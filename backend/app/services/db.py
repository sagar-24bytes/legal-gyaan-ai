"""
SQLite Database and SQLAlchemy ORM Models for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 8.1, Section 8.5).

Owned by Ojasvi.

Persists:
1. documents: Document metadata, status, extraction stats, and file paths.
2. conversations: Document-associated conversation sessions.
3. messages: Chat history containing queries and structured AnswerResponse JSON.

Constraint (Master Plan §8.5):
Strictly three tables. Do NOT create tables for chunks, embeddings, or audit logs.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import Any, Generator

import sqlalchemy as sa
from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import (
    DeclarativeBase,
    Session,
    relationship,
    sessionmaker,
)

from app.config import settings

logger = logging.getLogger("legal_gyaan_ai.db")


# ---------------------------------------------------------------------------
# Custom Types
# ---------------------------------------------------------------------------

class UTCDateTime(sa.TypeDecorator):
    """DateTime type that guarantees timezone-aware UTC datetime values."""
    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        if value is not None:
            if not isinstance(value, datetime):
                raise TypeError(f"Expected datetime object, got {type(value)}")
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            else:
                value = value.astimezone(timezone.utc)
        return value

    def process_result_value(self, value: Any, dialect: Any) -> Any:
        if value is not None:
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            else:
                value = value.astimezone(timezone.utc)
        return value


# ---------------------------------------------------------------------------
# Declarative Base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""
    pass


# ---------------------------------------------------------------------------
# ORM Models (Master Plan §8.5: Exactly THREE tables)
# ---------------------------------------------------------------------------

class Document(Base):
    """
    Metadata for uploaded or ingested legal documents.
    Table: 'documents'
    """
    __tablename__ = "documents"

    document_id = Column(String(64), primary_key=True, index=True)
    source_type = Column(String(32), nullable=False)
    source_name = Column(String(255), nullable=False)
    title = Column(String(255), nullable=True)
    url = Column(String(2048), nullable=True)
    num_pages = Column(Integer, nullable=True, default=0)
    num_chunks = Column(Integer, nullable=False, default=0)
    status = Column(String(32), nullable=False, default="ready")
    warnings = Column(JSON, nullable=False, default=list)
    page_ranges = Column(JSON, nullable=False, default=list)
    content_hash = Column(String(64), nullable=True, index=True)
    stored_path = Column(String(1024), nullable=True)
    created_at = Column(
        UTCDateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    # Relationships: One document has multiple conversations
    conversations = relationship(
        "Conversation",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return f"<Document id={self.document_id} name={self.source_name!r} status={self.status}>"


class Conversation(Base):
    """
    Conversation session associated with a specific document.
    Table: 'conversations'
    """
    __tablename__ = "conversations"

    conversation_id = Column(String(64), primary_key=True, index=True)
    document_id = Column(
        String(64),
        ForeignKey("documents.document_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_at = Column(
        UTCDateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    # Relationships: Belongs to one Document, has many Messages
    document = relationship("Document", back_populates="conversations")
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Message.created_at",
    )

    def __repr__(self) -> str:
        return f"<Conversation id={self.conversation_id} doc_id={self.document_id}>"


class Message(Base):
    """
    Individual chat message in a conversation.
    Table: 'messages'
    """
    __tablename__ = "messages"

    message_id = Column(String(64), primary_key=True, index=True)
    conversation_id = Column(
        String(64),
        ForeignKey("conversations.conversation_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role = Column(String(32), nullable=False)  # "user" | "assistant"
    content_json = Column(JSON, nullable=False)
    created_at = Column(
        UTCDateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    # Relationships: Belongs to one Conversation
    conversation = relationship("Conversation", back_populates="messages")

    def __repr__(self) -> str:
        return f"<Message id={self.message_id} role={self.role}>"


# ---------------------------------------------------------------------------
# SQLite Foreign Key Pragma Listener
# ---------------------------------------------------------------------------

@event.listens_for(Engine, "connect")
def _set_sqlite_pragma(dbapi_connection: Any, connection_record: Any) -> None:
    """Enforce foreign key constraints on SQLite connections."""
    if "sqlite" in type(dbapi_connection).__module__:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


# ---------------------------------------------------------------------------
# Engine and Session Factory
# ---------------------------------------------------------------------------

def create_db_engine(sqlite_path: str | None = None) -> Engine:
    """
    Factory creating a configured SQLAlchemy engine for SQLite.
    Resolves relative paths cleanly.
    Passes configured timeout to SQLite connect_args for safe multi-process/thread concurrency.
    """
    raw_path = sqlite_path or str(settings.resolved_sqlite_path)
    if raw_path == ":memory:" or raw_path.startswith("sqlite://"):
        url = raw_path if raw_path.startswith("sqlite://") else f"sqlite:///{raw_path}"
    else:
        path = Path(raw_path)
        url = f"sqlite:///{path.resolve().as_posix()}"

    return sa.create_engine(
        url,
        connect_args={
            "check_same_thread": False,  # Needed for FastAPI / multi-threading
            "timeout": float(getattr(settings, "SQLITE_BUSY_TIMEOUT_S", 15.0)),  # SQLite busy timeout in seconds
        },
        echo=False,
    )


# Default engine and sessionmaker using settings.SQLITE_PATH
engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


# ---------------------------------------------------------------------------
# Database Initialization and Session Utilities
# ---------------------------------------------------------------------------

def init_db(target_engine: Engine | None = None) -> None:
    """
    Initialize SQLite database tables safely.
    Creates parent directories if missing and invokes metadata create_all.
    Idempotent: safe to run multiple times without data loss or dropping tables.
    """
    eng = target_engine or engine
    db_file = eng.url.database
    if db_file and db_file != ":memory:":
        db_path = Path(db_file)
        db_path.parent.mkdir(parents=True, exist_ok=True)

    Base.metadata.create_all(bind=eng)
    with eng.begin() as conn:
        cols = {row[1] for row in conn.execute(sa.text("PRAGMA table_info(documents)"))}
        if "page_ranges" not in cols:
            conn.execute(sa.text("ALTER TABLE documents ADD COLUMN page_ranges JSON NOT NULL DEFAULT '[]'"))
    logger.info("SQLite database tables initialized successfully.")


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency yielding a database session and ensuring proper close.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_context(target_sessionmaker: sessionmaker[Session] | None = None) -> Generator[Session, None, None]:
    """
    Context manager for obtaining a database session outside FastAPI HTTP requests.
    Rolls back transaction on error and guarantees session close.
    """
    factory = target_sessionmaker or SessionLocal
    db = factory()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
