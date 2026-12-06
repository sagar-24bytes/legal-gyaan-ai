"""
Unit tests for Task F-03: SQLite Database Integration & ORM Models.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 8.1, Section 8.5).

Covers all 12 mandatory verification areas:
1. Database engine initialization.
2. Database creation when the database file does not exist.
3. Table creation (strictly documents, conversations, messages).
4. Document model creation and retrieval.
5. Conversation-to-document relationship.
6. Message-to-conversation relationship.
7. JSON serialization and deserialization for warnings and content_json.
8. UTC timestamp handling.
9. Foreign key constraints and cascade deletion.
10. Database session cleanup.
11. Repeated initialization without data loss.
12. Persistence after closing and reopening a database connection.
"""

from datetime import datetime, timezone
from pathlib import Path
import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.services.db import (
    Base,
    Conversation,
    Document,
    Message,
    UTCDateTime,
    create_db_engine,
    get_db,
    get_db_context,
    init_db,
)


@pytest.fixture
def mem_db():
    """In-memory SQLite database engine with foreign keys enabled."""
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    init_db(engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    yield engine, Session
    engine.dispose()


@pytest.fixture
def file_db(tmp_path):
    """File-backed temporary SQLite database engine."""
    db_file = tmp_path / "test_app.db"
    engine = create_db_engine(str(db_file))
    init_db(engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    yield engine, Session, db_file
    engine.dispose()


# ===========================================================================
# 1. Engine Initialization Tests
# ===========================================================================

def test_01_database_engine_initialization():
    """Verify create_db_engine configures SQLite engine with check_same_thread=False."""
    eng = create_db_engine(":memory:")
    assert eng.name == "sqlite"
    assert eng.dialect.name == "sqlite"

    with eng.connect() as conn:
        result = conn.execute(sa.text("PRAGMA foreign_keys")).scalar()
        assert result == 1, "PRAGMA foreign_keys must be enabled"


# ===========================================================================
# 2. Database File Creation When Missing
# ===========================================================================

def test_02_database_creation_when_file_does_not_exist(tmp_path):
    """Verify init_db creates parent directories and database file if missing."""
    nested_dir = tmp_path / "deep" / "storage"
    db_file = nested_dir / "meta.db"
    assert not nested_dir.exists()
    assert not db_file.exists()

    eng = create_db_engine(str(db_file))
    init_db(eng)

    assert nested_dir.exists()
    assert db_file.exists()
    eng.dispose()


# ===========================================================================
# 3. Table Creation Tests (Strictly 3 Tables: documents, conversations, messages)
# ===========================================================================

def test_03_table_creation(mem_db):
    """
    Verify metadata table creation.
    Strictly THREE tables must exist: documents, conversations, messages.
    No Chunk, QueryLog, or extraneous tables.
    """
    engine, _ = mem_db
    inspector = sa.inspect(engine)
    table_names = set(inspector.get_table_names())

    assert table_names == {"documents", "conversations", "messages"}

    # Verify documents table columns
    doc_cols = {col["name"] for col in inspector.get_columns("documents")}
    expected_doc_cols = {
        "document_id", "source_type", "source_name", "title", "url",
        "num_pages", "num_chunks", "status", "warnings", "content_hash",
        "stored_path", "created_at",
    }
    assert expected_doc_cols.issubset(doc_cols)

    # Verify conversations table columns
    conv_cols = {col["name"] for col in inspector.get_columns("conversations")}
    assert {"conversation_id", "document_id", "created_at"}.issubset(conv_cols)

    # Verify messages table columns
    msg_cols = {col["name"] for col in inspector.get_columns("messages")}
    assert {"message_id", "conversation_id", "role", "content_json", "created_at"}.issubset(msg_cols)


# ===========================================================================
# 4. Document Model Creation and Retrieval
# ===========================================================================

def test_04_document_model_creation_and_retrieval(mem_db):
    """Verify document record insertion, querying, and field integrity."""
    _, Session = mem_db
    with Session() as session:
        doc = Document(
            document_id="doc_a1b2c3d4e5f67890123456789abcdef0",
            source_type="pdf",
            source_name="master_services_agreement.pdf",
            title="Master Services Agreement",
            url=None,
            num_pages=15,
            num_chunks=42,
            status="ready",
            warnings=["Page 4 header unreadable"],
            content_hash="sha256_mock_hash_9876543210",
            stored_path="./backend/data/uploads/sample.pdf",
        )
        session.add(doc)
        session.commit()

    with Session() as session:
        retrieved = session.query(Document).filter_by(
            document_id="doc_a1b2c3d4e5f67890123456789abcdef0"
        ).first()

        assert retrieved is not None
        assert retrieved.source_type == "pdf"
        assert retrieved.source_name == "master_services_agreement.pdf"
        assert retrieved.title == "Master Services Agreement"
        assert retrieved.num_pages == 15
        assert retrieved.num_chunks == 42
        assert retrieved.status == "ready"
        assert retrieved.warnings == ["Page 4 header unreadable"]
        assert retrieved.content_hash == "sha256_mock_hash_9876543210"
        assert retrieved.stored_path == "./backend/data/uploads/sample.pdf"
        assert isinstance(retrieved.created_at, datetime)
        assert "<Document" in repr(retrieved)


# ===========================================================================
# 5. Conversation-to-Document Relationship
# ===========================================================================

def test_05_conversation_to_document_relationship(mem_db):
    """Verify one-to-many relationship between Document and Conversation."""
    _, Session = mem_db
    doc_id = "doc_rel_test_1"

    with Session() as session:
        doc = Document(
            document_id=doc_id,
            source_type="txt",
            source_name="terms.txt",
            num_chunks=3,
            status="ready",
        )
        conv1 = Conversation(conversation_id="conv_1", document=doc)
        conv2 = Conversation(conversation_id="conv_2", document=doc)
        session.add_all([doc, conv1, conv2])
        session.commit()

    with Session() as session:
        queried_doc = session.query(Document).filter_by(document_id=doc_id).first()
        assert queried_doc is not None
        assert len(queried_doc.conversations) == 2
        conv_ids = {c.conversation_id for c in queried_doc.conversations}
        assert conv_ids == {"conv_1", "conv_2"}

        queried_conv = session.query(Conversation).filter_by(conversation_id="conv_1").first()
        assert queried_conv.document.document_id == doc_id
        assert "<Conversation" in repr(queried_conv)


# ===========================================================================
# 6. Message-to-Conversation Relationship
# ===========================================================================

def test_06_message_to_conversation_relationship(mem_db):
    """Verify one-to-many relationship between Conversation and Message."""
    _, Session = mem_db

    with Session() as session:
        doc = Document(
            document_id="doc_msg_test",
            source_type="text",
            source_name="pasted.txt",
            num_chunks=1,
            status="ready",
        )
        conv = Conversation(conversation_id="conv_msg_test", document=doc)
        msg1 = Message(
            message_id="msg_1",
            conversation=conv,
            role="user",
            content_json={"question": "What is the penalty?"},
        )
        msg2 = Message(
            message_id="msg_2",
            conversation=conv,
            role="assistant",
            content_json={"answer": "The penalty is $500."},
        )
        session.add_all([doc, conv, msg1, msg2])
        session.commit()

    with Session() as session:
        queried_conv = session.query(Conversation).filter_by(conversation_id="conv_msg_test").first()
        assert queried_conv is not None
        assert len(queried_conv.messages) == 2
        assert queried_conv.messages[0].role == "user"
        assert queried_conv.messages[1].role == "assistant"
        assert queried_conv.messages[0].content_json == {"question": "What is the penalty?"}
        assert queried_conv.messages[0].conversation.conversation_id == "conv_msg_test"
        assert "<Message" in repr(queried_conv.messages[0])


# ===========================================================================
# 7. JSON Serialization and Deserialization
# ===========================================================================

def test_07_json_serialization_deserialization(mem_db):
    """Verify JSON fields (warnings list, content_json dict/structure) serialize and deserialize cleanly."""
    _, Session = mem_db

    warnings_payload = [
        "Warning: Low DPI scan on page 2",
        "Warning: Potential truncated table on page 5",
    ]
    structured_assistant_payload = {
        "status": "answered",
        "answer": "The governing law is the laws of Delaware.",
        "claims": [
            {"text": "The agreement is governed by Delaware law.", "citation_indices": [0]}
        ],
        "citations": [
            {
                "chunk_id": "chunk_delaware_01",
                "quote": "This Agreement shall be governed by Delaware law.",
                "source_type": "pdf",
                "source_name": "contract.pdf",
                "page": 12,
            }
        ],
        "warnings": [],
        "retry_count": 0,
        "latency_ms": 320,
    }

    with Session() as session:
        doc = Document(
            document_id="doc_json_test",
            source_type="pdf",
            source_name="contract.pdf",
            num_chunks=5,
            status="ready",
            warnings=warnings_payload,
        )
        conv = Conversation(conversation_id="conv_json_test", document=doc)
        msg = Message(
            message_id="msg_json_test",
            conversation=conv,
            role="assistant",
            content_json=structured_assistant_payload,
        )
        session.add_all([doc, conv, msg])
        session.commit()

    with Session() as session:
        retrieved_doc = session.query(Document).filter_by(document_id="doc_json_test").first()
        retrieved_msg = session.query(Message).filter_by(message_id="msg_json_test").first()

        # Check Document warnings
        assert isinstance(retrieved_doc.warnings, list)
        assert len(retrieved_doc.warnings) == 2
        assert retrieved_doc.warnings[0] == "Warning: Low DPI scan on page 2"

        # Check Message content_json
        assert isinstance(retrieved_msg.content_json, dict)
        assert retrieved_msg.content_json["status"] == "answered"
        assert retrieved_msg.content_json["answer"] == "The governing law is the laws of Delaware."
        assert len(retrieved_msg.content_json["citations"]) == 1
        assert retrieved_msg.content_json["citations"][0]["chunk_id"] == "chunk_delaware_01"


# ===========================================================================
# 8. UTC Timestamp Handling
# ===========================================================================

def test_08_utc_timestamp_handling(mem_db):
    """Verify UTCDateTime type decorator enforces timezone-aware UTC timestamps."""
    _, Session = mem_db

    with Session() as session:
        doc = Document(
            document_id="doc_time_test",
            source_type="txt",
            source_name="notice.txt",
            num_chunks=1,
            status="ready",
        )
        session.add(doc)
        session.commit()

    with Session() as session:
        retrieved = session.query(Document).filter_by(document_id="doc_time_test").first()
        assert retrieved.created_at is not None
        assert retrieved.created_at.tzinfo is not None
        assert retrieved.created_at.tzinfo == timezone.utc

    # Verify passing explicit naive datetime gets assigned UTC timezone
    with Session() as session:
        naive_dt = datetime(2026, 6, 15, 10, 30, 0)
        doc2 = Document(
            document_id="doc_time_test_2",
            source_type="txt",
            source_name="notice2.txt",
            num_chunks=1,
            status="ready",
            created_at=naive_dt,
        )
        session.add(doc2)
        session.commit()

    with Session() as session:
        retrieved2 = session.query(Document).filter_by(document_id="doc_time_test_2").first()
        assert retrieved2.created_at.tzinfo == timezone.utc
        assert retrieved2.created_at.year == 2026
        assert retrieved2.created_at.month == 6


# ===========================================================================
# 9. Foreign Key Constraints and Cascade Deletion
# ===========================================================================

def test_09_foreign_key_constraints(mem_db):
    """Verify foreign key enforcement on insert and CASCADE behavior on delete."""
    _, Session = mem_db

    # 1. Invalid foreign key on Conversation insert
    with Session() as session:
        orphan_conv = Conversation(
            conversation_id="orphan_conv",
            document_id="non_existent_document_id",
        )
        session.add(orphan_conv)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

    # 2. Invalid foreign key on Message insert
    with Session() as session:
        orphan_msg = Message(
            message_id="orphan_msg",
            conversation_id="non_existent_conv_id",
            role="user",
            content_json={"text": "hello"},
        )
        session.add(orphan_msg)
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

    # 3. Cascade deletion: deleting Document deletes Conversations and Messages
    with Session() as session:
        doc = Document(
            document_id="doc_cascade_test",
            source_type="pdf",
            source_name="del.pdf",
            num_chunks=1,
            status="ready",
        )
        conv = Conversation(conversation_id="conv_cascade_test", document=doc)
        msg = Message(
            message_id="msg_cascade_test",
            conversation=conv,
            role="user",
            content_json={"q": "cascade?"},
        )
        session.add_all([doc, conv, msg])
        session.commit()

    # Delete the document
    with Session() as session:
        doc = session.query(Document).filter_by(document_id="doc_cascade_test").first()
        session.delete(doc)
        session.commit()

    # Verify conversation and message are deleted
    with Session() as session:
        assert session.query(Document).filter_by(document_id="doc_cascade_test").first() is None
        assert session.query(Conversation).filter_by(conversation_id="conv_cascade_test").first() is None
        assert session.query(Message).filter_by(message_id="msg_cascade_test").first() is None


# ===========================================================================
# 10. Database Session Cleanup
# ===========================================================================

def test_10_database_session_cleanup():
    """Verify get_db dependency and get_db_context close sessions reliably."""
    from unittest.mock import MagicMock

    # 1. Test get_db generator closes session
    gen = get_db()
    sess = next(gen)
    assert isinstance(sess, sa.orm.Session)
    sess.close = MagicMock(wraps=sess.close)

    try:
        next(gen)
    except StopIteration:
        pass
    assert sess.close.called, "get_db must call session.close() in finally block"

    # 2. Test get_db_context calls rollback and close on exception
    mock_session = MagicMock(spec=sa.orm.Session)
    mock_factory = MagicMock(return_value=mock_session)

    with pytest.raises(ValueError, match="simulated failure"):
        with get_db_context(target_sessionmaker=mock_factory):
            raise ValueError("simulated failure")

    assert mock_session.rollback.called, "get_db_context must call rollback on exception"
    assert mock_session.close.called, "get_db_context must call close in finally block"


# ===========================================================================
# 11. Repeated Initialization Without Data Loss
# ===========================================================================

def test_11_repeated_initialization_without_data_loss(file_db):
    """Verify init_db is idempotent and does not drop or overwrite existing tables."""
    engine, Session, _ = file_db

    # Insert a record
    with Session() as session:
        doc = Document(
            document_id="doc_idempotent_test",
            source_type="txt",
            source_name="stable.txt",
            num_chunks=2,
            status="ready",
        )
        session.add(doc)
        session.commit()

    # Call init_db repeatedly
    init_db(engine)
    init_db(engine)

    # Verify record still exists
    with Session() as session:
        retrieved = session.query(Document).filter_by(document_id="doc_idempotent_test").first()
        assert retrieved is not None
        assert retrieved.source_name == "stable.txt"


# ===========================================================================
# 12. Persistence Across Closing and Reopening Connections
# ===========================================================================

def test_12_persistence_after_closing_and_reopening(tmp_path):
    """Verify database records persist across engine restarts and new connections."""
    db_path = tmp_path / "persistent_storage.db"

    # Stage 1: Create engine, init db, insert data, and dispose engine
    engine1 = create_db_engine(str(db_path))
    init_db(engine1)
    Session1 = sessionmaker(autocommit=False, autoflush=False, bind=engine1)

    with Session1() as session:
        doc = Document(
            document_id="doc_persist_123",
            source_type="pdf",
            source_name="contract_v1.pdf",
            title="Non-Disclosure Agreement",
            num_pages=3,
            num_chunks=7,
            status="ready",
            content_hash="hash_persist_999",
        )
        conv = Conversation(conversation_id="conv_persist_456", document=doc)
        msg = Message(
            message_id="msg_persist_789",
            conversation=conv,
            role="user",
            content_json={"query": "Is confidentiality indefinite?"},
        )
        session.add_all([doc, conv, msg])
        session.commit()

    engine1.dispose()

    # Stage 2: Reopen with fresh engine pointing to the exact same file
    engine2 = create_db_engine(str(db_path))
    Session2 = sessionmaker(autocommit=False, autoflush=False, bind=engine2)

    with Session2() as session:
        doc = session.query(Document).filter_by(document_id="doc_persist_123").first()
        assert doc is not None
        assert doc.source_name == "contract_v1.pdf"
        assert doc.title == "Non-Disclosure Agreement"
        assert doc.num_pages == 3
        assert doc.num_chunks == 7

        assert len(doc.conversations) == 1
        conv = doc.conversations[0]
        assert conv.conversation_id == "conv_persist_456"

        assert len(conv.messages) == 1
        msg = conv.messages[0]
        assert msg.message_id == "msg_persist_789"
        assert msg.content_json == {"query": "Is confidentiality indefinite?"}

    engine2.dispose()
