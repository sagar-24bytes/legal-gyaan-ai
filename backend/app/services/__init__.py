"""
Services package for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 8.1, Section 8.5).
"""

from app.services.db import (
    Base,
    Conversation,
    Document,
    Message,
    SessionLocal,
    UTCDateTime,
    create_db_engine,
    engine,
    get_db,
    get_db_context,
    init_db,
)

__all__ = [
    "Base",
    "Conversation",
    "Document",
    "Message",
    "SessionLocal",
    "UTCDateTime",
    "create_db_engine",
    "engine",
    "get_db",
    "get_db_context",
    "init_db",
]
