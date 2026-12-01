from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy.orm import sessionmaker

from app.services.db import Base, create_db_engine, Document
from app.services.document_service import (
    DuplicateReservation,
    make_duplicate_finder,
    make_metadata_persister,
    make_reservation_rollbacker,
)


def _session():
    engine = create_db_engine(":memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, factory()


def _record(session, document_id, content_hash, status="ready", num_chunks=2):
    session.add(Document(
        document_id=document_id,
        source_type="pdf",
        source_name=document_id + ".pdf",
        num_chunks=num_chunks,
        status=status,
        warnings=[],
        content_hash=content_hash,
        created_at=datetime.now(timezone.utc),
    ))
    session.commit()


def test_new_hash_reservation_and_rollback():
    engine, db = _session()
    try:
        result = make_duplicate_finder(db)("hash-a")
        assert result == DuplicateReservation(False, None, 0, "NEW")
        make_reservation_rollbacker(db)()
        assert not db.in_transaction()
    finally:
        db.close()
        engine.dispose()


def test_ready_duplicate_returns_canonical_record():
    engine, db = _session()
    try:
        _record(db, "doc_a", "hash-a")
        result = make_duplicate_finder(db)("hash-a")
        assert result.reservation_status == "READY"
        assert result.content_ready is True
        assert result.canonical_document_id == "doc_a"
        assert result.canonical_chunk_count == 2
        make_reservation_rollbacker(db)()
    finally:
        db.close()
        engine.dispose()


def test_deleting_state_blocks_reuse():
    engine, db = _session()
    try:
        _record(db, "doc_a", "hash-a", status="deleting")
        result = make_duplicate_finder(db)("hash-a")
        assert result.reservation_status == "DELETING"
        assert result.content_ready is False
        make_reservation_rollbacker(db)()
    finally:
        db.close()
        engine.dispose()


def test_metadata_persister_creates_distinct_record_for_same_hash():
    engine, db = _session()
    try:
        _record(db, "doc_a", "hash-a")
        make_duplicate_finder(db)("hash-a")
        persist = make_metadata_persister(db, stored_path="/uploads/doc_b.pdf")
        persist({
            "document_id": "doc_b",
            "source_type": "pdf",
            "source_name": "second.pdf",
            "title": "Second",
            "url": None,
            "num_pages": 3,
            "num_chunks": 2,
            "content_hash": "hash-a",
        })
        rows = db.query(Document).filter(Document.content_hash == "hash-a").all()
        assert {row.document_id for row in rows} == {"doc_a", "doc_b"}
        assert len(rows) == 2
    finally:
        db.close()
        engine.dispose()


def test_failed_existing_record_is_not_mistaken_for_ready():
    engine, db = _session()
    try:
        _record(db, "doc_a", "hash-a", status="failed", num_chunks=0)
        result = make_duplicate_finder(db)("hash-a")
        assert result.reservation_status == "FAILED"
        assert result.content_ready is False
        make_reservation_rollbacker(db)()
    finally:
        db.close()
        engine.dispose()
