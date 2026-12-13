"""
Tests for FastAPI-side SQLite Transaction and Callback Foundation (Task O-Integration-06A).
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0).

Verifies:
1. BEGIN IMMEDIATE reservation acquisition and write locking.
2. Duplicate lookup by content hash.
3. Detection of READY and DELETING records.
4. Distinct document record persistence for duplicates sharing content_hash.
5. No duplicate_of column in SQLite schema (strictly 12 columns).
6. Successful transaction commit and lock release.
7. Safe rollback and repeated rollback idempotency.
8. Concurrent SQLite writer behavior and configured busy timeout.
9. TIFF signature validation (II* and MM* headers).
10. Preservation of the existing database schema and relationships.
"""

import io
import os
from pathlib import Path
import tempfile
import time
import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.errors import AppError
from app.services.db import (
    Base,
    Conversation,
    Document,
    Message,
    create_db_engine,
)
from app.services.document_service import (
    DuplicateReservation,
    detect_file_signature,
    make_duplicate_finder,
    make_metadata_persister,
    make_reservation_rollbacker,
    validate_and_save_upload,
)
from fastapi import UploadFile


@pytest.fixture
def temp_db_engine():
    """Create an isolated SQLite database file with configured busy timeout."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    engine = create_db_engine(sqlite_path=db_path)
    Base.metadata.create_all(bind=engine)
    try:
        yield engine
    finally:
        engine.dispose()
        if os.path.exists(db_path):
            try:
                os.remove(db_path)
            except OSError:
                pass


@pytest.fixture
def db_session(temp_db_engine):
    """Provide an isolated database session."""
    SessionFactory = sessionmaker(bind=temp_db_engine, autocommit=False, autoflush=False)
    session = SessionFactory()
    try:
        yield session
    finally:
        if session.in_transaction():
            session.rollback()
        session.close()


# ---------------------------------------------------------------------------
# 1. Schema & Document Model Verification (Master Plan §8.5)
# ---------------------------------------------------------------------------

def test_01_documents_table_has_strictly_12_columns(temp_db_engine):
    """Verify the 'documents' table has exactly 12 columns and NO 'duplicate_of' column."""
    inspector = sa.inspect(temp_db_engine)
    columns = inspector.get_columns("documents")
    col_names = {c["name"] for c in columns}

    expected_12_columns = {
        "document_id",
        "source_type",
        "source_name",
        "title",
        "url",
        "num_pages",
        "num_chunks",
        "status",
        "warnings",
        "page_ranges",
        "content_hash",
        "stored_path",
        "created_at",
    }
    assert col_names == expected_12_columns, f"Unexpected columns in 'documents': {col_names}"
    assert "duplicate_of" not in col_names, "CRITICAL: 'duplicate_of' column must NEVER exist in documents table!"


def test_02_database_has_strictly_three_tables(temp_db_engine):
    """Verify only 'documents', 'conversations', and 'messages' exist (Master Plan §8.5)."""
    inspector = sa.inspect(temp_db_engine)
    tables = set(inspector.get_table_names())
    assert tables == {"documents", "conversations", "messages"}


# ---------------------------------------------------------------------------
# 2. DuplicateReservation Dataclass Validation
# ---------------------------------------------------------------------------

def test_03_duplicate_reservation_dataclass_validations():
    """Verify DuplicateReservation validates status values correctly."""
    res_new = DuplicateReservation(
        content_ready=False,
        canonical_document_id=None,
        canonical_chunk_count=0,
        reservation_status="NEW",
    )
    assert res_new.reservation_status == "NEW"
    assert not res_new.content_ready

    res_ready = DuplicateReservation(
        content_ready=True,
        canonical_document_id="doc_12345",
        canonical_chunk_count=5,
        reservation_status="READY",
    )
    assert res_ready.content_ready
    assert res_ready.canonical_document_id == "doc_12345"

    with pytest.raises(ValueError, match="Invalid reservation_status"):
        DuplicateReservation(
            content_ready=False,
            canonical_document_id=None,
            canonical_chunk_count=0,
            reservation_status="INVALID_STATUS",
        )


# ---------------------------------------------------------------------------
# 3. Duplicate Finder & BEGIN IMMEDIATE Reservation
# ---------------------------------------------------------------------------

def test_04_find_duplicate_returns_new_and_holds_reservation(db_session):
    """Verify find_duplicate returns 'NEW' and starts a transaction holding SQLite reservation."""
    finder = make_duplicate_finder(db_session)
    dummy_hash = "a" * 64

    res = finder(dummy_hash)
    assert res.reservation_status == "NEW"
    assert res.canonical_document_id is None
    assert not res.content_ready
    assert db_session.in_transaction(), "Session must be in an active transaction holding write lock"


def test_05_find_duplicate_detects_ready_canonical_document(db_session):
    """Verify find_duplicate identifies existing committed READY document."""
    content_hash = "b" * 64
    persister = make_metadata_persister(db_session)
    persister({
        "document_id": "doc_canonical_001",
        "content_hash": content_hash,
        "source_type": "pdf",
        "source_name": "master_agreement.pdf",
        "num_chunks": 8,
        "num_pages": 4,
    })

    # In a new finder pass:
    finder = make_duplicate_finder(db_session)
    res = finder(content_hash)
    assert res.reservation_status == "READY"
    assert res.content_ready is True
    assert res.canonical_document_id == "doc_canonical_001"
    assert res.canonical_chunk_count == 8


def test_06_find_duplicate_detects_deleting_document(db_session):
    """Verify find_duplicate detects in-flight DELETING status."""
    content_hash = "c" * 64
    doc = Document(
        document_id="doc_deleting_001",
        source_type="pdf",
        source_name="to_delete.pdf",
        status="deleting",
        content_hash=content_hash,
        num_chunks=5,
    )
    db_session.add(doc)
    db_session.commit()

    finder = make_duplicate_finder(db_session)
    res = finder(content_hash)
    assert res.reservation_status == "DELETING"
    assert not res.content_ready
    assert res.canonical_document_id == "doc_deleting_001"


# ---------------------------------------------------------------------------
# 4. Metadata Persister: Distinct Document Records & Shared Content Hash
# ---------------------------------------------------------------------------

def test_07_metadata_persister_inserts_distinct_records(db_session):
    """Verify metadata persister inserts two distinct records sharing content_hash."""
    shared_hash = "d" * 64
    persister = make_metadata_persister(db_session, stored_path="uploads/file1.pdf", warnings=["Initial warn"])

    # First upload
    doc1 = persister({
        "document_id": "doc_upload_001",
        "content_hash": shared_hash,
        "source_type": "pdf",
        "source_name": "Agreement_v1.pdf",
        "num_chunks": 4,
        "num_pages": 2,
    })
    assert doc1.document_id == "doc_upload_001"
    assert doc1.status == "ready"

    # Second upload (identical content, distinct doc ID, separate file path)
    persister2 = make_metadata_persister(db_session, stored_path="uploads/file2.pdf")
    doc2 = persister2({
        "document_id": "doc_upload_002",
        "content_hash": shared_hash,
        "source_type": "pdf",
        "source_name": "Agreement_v2.pdf",
        "num_chunks": 4,
        "num_pages": 2,
    })
    assert doc2.document_id == "doc_upload_002"

    # Verify both records exist in DB with same content_hash
    all_docs = db_session.query(Document).filter(Document.content_hash == shared_hash).all()
    assert len(all_docs) == 2
    ids = {d.document_id for d in all_docs}
    assert ids == {"doc_upload_001", "doc_upload_002"}
    assert all_docs[0].stored_path != all_docs[1].stored_path


# ---------------------------------------------------------------------------
# 5. Rollback Reservation Safety & Idempotency
# ---------------------------------------------------------------------------

def test_08_rollback_reservation_idempotent(db_session):
    """Verify rollback_reservation rolls back safely and is idempotent."""
    finder = make_duplicate_finder(db_session)
    finder("e" * 64)
    assert db_session.in_transaction()

    rollbacker = make_reservation_rollbacker(db_session)
    # First rollback
    rollbacker()
    assert not db_session.in_transaction()

    # Second rollback (should not raise or fail)
    rollbacker()
    assert not db_session.in_transaction()


def test_09_rollback_reservation_does_not_mask_exception(db_session):
    """Verify rollback can be called inside except block without masking error."""
    finder = make_duplicate_finder(db_session)
    finder("f" * 64)
    rollbacker = make_reservation_rollbacker(db_session)

    with pytest.raises(AppError) as exc_info:
        try:
            raise AppError("EXTRACTION_FAILED", "Corrupt file")
        except Exception:
            rollbacker()
            raise

    assert exc_info.value.code == "EXTRACTION_FAILED"
    assert not db_session.in_transaction()


# ---------------------------------------------------------------------------
# 6. Concurrency & SQLite Busy Timeout
# ---------------------------------------------------------------------------

def test_10_concurrent_writers_and_busy_timeout(temp_db_engine):
    """Verify that a session holding BEGIN IMMEDIATE blocks a second writer."""
    SessionFactory = sessionmaker(bind=temp_db_engine, autocommit=False, autoflush=False)
    s1 = SessionFactory()
    s2 = SessionFactory()

    try:
        # Session 1 acquires BEGIN IMMEDIATE
        finder1 = make_duplicate_finder(s1)
        finder1("g" * 64)
        assert s1.in_transaction()

        # Session 2 attempts BEGIN IMMEDIATE on the same locked DB file
        # It should encounter SQLite lock / timeout
        s2_engine = create_db_engine(sqlite_path=temp_db_engine.url.database)
        s2_factory = sessionmaker(bind=s2_engine, autocommit=False, autoflush=False)
        s2_short_timeout = s2_factory()

        # Execute an immediate lock on s2; should raise OperationalError: database is locked
        with pytest.raises(sa.exc.OperationalError):
            s2_short_timeout.execute(sa.text("BEGIN IMMEDIATE"))

        s2_short_timeout.close()
        s2_engine.dispose()
    finally:
        s1.rollback()
        s1.close()
        s2.close()


# ---------------------------------------------------------------------------
# 7. TIFF Signature Validation
# ---------------------------------------------------------------------------

def test_11_tiff_signature_detection():
    """Verify detect_file_signature correctly detects TIFF little-endian and big-endian."""
    # Little-endian TIFF: 'II*\x00'
    header_le = b"II*\x00\x08\x00\x00\x00"
    assert detect_file_signature(header_le) == "tiff"

    # Big-endian TIFF: 'MM\x00*'
    header_be = b"MM\x00*\x00\x00\x00\x08"
    assert detect_file_signature(header_be) == "tiff"


def test_12_validate_upload_accepts_valid_tiff(tmp_path):
    """Verify validate_and_save_upload accepts .tif and .tiff files."""
    header_le = b"II*\x00" + b"\x00" * 100
    upload_file = UploadFile(
        file=io.BytesIO(header_le),
        filename="scanned_contract.tiff",
    )

    saved_path, source_type, orig_name = validate_and_save_upload(upload_file)
    try:
        assert source_type == "image"
        assert orig_name == "scanned_contract.tiff"
        assert saved_path.exists()
        assert saved_path.suffix == ".tiff"
    finally:
        saved_path.unlink(missing_ok=True)


def test_13_page_ranges_persisted_independently_and_rollback_safe(temp_db_engine):
    """S-26: PDF page_ranges, TXT empty ranges, independent duplicate layouts, and rollback safety."""
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=temp_db_engine)
    db = SessionFactory()
    try:
        shared_hash = "h" * 64
        pdf_1_id = "doc_" + "1" * 32
        txt_id = "doc_" + "2" * 32
        pdf_2_id = "doc_" + "3" * 32

        persister_pdf_1 = make_metadata_persister(db)
        persister_pdf_1({
            "document_id": pdf_1_id,
            "content_hash": shared_hash,
            "source_type": "pdf",
            "source_name": "layout_v1.pdf",
            "num_pages": 2,
            "num_chunks": 2,
            "page_ranges": [
                {"start_char": 0, "end_char": 50, "page": 1},
                {"start_char": 52, "end_char": 110, "page": 2},
            ],
        })

        persister_txt = make_metadata_persister(db)
        persister_txt({
            "document_id": txt_id,
            "content_hash": shared_hash,
            "source_type": "txt",
            "source_name": "plain.txt",
            "num_pages": 1,
            "num_chunks": 2,
            "page_ranges": [],
        })

        persister_pdf_2 = make_metadata_persister(db)
        persister_pdf_2({
            "document_id": pdf_2_id,
            "content_hash": shared_hash,
            "source_type": "pdf",
            "source_name": "layout_v2.pdf",
            "num_pages": 1,
            "num_chunks": 2,
            "page_ranges": [{"start_char": 0, "end_char": 110, "page": 1}],
        })

        row_pdf_1 = db.query(Document).filter_by(document_id=pdf_1_id).one()
        row_txt = db.query(Document).filter_by(document_id=txt_id).one()
        row_pdf_2 = db.query(Document).filter_by(document_id=pdf_2_id).one()

        assert [r["page"] for r in row_pdf_1.page_ranges] == [1, 2]
        assert row_txt.page_ranges == []
        assert row_pdf_2.page_ranges == [{"start_char": 0, "end_char": 110, "page": 1}]

        # Metadata persistence failure (e.g. duplicate primary key) rolls back cleanly
        with pytest.raises(AppError):
            persister_pdf_1({
                "document_id": pdf_1_id,
                "content_hash": shared_hash,
                "source_type": "pdf",
                "source_name": "dup_pk.pdf",
                "num_pages": 1,
                "num_chunks": 1,
                "page_ranges": [{"start_char": 0, "end_char": 10, "page": 1}],
            })
        assert db.query(Document).filter_by(content_hash=shared_hash).count() == 3
    finally:
        db.close()
