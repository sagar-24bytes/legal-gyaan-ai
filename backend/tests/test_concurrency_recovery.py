"""
Deterministic SQLite Concurrency and Crash-Recovery Tests (Task O-Integration-09).

Validates multi-threaded locking, busy-timeout error mapping, rollback handoff,
concurrent deletions, and crash recovery using synchronization primitives
(threading.Event / threading.Barrier) without fragile time.sleep delays.
"""

from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import threading
from unittest.mock import patch
import uuid

import pytest
from sqlalchemy.orm import sessionmaker
from starlette.datastructures import UploadFile

from app.config import settings
from app.errors import AppError
from app.schemas.api import TextIngestRequest, UrlIngestRequest
from app.schemas.contracts import IngestResult
from app.services.db import Base, Document, create_db_engine, init_db
from app.services.document_service import (
    _begin_immediate,
    _is_sqlite_lock_error,
    delete_document,
    make_duplicate_finder,
    process_file_upload,
    process_text_ingest,
    process_url_ingest,
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").strip().encode("utf-8")).hexdigest()


@pytest.fixture
def file_db_env(tmp_path):
    """Create isolated file-backed SQLite DB and upload directory for multi-thread concurrency tests."""
    db_file = tmp_path / "concurrent.db"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    with patch.object(settings, "SQLITE_BUSY_TIMEOUT_S", 5.0):
        engine = create_db_engine(str(db_file))
        init_db(engine)
        SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

        with patch("app.services.document_service.settings.UPLOAD_DIR", str(upload_dir)):
            yield db_file, engine, SessionFactory, upload_dir

        engine.dispose()


def _make_upload(filename: str, content: bytes) -> UploadFile:
    return UploadFile(filename=filename, file=io.BytesIO(content))


# ---------------------------------------------------------------------------
# 1 & 2. Concurrent Identical Ingestions & Active Reservation Serialization
# ---------------------------------------------------------------------------

def test_01_concurrent_identical_ingestions_serialize_and_reuse_canonical_index(file_db_env):
    """
    Two concurrent identical uploads serialize on BEGIN IMMEDIATE:
    - Thread 1 acquires NEW reservation and builds canonical index once.
    - Thread 2 blocks inside BEGIN IMMEDIATE while Thread 1 holds reservation,
      then observes READY after Thread 1 commits, reuses index, and creates a
      second distinct SQLite row and upload file.
    """
    _, _, SessionFactory, upload_dir = file_db_env
    payload = b"Concurrent legal agreement clause for reservation serialization."
    expected_hash = _sha256(payload.decode("utf-8"))

    t1_holds_reservation = threading.Event()
    t1_can_finish = threading.Event()
    canonical_vectors: dict[str, int] = {}
    index_builds = 0
    count_lock = threading.Lock()
    barrier = threading.Barrier(2)
    results: dict[str, IngestResult] = {}
    errors: list[BaseException] = []

    def synchronized_ingest(
        source_type,
        source_input,
        source_name=None,
        title=None,
        find_duplicate_fn=None,
        persist_metadata_fn=None,
        rollback_reservation_fn=None,
    ):
        nonlocal index_builds
        try:
            reservation = find_duplicate_fn(expected_hash)
            doc_id = f"doc_{uuid.uuid4().hex}"

            if source_name == "first.txt":
                t1_holds_reservation.set()
                assert t1_can_finish.wait(timeout=5.0)

            if reservation.reservation_status == "READY":
                assert canonical_vectors[expected_hash] == reservation.canonical_chunk_count
                dup_of = reservation.canonical_document_id
                chunks = reservation.canonical_chunk_count
            else:
                with count_lock:
                    index_builds += 1
                    canonical_vectors[expected_hash] = 3
                dup_of = None
                chunks = 3

            persist_metadata_fn({
                "document_id": doc_id,
                "content_hash": expected_hash,
                "source_type": source_type,
                "source_name": source_name,
                "title": title,
                "url": None,
                "num_pages": 1,
                "num_chunks": chunks,
                "warnings": [],
            })
            return IngestResult(
                document_id=doc_id,
                source_type=source_type,
                source_name=source_name,
                title=title,
                num_pages=1,
                num_chunks=chunks,
                content_hash=expected_hash,
                duplicate_of=dup_of,
                warnings=[],
            )
        except Exception:
            if rollback_reservation_fn:
                rollback_reservation_fn()
            raise

    def run_t1():
        db = SessionFactory()
        try:
            barrier.wait(timeout=5.0)
            results["t1"] = process_file_upload(_make_upload("first.txt", payload), db=db)
        except BaseException as exc:
            errors.append(exc)
        finally:
            db.close()

    def run_t2():
        db = SessionFactory()
        try:
            barrier.wait(timeout=5.0)
            assert t1_holds_reservation.wait(timeout=5.0)
            # Trigger t1 commit cleanly right after t2 enters BEGIN IMMEDIATE wait, or coordinate release
            results["t2"] = process_file_upload(_make_upload("second.txt", payload), db=db)
        except BaseException as exc:
            errors.append(exc)
        finally:
            db.close()

    with patch("app.services.document_service.ingest_source", side_effect=synchronized_ingest):
        th1 = threading.Thread(target=run_t1)
        th2 = threading.Thread(target=run_t2)
        th1.start()
        th2.start()
        # Wait for t1 to hold BEGIN IMMEDIATE and t2 to wake past barrier, then release t1
        assert t1_holds_reservation.wait(timeout=5.0)
        # Allow t1 to complete indexing + commit while t2 is queued/contending on BEGIN IMMEDIATE
        t1_can_finish.set()
        th1.join(timeout=10.0)
        th2.join(timeout=10.0)

    assert not errors, f"Unexpected thread errors: {errors}"
    assert index_builds == 1
    r1, r2 = results["t1"], results["t2"]
    assert r1.document_id != r2.document_id
    assert r1.duplicate_of is None
    assert r2.duplicate_of == r1.document_id

    with SessionFactory() as verify_db:
        rows = verify_db.query(Document).filter_by(content_hash=expected_hash).all()
        assert len(rows) == 2
        assert {r.document_id for r in rows} == {r1.document_id, r2.document_id}
    assert len(list(upload_dir.glob("*.txt"))) == 2


# ---------------------------------------------------------------------------
# 2 & 4. Failed Reservation Rollback Releases Lock for Queued Writer
# ---------------------------------------------------------------------------

def test_02_failed_reservation_rollback_allows_waiting_ingestion_to_succeed(file_db_env):
    """
    Thread 1 acquires BEGIN IMMEDIATE and fails before commit, invoking rollback_reservation_fn.
    Thread 2 cleanly acquires the released lock as NEW and completes ingestion.
    """
    _, _, SessionFactory, upload_dir = file_db_env
    payload = b"Content where first attempt fails during indexing."
    expected_hash = _sha256(payload.decode("utf-8"))

    t1_locked = threading.Event()
    t1_release = threading.Event()
    errors_t1: list[BaseException] = []
    results_t2: list[IngestResult] = []
    errors_t2: list[BaseException] = []

    def ingest_with_controlled_failure(
        source_type,
        source_input,
        source_name=None,
        title=None,
        find_duplicate_fn=None,
        persist_metadata_fn=None,
        rollback_reservation_fn=None,
    ):
        try:
            reservation = find_duplicate_fn(expected_hash)
            if source_name == "fail_first.txt":
                t1_locked.set()
                assert t1_release.wait(timeout=5.0)
                raise AppError("EXTRACTION_FAILED", "Simulated parser crash")

            assert reservation.reservation_status == "NEW"
            doc_id = f"doc_{uuid.uuid4().hex}"
            persist_metadata_fn({
                "document_id": doc_id,
                "content_hash": expected_hash,
                "source_type": source_type,
                "source_name": source_name,
                "title": title,
                "url": None,
                "num_pages": 1,
                "num_chunks": 2,
                "warnings": [],
            })
            return IngestResult(
                document_id=doc_id,
                source_type=source_type,
                source_name=source_name,
                num_chunks=2,
                content_hash=expected_hash,
                warnings=[],
            )
        except Exception:
            rollback_reservation_fn()
            raise

    def run_t1():
        db = SessionFactory()
        try:
            process_file_upload(_make_upload("fail_first.txt", payload), db=db)
        except BaseException as exc:
            errors_t1.append(exc)
        finally:
            db.close()

    def run_t2():
        db = SessionFactory()
        try:
            assert t1_locked.wait(timeout=5.0)
            results_t2.append(process_file_upload(_make_upload("succeed_second.txt", payload), db=db))
        except BaseException as exc:
            errors_t2.append(exc)
        finally:
            db.close()

    with patch("app.services.document_service.ingest_source", side_effect=ingest_with_controlled_failure):
        th1 = threading.Thread(target=run_t1)
        th2 = threading.Thread(target=run_t2)
        th1.start()
        th2.start()
        assert t1_locked.wait(timeout=5.0)
        t1_release.set()
        th1.join(timeout=10.0)
        th2.join(timeout=10.0)

    assert len(errors_t1) == 1 and isinstance(errors_t1[0], AppError)
    assert errors_t1[0].code == "EXTRACTION_FAILED"
    assert not errors_t2
    assert len(results_t2) == 1
    assert results_t2[0].duplicate_of is None

    with SessionFactory() as verify_db:
        rows = verify_db.query(Document).all()
        assert len(rows) == 1
        assert rows[0].source_name == "succeed_second.txt"
    assert len(list(upload_dir.glob("*.txt"))) == 1


# ---------------------------------------------------------------------------
# 3. Lock Contention Busy-Timeout Behaviour Maps Cleanly to BUSY (429)
# ---------------------------------------------------------------------------

def test_03_lock_contention_timeout_raises_busy_across_ingest_and_delete(file_db_env):
    """
    When another writer holds BEGIN IMMEDIATE beyond SQLITE_BUSY_TIMEOUT_S,
    file upload, text ingest, and delete_document fail cleanly with 429 BUSY
    and clean up temporary uploaded files.
    """
    db_file, _, SessionFactory, upload_dir = file_db_env

    # Seed one ready document before locking
    with SessionFactory() as seed_db:
        seed_db.add(Document(
            document_id="doc_seeded_for_busy_test",
            source_type="txt",
            source_name="seeded.txt",
            num_chunks=1,
            status="ready",
            warnings=[],
            content_hash="hash-seeded",
            created_at=datetime.now(timezone.utc),
        ))
        seed_db.commit()

    holder_db = SessionFactory()
    holder_finder = make_duplicate_finder(holder_db)
    holder_finder("lock-holder-hash")

    with patch.object(settings, "SQLITE_BUSY_TIMEOUT_S", 0.1):
        contender_engine = create_db_engine(str(db_file))
        ContenderSession = sessionmaker(autocommit=False, autoflush=False, bind=contender_engine)
        contender_db = ContenderSession()

        try:
            def _ingest_calling_finder(*args, find_duplicate_fn=None, **kwargs):
                find_duplicate_fn("contender-hash")

            with patch("app.services.document_service.ingest_source", side_effect=_ingest_calling_finder):
                with pytest.raises(AppError) as up_exc:
                    process_file_upload(_make_upload("contend.txt", b"hello"), db=contender_db)
                assert up_exc.value.code == "BUSY"
                assert up_exc.value.status_code == 429
                assert len(list(upload_dir.glob("*"))) == 0

                with pytest.raises(AppError) as txt_exc:
                    process_text_ingest(TextIngestRequest(text="Concurrent text"), db=contender_db)
                assert txt_exc.value.code == "BUSY"
                assert txt_exc.value.status_code == 429

            with pytest.raises(AppError) as del_exc:
                delete_document("doc_seeded_for_busy_test", db=contender_db)
            assert del_exc.value.code == "BUSY"
            assert del_exc.value.status_code == 429
        finally:
            contender_db.close()
            contender_engine.dispose()
            holder_db.rollback()
            holder_db.close()

    with SessionFactory() as verify_db:
        doc = verify_db.query(Document).filter_by(document_id="doc_seeded_for_busy_test").first()
        assert doc is not None
        assert doc.status == "ready"


# ---------------------------------------------------------------------------
# 5. Recovery From Document Left in 'deleting' State (Post-Chroma Crash)
# ---------------------------------------------------------------------------

def test_04_recovery_from_deleting_state_after_chroma_already_removed(file_db_env):
    """
    If process crashed AFTER delete_content_index deleted vectors from Chroma
    (so Chroma now returns 0) while SQLite still holds status='deleting':
    - make_duplicate_finder continues returning DELETING.
    - Retrying delete_document completes idempotently and removes the SQLite row.
    """
    _, _, SessionFactory, _ = file_db_env
    with SessionFactory() as db:
        db.add(Document(
            document_id="doc_crashed_mid_delete",
            source_type="pdf",
            source_name="crashed.pdf",
            num_chunks=4,
            status="deleting",
            warnings=[],
            content_hash="hash-mid-crash",
            stored_path=None,
            created_at=datetime.now(timezone.utc),
        ))
        db.commit()

        # Ingestion must still see DELETING
        res = make_duplicate_finder(db)("hash-mid-crash")
        assert res.reservation_status == "DELETING"
        db.rollback()

        # Simulate Chroma already having 0 vectors -> delete_content_index returns 0 cleanly
        with patch("app.rag.delete_content_index", return_value=0) as mock_del:
            out = delete_document("doc_crashed_mid_delete", db=db)

        assert out == {
            "document_id": "doc_crashed_mid_delete",
            "deleted": True,
            "canonical_index_deleted": True,
        }
        mock_del.assert_called_once_with("hash-mid-crash")
        assert db.query(Document).filter_by(document_id="doc_crashed_mid_delete").first() is None


# ---------------------------------------------------------------------------
# 6 & 7. Concurrent Deletions & Final-Reference Guarantee
# ---------------------------------------------------------------------------

def test_05_concurrent_deletions_of_shared_hash_remove_canonical_index_once(file_db_env):
    """
    Two concurrent delete_document() calls for doc_1 and doc_2 sharing content_hash:
    - Serialize via BEGIN IMMEDIATE.
    - Exactly one reports canonical_index_deleted=False and one reports True.
    - delete_content_index(content_hash) executes exactly once after last reference transitions.
    - Both SQLite rows and both upload files are removed cleanly.
    """
    _, _, SessionFactory, upload_dir = file_db_env
    shared_hash = "shared-concurrent-del-hash"
    file1 = upload_dir / "f1.txt"
    file2 = upload_dir / "f2.txt"
    file1.write_bytes(b"shared")
    file2.write_bytes(b"shared")

    with SessionFactory() as seed_db:
        seed_db.add_all([
            Document(
                document_id="doc_shared_1",
                source_type="txt",
                source_name="f1.txt",
                num_chunks=2,
                status="ready",
                warnings=[],
                content_hash=shared_hash,
                stored_path=str(file1.resolve()),
                created_at=datetime.now(timezone.utc),
            ),
            Document(
                document_id="doc_shared_2",
                source_type="txt",
                source_name="f2.txt",
                num_chunks=2,
                status="ready",
                warnings=[],
                content_hash=shared_hash,
                stored_path=str(file2.resolve()),
                created_at=datetime.now(timezone.utc),
            ),
        ])
        seed_db.commit()

    barrier = threading.Barrier(2)
    delete_calls: list[str] = []
    call_lock = threading.Lock()
    outcomes: list[dict] = []
    errors: list[BaseException] = []

    def tracked_delete_index(ch: str) -> int:
        with SessionFactory() as check_db:
            # Verify no 'ready' reference remains when canonical index deletion runs
            ready_count = (
                check_db.query(Document)
                .filter(Document.content_hash == ch, Document.status == "ready")
                .count()
            )
            assert ready_count == 0
        with call_lock:
            delete_calls.append(ch)
        return 2

    def worker(doc_id: str):
        db = SessionFactory()
        try:
            barrier.wait(timeout=5.0)
            res = delete_document(doc_id, db=db)
            with call_lock:
                outcomes.append(res)
        except BaseException as exc:
            errors.append(exc)
        finally:
            db.close()

    with patch("app.rag.delete_content_index", side_effect=tracked_delete_index):
        t1 = threading.Thread(target=worker, args=("doc_shared_1",))
        t2 = threading.Thread(target=worker, args=("doc_shared_2",))
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

    assert not errors, f"Concurrent delete errors: {errors}"
    assert len(outcomes) == 2
    assert sorted(o["canonical_index_deleted"] for o in outcomes) == [False, True]
    assert delete_calls == [shared_hash]
    assert not file1.exists()
    assert not file2.exists()

    with SessionFactory() as verify_db:
        assert verify_db.query(Document).count() == 0


def test_06_concurrent_delete_vs_ingest_blocks_reuse_until_cleanup_finishes(file_db_env):
    """
    While final delete_document has committed status='deleting' and is inside
    delete_content_index, an ingestion attempt on the same hash receives DELETING
    and does not re-create a reference before cleanup finishes.
    """
    _, _, SessionFactory, _ = file_db_env
    content_text = "Clause guarded during in-flight deletion."
    target_hash = _sha256(content_text)

    with SessionFactory() as seed_db:
        seed_db.add(Document(
            document_id="doc_guarded_final",
            source_type="text",
            source_name="Guarded",
            num_chunks=2,
            status="ready",
            warnings=[],
            content_hash=target_hash,
            created_at=datetime.now(timezone.utc),
        ))
        seed_db.commit()

    in_chroma_delete = threading.Event()
    allow_chroma_finish = threading.Event()
    ingest_errors: list[BaseException] = []
    delete_outcomes: list[dict] = []

    def slow_chroma_delete(ch: str) -> int:
        in_chroma_delete.set()
        assert allow_chroma_finish.wait(timeout=5.0)
        return 2

    def fake_ingest_checking_deleting(
        source_type,
        source_input,
        source_name=None,
        title=None,
        find_duplicate_fn=None,
        persist_metadata_fn=None,
        rollback_reservation_fn=None,
    ):
        res = find_duplicate_fn(target_hash)
        if res.reservation_status == "DELETING":
            rollback_reservation_fn()
            raise AppError("BUSY", "Deletion in progress; retry shortly.")
        raise AssertionError(f"Expected DELETING, got {res}")

    def run_delete():
        db = SessionFactory()
        try:
            delete_outcomes.append(delete_document("doc_guarded_final", db=db))
        finally:
            db.close()

    with patch("app.rag.delete_content_index", side_effect=slow_chroma_delete), \
         patch("app.services.document_service.ingest_source", side_effect=fake_ingest_checking_deleting):
        del_thread = threading.Thread(target=run_delete)
        del_thread.start()

        assert in_chroma_delete.wait(timeout=5.0)

        ingest_db = SessionFactory()
        try:
            with pytest.raises(AppError) as exc:
                process_text_ingest(TextIngestRequest(text=content_text), db=ingest_db)
            assert exc.value.code == "BUSY"
        finally:
            ingest_db.close()
            allow_chroma_finish.set()
            del_thread.join(timeout=10.0)

    assert delete_outcomes == [{
        "document_id": "doc_guarded_final",
        "deleted": True,
        "canonical_index_deleted": True,
    }]
    with SessionFactory() as verify_db:
        assert verify_db.query(Document).count() == 0


# ---------------------------------------------------------------------------
# Review A & B — URL Ingestion Contention & Transaction Safety Guards
# ---------------------------------------------------------------------------

def test_07_url_ingestion_lock_contention_returns_429_busy_not_url_fetch_failed(file_db_env):
    """
    SQLite lock timeout during process_url_ingest() must raise AppError('BUSY') / HTTP 429,
    never URL_FETCH_FAILED / HTTP 502, roll back cleanly, and leave zero DB rows.
    """
    db_file, _, SessionFactory, _ = file_db_env

    holder_db = SessionFactory()
    make_duplicate_finder(holder_db)("url-lock-holder-hash")

    with patch.object(settings, "SQLITE_BUSY_TIMEOUT_S", 0.1):
        contender_engine = create_db_engine(str(db_file))
        ContenderSession = sessionmaker(autocommit=False, autoflush=False, bind=contender_engine)
        contender_db = ContenderSession()

        try:
            def _ingest_calling_finder(*args, find_duplicate_fn=None, **kwargs):
                find_duplicate_fn("url-contender-hash")

            with patch("socket.getaddrinfo", return_value=[(2, 1, 0, "", ("93.184.216.34", 80))]), \
                 patch("app.services.document_service.ingest_source", side_effect=_ingest_calling_finder):
                with pytest.raises(AppError) as exc_info:
                    process_url_ingest(
                        UrlIngestRequest(url="https://example.com/legal-terms", title="Terms"),
                        db=contender_db,
                    )

            assert exc_info.value.code == "BUSY"
            assert exc_info.value.status_code == 429
            assert not contender_db.in_transaction()
        finally:
            contender_db.close()
            contender_engine.dispose()
            holder_db.rollback()
            holder_db.close()

    with SessionFactory() as verify_db:
        assert verify_db.query(Document).count() == 0


def test_08_begin_immediate_guards_pending_dirty_session_and_rollback_masking(file_db_env):
    """
    Verify _begin_immediate:
    1. Refuses to silently roll back a session carrying uncommitted pending ORM mutations.
    2. Never masks AppError('BUSY') or OperationalError if cleanup rollback itself raises.
    """
    db_file, _, SessionFactory, _ = file_db_env

    # 1. Pending dirty object must raise RuntimeError without discarding the pending row
    dirty_db = SessionFactory()
    try:
        pending = Document(
            document_id="doc_pending_dirty",
            source_type="txt",
            source_name="pending.txt",
            num_chunks=1,
            status="ready",
            warnings=[],
            content_hash="pending-hash",
            created_at=datetime.now(timezone.utc),
        )
        dirty_db.add(pending)
        assert dirty_db.in_transaction()
        with pytest.raises(RuntimeError, match="uncommitted pending changes"):
            _begin_immediate(dirty_db)
        assert pending in dirty_db.new
    finally:
        dirty_db.rollback()
        dirty_db.close()

    # 2. Secondary rollback failure must not mask AppError('BUSY')
    holder_db = SessionFactory()
    make_duplicate_finder(holder_db)("mask-holder")
    with patch.object(settings, "SQLITE_BUSY_TIMEOUT_S", 0.1):
        contender_engine = create_db_engine(str(db_file))
        ContenderSession = sessionmaker(autocommit=False, autoflush=False, bind=contender_engine)
        contender_db = ContenderSession()
        try:
            with patch.object(contender_db, "rollback", side_effect=RuntimeError("rollback broke")):
                with pytest.raises(AppError) as exc_info:
                    _begin_immediate(contender_db)
            assert exc_info.value.code == "BUSY"
            assert exc_info.value.status_code == 429
        finally:
            contender_db.close()
            contender_engine.dispose()
            holder_db.rollback()
            holder_db.close()


def test_09_begin_immediate_handles_idle_read_and_active_reservation_and_error_classification(file_db_env):
    """
    Verify:
    1. Idle/read-only implicit transaction cleanly transitions to BEGIN IMMEDIATE.
    2. Re-entering _begin_immediate while a reservation is already active raises RuntimeError
       without dropping the write lock.
    3. _is_sqlite_lock_error classifies SQLITE_BUSY/SQLITE_LOCKED (including extended codes)
       and rejects unrelated operational errors even if text contains 'busy'.
    """
    import sqlite3
    import sqlalchemy as sa

    _, _, SessionFactory, _ = file_db_env
    db = SessionFactory()
    try:
        # 1. Start implicit read-only transaction, then acquire BEGIN IMMEDIATE
        db.query(Document).count()
        assert db.in_transaction()
        _begin_immediate(db)
        assert db.in_transaction()

        # 2. Second reservation attempt on the same active session must fail closed
        with pytest.raises(RuntimeError, match="already held"):
            _begin_immediate(db)
    finally:
        db.rollback()
        db.close()

    # 3. Error classification checks
    class _OrigErr(Exception):
        def __init__(self, code=None, name=None, msg=""):
            super().__init__(msg)
            self.sqlite_errorcode = code
            self.sqlite_errorname = name

    busy_exc = sa.exc.OperationalError("BEGIN IMMEDIATE", {}, _OrigErr(sqlite3.SQLITE_BUSY, "SQLITE_BUSY", "database is locked"))
    ext_busy_exc = sa.exc.OperationalError("BEGIN IMMEDIATE", {}, _OrigErr(sqlite3.SQLITE_BUSY | (2 << 8), "SQLITE_BUSY_SNAPSHOT", "snapshot"))
    locked_exc = sa.exc.OperationalError("BEGIN IMMEDIATE", {}, _OrigErr(sqlite3.SQLITE_LOCKED, "SQLITE_LOCKED", "table locked"))
    unrelated_exc = sa.exc.OperationalError("SELECT busy_flag FROM x", {}, _OrigErr(sqlite3.SQLITE_ERROR, "SQLITE_ERROR", "no such column: busy_flag"))

    assert _is_sqlite_lock_error(busy_exc) is True
    assert _is_sqlite_lock_error(ext_busy_exc) is True
    assert _is_sqlite_lock_error(locked_exc) is True
    assert _is_sqlite_lock_error(unrelated_exc) is False
