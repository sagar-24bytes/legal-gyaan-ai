"""
Focused Unit Tests for Reservation-Based Canonical Ingestion (Tasks S-07 & S-18)

Covers all 13 S-18 requirements:
1. NEW content hash is indexed and verified before metadata persistence.
2. Every ingestion event gets a distinct document_id.
3. Repeated identical content reuses the READY canonical index.
4. READY duplicate ingestion does not trigger embedding or vector-add operations.
5. READY duplicate metadata persistence failure does NOT delete existing vectors.
6. NEW ingestion failure cleans up only the newly created hash index.
7. rollback_reservation_fn is invoked on failure.
8. DELETING content is rejected without indexing or metadata persistence.
9. FAILED/incomplete content is not treated as READY.
10. Missing expected IDs cause verification failure and cleanup for NEW reservation.
11. Partial callback configuration fails clearly.
12. No duplicate-detection path relies on document_id metadata.
13. Content hashing determinism, normalization, PDF page metadata, and empty rejections.
"""

import os
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("HF_HUB_OFFLINE", "1")

backend_dir = Path(__file__).resolve().parent.parent.parent
rag_dir = backend_dir / "app" / "rag"
if str(rag_dir) not in sys.path:
    sys.path.insert(0, str(rag_dir))
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
from langchain_core.documents import Document

from app.errors import AppError
from ingestion import (
    DuplicateReservation,
    IngestionOutcome,
    compute_content_hash,
    generate_document_id,
    ingest_documents,
)
from vectorstore import (
    get_hash_chunk_count,
    get_vector_store,
    hash_index_exists,
    reset_vector_stores,
)


@pytest.fixture(autouse=True)
def cleanup_stores():
    yield
    reset_vector_stores()


# --- A. Content Hashing & Document IDs ---


def test_content_hash_determinism_normalization_and_empty_rejection():
    doc1 = Document(page_content="Line one.\r\nLine two.  ")
    doc2 = Document(page_content="  Line one.\nLine two.")
    doc_diff = Document(page_content="Line one.\nLine three.")

    h1 = compute_content_hash([doc1])
    h2 = compute_content_hash([doc2])
    h_diff = compute_content_hash([doc_diff])

    assert len(h1) == 64 and h1 == h2 and h1 != h_diff
    assert compute_content_hash([doc1, doc_diff]) != compute_content_hash([doc_diff, doc1])

    with pytest.raises(ValueError, match="empty document list"):
        compute_content_hash([])
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        compute_content_hash([Document(page_content="   \n\t  ")])


def test_document_id_format_and_uniqueness():
    id1 = generate_document_id()
    id2 = generate_document_id()
    assert re.match(r"^doc_[0-9a-f]{32}$", id1)
    assert re.match(r"^doc_[0-9a-f]{32}$", id2)
    assert id1 != id2


# --- B. Reservation Workflow (S-18) ---


def test_new_ingestion_indexes_verifies_then_persists_metadata():
    """Tests 1 & 2: NEW content is indexed, verified, then persisted; each event gets a fresh document_id."""
    doc = Document(
        page_content="A tenant must give 30 days written notice before terminating the rental agreement.",
        metadata={"source_type": "txt", "source_name": "lease.txt"},
    )
    events: list[str] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        def find_dup(_h: str):
            events.append("find_duplicate")
            return DuplicateReservation(reservation_status="NEW", content_ready=False)

        def persist_meta(rec: dict):
            # Vectors must already exist and be verified when persist_metadata_fn runs
            assert hash_index_exists(rec["content_hash"], persist_directory=tmp_dir) is True
            events.append("persist_metadata")

        res = ingest_documents(
            [doc],
            source_type="txt",
            source_name="lease.txt",
            find_duplicate_fn=find_dup,
            persist_metadata_fn=persist_meta,
            rollback_reservation_fn=lambda: events.append("rollback"),
            persist_directory=tmp_dir,
        )

        assert isinstance(res, IngestionOutcome)
        assert res.is_duplicate is False
        assert res.duplicate_of is None
        assert res.num_chunks == 1
        assert events == ["find_duplicate", "persist_metadata"]

        store = get_vector_store(tmp_dir)
        stored = store.get(where={"content_hash": res.content_hash})
        assert len(stored["ids"]) == 1
        assert stored["ids"][0] == f"{res.content_hash}_chunk_0000"
        assert "document_id" not in stored["metadatas"][0]


def test_ready_duplicate_reuses_index_without_vector_writes_and_creates_new_doc_id():
    """Tests 2, 3, 4 & 12: READY duplicate gets a new document_id, skips add_chunks_for_hash/embeddings, and persists metadata."""
    doc = Document(
        page_content="Arbitration proceedings shall be conducted in English under Indian law.",
        metadata={"source_type": "txt", "source_name": "arb.txt"},
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        first = ingest_documents(
            [doc],
            source_type="txt",
            source_name="arb_v1.txt",
            find_duplicate_fn=lambda _h: DuplicateReservation(reservation_status="NEW"),
            persist_metadata_fn=lambda _r: None,
            rollback_reservation_fn=lambda: None,
            persist_directory=tmp_dir,
        )

        persisted_records = []
        rollbacks = []

        with patch("ingestion.add_chunks_for_hash", side_effect=AssertionError("Should not write vectors")):
            second = ingest_documents(
                [doc],
                source_type="txt",
                source_name="arb_v2.txt",
                find_duplicate_fn=lambda _h: DuplicateReservation(
                    reservation_status="READY",
                    content_ready=True,
                    canonical_document_id=first.document_id,
                    canonical_chunk_count=first.num_chunks,
                ),
                persist_metadata_fn=lambda r: persisted_records.append(r),
                rollback_reservation_fn=lambda: rollbacks.append(True),
                persist_directory=tmp_dir,
            )

        assert second.document_id != first.document_id
        assert second.is_duplicate is True
        assert second.duplicate_of == first.document_id
        assert second.num_chunks == first.num_chunks
        assert len(persisted_records) == 1
        assert persisted_records[0]["document_id"] == second.document_id
        assert rollbacks == []


def test_ready_duplicate_metadata_failure_does_not_delete_existing_vectors():
    """Tests 5 & 7: If metadata persistence fails for a READY duplicate, existing vectors remain intact and rollback runs."""
    doc = Document(
        page_content="Indemnity clause: Each party indemnifies the other against third-party claims.",
        metadata={"source_type": "txt", "source_name": "indemnity.txt"},
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        first = ingest_documents([doc], source_type="txt", persist_directory=tmp_dir)
        rollbacks = []

        def failing_persist(_rec):
            raise RuntimeError("Simulated SQLite error on duplicate")

        with pytest.raises(RuntimeError, match="Simulated SQLite error on duplicate"):
            ingest_documents(
                [doc],
                source_type="txt",
                find_duplicate_fn=lambda _h: DuplicateReservation(
                    reservation_status="READY",
                    content_ready=True,
                    canonical_document_id=first.document_id,
                    canonical_chunk_count=first.num_chunks,
                ),
                persist_metadata_fn=failing_persist,
                rollback_reservation_fn=lambda: rollbacks.append(True),
                persist_directory=tmp_dir,
            )

        assert rollbacks == [True]
        assert hash_index_exists(first.content_hash, persist_directory=tmp_dir) is True
        assert get_hash_chunk_count(first.content_hash, persist_directory=tmp_dir) == first.num_chunks


def test_new_ingestion_failure_cleans_only_new_hash_and_rolls_back_reservation():
    """Tests 6 & 7: NEW metadata failure deletes only new hash vectors, keeps other hashes, and calls rollback."""
    doc_other = Document(page_content="Other unrelated document content with enough characters.")
    doc_fail = Document(page_content="Failing document content that will fail metadata persistence.")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        other_res = ingest_documents([doc_other], source_type="txt", persist_directory=tmp_dir)
        rollbacks = []

        with pytest.raises(RuntimeError, match="Simulated SQLite write failure"):
            ingest_documents(
                [doc_fail],
                source_type="txt",
                find_duplicate_fn=lambda _h: DuplicateReservation(reservation_status="NEW"),
                persist_metadata_fn=lambda _r: (_ for _ in ()).throw(RuntimeError("Simulated SQLite write failure")),
                rollback_reservation_fn=lambda: rollbacks.append(True),
                persist_directory=tmp_dir,
            )

        fail_hash = compute_content_hash([doc_fail])
        assert rollbacks == [True]
        assert hash_index_exists(fail_hash, persist_directory=tmp_dir) is False
        assert hash_index_exists(other_res.content_hash, persist_directory=tmp_dir) is True


def test_deleting_and_failed_reservation_states_rejected():
    """Tests 8 & 9: DELETING raises BUSY; FAILED raises INTERNAL_ERROR without indexing or persisting."""
    doc = Document(page_content="Content under deletion or failed state with sufficient length.")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        persisted = []

        with pytest.raises(AppError) as exc_del:
            ingest_documents(
                [doc],
                source_type="txt",
                find_duplicate_fn=lambda _h: DuplicateReservation(reservation_status="DELETING"),
                persist_metadata_fn=lambda r: persisted.append(r),
                rollback_reservation_fn=lambda: None,
                persist_directory=tmp_dir,
            )
        assert exc_del.value.code == "BUSY"

        with pytest.raises(AppError) as exc_fail:
            ingest_documents(
                [doc],
                source_type="txt",
                find_duplicate_fn=lambda _h: DuplicateReservation(reservation_status="FAILED"),
                persist_metadata_fn=lambda r: persisted.append(r),
                rollback_reservation_fn=lambda: None,
                persist_directory=tmp_dir,
            )
        assert exc_fail.value.code == "INTERNAL_ERROR"
        assert persisted == []
        assert len(get_vector_store(tmp_dir).get()["ids"]) == 0


def test_verification_failure_for_new_reservation_cleans_up_vectors():
    """Test 10: If verify_hash_index returns False after NEW indexing, vectors are cleaned up and rollback runs."""
    doc = Document(page_content="Verification failure test legal paragraph with enough text.")
    rollbacks = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        with patch("ingestion.verify_hash_index", return_value=False):
            with pytest.raises(AppError) as exc_info:
                ingest_documents(
                    [doc],
                    source_type="txt",
                    find_duplicate_fn=lambda _h: DuplicateReservation(reservation_status="NEW"),
                    persist_metadata_fn=lambda _r: None,
                    rollback_reservation_fn=lambda: rollbacks.append(True),
                    persist_directory=tmp_dir,
                )

        assert exc_info.value.code == "INTERNAL_ERROR"
        assert rollbacks == [True]
        assert len(get_vector_store(tmp_dir).get()["ids"]) == 0


def test_partial_callback_configuration_rejected():
    """Test 11: Supplying only 1 or 2 of the 3 reservation callbacks raises ValueError."""
    doc = Document(page_content="Partial callback validation test paragraph with enough text.")

    with pytest.raises(ValueError, match="Partial reservation callback configuration"):
        ingest_documents([doc], source_type="txt", find_duplicate_fn=lambda _h: None)

    with pytest.raises(ValueError, match="Partial reservation callback configuration"):
        ingest_documents(
            [doc],
            source_type="txt",
            find_duplicate_fn=lambda _h: None,
            persist_metadata_fn=lambda _r: None,
        )


def test_pdf_page_metadata_and_empty_chunk_rejection():
    """Test 13: PDF page_ranges computed on IngestionOutcome while canonical Chroma vectors exclude page."""
    pdf_pages = [
        Document(
            page_content="Page 1: Tenant agrees to pay monthly rent on or before the 5th of every month.",
            metadata={"source_type": "pdf", "source_name": "contract.pdf", "page": 1, "start_index": 0},
        ),
        Document(
            page_content="Page 2: Either party may terminate this lease with 60 days prior written notice.",
            metadata={"source_type": "pdf", "source_name": "contract.pdf", "page": 2, "start_index": 0},
        ),
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        res = ingest_documents(pdf_pages, source_type="pdf", persist_directory=tmp_dir)
        assert res.num_pages == 2
        assert res.num_chunks == 1
        assert [r["page"] for r in res.page_ranges] == [1, 2]
        assert res.page_ranges[0]["start_char"] == 0
        assert res.page_ranges[1]["start_char"] == res.page_ranges[0]["end_char"] + 2

        store = get_vector_store(tmp_dir)
        stored = store.get(where={"content_hash": res.content_hash})
        assert all("page" not in m for m in stored["metadatas"])
        assert all("document_id" not in m for m in stored["metadatas"])

        with pytest.raises(ValueError):
            ingest_documents([], source_type="txt", persist_directory=tmp_dir)
        with pytest.raises(ValueError, match="0 usable chunks"):
            ingest_documents([Document(page_content="Too short.")], source_type="txt", persist_directory=tmp_dir)


def test_cross_format_pdf_and_txt_share_hash_chunk_ids_and_ready_duplicate():
    """Option A: Multi-page PDF and equivalent TXT share content_hash, chunk IDs, and pass READY verification."""
    p1 = "Article 1: The lessee shall pay monthly rent on the first business day."
    p2 = "Article 2: The lessor shall maintain the structural roof and exterior walls."
    pdf_docs = [
        Document(page_content=p1, metadata={"source_type": "pdf", "page": 1}),
        Document(page_content=p2, metadata={"source_type": "pdf", "page": 2}),
    ]
    txt_docs = [
        Document(page_content=f"{p1}\n\n{p2}", metadata={"source_type": "txt"}),
    ]

    assert compute_content_hash(pdf_docs) == compute_content_hash(txt_docs)

    persisted_records = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        # 1. Ingest PDF as NEW
        first = ingest_documents(
            pdf_docs,
            source_type="pdf",
            source_name="lease.pdf",
            find_duplicate_fn=lambda _h: DuplicateReservation(reservation_status="NEW"),
            persist_metadata_fn=lambda rec: persisted_records.append(rec),
            rollback_reservation_fn=lambda: None,
            persist_directory=tmp_dir,
        )

        # 2. Ingest equivalent TXT as READY duplicate (must verify complete ID set and persist empty page_ranges)
        with patch("app.rag.ingestion.add_chunks_for_hash") as mock_add:
            second = ingest_documents(
                txt_docs,
                source_type="txt",
                source_name="lease.txt",
                find_duplicate_fn=lambda _h: DuplicateReservation(
                    reservation_status="READY",
                    content_ready=True,
                    canonical_document_id=first.document_id,
                    canonical_chunk_count=first.num_chunks,
                ),
                persist_metadata_fn=lambda rec: persisted_records.append(rec),
                rollback_reservation_fn=lambda: None,
                persist_directory=tmp_dir,
            )
            mock_add.assert_not_called()

        assert first.content_hash == second.content_hash
        assert first.num_chunks == second.num_chunks
        assert first.document_id != second.document_id
        assert second.is_duplicate is True
        assert second.duplicate_of == first.document_id
        assert len(persisted_records) == 2
        assert [r["page"] for r in persisted_records[0]["page_ranges"]] == [1, 2]
        assert persisted_records[1]["page_ranges"] == []


def test_reservation_coercion_cross_module_dict_and_malformed_rejection():
    """S-28: Accepts cross-module reservation objects and dicts; rejects malformed/invalid ones before any writes."""
    from dataclasses import dataclass
    from app.services.document_service import DuplicateReservation as ServiceDuplicateReservation

    @dataclass
    class MissingFieldObj:
        reservation_status: str = "NEW"

    @dataclass
    class BadTypedObj:
        reservation_status: str = "READY"
        content_ready: str = "yes"
        canonical_document_id: str | None = None
        canonical_chunk_count: int | None = 1

    doc = Document(page_content="Reservation coercion test clause with sufficient characters for chunking.")
    content_hash = compute_content_hash([doc])

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        persisted = []
        # 1. Valid cross-module DuplicateReservation (from app.services.document_service)
        res_service = ingest_documents(
            [doc],
            source_type="txt",
            find_duplicate_fn=lambda _h: ServiceDuplicateReservation(
                content_ready=False,
                canonical_document_id=None,
                canonical_chunk_count=0,
                reservation_status="NEW",
            ),
            persist_metadata_fn=lambda rec: persisted.append(rec),
            rollback_reservation_fn=lambda: None,
            persist_directory=tmp_dir,
        )
        assert res_service.content_hash == content_hash
        assert len(persisted) == 1

        # 2. Valid dictionary reservation (READY)
        res_dict = ingest_documents(
            [doc],
            source_type="txt",
            find_duplicate_fn=lambda _h: {
                "reservation_status": "READY",
                "content_ready": True,
                "canonical_document_id": res_service.document_id,
                "canonical_chunk_count": res_service.num_chunks,
            },
            persist_metadata_fn=lambda rec: persisted.append(rec),
            rollback_reservation_fn=lambda: None,
            persist_directory=tmp_dir,
        )
        assert res_dict.is_duplicate is True
        assert res_dict.duplicate_of == res_service.document_id
        assert len(persisted) == 2

    # 3-6. Malformed reservation responses must fail BEFORE any vector writes or metadata persistence
    fresh_doc = Document(page_content="Malformed reservation test clause that must never be indexed.")
    fresh_hash = compute_content_hash([fresh_doc])

    malformed_cases = [
        ({"content_ready": False}, ValueError),
        ({"reservation_status": "NEW"}, ValueError),
        ({"reservation_status": "PENDING", "content_ready": False}, ValueError),
        ({"reservation_status": "NEW", "content_ready": "yes"}, TypeError),
        ({"reservation_status": "READY", "content_ready": True, "canonical_chunk_count": "two"}, TypeError),
        ({"reservation_status": "READY", "content_ready": True, "canonical_chunk_count": True}, TypeError),
        ({"reservation_status": "READY", "content_ready": True, "canonical_document_id": 123}, TypeError),
        (MissingFieldObj(), TypeError),
        (BadTypedObj(), TypeError),
        ("NEW", TypeError),
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        for bad_return, expected_exc in malformed_cases:
            persisted_bad = []
            with pytest.raises(expected_exc):
                ingest_documents(
                    [fresh_doc],
                    source_type="txt",
                    find_duplicate_fn=lambda _h, val=bad_return: val,
                    persist_metadata_fn=lambda rec, buf=persisted_bad: buf.append(rec),
                    rollback_reservation_fn=lambda: None,
                    persist_directory=tmp_dir,
                )
            assert persisted_bad == []
            assert hash_index_exists(fresh_hash, persist_directory=tmp_dir) is False


def test_reservation_mode_rejects_none_and_contradictory_states_with_rollback_while_standalone_works():
    """S-28A: Reservation-managed mode rejects None & contradictory states and invokes rollback; standalone works."""
    standalone_doc = Document(page_content="Standalone mode ingestion clause with sufficient length.")
    managed_doc = Document(page_content="Managed mode rejection clause that must never be indexed.")
    managed_hash = compute_content_hash([managed_doc])

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        # 1. Standalone mode (all 3 callbacks omitted) still works
        standalone_res = ingest_documents(
            [standalone_doc],
            source_type="txt",
            persist_directory=tmp_dir,
        )
        assert standalone_res.success is True
        assert hash_index_exists(standalone_res.content_hash, persist_directory=tmp_dir) is True

        # 2. Reservation-managed mode rejects None + invokes rollback_reservation_fn
        rollbacks = []
        persisted = []
        with pytest.raises(TypeError, match="got None"):
            ingest_documents(
                [managed_doc],
                source_type="txt",
                find_duplicate_fn=lambda _h: None,
                persist_metadata_fn=lambda rec: persisted.append(rec),
                rollback_reservation_fn=lambda: rollbacks.append("rolled_back"),
                persist_directory=tmp_dir,
            )
        assert rollbacks == ["rolled_back"]
        assert persisted == []
        assert hash_index_exists(managed_hash, persist_directory=tmp_dir) is False

        # 3. Contradictory state combinations raise ValueError, invoke rollback, and write no vectors
        contradictory_cases = [
            DuplicateReservation(reservation_status="NEW", content_ready=True),
            DuplicateReservation(reservation_status="READY", content_ready=False),
            DuplicateReservation(reservation_status="READY", content_ready=True, canonical_chunk_count=0),
            DuplicateReservation(reservation_status="DELETING", content_ready=True),
            DuplicateReservation(reservation_status="FAILED", content_ready=True),
        ]
        for bad_res in contradictory_cases:
            case_rollbacks = []
            case_persisted = []
            with pytest.raises(ValueError, match="Contradictory reservation"):
                ingest_documents(
                    [managed_doc],
                    source_type="txt",
                    find_duplicate_fn=lambda _h, val=bad_res: val,
                    persist_metadata_fn=lambda rec, buf=case_persisted: buf.append(rec),
                    rollback_reservation_fn=lambda buf=case_rollbacks: buf.append(True),
                    persist_directory=tmp_dir,
                )
            assert case_rollbacks == [True]
            assert case_persisted == []
            assert hash_index_exists(managed_hash, persist_directory=tmp_dir) is False
