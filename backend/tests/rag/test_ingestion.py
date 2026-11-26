"""
Focused Unit Tests for Common RAG Ingestion Pipeline & Duplicate Detection (Task S-07)

Covers:
A. Content hashing (determinism, normalization, multi-doc ordering, empty rejection).
B. Document ID generation (uniqueness, format, consistent assignment across chunks).
C. Duplicate detection (via DB hook and Chroma fallback, no extra vectors created).
D. End-to-end ingestion pipeline (TXT, pasted text, PDF page metadata, chunking/indexing
   failures, metadata DB persistence failure triggering vector rollback).
"""

import os
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

# Ensure Hugging Face Hub uses local offline cache to prevent network delays in tests
os.environ.setdefault("HF_HUB_OFFLINE", "1")

backend_dir = Path(__file__).resolve().parent.parent.parent
rag_dir = backend_dir / "app" / "rag"
if str(rag_dir) not in sys.path:
    sys.path.insert(0, str(rag_dir))
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
from langchain_core.documents import Document

from ingestion import (
    IngestionOutcome,
    compute_content_hash,
    generate_document_id,
    ingest_documents,
)
from vectorstore import document_exists, get_vector_store, reset_vector_stores


@pytest.fixture(autouse=True)
def cleanup_stores():
    yield
    reset_vector_stores()


# --- A. Content Hashing ---


def test_content_hash_determinism_and_normalization():
    doc1 = Document(page_content="Line one.\r\nLine two.  ")
    doc2 = Document(page_content="  Line one.\nLine two.")
    doc_diff = Document(page_content="Line one.\nLine three.")

    h1 = compute_content_hash([doc1])
    h2 = compute_content_hash([doc2])
    h_diff = compute_content_hash([doc_diff])

    assert len(h1) == 64
    assert h1 == h2
    assert h1 != h_diff


def test_content_hash_multi_document_order_and_empty_rejection():
    p1 = Document(page_content="Page one text.")
    p2 = Document(page_content="Page two text.")

    h_forward = compute_content_hash([p1, p2])
    h_reversed = compute_content_hash([p2, p1])
    assert h_forward != h_reversed

    with pytest.raises(ValueError, match="empty document list"):
        compute_content_hash([])

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        compute_content_hash([Document(page_content="   \n\t  ")])


# --- B. Document IDs ---


def test_document_id_format_and_uniqueness():
    id1 = generate_document_id()
    id2 = generate_document_id()

    assert re.match(r"^doc_[0-9a-f]{32}$", id1)
    assert re.match(r"^doc_[0-9a-f]{32}$", id2)
    assert id1 != id2


# --- C. Duplicate Detection ---


def test_duplicate_detection_via_db_hook_and_chroma_fallback():
    doc = Document(
        page_content="A tenant must give 30 days written notice before terminating the rental agreement.",
        metadata={"source_type": "txt", "source_name": "lease.txt"},
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        # 1. First ingestion indexes the document
        first = ingest_documents(
            [doc],
            source_type="txt",
            source_name="lease.txt",
            title="Lease Agreement",
            persist_directory=tmp_dir,
        )
        assert isinstance(first, IngestionOutcome)
        assert first.success is True
        assert first.is_duplicate is False
        assert first.duplicate_of is None
        assert first.num_chunks == 1
        assert document_exists(first.document_id, persist_directory=tmp_dir) is True

        # 2. Duplicate via ChromaDB metadata lookup after reopening store (no DB hook)
        reset_vector_stores()
        dup_chroma = ingest_documents(
            [doc],
            source_type="txt",
            source_name="lease_copy.txt",
            persist_directory=tmp_dir,
        )
        assert dup_chroma.success is True
        assert dup_chroma.is_duplicate is True
        assert dup_chroma.duplicate_of == first.document_id
        assert dup_chroma.document_id == first.document_id
        assert dup_chroma.num_chunks == first.num_chunks
        assert dup_chroma.num_chunks >= 1

        # Verify no extra vectors were added
        store = get_vector_store(tmp_dir)
        assert len(store.get()["ids"]) == 1

        # 3. Duplicate via explicit DB lookup hook (simulating Ojasvi's SQLite DB)
        registry = {first.content_hash: first.document_id}
        dup_db = ingest_documents(
            [doc],
            source_type="txt",
            source_name="lease_copy2.txt",
            find_duplicate_fn=lambda h: registry.get(h),
            persist_directory=tmp_dir,
        )
        assert dup_db.is_duplicate is True
        assert dup_db.document_id == first.document_id
        assert dup_db.duplicate_of == first.document_id
        assert dup_db.num_chunks == 1

        # 4. Zero-chunk duplicate edge case: DB hook returns an ID with 0 chunks in ChromaDB
        from app.errors import AppError

        with pytest.raises(AppError) as exc_info:
            ingest_documents(
                [doc],
                source_type="txt",
                source_name="lease_orphan.txt",
                find_duplicate_fn=lambda _h: "doc_000000000000000000000000deadbeef",
                persist_directory=tmp_dir,
            )
        assert exc_info.value.code == "INTERNAL_ERROR"


# --- D. Ingestion Pipeline ---


def test_ingest_txt_and_pasted_text_documents():
    txt_doc = Document(
        page_content="The landlord shall refund the security deposit within 15 days of vacating the property.",
        metadata={"source_type": "txt", "source_name": "deposit.txt", "start_index": 0},
    )
    paste_doc = Document(
        page_content="Arbitration proceedings shall be conducted in English under Indian law.",
        metadata={"source_type": "text", "source_name": "Pasted Clause", "title": "Pasted Clause", "start_index": 0},
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        res_txt = ingest_documents([txt_doc], source_type="txt", persist_directory=tmp_dir)
        res_paste = ingest_documents([paste_doc], source_type="text", persist_directory=tmp_dir)

        assert res_txt.success is True and res_txt.num_chunks == 1
        assert res_paste.success is True and res_paste.num_chunks == 1
        assert res_txt.document_id != res_paste.document_id

        store = get_vector_store(tmp_dir)
        txt_stored = store.get(where={"document_id": res_txt.document_id})
        assert txt_stored["metadatas"][0]["page"] == -1  # No invented page number for TXT


def test_ingest_pdf_preserves_page_metadata_and_single_doc_id():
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
        res = ingest_documents(
            pdf_pages,
            source_type="pdf",
            source_name="contract.pdf",
            title="Rental Contract",
            persist_directory=tmp_dir,
        )
        assert res.success is True
        assert res.num_pages == 2
        assert res.num_chunks == 2

        store = get_vector_store(tmp_dir)
        stored = store.get(where={"document_id": res.document_id})
        assert len(stored["ids"]) == 2
        stored_pages = sorted(m["page"] for m in stored["metadatas"])
        assert stored_pages == [1, 2]
        assert all(m["document_id"] == res.document_id for m in stored["metadatas"])


def test_empty_and_chunking_failure_rejections():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        with pytest.raises(ValueError):
            ingest_documents([], source_type="txt", persist_directory=tmp_dir)

        # Too short (< 20 non-ws chars) -> chunk_documents yields [] -> rejected
        short_doc = Document(page_content="Too short.", metadata={"source_type": "txt"})
        with pytest.raises(ValueError, match="0 usable chunks"):
            ingest_documents([short_doc], source_type="txt", persist_directory=tmp_dir)


def test_indexing_failure_and_metadata_db_failure_rollback():
    doc = Document(
        page_content="Indemnity clause: Each party indemnifies the other against third-party claims.",
        metadata={"source_type": "txt", "source_name": "indemnity.txt"},
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        # 1. Metadata DB persistence failure triggers vector rollback and re-raises original error
        def failing_db_save(_record):
            raise RuntimeError("Simulated SQLite write failure")

        with pytest.raises(RuntimeError, match="Simulated SQLite write failure"):
            ingest_documents(
                [doc],
                source_type="txt",
                persist_metadata_fn=failing_db_save,
                persist_directory=tmp_dir,
            )

        store = get_vector_store(tmp_dir)
        assert len(store.get()["ids"]) == 0

        # 2. Vector rollback failure itself does not mask the original DB error
        with patch("ingestion.delete_document_index", side_effect=OSError("Cleanup failed")):
            with pytest.raises(RuntimeError, match="Simulated SQLite write failure"):
                ingest_documents(
                    [doc],
                    source_type="txt",
                    persist_metadata_fn=failing_db_save,
                    persist_directory=tmp_dir,
                )

        # 3. Indexing failure propagates and never calls persist_metadata_fn
        doc_index_fail = Document(
            page_content="Force majeure: Neither party is liable for delays caused by natural disasters.",
            metadata={"source_type": "txt", "source_name": "force_majeure.txt"},
        )
        db_called = False

        def track_db_save(_record):
            nonlocal db_called
            db_called = True

        with patch("ingestion.add_document_chunks", side_effect=RuntimeError("Simulated Chroma failure")):
            with pytest.raises(RuntimeError, match="Simulated Chroma failure"):
                ingest_documents(
                    [doc_index_fail],
                    source_type="txt",
                    persist_metadata_fn=track_db_save,
                    persist_directory=tmp_dir,
                )
        assert db_called is False
