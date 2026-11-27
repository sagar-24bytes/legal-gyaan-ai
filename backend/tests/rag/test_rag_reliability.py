"""
RAG Reliability, Failure Handling & Edge-Case Tests (Task S-13)

Tests A-G covering repeated duplicate ingestion, near-duplicate differentiation,
partial vector-indexing rollback, duplicate-with-missing-vectors, unknown document
deletion, retrieval/metadata validation, and duplicate callback failure boundaries.
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

backend_dir = Path(__file__).resolve().parent.parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.errors import AppError
from app.rag import (
    delete_document_index,
    document_exists,
    ingest_source,
    retrieve_chunks,
)
from app.rag.vectorstore import (
    add_document_chunks,
    get_document_chunk_count,
    get_vector_store,
    reset_vector_stores,
)


@pytest.fixture(autouse=True)
def isolated_chroma(tmp_path, monkeypatch):
    """Isolates ChromaDB to pytest's tmp_path for every reliability test."""
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    reset_vector_stores()
    yield tmp_path / "chroma"
    reset_vector_stores()


def test_a_repeated_duplicate_ingestion_three_times():
    """Test A: Ingesting identical normalized content 3 times returns the same ID and chunk count with no extra vectors."""
    base_text = "Section 12: Either party may terminate this agreement with 30 days written notice."

    first = ingest_source("text", base_text, source_name="notice_v1.txt", title="Notice Terms")
    second = ingest_source("text", f"  {base_text}\r\n", source_name="notice_v2.txt", title="Notice Terms")
    third = ingest_source("text", f"\n{base_text}  ", source_name="notice_v3.txt", title="Notice Terms")

    assert first.duplicate_of is None
    assert first.num_chunks >= 1

    for dup in (second, third):
        assert dup.document_id == first.document_id
        assert dup.duplicate_of == first.document_id
        assert dup.content_hash == first.content_hash
        assert dup.num_chunks == first.num_chunks

    assert get_document_chunk_count(first.document_id) == first.num_chunks
    assert len(get_vector_store().get()["ids"]) == first.num_chunks


def test_b_similar_but_different_content_not_deduplicated():
    """Test B: Similar legal text with a different numeric/factual term gets distinct IDs and retrieves independently."""
    res_30 = ingest_source(
        "text",
        "Termination Clause: The tenant must provide 30 days prior written notice before vacating.",
        title="30-Day Lease",
    )
    res_60 = ingest_source(
        "text",
        "Termination Clause: The tenant must provide 60 days prior written notice before vacating.",
        title="60-Day Lease",
    )

    assert res_30.document_id != res_60.document_id
    assert res_30.content_hash != res_60.content_hash
    assert res_60.duplicate_of is None

    chunks_30 = retrieve_chunks(res_30.document_id, "notice period")
    chunks_60 = retrieve_chunks(res_60.document_id, "notice period")

    assert len(chunks_30) == 1 and "30 days" in chunks_30[0].text
    assert len(chunks_60) == 1 and "60 days" in chunks_60[0].text


def test_c_partial_indexing_failure_rolls_back_without_affecting_other_docs():
    """Test C: Mid-indexing failure in add_document_chunks cleans partial vectors, keeps unrelated docs, and preserves exception."""
    existing = ingest_source(
        "text",
        "Existing Policy: All employees are entitled to annual health coverage.",
        title="Health Policy",
    )

    doc_fail_id = "doc_11111111111111111111111111111111"
    fail_chunks = [
        Document(
            page_content="Failing chunk 1: Confidentiality obligations.",
            metadata={"document_id": doc_fail_id, "chunk_id": f"{doc_fail_id}_chunk_0000", "chunk_index": 0, "source_type": "text", "source_name": "fail"},
        ),
        Document(
            page_content="Failing chunk 2: Governing law.",
            metadata={"document_id": doc_fail_id, "chunk_id": f"{doc_fail_id}_chunk_0001", "chunk_index": 1, "source_type": "text", "source_name": "fail"},
        ),
    ]

    store = get_vector_store()

    def partial_write_then_crash(documents, ids=None, **kwargs):
        store._collection.add(
            ids=[ids[0]],
            documents=[documents[0].page_content],
            metadatas=[documents[0].metadata],
            embeddings=[[0.01] * 384],
        )
        raise RuntimeError("Simulated mid-batch Chroma write failure")

    with patch.object(store, "add_documents", side_effect=partial_write_then_crash):
        with pytest.raises(RuntimeError, match="Simulated mid-batch Chroma write failure"):
            add_document_chunks(doc_fail_id, fail_chunks, content_hash="f" * 64)

    assert document_exists(doc_fail_id) is False
    assert get_document_chunk_count(doc_fail_id) == 0
    assert document_exists(existing.document_id) is True
    assert get_document_chunk_count(existing.document_id) == existing.num_chunks


def test_d_duplicate_metadata_with_missing_vectors_raises_internal_error():
    """Test D: Duplicate ID returned by DB callback with 0 vectors in Chroma raises AppError('INTERNAL_ERROR')."""
    orphan_id = "doc_deadbeefdeadbeefdeadbeefdeadbeef"

    with pytest.raises(AppError) as exc_info:
        ingest_source(
            "text",
            "Arbitration Clause: Disputes shall be resolved in Bengaluru.",
            find_duplicate_fn=lambda _h: orphan_id,
        )

    assert exc_info.value.code == "INTERNAL_ERROR"
    assert document_exists(orphan_id) is False


def test_e_unknown_document_deletion_returns_zero_and_preserves_existing():
    """Test E: Deleting an unknown document_id returns 0 and leaves indexed documents intact."""
    existing = ingest_source(
        "text",
        "Indemnity Clause: Vendor indemnifies Client against IP infringement claims.",
        title="Indemnity",
    )

    deleted = delete_document_index("doc_99999999999999999999999999999999")
    assert deleted == 0
    assert document_exists(existing.document_id) is True
    assert get_document_chunk_count(existing.document_id) == existing.num_chunks


def test_f_invalid_retrieval_and_unexpected_metadata_cases():
    """Test F: Validates retrieval errors, missing optional metadata restoration, and non-scalar metadata rejection."""
    res = ingest_source(
        "text",
        "Governing Law: This contract is governed by the laws of India.",
    )

    # Empty / whitespace question -> QUESTION_INVALID
    for bad_q in ("", "   \t\n "):
        with pytest.raises(AppError) as exc_q:
            retrieve_chunks(res.document_id, bad_q)
        assert exc_q.value.code == "QUESTION_INVALID"

    # Invalid top_k -> ValueError
    for bad_k in (0, -3, True, "2"):
        with pytest.raises(ValueError):
            retrieve_chunks(res.document_id, "governing law", top_k=bad_k)  # type: ignore[arg-type]

    # Unknown document_id -> DOCUMENT_NOT_FOUND
    with pytest.raises(AppError) as exc_doc:
        retrieve_chunks("doc_00000000000000000000000000000000", "governing law")
    assert exc_doc.value.code == "DOCUMENT_NOT_FOUND"

    # Missing optional metadata (page/url/section_heading) restored to None
    chunks = retrieve_chunks(res.document_id, "governing law")
    assert len(chunks) == 1
    assert chunks[0].page is None
    assert chunks[0].url is None
    assert chunks[0].section_heading is None

    # Non-scalar metadata rejected during indexing
    bad_doc_id = "doc_22222222222222222222222222222222"
    bad_chunk = Document(
        page_content="Nested metadata test chunk with enough characters.",
        metadata={
            "document_id": bad_doc_id,
            "chunk_id": f"{bad_doc_id}_chunk_0000",
            "nested": {"key": "value"},
        },
    )
    with pytest.raises(ValueError, match="Unsupported non-scalar metadata value"):
        add_document_chunks(bad_doc_id, [bad_chunk], content_hash="e" * 64)


def test_g_duplicate_callback_exception_creates_no_vectors():
    """Test G: If find_duplicate_fn raises an exception, no chunks or vectors are created and the error propagates."""
    def failing_dup_lookup(_hash: str) -> str | None:
        raise RuntimeError("Simulated SQLite read failure")

    with pytest.raises(RuntimeError, match="Simulated SQLite read failure"):
        ingest_source(
            "text",
            "Force Majeure: Neither party is liable for acts of God.",
            find_duplicate_fn=failing_dup_lookup,
        )

    assert len(get_vector_store().get()["ids"]) == 0
