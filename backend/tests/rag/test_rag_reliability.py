"""
RAG Reliability, Failure Handling & Edge-Case Tests (Tasks S-13 & S-19)

Tests A-G covering repeated canonical ingestion, near-duplicate differentiation,
partial vector-indexing rollback, incomplete/missing canonical vectors, unknown
hash deletion, retrieval/metadata validation, and callback failure boundaries.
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
from app.rag import ingest_source, retrieve_chunks
from app.rag.ingestion import DuplicateReservation
from app.rag.vectorstore import (
    add_chunks_for_hash,
    delete_hash_index,
    get_hash_chunk_count,
    get_vector_store,
    hash_index_exists,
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
    """Test A: Ingesting identical normalized content 3 times reuses one canonical index with distinct document_ids."""
    base_text = "Section 12: Either party may terminate this agreement with 30 days written notice."

    first = ingest_source("text", base_text, source_name="notice_v1.txt", title="Notice Terms")
    second = ingest_source("text", f"  {base_text}\r\n", source_name="notice_v2.txt", title="Notice Terms")
    third = ingest_source("text", f"\n{base_text}  ", source_name="notice_v3.txt", title="Notice Terms")

    assert first.num_chunks >= 1
    assert len({first.document_id, second.document_id, third.document_id}) == 3

    for dup in (second, third):
        assert dup.content_hash == first.content_hash
        assert dup.num_chunks == first.num_chunks

    assert get_hash_chunk_count(first.content_hash) == first.num_chunks
    assert len(get_vector_store().get()["ids"]) == first.num_chunks


def test_b_similar_but_different_content_not_deduplicated():
    """Test B: Similar legal text with a different numeric/factual term gets distinct hashes and retrieves independently."""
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

    chunks_30 = retrieve_chunks(res_30.content_hash, "notice period")
    chunks_60 = retrieve_chunks(res_60.content_hash, "notice period")

    assert len(chunks_30) == 1 and "30 days" in chunks_30[0].text
    assert len(chunks_60) == 1 and "60 days" in chunks_60[0].text
    assert chunks_30[0].document_id == "" and chunks_60[0].document_id == ""


def test_c_partial_indexing_failure_rolls_back_without_affecting_other_hashes():
    """Test C: Mid-indexing failure in add_chunks_for_hash cleans partial vectors, keeps other hashes, and preserves exception."""
    existing = ingest_source(
        "text",
        "Existing Policy: All employees are entitled to annual health coverage.",
        title="Health Policy",
    )

    fail_hash = "1" * 64
    fail_chunks = [
        Document(
            page_content="Failing chunk 1: Confidentiality obligations.",
            metadata={"chunk_id": f"{fail_hash}_chunk_0000", "chunk_index": 0, "source_type": "text", "source_name": "fail"},
        ),
        Document(
            page_content="Failing chunk 2: Governing law.",
            metadata={"chunk_id": f"{fail_hash}_chunk_0001", "chunk_index": 1, "source_type": "text", "source_name": "fail"},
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
            add_chunks_for_hash(fail_hash, fail_chunks)

    assert hash_index_exists(fail_hash) is False
    assert get_hash_chunk_count(fail_hash) == 0
    assert hash_index_exists(existing.content_hash) is True
    assert get_hash_chunk_count(existing.content_hash) == existing.num_chunks


def test_d_ready_reservation_with_missing_vectors_raises_internal_error():
    """Test D: READY reservation with 0 vectors in Chroma raises AppError('INTERNAL_ERROR') and calls rollback."""
    rollbacks = []
    orphan_id = "doc_deadbeefdeadbeefdeadbeefdeadbeef"

    with pytest.raises(AppError) as exc_info:
        ingest_source(
            "text",
            "Arbitration Clause: Disputes shall be resolved in Bengaluru.",
            find_duplicate_fn=lambda _h: DuplicateReservation(
                reservation_status="READY",
                content_ready=True,
                canonical_document_id=orphan_id,
                canonical_chunk_count=1,
            ),
            persist_metadata_fn=lambda _r: None,
            rollback_reservation_fn=lambda: rollbacks.append(True),
        )

    assert exc_info.value.code == "INTERNAL_ERROR"
    assert rollbacks == [True]


def test_e_unknown_hash_deletion_returns_zero_and_preserves_existing():
    """Test E: Deleting an unknown content_hash returns 0 and leaves indexed hashes intact."""
    existing = ingest_source(
        "text",
        "Indemnity Clause: Vendor indemnifies Client against IP infringement claims.",
        title="Indemnity",
    )

    deleted = delete_hash_index("9" * 64)
    assert deleted == 0
    assert hash_index_exists(existing.content_hash) is True
    assert get_hash_chunk_count(existing.content_hash) == existing.num_chunks


def test_f_invalid_retrieval_and_unexpected_metadata_cases():
    """Test F: Validates retrieval errors, missing optional metadata restoration, and non-scalar metadata rejection."""
    res = ingest_source(
        "text",
        "Governing Law: This contract is governed by the laws of India.",
    )

    for bad_q in ("", "   \t\n "):
        with pytest.raises(AppError) as exc_q:
            retrieve_chunks(res.content_hash, bad_q)
        assert exc_q.value.code == "QUESTION_INVALID"

    for bad_k in (0, -3, True, "2"):
        with pytest.raises(ValueError):
            retrieve_chunks(res.content_hash, "governing law", top_k=bad_k)  # type: ignore[arg-type]

    with pytest.raises(AppError) as exc_doc:
        retrieve_chunks("0" * 64, "governing law")
    assert exc_doc.value.code == "DOCUMENT_NOT_FOUND"

    chunks = retrieve_chunks(res.content_hash, "governing law")
    assert len(chunks) == 1
    assert chunks[0].document_id == ""
    assert chunks[0].page is None
    assert chunks[0].url is None
    assert chunks[0].section_heading is None

    bad_hash = "2" * 64
    bad_chunk = Document(
        page_content="Nested metadata test chunk with enough characters.",
        metadata={
            "chunk_id": f"{bad_hash}_chunk_0000",
            "nested": {"key": "value"},
        },
    )
    with pytest.raises(ValueError, match="Unsupported non-scalar metadata value"):
        add_chunks_for_hash(bad_hash, [bad_chunk])


def test_g_duplicate_callback_exception_creates_no_vectors():
    """Test G: If find_duplicate_fn raises an exception, no chunks or vectors are created and the error propagates."""
    def failing_dup_lookup(_hash: str):
        raise RuntimeError("Simulated SQLite read failure")

    with pytest.raises(RuntimeError, match="Simulated SQLite read failure"):
        ingest_source(
            "text",
            "Force Majeure: Neither party is liable for acts of God.",
            find_duplicate_fn=failing_dup_lookup,
            persist_metadata_fn=lambda _r: None,
            rollback_reservation_fn=lambda: None,
        )

    assert len(get_vector_store().get()["ids"]) == 0
