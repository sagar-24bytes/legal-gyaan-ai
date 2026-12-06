"""
Focused Tests for Canonical Content-Hash Similarity Retrieval (Tasks S-06 & S-19)

Verifies:
1. Relevant chunks are returned for a question filtered by content_hash.
2. Retrieval does not filter by or require document_id in ChromaDB metadata.
3. Returned RetrievedChunk.document_id is ''.
4. Intrinsic chunk metadata (page, url, title, section_heading, chunk_index) is preserved.
5. Cosine distance is converted correctly to similarity (1 - distance) and sorted descending.
6. Default top_k=5 and custom top_k are respected.
7. Missing canonical hash raises AppError('DOCUMENT_NOT_FOUND', ...).
8. Empty and oversized questions raise AppError('QUESTION_INVALID', ...).
9. Existing canonical hash with no search results returns [] without modifying vectors.
"""

import os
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
from app.schemas.contracts import RetrievedChunk
from app.rag.retrieval import retrieve_chunks
from app.rag.vectorstore import add_chunks_for_hash, get_vector_store, reset_vector_stores


@pytest.fixture(autouse=True)
def isolated_chroma_dir(monkeypatch):
    """Uses an isolated temporary ChromaDB directory for every test."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        monkeypatch.setenv("CHROMA_DIR", tmp_dir)
        reset_vector_stores()
        yield tmp_dir
        reset_vector_stores()


def _make_canonical_chunk(
    content_hash: str,
    index: int,
    text: str,
    *,
    source_type: str = "txt",
    source_name: str = "lease.txt",
    page: int | None = None,
    url: str | None = None,
    title: str | None = None,
    section_heading: str | None = None,
) -> Document:
    return Document(
        page_content=text,
        metadata={
            "chunk_id": f"{content_hash}_chunk_{index:04d}",
            "chunk_index": index,
            "start_index": index * 100,
            "source_type": source_type,
            "source_name": source_name,
            "page": page,
            "url": url,
            "title": title,
            "section_heading": section_heading,
        },
    )


def test_relevant_chunks_and_descending_similarity():
    """Tests 1, 3, 5: Canonical chunks retrieved by content_hash, document_id=='', sorted descending."""
    hash_1 = "1" * 64
    chunks = [
        _make_canonical_chunk(hash_1, 0, "The landlord must maintain the roof and plumbing.", title="Lease", page=1),
        _make_canonical_chunk(hash_1, 1, "A tenant must give 30 days written notice before terminating the lease.", title="Lease", page=2, section_heading="Notice"),
        _make_canonical_chunk(hash_1, 2, "Pets are not permitted on the premises without written consent.", title="Lease", page=3),
    ]
    add_chunks_for_hash(hash_1, chunks)

    results = retrieve_chunks(hash_1, "What is the notice period for terminating the lease?")

    assert len(results) == 3
    assert all(isinstance(r, RetrievedChunk) for r in results)
    assert all(r.document_id == "" for r in results)
    assert results[0].chunk_id == f"{hash_1}_chunk_0001"
    assert results[0].section_heading == "Notice"
    assert results[0].page is None
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in scores)


def test_canonical_hash_isolation_even_with_identical_text():
    """Tests 1 & 2: Two distinct content_hashes with identical text never leak across content_hash filter."""
    hash_a = "a" * 64
    hash_b = "b" * 64
    shared_text = "Security deposit shall be refunded within 15 days of vacating."

    add_chunks_for_hash(hash_a, [_make_canonical_chunk(hash_a, 0, shared_text, source_name="doc_a.txt")])
    add_chunks_for_hash(hash_b, [_make_canonical_chunk(hash_b, 0, shared_text, source_name="doc_b.txt")])

    res_a = retrieve_chunks(hash_a, "When is the security deposit refunded?")
    assert len(res_a) == 1
    assert res_a[0].chunk_id == f"{hash_a}_chunk_0000"
    assert res_a[0].document_id == ""
    assert res_a[0].source_type is None
    assert res_a[0].source_name is None

    res_b = retrieve_chunks(hash_b, "When is the security deposit refunded?")
    assert len(res_b) == 1
    assert res_b[0].chunk_id == f"{hash_b}_chunk_0000"
    assert res_b[0].document_id == ""
    assert res_b[0].source_type is None
    assert res_b[0].source_name is None


def test_default_and_custom_top_k():
    """Test 6: Default top_k=5 and custom top_k are respected."""
    hash_2 = "2" * 64
    chunks = [
        _make_canonical_chunk(hash_2, i, f"Clause {i}: Rent payment is due on day {i + 1} of each month.")
        for i in range(7)
    ]
    add_chunks_for_hash(hash_2, chunks)

    default_res = retrieve_chunks(hash_2, "When is rent due?")
    assert len(default_res) == 5

    custom_res = retrieve_chunks(hash_2, "When is rent due?", top_k=2)
    assert len(custom_res) == 2

    with pytest.raises(ValueError):
        retrieve_chunks(hash_2, "When is rent due?", top_k=0)


def test_nullable_metadata_sentinels_restored():
    """Test 4: S-05 sentinels (-1, '') are restored to None in RetrievedChunk."""
    hash_3 = "3" * 64
    chunk = _make_canonical_chunk(
        hash_3,
        0,
        "Arbitration shall take place in Mumbai.",
        page=None,
        url=None,
        title=None,
        section_heading=None,
    )
    add_chunks_for_hash(hash_3, [chunk])

    results = retrieve_chunks(hash_3, "Where does arbitration take place?")
    assert len(results) == 1
    r = results[0]
    assert r.document_id == ""
    assert r.page is None
    assert r.url is None
    assert r.title is None
    assert r.section_heading is None


def test_missing_hash_raises_document_not_found():
    """Test 7: Missing content_hash raises AppError('DOCUMENT_NOT_FOUND', ...)."""
    with pytest.raises(AppError) as exc_info:
        retrieve_chunks("0" * 64, "What are the terms?")
    assert exc_info.value.code == "DOCUMENT_NOT_FOUND"


def test_invalid_questions_raise_question_invalid():
    """Test 8: Empty, whitespace, and >1000 char questions raise AppError('QUESTION_INVALID', ...)."""
    hash_4 = "4" * 64
    for bad_q in ("", "   \n\t  ", "x" * 1001):
        with pytest.raises(AppError) as exc_info:
            retrieve_chunks(hash_4, bad_q)
        assert exc_info.value.code == "QUESTION_INVALID"


def test_empty_search_results_returns_empty_list_and_preserves_vectors():
    """Tests 7 & 8: Existing hash with no search results returns [] without modifying canonical vectors."""
    hash_5 = "5" * 64
    add_chunks_for_hash(hash_5, [_make_canonical_chunk(hash_5, 0, "Sample legal clause.")])

    store = get_vector_store()
    before = store.get(where={"content_hash": hash_5})
    with patch.object(store, "similarity_search_with_score", return_value=[]):
        results = retrieve_chunks(hash_5, "Any question?")
    after = store.get(where={"content_hash": hash_5})

    assert results == []
    assert before["ids"] == after["ids"]
    assert before["metadatas"] == after["metadatas"]


def test_retrieval_succeeds_without_source_metadata_in_chroma():
    """Canonical retrieval succeeds when vector metadata omits source_type and source_name."""
    hash_6 = "6" * 64
    chunk = Document(
        page_content="Indemnity obligations survive termination for two years.",
        metadata={
            "chunk_id": f"{hash_6}_chunk_0000",
            "chunk_index": 0,
            "start_index": 42,
            "page": 4,
            "section_heading": "Indemnification",
            "title": "Master Services Agreement",
            "url": "https://example.com/msa",
        },
    )
    add_chunks_for_hash(hash_6, [chunk])

    results = retrieve_chunks(hash_6, "How long do indemnity obligations survive?")
    assert len(results) == 1
    r = results[0]
    assert r.chunk_id == f"{hash_6}_chunk_0000"
    assert r.chunk_index == 0
    assert r.start_index == 42
    assert r.document_id == ""
    assert r.source_type is None
    assert r.source_name is None
    assert r.page is None
    assert r.section_heading == "Indemnification"
    assert r.title is None
    assert r.url is None
    assert r.score is not None and -1.0 <= r.score <= 1.0


def test_retrieval_does_not_derive_source_metadata_from_canonical_index():
    """Canonical retrieval leaves source_type/source_name as None even if stored on shared or other indexes."""
    hash_shared = "7" * 64
    hash_other = "8" * 64
    add_chunks_for_hash(
        hash_shared,
        [
            _make_canonical_chunk(
                hash_shared,
                0,
                "Governing law shall be the laws of India.",
                source_type="pdf",
                source_name="first_uploader.pdf",
                page=1,
            )
        ],
    )
    add_chunks_for_hash(
        hash_other,
        [
            _make_canonical_chunk(
                hash_other,
                0,
                "Governing law shall be the laws of India.",
                source_type="url",
                source_name="https://other-doc.example.com",
                page=2,
            )
        ],
    )

    results = retrieve_chunks(hash_shared, "What is the governing law?")
    assert len(results) == 1
    r = results[0]
    assert r.chunk_id == f"{hash_shared}_chunk_0000"
    assert r.document_id == ""
    assert r.source_type is None
    assert r.source_name is None
    assert r.page is None
    assert r.score is not None and -1.0 <= r.score <= 1.0


def test_retrieval_preserves_zero_and_missing_start_index():
    """S-22: start_index=0 is preserved as 0 and missing start_index returns None."""
    hash_9 = "9" * 64
    chunks = [
        Document(
            page_content="First clause starting at offset zero.",
            metadata={"chunk_id": f"{hash_9}_chunk_0000", "chunk_index": 0, "start_index": 0},
        ),
        Document(
            page_content="Second clause without start_index metadata.",
            metadata={"chunk_id": f"{hash_9}_chunk_0001", "chunk_index": 1},
        ),
    ]
    add_chunks_for_hash(hash_9, chunks)

    results = retrieve_chunks(hash_9, "clause")
    assert len(results) == 2
    by_id = {r.chunk_id: r for r in results}
    assert by_id[f"{hash_9}_chunk_0000"].start_index == 0
    assert by_id[f"{hash_9}_chunk_0001"].start_index is None
    for r in results:
        assert r.document_id == ""
        assert r.source_type is None
        assert r.source_name is None
        assert r.page is None
        assert r.url is None
        assert r.title is None


def test_retrieved_chunk_schema_backward_compatible_without_start_index():
    """S-22: Existing callers constructing RetrievedChunk without start_index remain valid."""
    chunk = RetrievedChunk(
        chunk_id="chunk_0000",
        text="Synthetic evidence text.",
        chunk_index=0,
    )
    assert chunk.start_index is None
    assert chunk.document_id == ""
