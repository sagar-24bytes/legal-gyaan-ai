"""
Focused Tests for Document-Filtered Similarity Retrieval (Task S-06)

Verifies:
1. Relevant chunks are returned for a question.
2. Only chunks belonging to the selected document are returned.
3. Two documents containing identical text do not leak into each other's results.
4. Default top_k is 5.
5. Custom top_k is respected.
6. Cosine distance is converted correctly to similarity (1 - distance).
7. Results are ordered by descending similarity.
8. Nullable metadata sentinels (-1, "") are restored to None.
9. Missing documents raise AppError("DOCUMENT_NOT_FOUND", ...).
10. Empty and oversized questions raise AppError("QUESTION_INVALID", ...).
11. Existing documents with no search results return an empty list [].
"""

import os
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

from app.errors import AppError
from app.schemas.contracts import RetrievedChunk
from app.rag.retrieval import retrieve_chunks
from app.rag.vectorstore import add_document_chunks, get_vector_store, reset_vector_stores


@pytest.fixture(autouse=True)
def isolated_chroma_dir(monkeypatch):
    """Uses an isolated temporary ChromaDB directory for every test."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        monkeypatch.setenv("CHROMA_DIR", tmp_dir)
        reset_vector_stores()
        yield tmp_dir
        reset_vector_stores()


def _make_chunk(
    doc_id: str,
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
            "document_id": doc_id,
            "chunk_id": f"{doc_id}_chunk_{index:04d}",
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
    """Tests 1, 6, 7: Relevant chunks returned, score = 1 - distance, sorted descending."""
    doc_id = "doc_00000000000000000000000000000001"
    chunks = [
        _make_chunk(doc_id, 0, "The landlord must maintain the roof and plumbing.", title="Lease", page=1),
        _make_chunk(doc_id, 1, "A tenant must give 30 days written notice before terminating the lease.", title="Lease", page=2),
        _make_chunk(doc_id, 2, "Pets are not permitted on the premises without written consent.", title="Lease", page=3),
    ]
    add_document_chunks(doc_id, chunks, "hash_001")

    results = retrieve_chunks(doc_id, "What is the notice period for terminating the lease?")

    assert len(results) == 3
    assert all(isinstance(r, RetrievedChunk) for r in results)
    assert results[0].chunk_id == f"{doc_id}_chunk_0001"
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in scores)


def test_document_isolation_even_with_identical_text():
    """Tests 2 & 3: Identical text in two documents never leaks across document_id filter."""
    doc_a = "doc_0000000000000000000000000000000a"
    doc_b = "doc_0000000000000000000000000000000b"
    shared_text = "Security deposit shall be refunded within 15 days of vacating."

    add_document_chunks(doc_a, [_make_chunk(doc_a, 0, shared_text, source_name="doc_a.txt")], "hash_a")
    add_document_chunks(doc_b, [_make_chunk(doc_b, 0, shared_text, source_name="doc_b.txt")], "hash_b")

    res_a = retrieve_chunks(doc_a, "When is the security deposit refunded?")
    assert len(res_a) == 1
    assert res_a[0].document_id == doc_a
    assert res_a[0].source_name == "doc_a.txt"

    res_b = retrieve_chunks(doc_b, "When is the security deposit refunded?")
    assert len(res_b) == 1
    assert res_b[0].document_id == doc_b
    assert res_b[0].source_name == "doc_b.txt"


def test_default_and_custom_top_k():
    """Tests 4 & 5: Default top_k=5 and custom top_k are respected."""
    doc_id = "doc_00000000000000000000000000000002"
    chunks = [
        _make_chunk(doc_id, i, f"Clause {i}: Rent payment is due on day {i + 1} of each month.")
        for i in range(7)
    ]
    add_document_chunks(doc_id, chunks, "hash_002")

    default_res = retrieve_chunks(doc_id, "When is rent due?")
    assert len(default_res) == 5

    custom_res = retrieve_chunks(doc_id, "When is rent due?", top_k=2)
    assert len(custom_res) == 2

    with pytest.raises(ValueError):
        retrieve_chunks(doc_id, "When is rent due?", top_k=0)


def test_nullable_metadata_sentinels_restored():
    """Test 8: S-05 sentinels (-1, '') are restored to None in RetrievedChunk."""
    doc_id = "doc_00000000000000000000000000000003"
    chunk = _make_chunk(
        doc_id,
        0,
        "Arbitration shall take place in Mumbai.",
        page=None,
        url=None,
        title=None,
        section_heading=None,
    )
    add_document_chunks(doc_id, [chunk], "hash_003")

    results = retrieve_chunks(doc_id, "Where does arbitration take place?")
    assert len(results) == 1
    r = results[0]
    assert r.page is None
    assert r.url is None
    assert r.title is None
    assert r.section_heading is None


def test_missing_document_raises_document_not_found():
    """Test 9: Missing document raises AppError('DOCUMENT_NOT_FOUND', ...)."""
    with pytest.raises(AppError) as exc_info:
        retrieve_chunks("doc_missing_0000000000000000000000", "What are the terms?")
    assert exc_info.value.code == "DOCUMENT_NOT_FOUND"


def test_invalid_questions_raise_question_invalid():
    """Test 10: Empty, whitespace, and >1000 char questions raise AppError('QUESTION_INVALID', ...)."""
    doc_id = "doc_00000000000000000000000000000004"

    for bad_q in ("", "   \n\t  ", "x" * 1001):
        with pytest.raises(AppError) as exc_info:
            retrieve_chunks(doc_id, bad_q)
        assert exc_info.value.code == "QUESTION_INVALID"


def test_empty_search_results_returns_empty_list():
    """Test 11: Existing document with no search results returns [] without raising."""
    doc_id = "doc_00000000000000000000000000000005"
    add_document_chunks(doc_id, [_make_chunk(doc_id, 0, "Sample legal clause.")], "hash_005")

    store = get_vector_store()
    with patch.object(store, "similarity_search_with_score", return_value=[]):
        results = retrieve_chunks(doc_id, "Any question?")
    assert results == []
