"""
End-to-End RAG Pipeline Validation Tests (Task S-10)

Exercises the real, unmocked RAG pipeline from source ingestion through
ChromaDB vector storage, document-filtered retrieval, duplicate detection,
and document deletion using isolated tmp_path ChromaDB storage and cached
local BAAI/bge-small-en-v1.5 embeddings on CPU.
"""

import os
import sys
from pathlib import Path

import pymupdf
import pytest

# Use locally cached BGE-small model without external network requests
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
from app.rag.vectorstore import get_document_chunk_count, reset_vector_stores
from app.schemas.contracts import IngestResult, RetrievedChunk


@pytest.fixture(autouse=True)
def isolated_chroma_storage(tmp_path, monkeypatch):
    """
    Isolates ChromaDB persistence to pytest's tmp_path for every test
    so the project's real ChromaDB directory is never touched.
    """
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    reset_vector_stores()
    yield chroma_dir
    reset_vector_stores()


def _create_sample_pdf(pdf_path: Path, pages_text: list[str]) -> None:
    """Creates a small valid digital PDF file using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((50, 72), text)
    doc.save(str(pdf_path))
    doc.close()


def test_e2e_pdf_ingestion_and_retrieval(tmp_path):
    """Test 1: Real PDF ingestion -> ChromaDB storage -> document-filtered retrieval."""
    pdf_path = tmp_path / "constitution_excerpt.pdf"
    _create_sample_pdf(
        pdf_path,
        [
            "Article 10: Every person shall have the right to equality before the law. "
            "No person shall be denied equal protection of the laws.",
            "Article 11: Freedom of peaceful assembly and association shall be guaranteed to all citizens.",
        ],
    )

    result = ingest_source("pdf", str(pdf_path))

    assert isinstance(result, IngestResult)
    assert result.source_type == "pdf"
    assert result.source_name == "constitution_excerpt.pdf"
    assert result.num_pages == 2
    assert result.num_chunks >= 2
    assert result.duplicate_of is None
    assert document_exists(result.document_id) is True
    assert get_document_chunk_count(result.document_id) == result.num_chunks

    chunks = retrieve_chunks(result.document_id, "What does Article 10 say about equality before the law?")
    assert len(chunks) >= 1
    assert all(isinstance(c, RetrievedChunk) for c in chunks)
    assert all(c.document_id == result.document_id for c in chunks)
    assert "equality before the law" in chunks[0].text.lower()
    assert chunks[0].page == 1


def test_e2e_txt_ingestion_and_retrieval(tmp_path):
    """Test 2: Real TXT file ingestion -> ChromaDB storage -> retrieval."""
    txt_path = tmp_path / "rental_terms.txt"
    txt_path.write_text(
        "Clause 5: The tenant must provide 30 days written notice before terminating the rental agreement.\n\n"
        "Clause 6: The security deposit shall be refunded within 15 days after vacating the premises.",
        encoding="utf-8",
    )

    result = ingest_source("txt", str(txt_path))

    assert isinstance(result, IngestResult)
    assert result.source_type == "txt"
    assert result.source_name == "rental_terms.txt"
    assert result.num_chunks >= 1
    assert document_exists(result.document_id) is True

    chunks = retrieve_chunks(result.document_id, "How many days notice is required to terminate?")
    assert len(chunks) >= 1
    assert all(c.document_id == result.document_id for c in chunks)
    assert "30 days" in chunks[0].text
    assert chunks[0].page is None


def test_e2e_pasted_text_ingestion_and_retrieval():
    """Test 3: Real pasted-text ('text') ingestion -> metadata -> storage -> retrieval."""
    sample_text = (
        "Section 4: Arbitration\n"
        "Any dispute arising under this service agreement shall be resolved by binding arbitration in New Delhi."
    )

    result = ingest_source(
        "text",
        sample_text,
        source_name="Service Agreement Excerpt",
        title="Service Agreement Excerpt",
    )

    assert isinstance(result, IngestResult)
    assert result.source_type == "text"
    assert result.source_name == "Service Agreement Excerpt"
    assert result.title == "Service Agreement Excerpt"
    assert result.num_chunks >= 1
    assert document_exists(result.document_id) is True

    chunks = retrieve_chunks(result.document_id, "Where will arbitration take place?")
    assert len(chunks) >= 1
    assert chunks[0].document_id == result.document_id
    assert chunks[0].title == "Service Agreement Excerpt"
    assert "New Delhi" in chunks[0].text


def test_e2e_document_specific_retrieval_filtering(tmp_path):
    """Test 4: Two ingested documents never leak into each other's retrieval results."""
    doc_a_path = tmp_path / "employment.txt"
    doc_a_path.write_text(
        "Employment Policy: Full-time employees receive 24 days of paid annual leave per calendar year.",
        encoding="utf-8",
    )
    doc_b_path = tmp_path / "nda.txt"
    doc_b_path.write_text(
        "Confidentiality Covenant: Proprietary trade secrets must remain strictly confidential for 5 years.",
        encoding="utf-8",
    )

    res_a = ingest_source("txt", str(doc_a_path))
    res_b = ingest_source("txt", str(doc_b_path))
    assert res_a.document_id != res_b.document_id

    chunks_a = retrieve_chunks(res_a.document_id, "paid annual leave or confidentiality")
    assert len(chunks_a) >= 1
    assert all(c.document_id == res_a.document_id for c in chunks_a)
    assert all("trade secrets" not in c.text for c in chunks_a)

    chunks_b = retrieve_chunks(res_b.document_id, "paid annual leave or confidentiality")
    assert len(chunks_b) >= 1
    assert all(c.document_id == res_b.document_id for c in chunks_b)
    assert all("annual leave" not in c.text for c in chunks_b)


def test_e2e_duplicate_ingestion(tmp_path):
    """Test 5: Re-ingesting identical normalized content detects duplicate without extra vectors."""
    file_one = tmp_path / "policy_v1.txt"
    file_two = tmp_path / "policy_v2.txt"
    content = "Article 14: All citizens are entitled to fair administrative hearing and due process of law."
    file_one.write_text(content, encoding="utf-8")
    file_two.write_text(f"  {content}\r\n\r\n", encoding="utf-8")

    first = ingest_source("txt", str(file_one))
    second = ingest_source("txt", str(file_two))

    assert first.duplicate_of is None
    assert first.num_chunks >= 1

    assert second.document_id == first.document_id
    assert second.duplicate_of == first.document_id
    assert second.content_hash == first.content_hash
    assert second.num_chunks == first.num_chunks
    assert second.num_chunks >= 1
    assert get_document_chunk_count(first.document_id) == first.num_chunks


def test_e2e_document_deletion():
    """Test 6: Deleting an indexed document removes it from ChromaDB and blocks subsequent retrieval."""
    sample_text = (
        "Warranty Clause: The supplier warrants that all delivered hardware is free from material defects "
        "for a period of twelve months from delivery."
    )
    result = ingest_source("text", sample_text, title="Warranty Terms")

    before_chunks = retrieve_chunks(result.document_id, "How long is the hardware warranty?")
    assert len(before_chunks) >= 1
    assert document_exists(result.document_id) is True

    deleted_count = delete_document_index(result.document_id)
    assert deleted_count == result.num_chunks
    assert document_exists(result.document_id) is False
    assert get_document_chunk_count(result.document_id) == 0

    with pytest.raises(AppError) as exc_info:
        retrieve_chunks(result.document_id, "How long is the hardware warranty?")
    assert exc_info.value.code == "DOCUMENT_NOT_FOUND"
