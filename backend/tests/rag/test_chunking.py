"""
Focused Tests for Document Chunking (Tasks S-04 & S-16)

Verifies RecursiveCharacterTextSplitter behavior, page-boundary preservation,
character offsets, section heading detection, short chunk filtering,
and canonical content-hash-based sequential chunk ID generation.
"""

import sys
from pathlib import Path
from langchain_core.documents import Document

# Add backend and backend/app/rag to sys.path
backend_dir = Path(__file__).resolve().parent.parent.parent
rag_dir = backend_dir / "app" / "rag"
if str(rag_dir) not in sys.path:
    sys.path.insert(0, str(rag_dir))
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from chunking import (
    canonicalize_documents,
    chunk_documents,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    MIN_CHUNK_CHARS,
)

HASH_A = "a" * 64
HASH_B = "b" * 64


def test_normal_document_splitting_and_size():
    """Test 1 & 2: Normal Document is split into multiple chunks following configured size."""
    paragraph = "A tenant must provide 30 days notice before terminating the rental agreement. " * 15
    doc = Document(
        page_content=paragraph,
        metadata={"source_type": "txt", "source_name": "notice.txt", "start_index": 0},
    )

    chunks = chunk_documents([doc], content_hash=HASH_A, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 1, f"Expected multiple chunks, got {len(chunks)}"
    for idx, chunk in enumerate(chunks):
        assert len(chunk.page_content) <= 350
        assert chunk.metadata["chunk_id"] == f"{HASH_A}_chunk_{idx:04d}"


def test_cross_page_canonical_determinism_and_page_ranges():
    """Option A: Multi-page PDF Documents and an equivalent single TXT Document produce identical chunks/IDs and accurate page_ranges."""
    page1_text = "Page 1: Lease terms and conditions. The tenant agrees to all provisions. " * 4
    page2_text = "Page 2: Maintenance and repairs. The landlord handles major repairs. " * 4

    doc_p1 = Document(
        page_content=page1_text,
        metadata={"source_type": "pdf", "source_name": "lease.pdf", "page": 1, "start_index": 0},
    )
    doc_p2 = Document(
        page_content=page2_text,
        metadata={"source_type": "pdf", "source_name": "lease.pdf", "page": 2, "start_index": 0},
    )
    txt_doc = Document(
        page_content=f"{page1_text.strip()}\n\n{page2_text.strip()}",
        metadata={"source_type": "txt", "source_name": "lease.txt", "start_index": 0},
    )

    pdf_canonical, pdf_ranges = canonicalize_documents([doc_p1, doc_p2])
    txt_canonical, txt_ranges = canonicalize_documents([txt_doc])
    assert pdf_canonical == txt_canonical
    assert txt_ranges == []
    assert len(pdf_ranges) == 2
    assert pdf_ranges[0]["page"] == 1
    assert pdf_ranges[1]["page"] == 2
    assert pdf_canonical[pdf_ranges[0]["start_char"]:pdf_ranges[0]["end_char"]] == page1_text.strip()
    assert pdf_canonical[pdf_ranges[1]["start_char"]:pdf_ranges[1]["end_char"]] == page2_text.strip()

    pdf_chunks = chunk_documents([doc_p1, doc_p2], content_hash=HASH_A, chunk_size=250, chunk_overlap=40)
    txt_chunks = chunk_documents([txt_doc], content_hash=HASH_A, chunk_size=250, chunk_overlap=40)

    assert len(pdf_chunks) >= 2
    assert [c.page_content for c in pdf_chunks] == [c.page_content for c in txt_chunks]
    assert [c.metadata["chunk_id"] for c in pdf_chunks] == [c.metadata["chunk_id"] for c in txt_chunks]
    assert [c.metadata["start_index"] for c in pdf_chunks] == [c.metadata["start_index"] for c in txt_chunks]
    for expected_idx, chunk in enumerate(pdf_chunks):
        assert chunk.metadata["chunk_index"] == expected_idx
        assert chunk.metadata["chunk_id"] == f"{HASH_A}_chunk_{expected_idx:04d}"


def test_metadata_preservation():
    """Test 5 & 9: Canonical chunks carry intrinsic chunk metadata and deterministic chunk IDs."""
    doc = Document(
        page_content="Legal clause content for testing metadata retention. " * 6,
        metadata={
            "source_type": "pdf",
            "source_name": "contract.pdf",
            "page": 3,
            "title": "Commercial Contract",
            "ocr_method": "native",
            "start_index": 0,
        },
    )

    chunks = chunk_documents([doc], content_hash=HASH_A, chunk_size=200, chunk_overlap=30)

    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_id"] == f"{HASH_A}_chunk_{idx:04d}"
        assert chunk.metadata["chunk_index"] == idx
        assert "start_index" in chunk.metadata
        assert "section_heading" in chunk.metadata


def test_start_index_points_to_original_content():
    """Test 6: start_index accurately references character position in original page content."""
    text = (
        "First section paragraph text here.\n\n"
        "Second section paragraph with more details.\n\n"
        "Third section paragraph concluding the page."
    )
    doc = Document(page_content=text, metadata={"source_type": "txt", "page": 1, "start_index": 0})

    chunks = chunk_documents([doc], content_hash=HASH_A, chunk_size=60, chunk_overlap=15)

    assert len(chunks) >= 2
    for chunk in chunks:
        offset = chunk.metadata["start_index"]
        assert offset >= 0
        snippet = chunk.page_content[:20]
        assert text[offset:].startswith(snippet)


def test_section_heading_detection():
    """Test 7: Simple section headings are accurately detected and stored in metadata."""
    text = (
        ("This preamble describes the agreement between the parties before any section heading. " * 2) + "\n\n"
        "ARTICLE IV\n" + ("The tenant shall maintain proper insurance during the entire lease period. " * 3) + "\n\n"
        "Section 12: Notice\n" + ("All official notices must be transmitted in writing via certified mail. " * 3) + "\n\n"
        "Clause 3.1\n" + ("Late payments incur a penalty fee of five percent on the unpaid balance. " * 3) + "\n\n"
        "4. Termination\n" + ("Either party may terminate with 30 days prior written notice to the other. " * 3)
    )
    doc = Document(page_content=text, metadata={"source_type": "txt", "page": 1, "start_index": 0})

    chunks = chunk_documents([doc], content_hash=HASH_A, chunk_size=120, chunk_overlap=20)

    headings_found = {c.metadata.get("section_heading") for c in chunks}
    assert None in headings_found, "Preamble chunks should have section_heading=None"
    assert "ARTICLE IV" in headings_found
    assert "Section 12: Notice" in headings_found
    assert "Clause 3.1" in headings_found
    assert "4. Termination" in headings_found

    for chunk in chunks:
        assert not chunk.page_content.startswith("Heading: ")


def test_short_chunk_filtering():
    """Test 8: Chunks with fewer than 20 non-whitespace characters are removed,
    and chunk_index values remain consecutive without gaps."""
    text = (
        "This is a substantive legal paragraph with plenty of detailed text explaining obligations.\n\n"
        "Short.\n\n"
        "Another substantive legal paragraph providing additional contractual conditions and terms."
    )
    doc = Document(page_content=text, metadata={"source_type": "txt", "start_index": 0})

    chunks = chunk_documents([doc], content_hash=HASH_A, chunk_size=120, chunk_overlap=10)

    for idx, chunk in enumerate(chunks):
        non_ws_count = len([c for c in chunk.page_content if not c.isspace()])
        assert non_ws_count >= MIN_CHUNK_CHARS, f"Found chunk with only {non_ws_count} characters"
        assert chunk.metadata["chunk_id"] == f"{HASH_A}_chunk_{idx:04d}"

    indices = [c.metadata["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks))), f"Indices have gaps: {indices}"


def test_deterministic_and_distinct_canonical_chunk_ids():
    """S-16: Repeated calls with the same content_hash produce identical IDs; different hashes produce distinct IDs."""
    text = "Article 21: No person shall be deprived of life or personal liberty except according to procedure established by law. " * 6
    doc_1 = Document(page_content=text, metadata={"source_type": "txt", "start_index": 0})
    doc_2 = Document(page_content=text, metadata={"source_type": "txt", "start_index": 0})

    run_1 = chunk_documents([doc_1], content_hash=HASH_A, chunk_size=200, chunk_overlap=30)
    run_2 = chunk_documents([doc_2], content_hash=HASH_A, chunk_size=200, chunk_overlap=30)
    run_diff = chunk_documents([doc_2], content_hash=HASH_B, chunk_size=200, chunk_overlap=30)

    ids_1 = [c.metadata["chunk_id"] for c in run_1]
    ids_2 = [c.metadata["chunk_id"] for c in run_2]
    ids_diff = [c.metadata["chunk_id"] for c in run_diff]

    assert len(ids_1) >= 2
    assert ids_1 == ids_2
    assert all(cid.startswith(f"{HASH_A}_chunk_") for cid in ids_1)
    assert all(cid.startswith(f"{HASH_B}_chunk_") for cid in ids_diff)
    assert set(ids_1).isdisjoint(set(ids_diff))
