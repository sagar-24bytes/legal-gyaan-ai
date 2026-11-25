"""
Focused Tests for Document Chunking (Task S-04)

Verifies RecursiveCharacterTextSplitter behavior, page-boundary preservation,
character offsets, section heading detection, short chunk filtering,
and sequential chunk ID generation.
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
    chunk_documents,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    MIN_CHUNK_CHARS,
)


def test_normal_document_splitting_and_size():
    """Test 1 & 2: Normal Document is split into multiple chunks following configured size."""
    doc_id = "doc_00000000000000000000000000000001"
    paragraph = "A tenant must provide 30 days notice before terminating the rental agreement. " * 15
    doc = Document(
        page_content=paragraph,
        metadata={"source_type": "txt", "source_name": "notice.txt", "start_index": 0},
    )

    chunks = chunk_documents([doc], document_id=doc_id, chunk_size=300, chunk_overlap=50)

    assert len(chunks) > 1, f"Expected multiple chunks, got {len(chunks)}"
    for chunk in chunks:
        assert len(chunk.page_content) <= 350
        assert chunk.metadata["document_id"] == doc_id


def test_page_boundary_preservation_and_sequential_indices():
    """Test 3, 4 & 10: PDF page metadata remains correct, chunks never cross page boundaries,
    and chunk indices are sequential across pages."""
    doc_id = "doc_00000000000000000000000000000002"
    page1_text = "Page 1: Lease terms and conditions. The tenant agrees to all provisions. " * 8
    page2_text = "Page 2: Maintenance and repairs. The landlord handles major repairs. " * 8

    doc_p1 = Document(
        page_content=page1_text,
        metadata={"source_type": "pdf", "source_name": "lease.pdf", "page": 1, "start_index": 0},
    )
    doc_p2 = Document(
        page_content=page2_text,
        metadata={"source_type": "pdf", "source_name": "lease.pdf", "page": 2, "start_index": 0},
    )

    chunks = chunk_documents([doc_p1, doc_p2], document_id=doc_id, chunk_size=250, chunk_overlap=40)

    assert len(chunks) >= 4, f"Expected at least 4 chunks across 2 pages, got {len(chunks)}"

    p1_chunks = [c for c in chunks if c.metadata["page"] == 1]
    p2_chunks = [c for c in chunks if c.metadata["page"] == 2]

    assert len(p1_chunks) > 0
    assert len(p2_chunks) > 0
    assert len(p1_chunks) + len(p2_chunks) == len(chunks)

    # Chunks from Page 1 must NEVER contain text from Page 2
    for c in p1_chunks:
        assert "Page 2:" not in c.page_content
        assert c.metadata["page"] == 1

    for c in p2_chunks:
        assert "Page 1:" not in c.page_content
        assert c.metadata["page"] == 2

    # Chunk indices must be strictly sequential 0, 1, 2, ... across both pages without reset
    for expected_idx, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == expected_idx
        assert chunk.metadata["chunk_id"] == f"{doc_id}_chunk_{expected_idx:04d}"


def test_metadata_preservation():
    """Test 5 & 9: All original loader metadata is preserved and stable chunk IDs created."""
    doc_id = "doc_00000000000000000000000000000003"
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

    chunks = chunk_documents([doc], document_id=doc_id, chunk_size=200, chunk_overlap=30)

    for chunk in chunks:
        assert chunk.metadata["source_type"] == "pdf"
        assert chunk.metadata["source_name"] == "contract.pdf"
        assert chunk.metadata["page"] == 3
        assert chunk.metadata["title"] == "Commercial Contract"
        assert chunk.metadata["ocr_method"] == "native"
        assert chunk.metadata["document_id"] == doc_id
        assert "chunk_id" in chunk.metadata
        assert "chunk_index" in chunk.metadata
        assert "start_index" in chunk.metadata


def test_start_index_points_to_original_content():
    """Test 6: start_index accurately references character position in original page content."""
    doc_id = "doc_00000000000000000000000000000004"
    text = (
        "First section paragraph text here.\n\n"
        "Second section paragraph with more details.\n\n"
        "Third section paragraph concluding the page."
    )
    doc = Document(page_content=text, metadata={"source_type": "txt", "page": 1, "start_index": 0})

    chunks = chunk_documents([doc], document_id=doc_id, chunk_size=60, chunk_overlap=15)

    assert len(chunks) >= 2
    for chunk in chunks:
        offset = chunk.metadata["start_index"]
        assert offset >= 0
        # The original text starting at offset must match the start of the chunk's content
        snippet = chunk.page_content[:20]
        assert text[offset:].startswith(snippet)


def test_section_heading_detection():
    """Test 7: Simple section headings are accurately detected and stored in metadata."""
    doc_id = "doc_00000000000000000000000000000005"
    text = (
        ("This preamble describes the agreement between the parties before any section heading. " * 2) + "\n\n"
        "ARTICLE IV\n" + ("The tenant shall maintain proper insurance during the entire lease period. " * 3) + "\n\n"
        "Section 12: Notice\n" + ("All official notices must be transmitted in writing via certified mail. " * 3) + "\n\n"
        "Clause 3.1\n" + ("Late payments incur a penalty fee of five percent on the unpaid balance. " * 3) + "\n\n"
        "4. Termination\n" + ("Either party may terminate with 30 days prior written notice to the other. " * 3)
    )
    doc = Document(page_content=text, metadata={"source_type": "txt", "page": 1, "start_index": 0})

    chunks = chunk_documents([doc], document_id=doc_id, chunk_size=120, chunk_overlap=20)

    # Verify that section_heading values are populated
    headings_found = {c.metadata.get("section_heading") for c in chunks}
    assert None in headings_found, "Preamble chunks should have section_heading=None"
    assert "ARTICLE IV" in headings_found
    assert "Section 12: Notice" in headings_found
    assert "Clause 3.1" in headings_found
    assert "4. Termination" in headings_found

    # Verify that heading is not inserted into page_content
    for chunk in chunks:
        assert not chunk.page_content.startswith("Heading: ")


def test_short_chunk_filtering():
    """Test 8: Chunks with fewer than 20 non-whitespace characters are removed,
    and chunk_index values remain consecutive without gaps."""
    doc_id = "doc_00000000000000000000000000000006"
    # Main paragraph followed by a short line (< 20 non-whitespace characters)
    text = (
        "This is a substantive legal paragraph with plenty of detailed text explaining obligations.\n\n"
        "Short.\n\n"
        "Another substantive legal paragraph providing additional contractual conditions and terms."
    )
    doc = Document(page_content=text, metadata={"source_type": "txt", "start_index": 0})

    chunks = chunk_documents([doc], document_id=doc_id, chunk_size=120, chunk_overlap=10)

    for chunk in chunks:
        non_ws_count = len([c for c in chunk.page_content if not c.isspace()])
        assert non_ws_count >= MIN_CHUNK_CHARS, f"Found chunk with only {non_ws_count} characters"

    # Verify sequential chunk_index without gaps
    indices = [c.metadata["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks))), f"Indices have gaps: {indices}"


if __name__ == "__main__":
    print("Running focused tests for S-04 document chunking...")
    test_normal_document_splitting_and_size()
    print("  [PASS] 1 & 2. Normal document splitting and chunk size/overlap")
    test_page_boundary_preservation_and_sequential_indices()
    print("  [PASS] 3, 4 & 10. Page boundary preservation and sequential index tracking across pages")
    test_metadata_preservation()
    print("  [PASS] 5 & 9. Metadata preservation and stable chunk_id format")
    test_start_index_points_to_original_content()
    print("  [PASS] 6. start_index accuracy against source text")
    test_section_heading_detection()
    print("  [PASS] 7. Section heading detection and metadata storage")
    test_short_chunk_filtering()
    print("  [PASS] 8. Short chunk (< 20 non-ws chars) filtering and gapless indexing")
    print("All focused S-04 verification checks completed successfully!")
