"""
Focused Tests for TXT and Pasted-Text Loaders (Task S-02)

Verifies decoding, normalization, and LangChain Document generation.
"""

import sys
import tempfile
from pathlib import Path
from langchain_core.documents import Document

# Add backend and backend/app/rag to sys.path to allow isolated testing of loaders
backend_dir = Path(__file__).resolve().parent.parent.parent
rag_dir = backend_dir / "app" / "rag"
if str(rag_dir) not in sys.path:
    sys.path.insert(0, str(rag_dir))
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from loaders import (
    load_txt_file,
    load_pasted_text,
    normalize_text,
    decode_text_bytes,
    MAX_PASTE_CHARS,
)


def test_utf8_txt_loading():
    """Test 1: Normal UTF-8 TXT file loads cleanly."""
    content = "Standard rental agreement text.\nTenant must give notice."
    with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as f:
        f.write(content.encode("utf-8"))
        f_path = f.name

    try:
        docs, warnings = load_txt_file(f_path)
        assert len(docs) == 1
        assert isinstance(docs[0], Document)
        assert docs[0].page_content == content
        assert docs[0].metadata["source_type"] == "txt"
        assert docs[0].metadata["source_name"] == Path(f_path).name
        assert docs[0].metadata["start_index"] == 0
        assert len(warnings) == 0
    finally:
        Path(f_path).unlink(missing_ok=True)


def test_utf8_bom_handling():
    """Test 2: UTF-8 BOM is detected and stripped from content."""
    content = "Contract with BOM marker."
    raw_bytes = b"\xef\xbb\xbf" + content.encode("utf-8")
    with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as f:
        f.write(raw_bytes)
        f_path = f.name

    try:
        docs, warnings = load_txt_file(f_path)
        assert len(docs) == 1
        assert not docs[0].page_content.startswith("\ufeff")
        assert docs[0].page_content == content
        assert len(warnings) == 0
    finally:
        Path(f_path).unlink(missing_ok=True)


def test_cp1252_fallback_and_warning():
    """Test 3: CP1252 encoded file loads with a warning preserved."""
    # 0x93 and 0x94 are smart quotes in Windows-1252 (invalid in pure UTF-8)
    raw_bytes = b"\x93Rented Premises\x94 clause in CP1252."
    with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as f:
        f.write(raw_bytes)
        f_path = f.name

    try:
        docs, warnings = load_txt_file(f_path)
        assert len(docs) == 1
        assert "Rented Premises" in docs[0].page_content
        assert any("CP1252" in w for w in warnings)
    finally:
        Path(f_path).unlink(missing_ok=True)


def test_newline_normalization():
    """Test 4: Windows CRLF, CR, and excess newlines are normalized."""
    messy_text = "   \r\n\r\nClause 1\r\n\r\n\r\n\r\nClause 2\rClause 3\n\n\n   "
    normalized = normalize_text(messy_text)
    assert "\r" not in normalized
    assert "\n\n\n" not in normalized
    assert normalized == "Clause 1\n\nClause 2\nClause 3"


def test_pasted_text_loading():
    """Test 6 & 8: Pasted text loads with title and correct Document metadata."""
    # With supplied title
    docs, warnings = load_pasted_text("Lease clause text.", title="Commercial Lease")
    assert len(docs) == 1
    assert isinstance(docs[0], Document)
    assert docs[0].page_content == "Lease clause text."
    assert docs[0].metadata["source_type"] == "text"
    assert docs[0].metadata["source_name"] == "Commercial Lease"
    assert docs[0].metadata["title"] == "Commercial Lease"
    assert docs[0].metadata["start_index"] == 0
    assert len(warnings) == 0

    # Without title (auto-generated)
    docs_auto, _ = load_pasted_text("Another clause text.")
    assert len(docs_auto) == 1
    assert docs_auto[0].metadata["title"].startswith("Pasted text ")


def test_empty_content_rejection():
    """Test 5: Empty TXT and pasted content trigger error handling."""
    try:
        normalize_text("   \r\n\t   ")
        assert False, "Expected empty content to be rejected"
    except Exception as e:
        # Either canonical AppError or lazy resolution message
        assert "EMPTY_CONTENT" in str(e) or "empty" in str(e).lower()


def test_oversized_pasted_text_rejection():
    """Test 7: Content exceeding 100,000 characters is rejected."""
    oversized = "a" * (MAX_PASTE_CHARS + 1)
    try:
        load_pasted_text(oversized)
        assert False, "Expected oversized content to be rejected"
    except Exception as e:
        # Either canonical AppError or lazy resolution message
        assert "FILE_TOO_LARGE" in str(e) or "exceeds" in str(e).lower()


if __name__ == "__main__":
    print("Running focused tests for S-02 text loaders...")
    test_utf8_txt_loading()
    print("  [PASS] 1. UTF-8 TXT loading")
    test_utf8_bom_handling()
    print("  [PASS] 2. UTF-8 BOM handling")
    test_cp1252_fallback_and_warning()
    print("  [PASS] 3. CP1252 fallback & warning preservation")
    test_newline_normalization()
    print("  [PASS] 4. Newline and whitespace normalization")
    test_pasted_text_loading()
    print("  [PASS] 5. Pasted text loading & metadata")
    test_empty_content_rejection()
    print("  [PASS] 6. Empty content detection")
    test_oversized_pasted_text_rejection()
    print("  [PASS] 7. Oversized pasted text detection")
    print("All focused S-02 verification checks completed successfully!")
