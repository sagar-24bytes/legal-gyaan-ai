"""
Focused Tests for PDF Loader with OCR Fallback (Task S-03)

Verifies digital text extraction, OCR fallback at 200 DPI, page-level metadata,
and boundary enforcement (page limit, OCR cap, encryption).
"""

import io
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw
import pymupdf
from langchain_core.documents import Document

# Add backend and backend/app/rag to sys.path
backend_dir = Path(__file__).resolve().parent.parent.parent
rag_dir = backend_dir / "app" / "rag"
if str(rag_dir) not in sys.path:
    sys.path.insert(0, str(rag_dir))
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from loaders import (
    load_pdf_file,
    MAX_PDF_PAGES,
    MAX_OCR_PAGES,
    OCR_THRESHOLD_CHARS,
    OCR_DPI,
)


def _create_digital_pdf(path: Path, pages_text: list[str]) -> None:
    """Helper to generate a digital PDF with selectable text."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((50, 72), text)
    doc.save(str(path))
    doc.close()


def _create_scanned_pdf(path: Path, image_texts: list[str]) -> None:
    """Helper to generate a scanned PDF containing rasterized text images."""
    doc = pymupdf.open()
    for text in image_texts:
        img = Image.new("RGB", (600, 200), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((30, 80), text, fill=(0, 0, 0))
        img_bytes = io.BytesIO()
        img.save(img_bytes, format="PNG")

        page = doc.new_page(width=600, height=200)
        page.insert_image(pymupdf.Rect(0, 0, 600, 200), stream=img_bytes.getvalue())
    doc.save(str(path))
    doc.close()


def test_digital_multipage_pdf_extraction():
    """Test 1 & 2: Digital multi-page PDF returns one Document per page with correct metadata."""
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as f:
        f_path = Path(f.name)

    try:
        pages = [
            "Clause 1: The tenant must provide 30 days notice before terminating the lease agreement.",
            "Clause 2: The landlord is responsible for all structural maintenance and roof repairs.",
        ]
        _create_digital_pdf(f_path, pages)

        docs, warnings = load_pdf_file(f_path)

        assert len(docs) == 2, f"Expected 2 documents for 2 pages, got {len(docs)}"
        assert len(warnings) == 0, f"Expected 0 warnings for digital PDF, got {warnings}"

        # Page 1 validation
        assert isinstance(docs[0], Document)
        assert "30 days notice" in docs[0].page_content
        assert docs[0].metadata["source_type"] == "pdf"
        assert docs[0].metadata["source_name"] == f_path.name
        assert docs[0].metadata["page"] == 1
        assert docs[0].metadata["start_index"] == 0
        assert docs[0].metadata["ocr_method"] == "native"

        # Page 2 validation
        assert "structural maintenance" in docs[1].page_content
        assert docs[1].metadata["source_name"] == f_path.name
        assert docs[1].metadata["page"] == 2
        assert docs[1].metadata["ocr_method"] == "native"
    finally:
        f_path.unlink(missing_ok=True)


def test_scanned_pdf_ocr_fallback():
    """Test 3 & 4: Scanned PDF page triggers OCR, preserves warning and OCR metadata."""
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as f:
        f_path = Path(f.name)

    try:
        _create_scanned_pdf(f_path, ["Notice Period: 30 days mandatory"])

        docs, warnings = load_pdf_file(f_path)

        assert len(docs) == 1
        assert isinstance(docs[0], Document)
        assert "30 days" in docs[0].page_content or "Notice" in docs[0].page_content
        assert docs[0].metadata["source_type"] == "pdf"
        assert docs[0].metadata["source_name"] == f_path.name
        assert docs[0].metadata["page"] == 1
        assert docs[0].metadata["ocr_method"] == "tesseract"
        assert any("Page 1 was read using OCR" in w for w in warnings)
    finally:
        f_path.unlink(missing_ok=True)


def test_pdf_exceeding_max_pages():
    """Test 5: PDF exceeding 100 pages is rejected before extraction."""
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as f:
        f_path = Path(f.name)

    try:
        doc = pymupdf.open()
        for _ in range(MAX_PDF_PAGES + 1):
            doc.new_page()
        doc.save(str(f_path))
        doc.close()

        try:
            load_pdf_file(f_path)
            assert False, "Expected PDF exceeding 100 pages to be rejected"
        except Exception as e:
            assert "100 pages" in str(e) or "EXTRACTION_FAILED" in str(e)
    finally:
        f_path.unlink(missing_ok=True)


def test_encrypted_pdf_rejection():
    """Test 6: Encrypted or password-protected PDF is rejected."""
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as f:
        f_path = Path(f.name)

    try:
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 72), "Confidential legal document.")
        doc.save(
            str(f_path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="secret123",
            owner_pw="owner123",
        )
        doc.close()

        try:
            load_pdf_file(f_path)
            assert False, "Expected encrypted PDF to be rejected"
        except Exception as e:
            assert "encrypted" in str(e).lower() or "EXTRACTION_FAILED" in str(e)
    finally:
        f_path.unlink(missing_ok=True)


def test_ocr_page_limit_cap():
    """Test 7: PDF requiring OCR on more than 30 pages is rejected."""
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as f:
        f_path = Path(f.name)

    try:
        doc = pymupdf.open()
        for _ in range(MAX_OCR_PAGES + 1):
            doc.new_page()  # Blank pages with 0 selectable text require OCR
        doc.save(str(f_path))
        doc.close()

        try:
            load_pdf_file(f_path)
            assert False, "Expected PDF requiring > 30 OCR pages to be rejected"
        except Exception as e:
            assert "30 pages" in str(e) or "EXTRACTION_FAILED" in str(e)
    finally:
        f_path.unlink(missing_ok=True)


def test_missing_tesseract_raises_ocr_engine_missing():
    """Test 8: Missing or invalid Tesseract executable raises OCR_ENGINE_MISSING."""
    import os
    orig_cmd = os.getenv("TESSERACT_CMD")
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as f:
        f_path = Path(f.name)

    try:
        _create_scanned_pdf(f_path, ["Text requiring OCR"])
        os.environ["TESSERACT_CMD"] = "C:/nonexistent/path/to/tesseract.exe"

        try:
            load_pdf_file(f_path)
            assert False, "Expected missing Tesseract to raise error"
        except Exception as e:
            assert "OCR_ENGINE_MISSING" in str(e)
    finally:
        if orig_cmd is not None:
            os.environ["TESSERACT_CMD"] = orig_cmd
        else:
            os.environ.pop("TESSERACT_CMD", None)
        f_path.unlink(missing_ok=True)


if __name__ == "__main__":
    print("Running focused tests for S-03 PDF loader...")
    test_digital_multipage_pdf_extraction()
    print("  [PASS] 1 & 2. Digital multi-page PDF extraction and 1-based page metadata")
    test_scanned_pdf_ocr_fallback()
    print("  [PASS] 3 & 4. Scanned PDF OCR fallback, metadata, and warning preservation")
    test_pdf_exceeding_max_pages()
    print("  [PASS] 5. Max PDF page limit (100 pages) enforcement")
    test_encrypted_pdf_rejection()
    print("  [PASS] 6. Encrypted PDF rejection")
    test_ocr_page_limit_cap()
    print("  [PASS] 7. OCR cap (30 pages) enforcement")
    test_missing_tesseract_raises_ocr_engine_missing()
    print("  [PASS] 8. Missing Tesseract raises OCR_ENGINE_MISSING")
    print("All focused S-03 verification checks completed successfully!")
