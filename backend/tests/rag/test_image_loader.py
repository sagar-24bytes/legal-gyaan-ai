"""
Focused Tests for Image Loader + OCR (Task S-08)

Covers:
1. Valid PNG image with readable text.
2. Valid JPEG image with readable text.
3. TIFF support.
4. Unsupported file extension.
5. Corrupt image.
6. Empty or text-free image.
7. Missing Tesseract executable.
8. OCR execution failure.
9. Oversized image rejection (megapixels & file size).
10. Correct LangChain Document output and metadata + real Tesseract OCR smoke test.
"""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from PIL import Image, ImageDraw
import pytest

backend_dir = Path(__file__).resolve().parent.parent.parent
rag_dir = backend_dir / "app" / "rag"
if str(rag_dir) not in sys.path:
    sys.path.insert(0, str(rag_dir))
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from loaders import load_image_file


def _create_test_image(path: Path, text: str = "", size: tuple[int, int] = (400, 120)) -> None:
    """Generates a test image using Pillow."""
    img = Image.new("RGB", size, color="white")
    if text:
        draw = ImageDraw.Draw(img)
        draw.text((20, 40), text, fill="black")
    img.save(path)


def test_png_image_loading_and_metadata():
    """Tests 1 & 10: Valid PNG image returns normalized LangChain Document with scalar metadata."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        img_path = Path(tmp_dir) / "notice.png"
        _create_test_image(img_path, "Legal Notice")

        with patch("image_loader._is_tesseract_available", return_value=True), patch(
            "image_loader.pytesseract.image_to_string",
            return_value="  Legal Notice\r\n\r\n\r\n30 days required.  ",
        ):
            docs, warnings = load_image_file(img_path)

        assert len(docs) == 1
        doc = docs[0]
        assert isinstance(doc, Document)
        assert doc.page_content == "Legal Notice\n\n30 days required."
        assert doc.metadata["source"] == "notice.png"
        assert doc.metadata["file_name"] == "notice.png"
        assert doc.metadata["file_type"] == "png"
        assert doc.metadata["source_type"] == "image"
        assert doc.metadata["source_name"] == "notice.png"
        assert doc.metadata["ocr_method"] == "tesseract"
        assert doc.metadata["start_index"] == 0
        assert "page" not in doc.metadata
        assert len(warnings) == 1


def test_jpeg_image_loading():
    """Test 2: Valid JPEG image (.jpg / .jpeg) is loaded and normalized as jpg."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        img_path = Path(tmp_dir) / "contract.jpeg"
        _create_test_image(img_path, "Rental Contract")

        with patch("image_loader._is_tesseract_available", return_value=True), patch(
            "image_loader.pytesseract.image_to_string",
            return_value="Rental Contract Clause 1",
        ):
            docs, _ = load_image_file(img_path)

        assert len(docs) == 1
        assert docs[0].page_content == "Rental Contract Clause 1"
        assert docs[0].metadata["file_type"] == "jpg"
        assert docs[0].metadata["file_name"] == "contract.jpeg"


def test_tiff_image_loading():
    """Test 3: Valid TIFF image (.tiff) is supported."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        img_path = Path(tmp_dir) / "scan.tiff"
        _create_test_image(img_path, "Scanned Affidavit")

        with patch("image_loader._is_tesseract_available", return_value=True), patch(
            "image_loader.pytesseract.image_to_string",
            return_value="Scanned Affidavit",
        ):
            docs, _ = load_image_file(img_path)

        assert len(docs) == 1
        assert docs[0].page_content == "Scanned Affidavit"
        assert docs[0].metadata["file_type"] == "tiff"


def test_unsupported_extension_rejected():
    """Test 4: Unsupported image formats (e.g. .bmp) are rejected with UNSUPPORTED_TYPE."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        bad_path = Path(tmp_dir) / "diagram.bmp"
        _create_test_image(bad_path)

        with pytest.raises(Exception) as exc_info:
            load_image_file(bad_path)
        assert exc_info.value.code == "UNSUPPORTED_TYPE"


def test_corrupt_image_rejected():
    """Test 5: Corrupt or unreadable image bytes are rejected cleanly."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        corrupt_path = Path(tmp_dir) / "broken.png"
        corrupt_path.write_bytes(b"not-a-valid-png-file-at-all")

        with pytest.raises(Exception) as exc_info:
            load_image_file(corrupt_path)
        assert exc_info.value.code == "EXTRACTION_FAILED"
        assert str(tmp_dir) not in str(exc_info.value)  # No internal path leaked


def test_empty_or_text_free_image_rejected():
    """Test 6: Image yielding no readable OCR text raises OCR_NO_TEXT."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        blank_path = Path(tmp_dir) / "blank.png"
        _create_test_image(blank_path, "")

        with patch("image_loader._is_tesseract_available", return_value=True), patch(
            "image_loader.pytesseract.image_to_string",
            return_value="   \n\t  ",
        ):
            with pytest.raises(Exception) as exc_info:
                load_image_file(blank_path)
        assert exc_info.value.code == "OCR_NO_TEXT"


def test_missing_tesseract_raises_ocr_engine_missing():
    """Test 7: Missing Tesseract executable raises OCR_ENGINE_MISSING."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        img_path = Path(tmp_dir) / "doc.png"
        _create_test_image(img_path, "Clause")

        with patch("image_loader._is_tesseract_available", return_value=False):
            with pytest.raises(Exception) as exc_info:
                load_image_file(img_path)
        assert "OCR_ENGINE_MISSING" in str(exc_info.value)


def test_ocr_execution_failure_handled_gracefully():
    """Test 8: Runtime OCR failure raises EXTRACTION_FAILED without leaking raw tracebacks."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        img_path = Path(tmp_dir) / "doc.png"
        _create_test_image(img_path, "Clause")

        with patch("image_loader._is_tesseract_available", return_value=True), patch(
            "image_loader.pytesseract.image_to_string",
            side_effect=RuntimeError("Internal tesseract crash"),
        ):
            with pytest.raises(Exception) as exc_info:
                load_image_file(img_path)
        assert "EXTRACTION_FAILED" in str(exc_info.value)
        assert "Internal tesseract crash" not in str(exc_info.value)


def test_oversized_image_rejected(monkeypatch):
    """Test 9: Oversized image (exceeding MAX_IMAGE_MEGAPIXELS) raises FILE_TOO_LARGE."""
    monkeypatch.setenv("MAX_IMAGE_MEGAPIXELS", "1")
    with tempfile.TemporaryDirectory() as tmp_dir:
        large_path = Path(tmp_dir) / "huge.png"
        # 1200 x 1000 = 1.2 MP > 1 MP limit
        _create_test_image(large_path, "", size=(1200, 1000))

        with pytest.raises(Exception) as exc_info:
            load_image_file(large_path)
        assert "FILE_TOO_LARGE" in str(exc_info.value)


def test_real_tesseract_ocr_smoke(monkeypatch):
    """Real OCR smoke test using local Tesseract if installed."""
    tesseract_exe = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if not tesseract_exe.is_file():
        pytest.skip("Local Tesseract executable not found at default Windows path")

    monkeypatch.setenv("TESSERACT_CMD", str(tesseract_exe))
    with tempfile.TemporaryDirectory() as tmp_dir:
        img_path = Path(tmp_dir) / "real_ocr.png"
        img = Image.new("RGB", (500, 120), color="white")
        draw = ImageDraw.Draw(img)
        draw.text((30, 40), "LEGAL NOTICE 2026", fill="black")
        img.save(img_path)

        docs, warnings = load_image_file(img_path)
        assert len(docs) == 1
        assert "LEGAL" in docs[0].page_content.upper()
        assert docs[0].metadata["ocr_method"] == "tesseract"
        assert len(warnings) == 1
