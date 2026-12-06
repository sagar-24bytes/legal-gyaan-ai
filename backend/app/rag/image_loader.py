"""
Image Loader + OCR Module (Task S-08)

Validates image files (PNG, JPG/JPEG, TIFF), extracts text using Tesseract OCR
(reusing pdf_loader's Tesseract configuration), normalizes text, and returns
standard LangChain Document objects.
Owned by: Sagar (Complete RAG Pipeline).
"""

import os
from pathlib import Path
import re

from langchain_core.documents import Document
from PIL import Image, ImageOps, UnidentifiedImageError
import pytesseract

try:
    from .pdf_loader import _configure_tesseract, _is_tesseract_available, _raise_app_error
    from .text_loader import normalize_text
except ImportError:
    from pdf_loader import _configure_tesseract, _is_tesseract_available, _raise_app_error
    from text_loader import normalize_text

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
DEFAULT_MAX_IMAGE_MEGAPIXELS = 25
DEFAULT_MAX_UPLOAD_MB = 10
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _get_int_config(key: str, default: int) -> int:
    """Reads an integer configuration value from os.environ, else app.config, else .env."""
    raw = os.environ.get(key)
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass

    try:
        from app import config as app_config

        settings = getattr(app_config, "settings", app_config)
        val = getattr(settings, key, None) or getattr(settings, key.lower(), None)
        if val is not None:
            return int(val)
    except (ImportError, TypeError, ValueError):
        pass

    try:
        from dotenv import load_dotenv

        load_dotenv(_REPO_ROOT / ".env")
    except ImportError:
        pass

    raw = os.environ.get(key)
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    return default


def _validate_image_file(path: Path) -> None:
    """Validates existence, extension, and file size before opening the image."""
    if not path.is_file():
        _raise_app_error("EXTRACTION_FAILED", f"Image file '{path.name}' was not found.")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        _raise_app_error(
            "UNSUPPORTED_TYPE",
            f"Unsupported image format '{ext or 'unknown'}'. Supported formats: PNG, JPG, JPEG, TIFF.",
        )

    max_upload_mb = _get_int_config("MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB)
    max_bytes = max_upload_mb * 1024 * 1024
    file_size = path.stat().st_size
    if file_size == 0:
        _raise_app_error("EXTRACTION_FAILED", f"Image file '{path.name}' is empty.")
    if file_size > max_bytes:
        _raise_app_error(
            "FILE_TOO_LARGE",
            f"Image '{path.name}' exceeds maximum file size of {max_upload_mb} MB.",
        )


def load_image_file(file_path: str | Path) -> tuple[list[Document], list[str]]:
    """
    Loads, validates, and extracts text from an image file using Tesseract OCR.

    Returns:
        tuple[list[Document], list[str]]: ([Document], warnings) compatible with
        ingest_documents() in S-07.
    """
    path = Path(file_path)
    _validate_image_file(path)

    max_mp = _get_int_config("MAX_IMAGE_MEGAPIXELS", DEFAULT_MAX_IMAGE_MEGAPIXELS)
    max_pixels = max_mp * 1_000_000

    # Open header first to check pixel dimensions before full decode (decompression-bomb guard)
    try:
        with Image.open(path) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                _raise_app_error("EXTRACTION_FAILED", f"Image '{path.name}' has invalid dimensions.")
            if width * height > max_pixels:
                _raise_app_error(
                    "FILE_TOO_LARGE",
                    f"Image '{path.name}' exceeds maximum resolution of {max_mp} megapixels.",
                )
            # Verify integrity and decode image in RGB for consistent OCR
            img.load()
            ocr_image = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        _raise_app_error(
            "EXTRACTION_FAILED",
            f"Image '{path.name}' is corrupt or unreadable.",
        )

    # Check Tesseract availability using shared pdf_loader configuration
    if not _is_tesseract_available():
        _raise_app_error(
            "OCR_ENGINE_MISSING",
            "Tesseract OCR engine is missing or not accessible on this system.",
        )

    # Execute OCR
    try:
        _configure_tesseract()
        raw_text = pytesseract.image_to_string(ocr_image, lang="eng")
    except (pytesseract.TesseractNotFoundError, FileNotFoundError):
        _raise_app_error(
            "OCR_ENGINE_MISSING",
            "Tesseract OCR engine is missing or not accessible on this system.",
        )
    except Exception:
        _raise_app_error(
            "EXTRACTION_FAILED",
            f"OCR processing failed for image '{path.name}'.",
        )

    # Reject text-free / whitespace-only OCR output
    if not raw_text or not re.sub(r"\s+", "", raw_text):
        _raise_app_error(
            "OCR_NO_TEXT",
            f"No readable text could be extracted from image '{path.name}'.",
        )

    clean_text = normalize_text(raw_text)
    file_type = path.suffix.lower().lstrip(".")
    if file_type == "jpeg":
        file_type = "jpg"
    elif file_type == "tif":
        file_type = "tiff"

    doc = Document(
        page_content=clean_text,
        metadata={
            "source_type": "image",
            "source_name": path.name,
            "source": path.name,
            "file_name": path.name,
            "file_type": file_type,
            "ocr_method": "tesseract",
            "start_index": 0,
        },
    )
    warnings = [f"Image '{path.name}' was read using Tesseract OCR"]
    return [doc], warnings
