"""
PDF Loader Module (Task S-03)

Extracts selectable text page-by-page using PyMuPDF and falls back to
Tesseract OCR at 200 DPI for scanned or image-based PDF pages.
Owned by: Sagar (Ingestion and Retrieval).
"""

import io
import os
import re
from pathlib import Path
from PIL import Image
import pymupdf
import pytesseract
from langchain_core.documents import Document

try:
    from .text_loader import normalize_text
except ImportError:
    from text_loader import normalize_text

MAX_PDF_PAGES = 100
MAX_OCR_PAGES = 30
OCR_THRESHOLD_CHARS = 30  # Minimum non-whitespace characters to consider a page native text
OCR_DPI = 200  # Rendering resolution for OCR fallback


def _raise_app_error(code: str, message: str) -> None:
    """
    Lazily resolves and raises the canonical AppError from app.errors.
    If app.errors is not yet available, raises a RuntimeError indicating
    the missing shared prerequisite without defining a local replacement class.
    """
    try:
        from app.errors import AppError
    except ImportError:
        raise RuntimeError(
            f"Cannot raise AppError('{code}', '{message}'): "
            "canonical app.errors.AppError is not yet available on this branch."
        )
    raise AppError(code, message)


def _configure_tesseract() -> None:
    """
    Configures pytesseract command from TESSERACT_CMD environment variable if set;
    otherwise defaults to 'tesseract' to resolve through the system PATH.
    """
    tesseract_cmd = os.getenv("TESSERACT_CMD")
    if tesseract_cmd and tesseract_cmd.strip():
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd.strip()
    else:
        pytesseract.pytesseract.tesseract_cmd = "tesseract"


def _is_tesseract_available() -> bool:
    """Checks whether the Tesseract OCR engine is accessible."""
    try:
        _configure_tesseract()
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _ocr_page(page: pymupdf.Page, page_number: int) -> str:
    """
    Renders a PDF page at 200 DPI and extracts text using Tesseract OCR (English).
    """
    if not _is_tesseract_available():
        _raise_app_error(
            "OCR_ENGINE_MISSING",
            "Tesseract OCR engine is missing or not accessible on this system."
        )

    # Render page at 200 DPI (default PyMuPDF resolution is 72 DPI)
    zoom = OCR_DPI / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix)

    # Convert pixmap to Pillow Image
    img_bytes = pix.tobytes("png")
    img = Image.open(io.BytesIO(img_bytes))

    # Run Tesseract OCR in English
    try:
        ocr_raw = pytesseract.image_to_string(img, lang="eng")
    except (pytesseract.TesseractNotFoundError, FileNotFoundError):
        _raise_app_error(
            "OCR_ENGINE_MISSING",
            "Tesseract OCR engine is missing or not accessible on this system."
        )
    return ocr_raw


def load_pdf_file(file_path: str | Path) -> tuple[list[Document], list[str]]:
    """
    Loads, validates, and extracts text from a PDF file page by page.
    Uses PyMuPDF for digital text and Tesseract OCR for scanned pages.

    Returns:
        tuple[list[Document], list[str]]: A tuple containing the list of LangChain
        Document objects (one per usable page) and any ingestion warnings.
    """
    path = Path(file_path)
    if not path.is_file():
        _raise_app_error("EXTRACTION_FAILED", f"PDF file not found: {path}")

    # 1. Open PDF with PyMuPDF
    try:
        doc = pymupdf.open(str(path))
    except Exception as e:
        _raise_app_error(
            "EXTRACTION_FAILED",
            f"Corrupt, invalid or unreadable PDF '{path.name}': {e}"
        )

    try:
        # 2. Check encryption / password protection
        if doc.is_encrypted:
            _raise_app_error(
                "EXTRACTION_FAILED",
                f"PDF '{path.name}' is encrypted or password-protected."
            )

        # 3. Check page count limit
        total_pages = len(doc)
        if total_pages == 0:
            _raise_app_error(
                "EXTRACTION_FAILED",
                f"PDF '{path.name}' contains 0 pages."
            )

        if total_pages > MAX_PDF_PAGES:
            _raise_app_error(
                "EXTRACTION_FAILED",
                f"PDF '{path.name}' exceeds the maximum limit of {MAX_PDF_PAGES} pages (found {total_pages})."
            )

        documents: list[Document] = []
        warnings: list[str] = []
        ocr_pages_count = 0

        # 4. Process page by page
        for page_index in range(total_pages):
            page_number = page_index + 1
            page = doc[page_index]

            raw_text = page.get_text()
            non_ws_count = len(re.sub(r"\s+", "", raw_text))

            if non_ws_count >= OCR_THRESHOLD_CHARS:
                # Digital text page
                try:
                    clean_text = normalize_text(raw_text)
                    documents.append(
                        Document(
                            page_content=clean_text,
                            metadata={
                                "source_type": "pdf",
                                "source_name": path.name,
                                "page": page_number,
                                "start_index": 0,
                                "ocr_method": "native",
                            },
                        )
                    )
                except Exception:
                    # Genuinely blank page after normalization - skip
                    continue
            else:
                # Scanned or image-based page: requires OCR
                ocr_pages_count += 1
                if ocr_pages_count > MAX_OCR_PAGES:
                    _raise_app_error(
                        "EXTRACTION_FAILED",
                        f"PDF '{path.name}' requires OCR for more than the maximum limit of {MAX_OCR_PAGES} pages."
                    )

                raw_ocr_text = _ocr_page(page, page_number)
                ocr_non_ws = len(re.sub(r"\s+", "", raw_ocr_text))

                if ocr_non_ws == 0:
                    warnings.append(f"Page {page_number}: Scanned page yielded no readable text")
                    continue

                try:
                    clean_text = normalize_text(raw_ocr_text)
                    warnings.append(f"Page {page_number} was read using OCR")
                    documents.append(
                        Document(
                            page_content=clean_text,
                            metadata={
                                "source_type": "pdf",
                                "source_name": path.name,
                                "page": page_number,
                                "start_index": 0,
                                "ocr_method": "tesseract",
                            },
                        )
                    )
                except Exception:
                    warnings.append(f"Page {page_number}: Scanned page yielded no readable text")
                    continue

        if not documents:
            _raise_app_error(
                "EXTRACTION_FAILED",
                f"No usable text could be extracted from PDF '{path.name}'."
            )

        return documents, warnings

    finally:
        doc.close()
