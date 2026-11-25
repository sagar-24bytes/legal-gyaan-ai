"""
Document Loaders Facade (Tasks S-02 and S-03)

Provides access to document loading functions for the RAG pipeline.
Owned by: Sagar (Ingestion and Retrieval).
"""

try:
    from .text_loader import (
        load_txt_file,
        load_pasted_text,
        normalize_text,
        decode_text_bytes,
        MAX_PASTE_CHARS,
    )
    from .pdf_loader import (
        load_pdf_file,
        MAX_PDF_PAGES,
        MAX_OCR_PAGES,
        OCR_THRESHOLD_CHARS,
        OCR_DPI,
    )
    from .image_loader import (
        load_image_file,
        SUPPORTED_IMAGE_EXTENSIONS,
    )
    from .url_loader import load_url
except ImportError:
    from text_loader import (
        load_txt_file,
        load_pasted_text,
        normalize_text,
        decode_text_bytes,
        MAX_PASTE_CHARS,
    )
    from pdf_loader import (
        load_pdf_file,
        MAX_PDF_PAGES,
        MAX_OCR_PAGES,
        OCR_THRESHOLD_CHARS,
        OCR_DPI,
    )
    from image_loader import (
        load_image_file,
        SUPPORTED_IMAGE_EXTENSIONS,
    )
    from url_loader import load_url

__all__ = [
    "load_txt_file",
    "load_pasted_text",
    "load_pdf_file",
    "load_image_file",
    "load_url",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "normalize_text",
    "decode_text_bytes",
    "MAX_PASTE_CHARS",
    "MAX_PDF_PAGES",
    "MAX_OCR_PAGES",
    "OCR_THRESHOLD_CHARS",
    "OCR_DPI",
]
