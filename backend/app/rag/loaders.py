"""
Document Loaders Facade (Task S-02)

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
except ImportError:
    from text_loader import (
        load_txt_file,
        load_pasted_text,
        normalize_text,
        decode_text_bytes,
        MAX_PASTE_CHARS,
    )

__all__ = [
    "load_txt_file",
    "load_pasted_text",
    "normalize_text",
    "decode_text_bytes",
    "MAX_PASTE_CHARS",
]
