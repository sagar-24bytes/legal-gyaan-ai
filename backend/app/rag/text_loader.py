"""
Text Loader Module (Task S-02)

Provides decoding, normalization, and document loading for TXT files and pasted text.
Owned by: Sagar (Ingestion and Retrieval).
"""

import re
from datetime import datetime
from pathlib import Path
from langchain_core.documents import Document

MAX_PASTE_CHARS = 100_000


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


def decode_text_bytes(content: bytes) -> tuple[str, list[str]]:
    """
    Decodes raw bytes into text using the required fallback strategy:
    1. UTF-8 (with BOM check via utf-8-sig)
    2. Standard UTF-8
    3. CP1252 fallback (with warning preserved)
    """
    warnings: list[str] = []

    # 1. UTF-8 with BOM check
    if content.startswith(b"\xef\xbb\xbf"):
        try:
            text = content.decode("utf-8-sig")
            return text, warnings
        except UnicodeDecodeError:
            pass

    # 2. Standard UTF-8
    try:
        text = content.decode("utf-8")
        if text.startswith("\ufeff"):
            text = text[1:]
        return text, warnings
    except UnicodeDecodeError:
        pass

    # 3. CP1252 fallback
    try:
        text = content.decode("cp1252")
        warnings.append("Decoded using CP1252 fallback encoding")
        return text, warnings
    except UnicodeDecodeError as e:
        _raise_app_error(
            "EXTRACTION_FAILED",
            f"Failed to decode text with UTF-8, UTF-8-SIG, or CP1252: {e}",
        )
        return "", warnings


def normalize_text(text: str) -> str:
    """
    Normalizes text according to Master Plan Section 6.1:
    - Converts CRLF (\\r\\n) and CR (\\r) into LF (\\n).
    - Collapses three or more consecutive newlines into two.
    - Strips leading and trailing whitespace.
    - Preserves meaningful internal formatting and paragraph breaks.
    - Rejects blank content with EMPTY_CONTENT.
    """
    if not text:
        _raise_app_error("EMPTY_CONTENT", "Text content is empty.")

    # Convert Windows CRLF and classic Mac CR to standard LF
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse 3 or more consecutive newlines into 2 (preserving paragraph breaks)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)

    # Strip leading/trailing whitespace
    normalized = normalized.strip()

    if not normalized:
        _raise_app_error("EMPTY_CONTENT", "Text content contains only whitespace.")

    return normalized


def load_txt_file(file_path: str | Path) -> tuple[list[Document], list[str]]:
    """
    Reads, decodes, and normalizes a TXT file from disk.
    Returns a tuple of (documents, warnings).
    """
    path = Path(file_path)
    if not path.is_file():
        _raise_app_error("EXTRACTION_FAILED", f"File not found: {path}")

    try:
        content_bytes = path.read_bytes()
    except Exception as e:
        _raise_app_error("EXTRACTION_FAILED", f"Failed to read file {path.name}: {e}")
        return [], []

    raw_text, warnings = decode_text_bytes(content_bytes)
    normalized_text = normalize_text(raw_text)

    doc = Document(
        page_content=normalized_text,
        metadata={
            "source_type": "txt",
            "source_name": path.name,
            "start_index": 0,
        },
    )

    return [doc], warnings


def load_pasted_text(
    text: str,
    title: str | None = None,
) -> tuple[list[Document], list[str]]:
    """
    Validates and normalizes raw pasted text input.
    Returns a tuple of (documents, warnings).
    """
    # 1. Validate original raw input length before normalization
    if len(text) > MAX_PASTE_CHARS:
        _raise_app_error(
            "FILE_TOO_LARGE",
            f"Pasted text exceeds maximum limit of {MAX_PASTE_CHARS} characters (received {len(text)}).",
        )

    # 2. Normalize text and reject empty content
    normalized_text = normalize_text(text)

    # 3. Resolve title
    if title and title.strip():
        resolved_title = title.strip()
    else:
        resolved_title = datetime.now().strftime("Pasted text %Y-%m-%d %H:%M")

    doc = Document(
        page_content=normalized_text,
        metadata={
            "source_type": "text",
            "source_name": resolved_title,
            "title": resolved_title,
            "start_index": 0,
        },
    )

    return [doc], []
