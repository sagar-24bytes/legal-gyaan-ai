"""
Source Router Module (Task S-01)

Dispatches document ingestion across supported input types (pdf, txt, text, image, url),
invokes the common RAG ingestion pipeline, and returns a validated IngestResult contract.
Owned by: Sagar (Complete RAG Pipeline).
"""

from typing import Any, Callable

from app.errors import AppError
from app.schemas.contracts import IngestResult, SourceType

try:
    from .ingestion import DuplicateReservation, ingest_documents
    from .loaders import (
        load_image_file,
        load_pdf_file,
        load_pasted_text,
        load_txt_file,
        load_url,
    )
except ImportError:
    from ingestion import DuplicateReservation, ingest_documents
    from loaders import (
        load_image_file,
        load_pdf_file,
        load_pasted_text,
        load_txt_file,
        load_url,
    )

_SUPPORTED_SOURCE_TYPES: tuple[str, ...] = ("pdf", "txt", "text", "image", "url")


def ingest_source(
    source_type: SourceType,
    source_input: str,
    source_name: str | None = None,
    title: str | None = None,
    find_duplicate_fn: Callable[[str], DuplicateReservation | dict[str, Any] | None] | None = None,
    persist_metadata_fn: Callable[[dict[str, Any]], None] | None = None,
    rollback_reservation_fn: Callable[[], None] | None = None,
) -> IngestResult:
    """
    Routes a source input to its corresponding loader, runs the common ingestion
    pipeline, and converts the IngestionOutcome into the shared IngestResult contract.
    """
    if not isinstance(source_type, str) or source_type not in _SUPPORTED_SOURCE_TYPES:
        raise AppError(
            "UNSUPPORTED_TYPE",
            f"Unsupported source type '{source_type}'. Supported types: {', '.join(_SUPPORTED_SOURCE_TYPES)}.",
        )

    if not isinstance(source_input, str) or not source_input.strip():
        raise AppError("EMPTY_CONTENT", "Source input cannot be empty or whitespace-only.")

    # 1. Dispatch to the appropriate source-specific loader
    if source_type == "pdf":
        documents, warnings = load_pdf_file(source_input)
    elif source_type == "txt":
        documents, warnings = load_txt_file(source_input)
    elif source_type == "text":
        documents, warnings = load_pasted_text(source_input, title=title)
    elif source_type == "image":
        documents, warnings = load_image_file(source_input)
    elif source_type == "url":
        documents, warnings = load_url(source_input)

    # 2. Resolve final URL for URL sources (preserving loader metadata with input fallback)
    resolved_url: str | None = None
    if source_type == "url":
        first_meta = (documents[0].metadata or {}) if documents else {}
        resolved_url = first_meta.get("url") or source_input

    # 3. Run common ingestion pipeline (hashing, reservation check, chunking, indexing)
    outcome = ingest_documents(
        documents=documents,
        source_type=source_type,
        source_name=source_name,
        title=title,
        url=resolved_url,
        warnings=warnings,
        find_duplicate_fn=find_duplicate_fn,
        persist_metadata_fn=persist_metadata_fn,
        rollback_reservation_fn=rollback_reservation_fn,
    )

    # 4. Convert IngestionOutcome into the canonical IngestResult contract
    return IngestResult(
        document_id=outcome.document_id,
        source_type=outcome.source_type,
        source_name=outcome.source_name,
        title=outcome.title,
        url=outcome.url,
        num_pages=outcome.num_pages,
        num_chunks=outcome.num_chunks,
        content_hash=outcome.content_hash,
        duplicate_of=outcome.duplicate_of,
        warnings=outcome.warnings,
    )
