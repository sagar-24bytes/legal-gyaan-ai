"""
RAG (Retrieval-Augmented Generation) package for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 5.8, Section 6).

Owned by Sagar.
Public interface contracts for cross-module integration:
- ingest_source
- retrieve_chunks
- delete_document_index
- document_exists
"""

from typing import Any, Callable
from app.schemas.contracts import IngestResult, RetrievedChunk, SourceType


def ingest_source(
    source_type: SourceType,
    source_input: str,
    source_name: str | None = None,
    title: str | None = None,
    find_duplicate_fn: Callable[[str], Any] | None = None,
    persist_metadata_fn: Callable[[dict[str, Any]], None] | None = None,
    rollback_reservation_fn: Callable[[], None] | None = None,
) -> IngestResult:
    """
    Ingest a legal document source into the RAG pipeline.
    Owned by Sagar (Task S-07).
    """
    raise NotImplementedError(
        "Sagar's RAG ingestion pipeline (S-01 through S-07) has not yet been delivered."
    )


def retrieve_chunks(
    content_hash: str,
    question: str,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """
    Retrieve canonical evidence chunks from ChromaDB by content_hash for a given query.
    Owned by Sagar (Task S-08).
    """
    raise NotImplementedError(
        "Sagar's RAG retrieval pipeline (S-08) has not yet been delivered."
    )


def delete_document_index(document_id: str) -> int:
    """
    Delete all vector records for a document from ChromaDB.
    Owned by Sagar (Task S-06).
    """
    raise NotImplementedError(
        "Sagar's ChromaDB deletion function has not yet been delivered."
    )


def delete_content_index(content_hash: str) -> int:
    """Delete the canonical vector index for one content hash (Sagar-owned)."""
    raise NotImplementedError(
        "Sagar's canonical content-hash deletion function has not yet been delivered."
    )


def document_exists(document_id: str) -> bool:
    """
    Check whether any indexed chunks exist for a document in ChromaDB.
    Owned by Sagar (Task S-06).
    """
    raise NotImplementedError(
        "Sagar's ChromaDB document_exists function has not yet been delivered."
    )


__all__ = [
    "ingest_source",
    "retrieve_chunks",
    "delete_document_index",
    "delete_content_index",
    "document_exists",
]
