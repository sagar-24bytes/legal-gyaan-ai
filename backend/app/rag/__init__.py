"""
RAG Module for Legal Gyaan AI.

Provides ingestion, storage, and retrieval functionality for legal documents.
Owned by: Sagar (Ingestion and Retrieval).
"""

from .source_router import ingest_source
from .vectorstore import (
    delete_hash_index,
    get_chunks_for_hash,
    get_hash_chunk_count,
    hash_index_exists,
    reconstruct_content_from_chunks,
    verify_hash_index,
)
from .retrieval import retrieve_chunks

# Compatibility alias for service-layer deletion callers
delete_content_index = delete_hash_index

__all__ = [
    "ingest_source",
    "delete_hash_index",
    "delete_content_index",
    "get_chunks_for_hash",
    "get_hash_chunk_count",
    "hash_index_exists",
    "reconstruct_content_from_chunks",
    "verify_hash_index",
    "retrieve_chunks",
]
