"""
RAG Module for Legal Gyaan AI.

Provides ingestion, storage, and retrieval functionality for legal documents.
Owned by: Sagar (Ingestion and Retrieval).
"""

from .source_router import ingest_source
from .vectorstore import delete_document_index, document_exists
from .retrieval import retrieve_chunks

__all__ = [
    "ingest_source",
    "delete_document_index",
    "document_exists",
    "retrieve_chunks",
]
