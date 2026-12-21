"""
API Request and Response Schemas for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 8.2, Section 8.3).

Owned by Ojasvi.
"""

from typing import Any

from pydantic import BaseModel, Field
from app.schemas.contracts import AnswerResponse


class TextIngestRequest(BaseModel):
    """Request payload for pasted text ingestion."""
    text: str = Field(
        ...,
        description="Pasted legal document text (up to 100,000 characters)",
    )
    title: str | None = Field(
        default=None,
        max_length=255,
        description="Optional title for the document",
    )


class UrlIngestRequest(BaseModel):
    """Request payload for webpage URL ingestion."""
    url: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="Public HTTP or HTTPS webpage URL",
    )
    title: str | None = Field(
        default=None,
        max_length=255,
        description="Optional title for the document",
    )


class DocumentMetadataResponse(BaseModel):
    """Serialized document metadata returned by document listing and detail endpoints."""
    document_id: str
    source_type: str
    source_name: str
    title: str | None = None
    url: str | None = None
    num_pages: int | None = None
    num_chunks: int
    status: str
    warnings: list[str] = Field(default_factory=list)
    content_hash: str | None = None
    created_at: str


class DocumentContentResponse(BaseModel):
    """Read-only reconstructed text preview for a pasted-text document."""
    document_id: str
    source_type: str
    source_name: str
    title: str | None = None
    content: str
    num_chunks: int


class DocumentListResponse(BaseModel):
    """Paginated response for GET /documents."""
    items: list[DocumentMetadataResponse]
    total: int


class DocumentDeleteResponse(BaseModel):
    """Response for DELETE /documents/{document_id}."""
    document_id: str
    deleted: bool
    canonical_index_deleted: bool


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""
    document_id: str = Field(..., min_length=1, max_length=64)
    question: str = Field(..., min_length=1, max_length=1000)
    conversation_id: str | None = Field(default=None, max_length=64)


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""
    conversation_id: str
    document_id: str
    response: "AnswerResponse"


class ConversationMessageResponse(BaseModel):
    """Single message entry within a conversation history payload."""
    message_id: str
    role: str
    content: dict[str, Any]
    created_at: str


class ConversationHistoryResponse(BaseModel):
    """Response payload for GET /conversations/{conversation_id}."""
    conversation_id: str
    document_id: str
    document_source_name: str | None = None
    document_title: str | None = None
    created_at: str
    messages: list[ConversationMessageResponse]


ChatResponse.model_rebuild()
