"""
API Request and Response Schemas for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 8.2, Section 8.3).

Owned by Ojasvi.
"""

from pydantic import BaseModel, Field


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
