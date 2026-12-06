"""
Shared Contracts Specification for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 5).

Shared ownership: Sagar (RAG), Ojasvi (Answer & FastAPI), Rohan (Frontend).
Do not modify without approval from all three team members.
"""

from typing import Literal
from pydantic import BaseModel, Field, model_validator

# 5.2 Source Types
SourceType = Literal[
    "pdf",
    "txt",
    "text",
    "image",
    "url",
]


# 5.3 IngestResult
class IngestResult(BaseModel):
    """Result returned by Sagar's ingest_source() after processing a source."""
    document_id: str = Field(
        ...,
        pattern=r"^doc_[0-9a-fA-F]{32}$",
        description="Unique document ID in format 'doc_' followed by 32 hex characters",
    )
    source_type: SourceType
    source_name: str
    title: str | None = None
    url: str | None = None
    num_pages: int | None = None
    num_chunks: int = Field(..., ge=1, description="Number of chunks created, must be at least 1")
    content_hash: str
    duplicate_of: str | None = None
    warnings: list[str] = Field(default_factory=list)


# 5.4 RetrievedChunk
class RetrievedChunk(BaseModel):
    """Single evidence chunk retrieved from ChromaDB for a given query."""
    chunk_id: str
    document_id: str = Field(
        default="",
        pattern=r"^(?:|doc_[0-9a-fA-F]{32})$",
        description="Parent document ID in format 'doc_' followed by 32 hex characters, or '' for canonical chunks",
    )
    text: str
    source_type: SourceType | None = None
    source_name: str | None = None
    page: int | None = None
    url: str | None = None
    title: str | None = None
    section_heading: str | None = None
    chunk_index: int
    start_index: int | None = None
    score: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Cosine similarity score between -1.0 and 1.0 (not confidence)",
    )


# 5.5 Citation
class Citation(BaseModel):
    """Verified quotation and its source metadata."""
    chunk_id: str
    quote: str
    source_type: SourceType
    source_name: str
    page: int | None = None
    url: str | None = None
    title: str | None = None


# 5.6 AnswerClaim
class AnswerClaim(BaseModel):
    """Individual atomic factual claim in the generated answer."""
    text: str
    citation_indices: list[int] = Field(default_factory=list)


# 5.7 AnswerResponse
class AnswerResponse(BaseModel):
    """Final output of Ojasvi's LangGraph answer generation pipeline."""
    status: Literal[
        "answered",
        "partially_answered",
        "abstained",
        "needs_clarification",
    ]
    answer: str
    claims: list[AnswerClaim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    retry_count: int = Field(
        default=0,
        ge=0,
        le=1,
        description="Retry count must be either 0 or 1",
    )
    latency_ms: int | None = None

    @model_validator(mode="after")
    def validate_citation_indices(self) -> "AnswerResponse":
        """Ensure all citation indices are valid zero-based indices into citations."""
        num_citations = len(self.citations)
        for claim_idx, claim in enumerate(self.claims):
            for cit_idx in claim.citation_indices:
                if cit_idx < 0 or cit_idx >= num_citations:
                    raise ValueError(
                        f"Claim at index {claim_idx} has invalid citation_index {cit_idx}. "
                        f"Must be a valid zero-based index into citations (total citations: {num_citations})."
                    )
        return self
