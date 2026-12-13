"""
LangGraph State Definition for Legal Gyaan AI Answer Generation Workflow.
Authoritative source: docs/MASTER_PLAN.pdf (Section 7.3, Section 7.6).

Owned by Ojasvi.

Defines the internal state schema for the answer-generation, verification,
retry, and abstention workflow managed by LangGraph.
"""

import sys
import time
from pathlib import Path
from typing import Any

# Ensure 'backend' directory is in sys.path
_backend_dir = str(Path(__file__).resolve().parent.parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from pydantic import BaseModel, Field

from app.schemas.contracts import AnswerResponse, RetrievedChunk
from app.answer.schemas import (
    Claim,
    GeneratedAnswer,
    SufficiencyDecision,
    SupportDecision,
)


class AnswerGraphState(BaseModel):
    """
    Internal state representation for the LangGraph answer generation workflow.

    Maintains state across nodes:
    - receive_evidence -> check_sufficiency -> generate_answer -> verify_answer -> retry/finalize/abstain
    """
    # 1. Inputs
    question: str = Field(
        ...,
        description="The original question submitted by the user.",
    )
    chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="List of RetrievedChunk evidence objects from Sagar's RAG retrieval.",
    )

    # 2. Evidence Aliases (Master Plan Section 7.3)
    # Maps short alias (e.g. '[C1]') to real chunk_id (e.g. 'doc_123_c0')
    alias_map: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping from short alias (e.g. '[C1]') to internal chunk_id.",
    )
    # Maps short alias (e.g. '[C1]') to the full RetrievedChunk instance
    chunk_map: dict[str, RetrievedChunk] = Field(
        default_factory=dict,
        description="Mapping from short alias (e.g. '[C1]') to RetrievedChunk object.",
    )

    # 3. Intermediate Decisions & Model Outputs
    sufficiency: SufficiencyDecision | None = Field(
        default=None,
        description="Result of the evidence sufficiency assessment node.",
    )
    generated_answer: GeneratedAnswer | None = Field(
        default=None,
        description="Structured claims and output produced by the local LLM.",
    )
    claims: list[Claim] = Field(
        default_factory=list,
        description="Current working list of claims being evaluated or refined.",
    )

    # 4. Verification & Validation Details
    verification_results: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Detailed record of deterministic and semantic checks per claim.",
    )

    # 5. Workflow Control & Generation History (Master Plan Section 7.6, Task O-09)
    first_generated_answer: GeneratedAnswer | None = Field(
        default=None,
        description="The initial GeneratedAnswer produced during Generation 1.",
    )
    first_verification_results: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Verification results for Generation 1 claims.",
    )
    valid_claims: list[Claim] = Field(
        default_factory=list,
        description="Accumulated independently verified claims preserved across generations.",
    )
    failed_claims: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Claims that failed verification along with their failure reasons.",
    )
    retry_feedback: str | None = Field(
        default=None,
        description="Actionable corrective feedback constructed for the retry prompt.",
    )
    retry_count: int = Field(
        default=0,
        ge=0,
        le=1,
        description="Number of retries executed. Allowed values: 0 or 1.",
    )

    # 6. Outputs, Warnings & Diagnostics
    final_response: AnswerResponse | None = Field(
        default=None,
        description="Final assembled AnswerResponse adhering to shared contracts.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Accumulated warnings across graph execution steps.",
    )
    error: str | None = Field(
        default=None,
        description="Error details if a recoverable or unrecoverable error occurs.",
    )
    error_code: str | None = Field(
        default=None,
        description="Specific error code (e.g. LLM_UNAVAILABLE) if an infrastructure failure occurred.",
    )
    error_stage: str | None = Field(
        default=None,
        description="Workflow node or stage where the error occurred.",
    )
    start_time: float | None = Field(
        default=None,
        description="High-resolution start timestamp (time.perf_counter()) for workflow latency calculation.",
    )


# Standard LangGraph state alias
GraphState = AnswerGraphState


def create_initial_state(
    question: str,
    chunks: list[RetrievedChunk],
) -> AnswerGraphState:
    """
    Factory helper to initialize the graph state and construct the alias map.

    In accordance with Master Plan Section 7.3:
    Builds aliases [C1], [C2], etc. so that internal chunk IDs are never passed
    directly to the LLM context.

    Args:
        question: User query string.
        chunks: List of retrieved evidence chunks.

    Returns:
        AnswerGraphState with populated alias mappings.
    """
    alias_map: dict[str, str] = {}
    chunk_map: dict[str, RetrievedChunk] = {}

    for idx, chunk in enumerate(chunks, start=1):
        alias = f"[C{idx}]"
        alias_map[alias] = chunk.chunk_id
        chunk_map[alias] = chunk

    return AnswerGraphState(
        question=question,
        chunks=chunks,
        alias_map=alias_map,
        chunk_map=chunk_map,
        retry_count=0,
        start_time=time.perf_counter(),
    )
