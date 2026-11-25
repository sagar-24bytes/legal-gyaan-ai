"""
Evidence Sufficiency & Question Ambiguity Evaluation Module for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Sections 7.6.2 and 7.8).

Owned by Ojasvi.

Determines whether retrieved evidence contains enough usable text to attempt
answering the user's question, and detects obviously ambiguous questions before
answer generation begins:
1. Stage A (Deterministic Pre-checks):
   - Validates question text (rejects empty/whitespace-only).
   - Detects obviously ambiguous/underspecified questions.
   - Validates evidence collection (rejects empty lists, empty/whitespace chunk text).
2. Stage B (Optional LLM Sufficiency Assessment):
   - Controlled by configuration setting LLM_SUFFICIENCY_CHECK.
   - Evaluates collective evidence coverage using structured SufficiencyDecision output.
   - Conservative evaluation: irrelevant or partial evidence is marked insufficient.
   - Does not use similarity scores alone to determine answerability.
   - Fails safely on model unavailability or malformed output (never falsely marks sufficient).
"""

import logging
import re
import sys
from pathlib import Path
from typing import Any

# Ensure 'backend' directory is in sys.path
_backend_dir = str(Path(__file__).resolve().parent.parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from app.answer.model import get_sufficiency_llm, invoke_llm
from app.answer.prompts import format_evidence_chunks, get_sufficiency_prompt
from app.answer.schemas import SufficiencyDecision
from app.config import settings
from app.errors import AppError
from app.schemas.contracts import RetrievedChunk

logger = logging.getLogger(__name__)

# Patterns matching obviously ambiguous questions lacking clear subject/topic
_AMBIGUOUS_REGEX_PATTERNS = [
    re.compile(r"^what\s+(about\s+)?(it|that|this)$", re.IGNORECASE),
    re.compile(r"^explain\s+(that|this|it)$", re.IGNORECASE),
    re.compile(r"^explain$", re.IGNORECASE),
    re.compile(r"^what\s+does\s+(this|that|it)\s+mean$", re.IGNORECASE),
    re.compile(r"^what\s+does\s+it\s+say(\s+about\s+(that|it|this))?$", re.IGNORECASE),
    re.compile(r"^what\s+is\s+the\s+rule$", re.IGNORECASE),
    re.compile(r"^what\s+is\s+(this|that|it)$", re.IGNORECASE),
    re.compile(r"^tell\s+me\s+about\s+(it|that|this|the\s+clause)$", re.IGNORECASE),
    re.compile(r"^tell\s+me\s+more$", re.IGNORECASE),
    re.compile(r"^why$", re.IGNORECASE),
    re.compile(r"^why\s+is\s+that$", re.IGNORECASE),
    re.compile(r"^what\s+happened$", re.IGNORECASE),
    re.compile(r"^how\s+about\s+(it|that|this)$", re.IGNORECASE),
]


def is_obviously_ambiguous_question(question: str) -> tuple[bool, str | None]:
    """
    Check whether a user query is obviously ambiguous, underspecified, or lacking a clear subject.

    Examples:
    - "What about it?"
    - "Explain that."
    - "What does this mean?"
    - "What is the rule?"
    - "Tell me about the clause."

    Returns:
        (is_ambiguous, reason)
    """
    clean_q = (question or "").strip()
    if not clean_q:
        return False, None

    # Strip trailing punctuation marks and normalize whitespace
    normalized = re.sub(r"[?!.,;:]+$", "", clean_q).strip()
    normalized = " ".join(normalized.split())

    for pattern in _AMBIGUOUS_REGEX_PATTERNS:
        if pattern.match(normalized):
            return (
                True,
                f"Question '{clean_q}' is too vague or ambiguous to identify the subject or clause.",
            )

    return False, None


def check_evidence_sufficiency(
    question: str,
    chunks: list[RetrievedChunk],
    check_llm: bool | None = None,
    llm: Any = None,
    raise_on_error: bool = False,
) -> SufficiencyDecision:
    """
    Evaluate whether retrieved evidence is sufficient to answer the user's question.

    In accordance with Master Plan Version 2.0 §7.6.2 and Task O-07:
    - Stage A (Deterministic Pre-checks):
      * Empty or whitespace question -> sufficient=False, ambiguous_question=False.
      * Obviously ambiguous question -> sufficient=False, ambiguous_question=True.
      * Empty chunk list -> sufficient=False, ambiguous_question=False.
      * Empty/whitespace chunk text -> sufficient=False, ambiguous_question=False.
      * If deterministic pre-checks fail, LLM is never invoked.
    - Stage B (Model-Based Assessment):
      * If check_llm=False or settings.LLM_SUFFICIENCY_CHECK=False, LLM call is skipped.
      * If enabled, invokes structured LLM to evaluate collective evidence coverage.
      * Conservative reasoning: irrelevant, incomplete, or ambiguous evidence -> sufficient=False.
      * Never uses retrieval similarity score alone to determine answerability.
      * Fails safely on model error/malformed output (never marks sufficient on error).

    Args:
        question: User query string.
        chunks: List of RetrievedChunk objects from retrieval.
        check_llm: Optional override for LLM sufficiency check (defaults to settings.LLM_SUFFICIENCY_CHECK).
        llm: Optional injectable Runnable for model assessment (defaults to get_sufficiency_llm()).
        raise_on_error: If True, re-raises AppError on model failure instead of safe fallback.

    Returns:
        SufficiencyDecision instance.
    """
    # -------------------------------------------------------------------------
    # Stage A: Deterministic Pre-checks
    # -------------------------------------------------------------------------

    # 1. Validate question presence
    clean_q = (question or "").strip()
    if not clean_q:
        return SufficiencyDecision(
            sufficient=False,
            ambiguous_question=False,
            reason="Question is empty or contains only whitespace.",
        )

    # 2. Check for obviously ambiguous question
    is_ambig, ambig_reason = is_obviously_ambiguous_question(clean_q)
    if is_ambig:
        return SufficiencyDecision(
            sufficient=False,
            ambiguous_question=True,
            reason=ambig_reason,
        )

    # 3. Check for evidence chunks presence
    if not chunks:
        return SufficiencyDecision(
            sufficient=False,
            ambiguous_question=False,
            reason="No retrieved evidence chunks available.",
        )

    # 4. Filter usable chunks with non-whitespace text
    usable_chunks = [c for c in chunks if c.text and c.text.strip()]
    if not usable_chunks:
        return SufficiencyDecision(
            sufficient=False,
            ambiguous_question=False,
            reason="Retrieved evidence chunks contain no usable text.",
        )

    # -------------------------------------------------------------------------
    # Stage B: Optional LLM Sufficiency Assessment
    # -------------------------------------------------------------------------

    should_run_llm = (
        check_llm
        if check_llm is not None
        else getattr(settings, "LLM_SUFFICIENCY_CHECK", True)
    )

    # If LLM assessment is disabled, deterministic pre-checks passing is sufficient
    if not should_run_llm:
        return SufficiencyDecision(
            sufficient=True,
            ambiguous_question=False,
            reason="Evidence passed deterministic pre-checks (LLM sufficiency check disabled).",
        )

    # Format evidence excerpts collectively for the prompt
    evidence_text = format_evidence_chunks(usable_chunks)
    prompt_messages = get_sufficiency_prompt().format_messages(
        question=clean_q,
        evidence=evidence_text,
    )

    runner = llm if llm is not None else get_sufficiency_llm()

    try:
        raw_decision = invoke_llm(runner, prompt_messages)
        if isinstance(raw_decision, SufficiencyDecision):
            return raw_decision
        if isinstance(raw_decision, dict):
            return SufficiencyDecision.model_validate(raw_decision)
        if hasattr(raw_decision, "sufficient"):
            return SufficiencyDecision(
                sufficient=bool(raw_decision.sufficient),
                ambiguous_question=bool(getattr(raw_decision, "ambiguous_question", False)),
                reason=getattr(raw_decision, "reason", None),
            )
        # Malformed model output
        logger.warning("Sufficiency model returned unparsable output: %s", raw_decision)
        if raise_on_error:
            raise AppError("LLM_UNAVAILABLE", "Sufficiency model returned invalid structured output format.")
        return SufficiencyDecision(
            sufficient=False,
            ambiguous_question=False,
            reason="Sufficiency evaluation failed: invalid model response format.",
        )
    except AppError:
        if raise_on_error:
            raise
        logger.warning("Sufficiency evaluation LLM unavailable.")
        return SufficiencyDecision(
            sufficient=False,
            ambiguous_question=False,
            reason="Sufficiency evaluation failed: local LLM service is unavailable.",
        )
    except Exception as exc:
        logger.warning("Sufficiency evaluation failed: %s", exc)
        if raise_on_error:
            raise AppError("LLM_UNAVAILABLE", f"Sufficiency evaluation error: {str(exc)}") from exc
        return SufficiencyDecision(
            sufficient=False,
            ambiguous_question=False,
            reason=f"Sufficiency evaluation failed: {str(exc)}",
        )
