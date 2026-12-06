"""
Unit tests for model-facing schemas in backend/app/answer/schemas.py (Task O-02).
"""

import sys
from pathlib import Path

_backend_dir = str(Path(__file__).resolve().parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

import pytest
from pydantic import ValidationError

from app.answer.schemas import (
    Claim,
    GeneratedAnswer,
    SufficiencyDecision,
    SupportDecision,
)


# ============================================================================
# Claim Tests
# ============================================================================

def test_claim_valid_construction_minimal():
    """Verify valid Claim construction with required text and default lists."""
    c = Claim(text="The agreement requires 30 days notice.")
    assert c.text == "The agreement requires 30 days notice."
    assert c.chunk_ids == []
    assert c.supporting_quotes == []


def test_claim_valid_construction_full():
    """Verify Claim with multiple chunk aliases and supporting quotations."""
    c = Claim(
        text="The agreement requires 30 days notice before termination.",
        chunk_ids=["[C1]", "[C2]"],
        supporting_quotes=[
            "A tenant must provide 30 days' notice before terminating",
            "Notice must be in writing",
        ],
    )
    assert c.text == "The agreement requires 30 days notice before termination."
    assert len(c.chunk_ids) == 2
    assert len(c.supporting_quotes) == 2
    assert "[C1]" in c.chunk_ids
    assert "[C2]" in c.chunk_ids


def test_claim_missing_required_text():
    """Verify Claim requires text and raises ValidationError if missing."""
    with pytest.raises(ValidationError):
        Claim(chunk_ids=["[C1]"])  # type: ignore


def test_claim_independent_default_lists():
    """Verify default lists in Claim instances are independent mutable instances."""
    c1 = Claim(text="Claim 1")
    c2 = Claim(text="Claim 2")

    c1.chunk_ids.append("[C1]")
    c1.supporting_quotes.append("Quote 1")

    assert c1.chunk_ids == ["[C1]"]
    assert c2.chunk_ids == []
    assert c1.supporting_quotes == ["Quote 1"]
    assert c2.supporting_quotes == []


# ============================================================================
# GeneratedAnswer Tests
# ============================================================================

def test_generated_answer_valid_construction():
    """Verify valid GeneratedAnswer construction with claims."""
    c1 = Claim(
        text="Notice period is 30 days.",
        chunk_ids=["[C1]"],
        supporting_quotes=["provide 30 days notice"],
    )
    ans = GeneratedAnswer(claims=[c1], insufficient_evidence=False)
    assert len(ans.claims) == 1
    assert ans.insufficient_evidence is False
    assert ans.claims[0].text == "Notice period is 30 days."


def test_generated_answer_defaults():
    """Verify GeneratedAnswer defaults to empty claims and insufficient_evidence=False."""
    ans = GeneratedAnswer()
    assert ans.claims == []
    assert ans.insufficient_evidence is False


def test_generated_answer_insufficient_evidence():
    """Verify GeneratedAnswer representing insufficient evidence output."""
    ans = GeneratedAnswer(claims=[], insufficient_evidence=True)
    assert ans.claims == []
    assert ans.insufficient_evidence is True


# ============================================================================
# SufficiencyDecision Tests
# ============================================================================

def test_sufficiency_decision_valid_sufficient():
    """Verify valid SufficiencyDecision when evidence is sufficient."""
    dec = SufficiencyDecision(sufficient=True)
    assert dec.sufficient is True
    assert dec.ambiguous_question is False
    assert dec.reason is None


def test_sufficiency_decision_valid_insufficient_with_reason():
    """Verify SufficiencyDecision when evidence is insufficient with reasoning."""
    dec = SufficiencyDecision(
        sufficient=False,
        ambiguous_question=False,
        reason="Retrieved chunks do not discuss lease renewal terms.",
    )
    assert dec.sufficient is False
    assert dec.ambiguous_question is False
    assert dec.reason == "Retrieved chunks do not discuss lease renewal terms."


def test_sufficiency_decision_ambiguous_question():
    """Verify SufficiencyDecision when question is too vague or ambiguous."""
    dec = SufficiencyDecision(
        sufficient=False,
        ambiguous_question=True,
        reason="Question asks 'what about the thing' without naming the clause.",
    )
    assert dec.sufficient is False
    assert dec.ambiguous_question is True


def test_sufficiency_decision_requires_sufficient_field():
    """Verify SufficiencyDecision requires the 'sufficient' boolean."""
    with pytest.raises(ValidationError):
        SufficiencyDecision()  # type: ignore


# ============================================================================
# SupportDecision Tests
# ============================================================================

def test_support_decision_supported():
    """Verify SupportDecision when claim is supported by quote."""
    sd = SupportDecision(supported=True)
    assert sd.supported is True
    assert sd.reason is None


def test_support_decision_unsupported_with_reason():
    """Verify SupportDecision when claim is unsupported."""
    sd = SupportDecision(
        supported=False,
        reason="The quote discusses notice period, not security deposit refunds.",
    )
    assert sd.supported is False
    assert sd.reason == "The quote discusses notice period, not security deposit refunds."


def test_support_decision_requires_supported_field():
    """Verify SupportDecision requires 'supported' field."""
    with pytest.raises(ValidationError):
        SupportDecision()  # type: ignore


# ============================================================================
# Serialization & Rejection Tests
# ============================================================================

def test_models_serialization_to_dict():
    """Verify model instances serialize cleanly to JSON-compatible dicts."""
    c = Claim(
        text="Sample claim.",
        chunk_ids=["[C1]"],
        supporting_quotes=["Sample quote."],
    )
    c_dict = c.model_dump()
    assert c_dict == {
        "text": "Sample claim.",
        "chunk_ids": ["[C1]"],
        "supporting_quotes": ["Sample quote."],
    }

    ans = GeneratedAnswer(claims=[c], insufficient_evidence=False)
    ans_dict = ans.model_dump()
    assert ans_dict["insufficient_evidence"] is False
    assert len(ans_dict["claims"]) == 1

    dec = SufficiencyDecision(sufficient=True, reason="Evidence complete.")
    assert dec.model_dump() == {
        "sufficient": True,
        "ambiguous_question": False,
        "reason": "Evidence complete.",
    }


def test_rejection_of_invalid_input_types():
    """Verify validation error when types do not match expectations."""
    # text cannot be a list/dict
    with pytest.raises(ValidationError):
        Claim(text=["Invalid text"])  # type: ignore

    # chunk_ids cannot be an int
    with pytest.raises(ValidationError):
        Claim(text="Valid", chunk_ids=123)  # type: ignore

    # sufficient cannot be a non-boolean dict
    with pytest.raises(ValidationError):
        SufficiencyDecision(sufficient={"not": "a bool"})  # type: ignore
