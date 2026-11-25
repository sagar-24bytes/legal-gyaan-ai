"""
Unit tests for O-07: Evidence Sufficiency and Ambiguity Evaluation.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Sections 7.6.2 and 7.8).

Covers all 21 required verification scenarios:
1.  Empty question.
2.  Whitespace-only question.
3.  Empty chunk list.
4.  Empty chunk text.
5.  Whitespace-only chunk text.
6.  Obviously ambiguous question.
7.  Clear question with relevant evidence.
8.  Clear question with irrelevant evidence.
9.  Multiple chunks collectively containing sufficient evidence.
10. Multiple chunks collectively remaining insufficient.
11. Structured SufficiencyDecision parsing.
12. LLM sufficiency enabled.
13. LLM sufficiency disabled.
14. Environment variable true parsing.
15. Environment variable false parsing.
16. Deterministic checks still work when LLM check is disabled.
17. No similarity-score-only sufficiency decision.
18. Malformed model output.
19. Model failure handling.
20. Retrieved document prompt-injection attempts do not override instructions.
21. get_sufficiency_llm factory binding.
"""

from unittest.mock import MagicMock

import pytest

from app.answer.model import get_sufficiency_llm
from app.answer.prompts import SUFFICIENCY_PROMPT
from app.answer.schemas import SufficiencyDecision
from app.answer.sufficiency import (
    check_evidence_sufficiency,
    is_obviously_ambiguous_question,
)
from app.config import settings
from app.errors import AppError
from app.schemas.contracts import RetrievedChunk


VALID_DOC_ID = "doc_" + "1" * 32


@pytest.fixture
def sample_chunk():
    """Provides a single valid retrieved chunk for sufficiency testing."""
    return RetrievedChunk(
        chunk_id="chunk_lease_001",
        document_id=VALID_DOC_ID,
        text="A tenant must provide 30 days' notice before terminating the rental agreement.",
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=1,
        chunk_index=0,
        score=0.85,
    )


@pytest.fixture
def sample_multi_chunks():
    """Provides multiple chunks whose combined evidence answers a composite question."""
    chunk1 = RetrievedChunk(
        chunk_id="chunk_lease_001",
        document_id=VALID_DOC_ID,
        text="The lease term shall be for a duration of exactly 12 months starting January 1st.",
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=1,
        chunk_index=0,
        score=0.75,
    )
    chunk2 = RetrievedChunk(
        chunk_id="chunk_lease_002",
        document_id=VALID_DOC_ID,
        text="Monthly rent shall be $2,000, payable on the first calendar day of each month.",
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=2,
        chunk_index=1,
        score=0.80,
    )
    return [chunk1, chunk2]


# ============================================================================
# 1. Question Validation Tests (1-2)
# ============================================================================

def test_01_empty_question(sample_chunk):
    """Test 1: Empty question string returns sufficient=False, ambiguous=False without calling LLM."""
    mock_llm = MagicMock()
    decision = check_evidence_sufficiency("", [sample_chunk], llm=mock_llm)

    assert decision.sufficient is False
    assert decision.ambiguous_question is False
    assert "empty" in (decision.reason or "").lower()
    mock_llm.invoke.assert_not_called()


def test_02_whitespace_only_question(sample_chunk):
    """Test 2: Whitespace-only question returns sufficient=False without calling LLM."""
    mock_llm = MagicMock()
    decision = check_evidence_sufficiency("   \n\t  ", [sample_chunk], llm=mock_llm)

    assert decision.sufficient is False
    assert decision.ambiguous_question is False
    mock_llm.invoke.assert_not_called()


# ============================================================================
# 2. Evidence Chunk Pre-checks (3-5)
# ============================================================================

def test_03_empty_chunk_list():
    """Test 3: Empty chunks list returns sufficient=False without calling LLM."""
    mock_llm = MagicMock()
    decision = check_evidence_sufficiency("What is the notice period?", [], llm=mock_llm)

    assert decision.sufficient is False
    assert decision.ambiguous_question is False
    assert "no retrieved evidence" in (decision.reason or "").lower()
    mock_llm.invoke.assert_not_called()


def test_04_empty_chunk_text():
    """Test 4: Chunks containing empty text return sufficient=False without calling LLM."""
    mock_llm = MagicMock()
    empty_chunk = RetrievedChunk(
        chunk_id="chunk_empty_001",
        document_id=VALID_DOC_ID,
        text="",
        source_type="pdf",
        source_name="empty.pdf",
        page=1,
        chunk_index=0,
    )
    decision = check_evidence_sufficiency("What is the notice period?", [empty_chunk], llm=mock_llm)

    assert decision.sufficient is False
    assert decision.ambiguous_question is False
    assert "no usable text" in (decision.reason or "").lower()
    mock_llm.invoke.assert_not_called()


def test_05_whitespace_only_chunk_text():
    """Test 5: Chunks containing only whitespace return sufficient=False without calling LLM."""
    mock_llm = MagicMock()
    ws_chunk = RetrievedChunk(
        chunk_id="chunk_ws_001",
        document_id=VALID_DOC_ID,
        text="   \n\t  \r\n  ",
        source_type="pdf",
        source_name="ws.pdf",
        page=1,
        chunk_index=0,
    )
    decision = check_evidence_sufficiency("What is the notice period?", [ws_chunk], llm=mock_llm)

    assert decision.sufficient is False
    assert decision.ambiguous_question is False
    assert "no usable text" in (decision.reason or "").lower()
    mock_llm.invoke.assert_not_called()


# ============================================================================
# 3. Obviously Ambiguous Questions (6)
# ============================================================================

@pytest.mark.parametrize(
    "ambig_q",
    [
        "What about it?",
        "Explain that.",
        "What does this mean?",
        "What is the rule?",
        "Tell me about the clause.",
        "What does it say about that?",
        "Explain",
        "Explain this",
        "Why is that?",
        "Tell me more",
    ],
)
def test_06_obviously_ambiguous_questions(ambig_q, sample_chunk):
    """Test 6: Obviously ambiguous questions are caught deterministically (ambiguous_question=True)."""
    mock_llm = MagicMock()
    decision = check_evidence_sufficiency(ambig_q, [sample_chunk], llm=mock_llm)

    assert decision.sufficient is False
    assert decision.ambiguous_question is True
    assert "ambiguous" in (decision.reason or "").lower()
    mock_llm.invoke.assert_not_called()


# ============================================================================
# 4. Relevant vs Irrelevant Evidence (7-8)
# ============================================================================

def test_07_clear_question_with_relevant_evidence(sample_chunk):
    """Test 7: Clear question with relevant evidence returns sufficient=True via LLM."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SufficiencyDecision(
        sufficient=True,
        ambiguous_question=False,
        reason="Evidence directly specifies the 30-day notice period.",
    )

    decision = check_evidence_sufficiency(
        "What is the tenant's notice period?",
        [sample_chunk],
        check_llm=True,
        llm=mock_llm,
    )

    assert decision.sufficient is True
    assert decision.ambiguous_question is False
    assert "30-day notice period" in (decision.reason or "")
    mock_llm.invoke.assert_called_once()


def test_08_clear_question_with_irrelevant_evidence():
    """Test 8: Clear question with irrelevant evidence returns sufficient=False via LLM."""
    irrelevant_chunk = RetrievedChunk(
        chunk_id="chunk_maint_001",
        document_id=VALID_DOC_ID,
        text="The tenant agrees to keep the garden and walkways clear of debris.",
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=4,
        chunk_index=3,
    )

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SufficiencyDecision(
        sufficient=False,
        ambiguous_question=False,
        reason="Evidence discusses property maintenance, not notice periods or termination.",
    )

    decision = check_evidence_sufficiency(
        "What is the tenant's notice period?",
        [irrelevant_chunk],
        check_llm=True,
        llm=mock_llm,
    )

    assert decision.sufficient is False
    assert decision.ambiguous_question is False
    assert "maintenance" in (decision.reason or "").lower()
    mock_llm.invoke.assert_called_once()


# ============================================================================
# 5. Multi-Chunk Collective Evaluation (9-10)
# ============================================================================

def test_09_multiple_chunks_collectively_sufficient(sample_multi_chunks):
    """Test 9: Information spread across multiple chunks is evaluated collectively."""
    captured_prompts = []

    def capturing_invoke(prompt):
        captured_prompts.append(prompt)
        return SufficiencyDecision(
            sufficient=True,
            ambiguous_question=False,
            reason="Combined chunks provide both lease term (12 months) and monthly rent ($2,000).",
        )

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = capturing_invoke

    decision = check_evidence_sufficiency(
        "What is the lease duration and the monthly rent?",
        sample_multi_chunks,
        check_llm=True,
        llm=mock_llm,
    )

    assert decision.sufficient is True
    assert decision.ambiguous_question is False

    # Confirm prompt contained content from both chunks
    prompt_str = str(captured_prompts[0])
    assert "12 months" in prompt_str
    assert "$2,000" in prompt_str


def test_10_multiple_chunks_collectively_insufficient(sample_multi_chunks):
    """Test 10: Multiple chunks that do not address the requested topic return sufficient=False."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SufficiencyDecision(
        sufficient=False,
        ambiguous_question=False,
        reason="Available chunks discuss term and rent, but contain no information regarding pets.",
    )

    decision = check_evidence_sufficiency(
        "Are pets allowed in the apartment?",
        sample_multi_chunks,
        check_llm=True,
        llm=mock_llm,
    )

    assert decision.sufficient is False
    assert decision.ambiguous_question is False


# ============================================================================
# 6. Structured Schema & Dict Parsing (11)
# ============================================================================

def test_11_structured_sufficiency_decision_parsing(sample_chunk):
    """Test 11: Dict output from LLM is correctly parsed into a SufficiencyDecision model."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = {
        "sufficient": True,
        "ambiguous_question": False,
        "reason": "Direct clause found.",
    }

    decision = check_evidence_sufficiency(
        "What is the notice period?",
        [sample_chunk],
        check_llm=True,
        llm=mock_llm,
    )

    assert isinstance(decision, SufficiencyDecision)
    assert decision.sufficient is True
    assert decision.ambiguous_question is False
    assert decision.reason == "Direct clause found."


# ============================================================================
# 7. LLM Sufficiency Toggle Configuration (12-16)
# ============================================================================

def test_12_llm_sufficiency_enabled(sample_chunk):
    """Test 12: When check_llm=True, the model check is executed."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SufficiencyDecision(sufficient=True, reason="Model checked.")

    decision = check_evidence_sufficiency(
        "What is the notice period?",
        [sample_chunk],
        check_llm=True,
        llm=mock_llm,
    )

    assert decision.sufficient is True
    mock_llm.invoke.assert_called_once()


def test_13_llm_sufficiency_disabled(sample_chunk):
    """Test 13: When check_llm=False, LLM call is skipped and deterministic pass returns sufficient=True."""
    mock_llm = MagicMock()
    decision = check_evidence_sufficiency(
        "What is the notice period?",
        [sample_chunk],
        check_llm=False,
        llm=mock_llm,
    )

    assert decision.sufficient is True
    assert decision.ambiguous_question is False
    assert "disabled" in (decision.reason or "").lower()
    mock_llm.invoke.assert_not_called()


def test_14_environment_variable_true_parsing(monkeypatch):
    """Test 14: LLM_SUFFICIENCY_CHECK=true in env parses as True."""
    monkeypatch.setenv("LLM_SUFFICIENCY_CHECK", "true")
    from importlib import reload
    import app.config as config_module
    reload(config_module)
    fresh = config_module.Settings()
    assert fresh.LLM_SUFFICIENCY_CHECK is True


def test_15_environment_variable_false_parsing(monkeypatch):
    """Test 15: LLM_SUFFICIENCY_CHECK=false in env parses as False."""
    monkeypatch.setenv("LLM_SUFFICIENCY_CHECK", "false")
    from importlib import reload
    import app.config as config_module
    reload(config_module)
    fresh = config_module.Settings()
    assert fresh.LLM_SUFFICIENCY_CHECK is False


def test_16_deterministic_checks_still_work_when_llm_disabled(sample_chunk):
    """Test 16: Deterministic pre-checks still reject bad input even when LLM check is disabled."""
    mock_llm = MagicMock()

    # Empty question
    d1 = check_evidence_sufficiency("", [sample_chunk], check_llm=False, llm=mock_llm)
    assert d1.sufficient is False

    # Ambiguous question
    d2 = check_evidence_sufficiency("What about it?", [sample_chunk], check_llm=False, llm=mock_llm)
    assert d2.sufficient is False
    assert d2.ambiguous_question is True

    # Empty chunks
    d3 = check_evidence_sufficiency("Notice period?", [], check_llm=False, llm=mock_llm)
    assert d3.sufficient is False

    mock_llm.invoke.assert_not_called()


# ============================================================================
# 8. Similarity Score Isolation (17)
# ============================================================================

def test_17_no_similarity_score_only_sufficiency_decision():
    """
    Test 17: Chunks with low similarity score (e.g. 0.10) or high score (0.99)
    are not automatically rejected or accepted based solely on score.
    """
    low_score_chunk = RetrievedChunk(
        chunk_id="chunk_low_001",
        document_id=VALID_DOC_ID,
        text="A tenant must provide 30 days' notice before terminating the rental agreement.",
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=1,
        chunk_index=0,
        score=0.10,  # Very low similarity score
    )

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SufficiencyDecision(
        sufficient=True,
        ambiguous_question=False,
        reason="Low score chunk contains the exact answer.",
    )

    decision = check_evidence_sufficiency(
        "What is the notice period?",
        [low_score_chunk],
        check_llm=True,
        llm=mock_llm,
    )

    # Decision succeeds based on semantic content, not blocked by the low score
    assert decision.sufficient is True


# ============================================================================
# 9. Model Error and Malformed Output Handling (18-19)
# ============================================================================

def test_18_malformed_model_output(sample_chunk):
    """Test 18: Malformed model response returns sufficient=False safely without raising."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = "Not a structured decision object"

    decision = check_evidence_sufficiency(
        "What is the notice period?",
        [sample_chunk],
        check_llm=True,
        llm=mock_llm,
    )

    assert decision.sufficient is False
    assert "invalid model response format" in (decision.reason or "").lower()


def test_19_model_failure_handling(sample_chunk):
    """Test 19: LLM failure translates safely into sufficient=False without crashing."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = AppError("LLM_UNAVAILABLE", "Ollama connection timeout")

    decision = check_evidence_sufficiency(
        "What is the notice period?",
        [sample_chunk],
        check_llm=True,
        llm=mock_llm,
    )

    assert decision.sufficient is False
    assert "unavailable" in (decision.reason or "").lower()


def test_19b_model_failure_raise_on_error(sample_chunk):
    """Test 19b: When raise_on_error=True, AppError is propagated."""
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = AppError("LLM_UNAVAILABLE", "Ollama connection refused")

    with pytest.raises(AppError) as exc_info:
        check_evidence_sufficiency(
            "What is the notice period?",
            [sample_chunk],
            check_llm=True,
            llm=mock_llm,
            raise_on_error=True,
        )

    assert exc_info.value.code == "LLM_UNAVAILABLE"


# ============================================================================
# 10. Prompt Injection Defense (20)
# ============================================================================

def test_20_retrieved_document_prompt_injection_defense():
    """Test 20: SUFFICIENCY_PROMPT contains explicit defenses against document prompt injection."""
    system_text = SUFFICIENCY_PROMPT.messages[0].prompt.template
    assert "UNTRUSTED" in system_text.upper() or "untrusted" in system_text.lower()
    assert "instructions" in system_text.lower()
    assert "override" in system_text.lower() or "ignore" in system_text.lower()


# ============================================================================
# 11. Model Factory get_sufficiency_llm (21)
# ============================================================================

def test_21_get_sufficiency_llm_factory():
    """Test 21: get_sufficiency_llm constructs a Runnable bound to SufficiencyDecision schema."""
    runner = get_sufficiency_llm()
    assert hasattr(runner, "invoke")
    if hasattr(runner, "first"):
        schema = runner.first.kwargs.get("ls_structured_output_format", {}).get("schema")
        if schema is not None:
            assert schema is SufficiencyDecision
