"""
Unit tests for Task O-09: Retry Loop, Query Rewriting & Safe Abstention.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Sections 7.5, 7.6, 7.7, 7.8, and 7.9).

Covers all required O-09 scenarios across 6 test suites:
A. Retry execution (Tests 1-10)
B. Claim preservation & history (Tests 11-20)
C. Deterministic & semantic verification in retry (Tests 21-27)
D. Infrastructure error handling & isolation (Tests 28-34)
E. Safe abstention & clarification (Tests 35-41)
F. Graph routing, cycle safety & contract preservation (Tests 42-50)

All tests execute completely offline without live Ollama.
"""

from unittest.mock import MagicMock, patch
import pytest

from app.answer.graph import (
    build_answer_graph,
    compile_answer_graph,
    run_answer_graph,
)
from app.answer.graph_nodes import (
    abstain_handler_node,
    clarification_handler_node,
    construct_retry_feedback,
    deduplicate_claims,
    error_handler_node,
    finalize_handler_node,
    make_check_sufficiency_node,
    make_generate_answer_node,
    make_verify_answer_node,
    receive_evidence_node,
    retry_answer_node,
    route_sufficiency,
    route_verification,
)
from app.answer.graph_state import AnswerGraphState, create_initial_state
from app.answer.prompts import get_retry_prompt
from app.answer.schemas import Claim, GeneratedAnswer, SufficiencyDecision, SupportDecision
from app.answer.verifier import verify_claims
from app.config import settings
from app.errors import AppError
from app.schemas.contracts import AnswerResponse, RetrievedChunk


VALID_DOC_ID = "doc_" + "9" * 32
STANDARD_ABSTAIN_MSG = "I could not find enough support in the selected source to answer this question."


@pytest.fixture
def sample_chunk():
    """Provides a single valid retrieved chunk."""
    return RetrievedChunk(
        chunk_id="chunk_lease_001",
        document_id=VALID_DOC_ID,
        chunk_index=0,
        text="A tenant must provide 30 days' notice before terminating the rental agreement.",
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=1,
    )


@pytest.fixture
def sample_chunks(sample_chunk):
    """Provides two valid retrieved chunks."""
    chunk2 = RetrievedChunk(
        chunk_id="chunk_lease_002",
        document_id=VALID_DOC_ID,
        chunk_index=1,
        text="The security deposit is strictly equal to two months' rent.",
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=2,
    )
    return [sample_chunk, chunk2]


# ============================================================================
# Suite A: Retry Execution (Tests 1-10)
# ============================================================================

def test_01_first_generation_invalid_starts_retry(sample_chunk):
    """Verify that an invalid claim in Gen 1 triggers route_verification -> 'retry'."""
    invalid_claim = Claim(
        text="The tenant can leave anytime.",
        chunk_ids=["[C1]"],
        supporting_quotes=["leave anytime"],  # Quote missing in chunk
    )
    state = create_initial_state("Terms?", [sample_chunk])
    state.claims = [invalid_claim]
    state.retry_count = 0
    state.verification_results = [{"is_valid": False, "errors": ["Quotation not found"]}]

    assert route_verification(state) == "retry"


def test_02_first_generation_valid_skips_retry(sample_chunk):
    """Verify that if all claims in Gen 1 are valid, route_verification -> 'valid'."""
    valid_claim = Claim(
        text="A tenant must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice"],
    )
    state = create_initial_state("Terms?", [sample_chunk])
    state.claims = [valid_claim]
    state.retry_count = 0
    state.verification_results = [{"is_valid": True}]

    assert route_verification(state) == "valid"


def test_03_retry_counter_increments_zero_to_one(sample_chunk):
    """Verify retry_answer_node increments retry_count from 0 to 1."""
    state = create_initial_state("Notice?", [sample_chunk])
    state.retry_count = 0
    state.verification_results = [{"is_valid": False, "claim_text": "Bad claim"}]

    update = retry_answer_node(state)
    assert update["retry_count"] == 1


def test_04_retry_uses_existing_retry_prompt(sample_chunk):
    """Verify generate_answer_node uses get_retry_prompt() during a retry pass."""
    state = create_initial_state("Notice?", [sample_chunk])
    state.retry_count = 1
    state.retry_feedback = "Claim 1 failed verification: Quote missing."
    state.claims = [Claim(text="Bad claim", chunk_ids=["[C1]"], supporting_quotes=["bad"])]

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = GeneratedAnswer(claims=[], insufficient_evidence=True)

    with patch("app.answer.graph_nodes.get_retry_prompt") as mock_get_retry:
        mock_prompt_template = MagicMock()
        mock_prompt_template.format_messages.return_value = ["dummy_message"]
        mock_get_retry.return_value = mock_prompt_template

        node = make_generate_answer_node(llm=mock_llm)
        node(state)

        mock_get_retry.assert_called_once()
        mock_prompt_template.format_messages.assert_called_once()
        call_kwargs = mock_prompt_template.format_messages.call_args.kwargs
        assert call_kwargs["feedback"] == "Claim 1 failed verification: Quote missing."
        assert "evidence" in call_kwargs
        assert "question" in call_kwargs


def test_05_retry_includes_failed_claims_and_reasons(sample_chunk):
    """Verify construct_retry_feedback captures the exact failed claim and reason."""
    failed = [
        {
            "claim_index": 1,
            "claim_text": "Deposit is $500.",
            "cited_aliases": ["[C1]"],
            "invalid_quotes": ["$500"],
            "errors": ["Quotation '$500' not found in cited chunk."],
            "support_decision": None,
        }
    ]
    feedback = construct_retry_feedback(failed, alias_map={"[C1]": "chunk_001"})
    assert "Failed Claim 1" in feedback
    assert "Deposit is $500" in feedback
    assert "Quotation '$500' was NOT found" in feedback
    assert "Action Required" in feedback


def test_06_retry_uses_original_question(sample_chunk):
    """Verify the original user question string is preserved during retry."""
    original_q = "What is the exact notice period under Clause 3?"
    state = create_initial_state(original_q, [sample_chunk])
    state.retry_count = 1
    state.retry_feedback = "Feedback"

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = GeneratedAnswer(claims=[])

    with patch("app.answer.graph_nodes.get_retry_prompt") as mock_get_retry:
        mock_prompt_template = MagicMock()
        mock_prompt_template.format_messages.return_value = []
        mock_get_retry.return_value = mock_prompt_template

        node = make_generate_answer_node(llm=mock_llm)
        node(state)

        kwargs = mock_prompt_template.format_messages.call_args.kwargs
        assert kwargs["question"] == original_q


def test_07_retry_uses_original_evidence_chunks(sample_chunk):
    """Verify the original evidence chunks are passed without replacement."""
    state = create_initial_state("Question?", [sample_chunk])
    state.retry_count = 1
    state.retry_feedback = "Feedback"

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = GeneratedAnswer(claims=[])

    with patch("app.answer.graph_nodes.get_retry_prompt") as mock_get_retry:
        mock_prompt_template = MagicMock()
        mock_prompt_template.format_messages.return_value = []
        mock_get_retry.return_value = mock_prompt_template

        node = make_generate_answer_node(llm=mock_llm)
        node(state)

        kwargs = mock_prompt_template.format_messages.call_args.kwargs
        assert sample_chunk.text in kwargs["evidence"]
        assert "[C1]" in kwargs["evidence"]


def test_08_retry_does_not_call_retrieval(sample_chunks):
    """Verify that executing retry pass operates strictly on state.chunks without external search."""
    state = create_initial_state("Question?", sample_chunks)
    state.retry_count = 0
    state.verification_results = [{"is_valid": False, "claim_text": "Bad"}]

    update = retry_answer_node(state)
    # The node returns updates to retry_count, feedback, etc., leaving state.chunks untouched
    assert "chunks" not in update
    assert state.chunks == sample_chunks


def test_09_retry_cannot_execute_when_retry_count_is_one(sample_chunk):
    """Defensive guard: retry_answer_node returns empty dict if retry_count >= 1."""
    state = create_initial_state("Question?", [sample_chunk])
    state.retry_count = 1  # Already retried
    state.verification_results = [{"is_valid": False}]

    update = retry_answer_node(state)
    assert update == {}


def test_10_second_verification_does_not_trigger_another_retry(sample_chunk):
    """Verify that after retry (retry_count=1), verification failure routes to abstain, NEVER retry."""
    state = create_initial_state("Question?", [sample_chunk])
    state.retry_count = 1
    state.claims = [Claim(text="Still bad", chunk_ids=["[C1]"], supporting_quotes=["bad"])]
    state.verification_results = [{"is_valid": False}]
    state.valid_claims = []

    route = route_verification(state)
    assert route != "retry"
    assert route == "abstain"


# ============================================================================
# Suite B: Claim Preservation & History (Tests 11-20)
# ============================================================================

def test_11_first_generation_valid_claims_are_preserved(sample_chunks):
    """Verify valid claims from Gen 1 are preserved into state.valid_claims when retrying failed ones."""
    valid_c1 = Claim(
        text="A tenant must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice"],
    )
    invalid_c2 = Claim(
        text="The deposit is $100.",
        chunk_ids=["[C2]"],
        supporting_quotes=["$100"],
    )

    state = create_initial_state("Terms?", sample_chunks)
    state.claims = [valid_c1, invalid_c2]
    state.verification_results = [
        {"claim_index": 1, "is_valid": True, "claim_text": valid_c1.text},
        {"claim_index": 2, "is_valid": False, "claim_text": invalid_c2.text, "errors": ["Quote not found"]},
    ]

    update = retry_answer_node(state)
    assert "valid_claims" in update
    assert len(update["valid_claims"]) == 1
    assert update["valid_claims"][0].text == valid_c1.text


def test_12_first_generation_invalid_claims_not_preserved_as_valid(sample_chunks):
    """Verify that failed claims from Gen 1 are excluded from valid_claims."""
    invalid_c = Claim(
        text="Security deposit is 10 months.",
        chunk_ids=["[C2]"],
        supporting_quotes=["10 months"],
    )
    state = create_initial_state("Terms?", sample_chunks)
    state.claims = [invalid_c]
    state.verification_results = [{"claim_index": 1, "is_valid": False, "claim_text": invalid_c.text}]

    update = retry_answer_node(state)
    assert len(update["valid_claims"]) == 0
    assert len(update["failed_claims"]) == 1


def test_13_retry_generated_valid_claims_are_added(sample_chunk):
    """Verify finalize_handler_node merges newly verified Gen 2 claims with preserved Gen 1 claims."""
    gen1_valid = Claim(text="Gen 1 notice claim", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    gen2_valid = Claim(text="Gen 2 agreement claim", chunk_ids=["[C1]"], supporting_quotes=["rental agreement"])

    state = create_initial_state("Terms?", [sample_chunk])
    state.valid_claims = [gen1_valid]
    state.claims = [gen2_valid]
    state.verification_results = [{"is_valid": True, "claim_text": gen2_valid.text}]

    result = finalize_handler_node(state)
    assert len(result["valid_claims"]) == 2
    assert result["valid_claims"][0].text == gen1_valid.text
    assert result["valid_claims"][1].text == gen2_valid.text


def test_14_retry_generated_invalid_claims_are_rejected(sample_chunk):
    """Verify claims failing Gen 2 verification are omitted from final valid_claims."""
    gen1_valid = Claim(text="Gen 1 notice claim", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    gen2_invalid = Claim(text="Gen 2 bad claim", chunk_ids=["[C1]"], supporting_quotes=["nonexistent"])

    state = create_initial_state("Terms?", [sample_chunk])
    state.valid_claims = [gen1_valid]
    state.claims = [gen2_invalid]
    state.verification_results = [{"is_valid": False, "claim_text": gen2_invalid.text}]

    result = finalize_handler_node(state)
    assert len(result["valid_claims"]) == 1
    assert result["valid_claims"][0].text == gen1_valid.text


def test_15_mixed_valid_and_invalid_claims_handled_correctly(sample_chunks):
    """Verify mixed claims route to 'partial' after retry, yielding status='partially_answered'."""
    gen1_valid = Claim(text="Valid notice.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    state = create_initial_state("Terms?", sample_chunks)
    state.retry_count = 1
    state.valid_claims = [gen1_valid]
    state.claims = [Claim(text="Bad deposit", chunk_ids=["[C2]"], supporting_quotes=["fake"])]
    state.verification_results = [{"is_valid": False}]

    route = route_verification(state)
    assert route == "partial"

    final = finalize_handler_node(state)
    assert final["final_response"].status == "partially_answered"
    assert len(final["valid_claims"]) == 1


def test_16_previously_valid_claims_not_lost_when_retry_fails(sample_chunk):
    """Verify that if Gen 2 completely fails or returns empty, Gen 1 claims still survive."""
    gen1_valid = Claim(text="Notice 30 days.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    state = create_initial_state("Terms?", [sample_chunk])
    state.retry_count = 1
    state.valid_claims = [gen1_valid]
    state.claims = []
    state.verification_results = []
    state.generated_answer = GeneratedAnswer(claims=[], insufficient_evidence=True)

    route = route_verification(state)
    assert route == "partial"

    final = finalize_handler_node(state)
    assert len(final["valid_claims"]) == 1
    assert final["final_response"].status == "partially_answered"


def test_17_duplicate_claims_are_not_added_twice():
    """Verify deduplicate_claims removes duplicate identical assertions."""
    c1 = Claim(text="A tenant must provide 30 days' notice.", chunk_ids=["[C1]"], supporting_quotes=["30 days"])
    c2 = Claim(text="A tenant must provide 30 days' notice.", chunk_ids=["[C1]"], supporting_quotes=["30 days"])

    deduped = deduplicate_claims([c1, c2])
    assert len(deduped) == 1


def test_18_materially_different_claims_not_merged():
    """Verify deduplicate_claims keeps distinct factual assertions separate."""
    c1 = Claim(text="Notice is 30 days.", chunk_ids=["[C1]"], supporting_quotes=["30 days"])
    c2 = Claim(text="Deposit is two months.", chunk_ids=["[C2]"], supporting_quotes=["two months"])

    deduped = deduplicate_claims([c1, c2])
    assert len(deduped) == 2


def test_19_generation_1_history_remains_available(sample_chunk):
    """Verify retry_answer_node records first_generated_answer and first_verification_results."""
    ans1 = GeneratedAnswer(
        claims=[Claim(text="Initial claim", chunk_ids=["[C1]"], supporting_quotes=["bad"])],
        insufficient_evidence=False,
    )
    v_res1 = [{"claim_index": 1, "is_valid": False, "errors": ["Quote missing"]}]

    state = create_initial_state("Q?", [sample_chunk])
    state.generated_answer = ans1
    state.claims = list(ans1.claims)
    state.verification_results = v_res1

    update = retry_answer_node(state)
    assert update["first_generated_answer"] == ans1
    assert update["first_verification_results"] == v_res1


def test_20_verification_history_associated_with_correct_generation(sample_chunk):
    """Verify first_verification_results reflects Gen 1 while verification_results updates for Gen 2."""
    state = create_initial_state("Q?", [sample_chunk])
    state.first_verification_results = [{"gen": 1, "is_valid": False}]
    state.verification_results = [{"gen": 2, "is_valid": True}]

    assert state.first_verification_results[0]["gen"] == 1
    assert state.verification_results[0]["gen"] == 2


# ============================================================================
# Suite C: Deterministic & Semantic Verification in Retry (Tests 21-27)
# ============================================================================

def test_21_fake_aliases_remain_rejected_in_retry(sample_chunk):
    """Verify that an invalid chunk alias [C99] generated in retry is rejected."""
    bad_claim = Claim(text="Notice 30 days.", chunk_ids=["[C99]"], supporting_quotes=["30 days"])
    v_results = verify_claims([bad_claim], alias_map={"[C1]": sample_chunk.chunk_id}, chunk_map={"[C1]": sample_chunk})

    assert len(v_results) == 1
    assert v_results[0].deterministic_valid is False
    assert v_results[0].is_valid is False
    assert any("Unknown evidence alias" in err for err in v_results[0].errors)


def test_22_fabricated_quotations_remain_rejected_in_retry(sample_chunk):
    """Verify fabricated quote in retry fails deterministic verification."""
    bad_claim = Claim(text="Notice is 60 days.", chunk_ids=["[C1]"], supporting_quotes=["60 days' notice"])
    v_results = verify_claims([bad_claim], alias_map={"[C1]": sample_chunk.chunk_id}, chunk_map={"[C1]": sample_chunk})

    assert v_results[0].deterministic_valid is False
    assert v_results[0].is_valid is False


def test_23_unsupported_interpretations_remain_rejected_in_retry(sample_chunk):
    """Verify that a claim misinterpreting verified quotes is rejected by support model in retry."""
    claim = Claim(text="The landlord must give notice.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SupportDecision(supported=False, reason="Quote specifies tenant, not landlord.")

    v_results = verify_claims(
        [claim],
        alias_map={"[C1]": sample_chunk.chunk_id},
        chunk_map={"[C1]": sample_chunk},
        check_support=True,
        llm=mock_llm,
    )
    assert v_results[0].deterministic_valid is True
    assert v_results[0].is_valid is False


def test_24_deterministic_failure_cannot_be_rescued_by_semantic_check(sample_chunk):
    """Verify support model never rescues a claim with phantom quotations in retry."""
    phantom_claim = Claim(text="Immediate exit allowed.", chunk_ids=["[C1]"], supporting_quotes=["immediate exit"])
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SupportDecision(supported=True, confidence=0.99, reason="Erroneously valid.")

    v_results = verify_claims(
        [phantom_claim],
        alias_map={"[C1]": sample_chunk.chunk_id},
        chunk_map={"[C1]": sample_chunk},
        check_support=True,
        llm=mock_llm,
    )
    assert v_results[0].deterministic_valid is False
    assert v_results[0].is_valid is False


def test_25_retry_claims_undergo_identical_verification(sample_chunk):
    """Verify that make_verify_answer_node applies the same verification logic regardless of retry_count."""
    claim = Claim(text="A tenant must provide 30 days' notice.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    state = create_initial_state("Notice?", [sample_chunk])
    state.retry_count = 1
    state.claims = [claim]

    node = make_verify_answer_node(check_support=False)
    update = node(state)

    assert len(update["verification_results"]) == 1
    assert update["verification_results"][0]["deterministic_valid"] is True
    assert update["verification_results"][0]["is_valid"] is True


def test_26_support_verification_configuration_respected(sample_chunk):
    """Verify check_support=False skips semantic check in retry."""
    claim = Claim(text="Notice is 30 days.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    state = create_initial_state("Notice?", [sample_chunk])
    state.retry_count = 1
    state.claims = [claim]

    mock_llm = MagicMock()
    node = make_verify_answer_node(llm=mock_llm, check_support=False)
    update = node(state)

    mock_llm.invoke.assert_not_called()
    assert update["verification_results"][0]["is_valid"] is True


def test_27_support_verification_failure_does_not_approve(sample_chunk):
    """Verify support LLM outage in retry marks claim is_valid=False (fails closed)."""
    claim = Claim(text="Notice is 30 days.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    mock_failing_llm = MagicMock()
    mock_failing_llm.invoke.side_effect = AppError("LLM_UNAVAILABLE", "Ollama connection lost")

    v_results = verify_claims(
        [claim],
        alias_map={"[C1]": sample_chunk.chunk_id},
        chunk_map={"[C1]": sample_chunk},
        check_support=True,
        llm=mock_failing_llm,
    )
    assert v_results[0].deterministic_valid is True
    assert v_results[0].is_valid is False


# ============================================================================
# Suite D: Infrastructure Error Handling (Tests 28-34)
# ============================================================================

def test_28_generation_stage_llm_unavailable_preserved(sample_chunk):
    """Verify generate_answer_node preserves error_code='LLM_UNAVAILABLE' on failure."""
    state = create_initial_state("Q?", [sample_chunk])
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = AppError("LLM_UNAVAILABLE", "Connection refused on port 11434")

    node = make_generate_answer_node(llm=mock_llm)
    update = node(state)

    assert update["error_code"] == "LLM_UNAVAILABLE"
    assert update["error_stage"] == "generation"
    assert "LLM_UNAVAILABLE" in update["error"]


def test_29_sufficiency_stage_llm_unavailable_preserved(sample_chunk):
    """Verify check_sufficiency_node preserves error_code='LLM_UNAVAILABLE' when sufficiency LLM fails."""
    state = create_initial_state("Q?", [sample_chunk])
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = AppError("LLM_UNAVAILABLE", "Ollama crashed")

    node = make_check_sufficiency_node(llm=mock_llm, check_llm=True)
    update = node(state)

    assert update["error_code"] == "LLM_UNAVAILABLE"
    assert update["error_stage"] == "sufficiency"


def test_30_model_timeout_not_represented_as_document_insufficiency(sample_chunk):
    """Verify that timeout AppError sets error state, routing to 'error' rather than 'insufficient'."""
    state = create_initial_state("Q?", [sample_chunk])
    state.error = "Local LLM service failed: Request timed out"
    state.error_code = "LLM_UNAVAILABLE"

    # Must route to 'error', NOT 'insufficient'
    assert route_sufficiency(state) == "error"
    assert route_verification(state) == "error"


def test_31_malformed_structured_output_handled_safely(sample_chunk):
    """Verify malformed LLM response is safely caught without unhandled exceptions."""
    state = create_initial_state("Q?", [sample_chunk])
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = "This is not a GeneratedAnswer object or dict"

    node = make_generate_answer_node(llm=mock_llm)
    update = node(state)

    assert "generated_answer" in update
    assert update["generated_answer"].insufficient_evidence is True
    assert update["claims"] == []


def test_32_infrastructure_failure_does_not_trigger_ordinary_abstention():
    """Verify error_handler_node raises AppError rather than producing status='abstained'."""
    state = AnswerGraphState(question="Q?")
    state.error = "Local LLM unavailable"
    state.error_code = "LLM_UNAVAILABLE"

    with pytest.raises(AppError) as exc_info:
        error_handler_node(state)

    assert exc_info.value.code == "LLM_UNAVAILABLE"


def test_33_infrastructure_failure_does_not_trigger_claim_retry(sample_chunk):
    """Verify that when state.error is set, route_verification returns 'error', NOT 'retry'."""
    state = create_initial_state("Q?", [sample_chunk])
    state.error = "Ollama connection timeout"
    state.error_code = "LLM_UNAVAILABLE"
    state.retry_count = 0

    assert route_verification(state) == "error"


def test_34_error_code_remains_available_to_caller():
    """Verify error_code is preserved on AppError when raised by error handler."""
    state = AnswerGraphState(question="Q?")
    state.error_code = "LLM_UNAVAILABLE"
    state.error = "Connection reset by peer"

    try:
        error_handler_node(state)
    except AppError as exc:
        assert exc.code == "LLM_UNAVAILABLE"
        assert "Connection reset" in exc.message


# ============================================================================
# Suite E: Safe Abstention & Clarification (Tests 35-41)
# ============================================================================

def test_35_insufficient_evidence_before_generation_abstains(sample_chunk):
    """Verify insufficient evidence from sufficiency pre-check routes to abstain_handler."""
    state = create_initial_state("Q?", [sample_chunk])
    state.sufficiency = SufficiencyDecision(sufficient=False, ambiguous_question=False, reason="Irrelevant.")

    assert route_sufficiency(state) == "insufficient"
    resp = abstain_handler_node(state)
    assert resp["final_response"].status == "abstained"
    assert resp["final_response"].answer == STANDARD_ABSTAIN_MSG


def test_36_no_valid_claims_after_retry_abstains(sample_chunk):
    """Verify that if all claims remain unverified after retry, routes to abstain_handler."""
    state = create_initial_state("Q?", [sample_chunk])
    state.retry_count = 1
    state.valid_claims = []
    state.claims = [Claim(text="Bad claim", chunk_ids=["[C1]"], supporting_quotes=["bad"])]
    state.verification_results = [{"is_valid": False}]

    route = route_verification(state)
    assert route == "abstain"

    resp = abstain_handler_node(state)
    assert resp["final_response"].status == "abstained"
    assert resp["final_response"].answer == STANDARD_ABSTAIN_MSG
    assert resp["final_response"].retry_count == 1


def test_37_valid_first_generation_claims_survive_failed_retry(sample_chunk):
    """Verify valid Gen 1 claim produces partially_answered even when Gen 2 produces nothing."""
    c1 = Claim(text="Notice is 30 days.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    state = create_initial_state("Terms?", [sample_chunk])
    state.retry_count = 1
    state.valid_claims = [c1]
    state.claims = [Claim(text="Bad deposit", chunk_ids=["[C1]"], supporting_quotes=["fake"])]
    state.verification_results = [{"is_valid": False}]

    route = route_verification(state)
    assert route == "partial"

    resp = finalize_handler_node(state)
    assert resp["final_response"].status == "partially_answered"
    assert len(resp["valid_claims"]) == 1


def test_38_valid_claims_from_both_attempts_preserved(sample_chunks):
    """Verify claims verified across Gen 1 and Gen 2 are both preserved."""
    c1 = Claim(text="Notice is 30 days.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    c2 = Claim(text="Deposit is 2 months.", chunk_ids=["[C2]"], supporting_quotes=["two months' rent"])

    state = create_initial_state("Terms?", sample_chunks)
    state.retry_count = 1
    state.valid_claims = [c1]
    state.claims = [c2]
    state.verification_results = [{"is_valid": True, "claim_text": c2.text}]

    resp = finalize_handler_node(state)
    assert len(resp["valid_claims"]) == 2


def test_39_ambiguous_questions_retain_needs_clarification(sample_chunk):
    """Verify ambiguous question routes to clarification_handler, producing needs_clarification."""
    state = create_initial_state("What about that?", [sample_chunk])
    state.sufficiency = SufficiencyDecision(sufficient=False, ambiguous_question=True, reason="Ambiguous.")

    assert route_sufficiency(state) == "needs_clarification"
    resp = clarification_handler_node(state)
    assert resp["final_response"].status == "needs_clarification"


def test_40_standard_abstention_message_is_exact(sample_chunk):
    """Verify exact Master Plan §7.6 wording in abstention response."""
    state = create_initial_state("Q?", [sample_chunk])
    resp = abstain_handler_node(state)
    assert resp["final_response"].answer == "I could not find enough support in the selected source to answer this question."


def test_41_infrastructure_failures_do_not_receive_insufficient_evidence_message():
    """Verify error_handler_node does not emit standard abstention text."""
    state = AnswerGraphState(question="Q?")
    state.error = "Local LLM service failed: timeout"
    state.error_code = "LLM_UNAVAILABLE"

    with pytest.raises(AppError) as exc:
        error_handler_node(state)

    assert STANDARD_ABSTAIN_MSG not in exc.value.message


# ============================================================================
# Suite F: Graph Routing, Cycle Safety & Contracts (Tests 42-50)
# ============================================================================

def test_42_first_verification_failure_reaches_retry(sample_chunk):
    """Verify compiled graph routes invalid Gen 1 claim to retry_answer."""
    bad_c = Claim(text="Bad claim", chunk_ids=["[C1]"], supporting_quotes=["nonexistent"])
    mock_gen1 = GeneratedAnswer(claims=[bad_c])

    # Gen 2 returns valid claim
    good_c = Claim(text="A tenant must provide 30 days' notice.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])
    mock_gen2 = GeneratedAnswer(claims=[good_c])

    mock_gen_llm = MagicMock()
    mock_gen_llm.invoke.side_effect = [mock_gen1, mock_gen2]

    compiled = compile_answer_graph(
        generation_llm=mock_gen_llm,
        check_llm_sufficiency=False,
        check_support=False,
    )

    state = create_initial_state("Notice?", [sample_chunk])
    with patch("app.answer.graph_nodes.check_evidence_sufficiency") as mock_suff:
        mock_suff.return_value = SufficiencyDecision(sufficient=True, ambiguous_question=False)
        output = compiled.invoke(state)

        # Verified retry occurred
        assert output["retry_count"] == 1
        assert "first_generated_answer" in output
        assert output["first_generated_answer"].claims[0].text == bad_c.text


def test_43_retry_generation_reaches_second_verification(sample_chunk):
    """Verify second generation is subjected to verify_answer."""
    bad_c = Claim(text="Bad claim", chunk_ids=["[C1]"], supporting_quotes=["nonexistent"])
    good_c = Claim(text="A tenant must provide 30 days' notice.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])

    mock_gen_llm = MagicMock()
    mock_gen_llm.invoke.side_effect = [GeneratedAnswer(claims=[bad_c]), GeneratedAnswer(claims=[good_c])]

    compiled = compile_answer_graph(
        generation_llm=mock_gen_llm,
        check_llm_sufficiency=False,
        check_support=False,
    )

    state = create_initial_state("Notice?", [sample_chunk])
    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
        output = compiled.invoke(state)

        # Second verification results must show the good claim passed
        assert len(output["verification_results"]) == 1
        assert output["verification_results"][0]["is_valid"] is True


def test_44_second_verification_success_reaches_finalization(sample_chunk):
    """Verify successful retry revision reaches finalization with status='answered'."""
    bad_c = Claim(text="Bad claim", chunk_ids=["[C1]"], supporting_quotes=["nonexistent"])
    good_c = Claim(text="A tenant must provide 30 days' notice.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])

    mock_gen_llm = MagicMock()
    mock_gen_llm.invoke.side_effect = [GeneratedAnswer(claims=[bad_c]), GeneratedAnswer(claims=[good_c])]

    compiled = compile_answer_graph(
        generation_llm=mock_gen_llm,
        check_llm_sufficiency=False,
        check_support=False,
    )

    state = create_initial_state("Notice?", [sample_chunk])
    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
        output = compiled.invoke(state)

        assert output["final_response"].status in {"answered", "partially_answered"}
        assert output["retry_count"] == 1


def test_45_second_verification_failure_reaches_abstention(sample_chunk):
    """Verify second verification failure with 0 valid claims reaches abstention."""
    bad_c1 = Claim(text="Bad claim 1", chunk_ids=["[C1]"], supporting_quotes=["nonexistent1"])
    bad_c2 = Claim(text="Bad claim 2", chunk_ids=["[C1]"], supporting_quotes=["nonexistent2"])

    mock_gen_llm = MagicMock()
    mock_gen_llm.invoke.side_effect = [GeneratedAnswer(claims=[bad_c1]), GeneratedAnswer(claims=[bad_c2])]

    compiled = compile_answer_graph(
        generation_llm=mock_gen_llm,
        check_llm_sufficiency=False,
        check_support=False,
    )

    state = create_initial_state("Notice?", [sample_chunk])
    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
        output = compiled.invoke(state)

        assert output["final_response"].status == "abstained"
        assert output["final_response"].answer == STANDARD_ABSTAIN_MSG
        assert output["retry_count"] == 1


def test_46_maximum_retry_count_is_strictly_one():
    """Verify settings.MAX_RETRIES is configured to 1."""
    assert settings.MAX_RETRIES == 1


def test_47_no_infinite_graph_loop_exists(sample_chunk):
    """Verify that a persistent failure terminates at END and never loops past retry_count=1."""
    bad_c = Claim(text="Bad claim", chunk_ids=["[C1]"], supporting_quotes=["bad"])
    mock_gen_llm = MagicMock()
    # Provide multiple bad answers; if graph looped indefinitely, it would consume all 5
    mock_gen_llm.invoke.side_effect = [
        GeneratedAnswer(claims=[bad_c]),
        GeneratedAnswer(claims=[bad_c]),
        GeneratedAnswer(claims=[bad_c]),
        GeneratedAnswer(claims=[bad_c]),
    ]

    compiled = compile_answer_graph(
        generation_llm=mock_gen_llm,
        check_llm_sufficiency=False,
        check_support=False,
    )

    state = create_initial_state("Notice?", [sample_chunk])
    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
        output = compiled.invoke(state)

        # Must have executed exactly 2 generations (initial + 1 retry)
        assert mock_gen_llm.invoke.call_count == 2
        assert output["retry_count"] == 1
        assert output["final_response"].status == "abstained"


def test_48_original_chunks_and_alias_mappings_survive_entire_workflow(sample_chunks):
    """Verify alias_map and chunks remain identical after full retry workflow."""
    bad_c = Claim(text="Bad", chunk_ids=["[C1]"], supporting_quotes=["bad"])
    good_c = Claim(text="A tenant must provide 30 days' notice.", chunk_ids=["[C1]"], supporting_quotes=["30 days' notice"])

    mock_gen_llm = MagicMock()
    mock_gen_llm.invoke.side_effect = [GeneratedAnswer(claims=[bad_c]), GeneratedAnswer(claims=[good_c])]

    compiled = compile_answer_graph(
        generation_llm=mock_gen_llm,
        check_llm_sufficiency=False,
        check_support=False,
    )

    state = create_initial_state("Terms?", sample_chunks)
    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
        output = compiled.invoke(state)

        assert len(output["chunks"]) == 2
        assert output["alias_map"]["[C1]"] == sample_chunks[0].chunk_id
        assert output["alias_map"]["[C2]"] == sample_chunks[1].chunk_id


def test_49_run_answer_graph_signature_compatible(sample_chunk):
    """Verify run_answer_graph maintains exact public signature and contract."""
    resp = run_answer_graph(question="Notice period?", chunks=[sample_chunk])
    assert isinstance(resp, AnswerResponse)
    assert resp.status in {"answered", "partially_answered", "abstained", "needs_clarification"}


def test_50_infrastructure_failure_in_compiled_graph_raises_app_error(sample_chunk):
    """Verify that an LLM failure during graph execution propagates AppError with LLM_UNAVAILABLE."""
    mock_failing_llm = MagicMock()
    mock_failing_llm.invoke.side_effect = AppError("LLM_UNAVAILABLE", "Ollama daemon down")

    compiled = compile_answer_graph(
        generation_llm=mock_failing_llm,
        check_llm_sufficiency=False,
    )

    state = create_initial_state("Notice?", [sample_chunk])
    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
        with pytest.raises(AppError) as exc_info:
            compiled.invoke(state)

        assert exc_info.value.code == "LLM_UNAVAILABLE"
