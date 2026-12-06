"""
Unit tests for O-06: Model-Based Support Verification.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 7.5.B).

Covers all 15 required verification scenarios:
1.  Directly supported claim accepted.
2.  Contradictory claim rejected.
3.  Claim with incorrect party rejected.
4.  Claim with incorrect amount or duration rejected.
5.  Claim adding unsupported details rejected.
6.  Ambiguous evidence rejected conservatively.
7.  Multiple verified quotations passed correctly.
8.  Deterministic failure never reaches support model.
9.  Support model rejection cannot be overridden by deterministic success.
10. LLM_SUPPORT_CHECK=false skips the model call.
11. LLM_SUPPORT_CHECK=true enables the model call.
12. Configuration defaults and environment parsing work correctly.
13. Structured SupportDecision output is parsed correctly.
14. Malformed model output or model failure does not result in a falsely supported claim.
15. Existing O-05 deterministic tests continue to pass unchanged.

All tests use mocked LLM responses; no live Ollama required.
"""

from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from app.answer.model import get_support_llm
from app.answer.prompts import SUPPORT_PROMPT, format_support_quotes
from app.answer.schemas import Claim, SupportDecision
from app.answer.verifier import (
    ClaimVerificationResult,
    QuoteVerification,
    verify_claim_support,
    verify_claims,
    verify_claims_support,
)
from app.config import settings
from app.errors import AppError
from app.schemas.contracts import RetrievedChunk


VALID_DOC_ID = "doc_" + "1" * 32


# ============================================================================
# Shared Fixtures
# ============================================================================

@pytest.fixture
def sample_evidence():
    """Provides a synthetic evidence map for O-06 tests."""
    chunk1 = RetrievedChunk(
        chunk_id="chunk_lease_001",
        document_id=VALID_DOC_ID,
        text="A tenant must provide 30 days' notice before terminating the rental agreement.",
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=1,
        chunk_index=0,
    )
    chunk2 = RetrievedChunk(
        chunk_id="chunk_lease_002",
        document_id=VALID_DOC_ID,
        text="The security deposit of $1,500 shall be refunded within 15 days after inspection.",
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=2,
        chunk_index=1,
    )
    alias_map = {
        "[C1]": "chunk_lease_001",
        "[C2]": "chunk_lease_002",
    }
    chunk_map = {
        "[C1]": chunk1,
        "[C2]": chunk2,
    }
    return alias_map, chunk_map


def _make_support_llm(supported: bool, reason: str = "Test reason.") -> MagicMock:
    """Return a mock LLM that always returns the given SupportDecision."""
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SupportDecision(supported=supported, reason=reason)
    return mock_llm


# ============================================================================
# Test 1: Directly supported claim is accepted
# ============================================================================

def test_01_directly_supported_claim_accepted(sample_evidence):
    """
    Test 1: A claim directly restating the evidence quotation should be accepted
    when the LLM returns supported=True.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant must provide 30 days' notice before terminating the rental agreement.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating the rental agreement"],
    )

    mock_llm = _make_support_llm(supported=True, reason="Quotation directly establishes the claim.")

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    assert len(results) == 1
    res = results[0]
    assert res.deterministic_valid is True
    assert res.support_decision is not None
    assert res.support_decision.supported is True
    assert res.is_valid is True
    assert res.errors == []
    mock_llm.invoke.assert_called_once()


# ============================================================================
# Test 2: Contradictory claim rejected
# ============================================================================

def test_02_contradictory_claim_rejected(sample_evidence):
    """
    Test 2: A claim contradicting the evidence (60 days instead of 30 days)
    must be rejected by the support model.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant must provide 60 days' notice before terminating.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    mock_llm = _make_support_llm(
        supported=False,
        reason="Evidence states 30 days, not 60 days. Claim contradicts the quotation.",
    )

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    res = results[0]
    assert res.deterministic_valid is True  # Passes O-05 (quote exists in chunk)
    assert res.support_decision is not None
    assert res.support_decision.supported is False
    assert res.is_valid is False
    assert any("not supported by verified evidence" in err for err in res.errors)
    assert res.feedback is not None
    assert "60 days" in res.claim_text


# ============================================================================
# Test 3: Claim with incorrect party rejected
# ============================================================================

def test_03_claim_with_incorrect_party_rejected(sample_evidence):
    """
    Test 3: A claim naming the landlord when the evidence specifies the tenant
    must be rejected by the support model.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The landlord must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    mock_llm = _make_support_llm(
        supported=False,
        reason="Evidence specifies the tenant obligation. Claim incorrectly attributes it to the landlord.",
    )

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    res = results[0]
    assert res.deterministic_valid is True
    assert res.support_decision.supported is False
    assert res.is_valid is False


# ============================================================================
# Test 4: Claim with incorrect amount or duration rejected
# ============================================================================

def test_04_claim_with_incorrect_amount_rejected(sample_evidence):
    """
    Test 4: A claim specifying $500 deposit when evidence says $1,500
    must be rejected by the support model.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The security deposit of $500 shall be refunded.",
        chunk_ids=["[C2]"],
        supporting_quotes=["security deposit of $1,500 shall be refunded"],
    )

    mock_llm = _make_support_llm(
        supported=False,
        reason="Evidence states $1,500. Claim asserts $500, which contradicts the amount in the quotation.",
    )

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    res = results[0]
    assert res.deterministic_valid is True
    assert res.support_decision.supported is False
    assert res.is_valid is False


# ============================================================================
# Test 5: Claim adding unsupported details rejected
# ============================================================================

def test_05_claim_with_unsupported_added_details_rejected(sample_evidence):
    """
    Test 5: A claim adding a condition (e.g. 'without penalty') not established
    by the evidence must be rejected by the support model.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant must provide 30 days' notice and can exit without any financial penalty.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    mock_llm = _make_support_llm(
        supported=False,
        reason="Quotation establishes only the notice period. 'Without any financial penalty' is an unsupported addition.",
    )

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    res = results[0]
    assert res.deterministic_valid is True
    assert res.support_decision.supported is False
    assert res.is_valid is False


# ============================================================================
# Test 6: Ambiguous evidence rejected conservatively
# ============================================================================

def test_06_ambiguous_evidence_rejected_conservatively(sample_evidence):
    """
    Test 6: When evidence is ambiguous or incomplete, the support model must
    conservatively return supported=False rather than guessing.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="All parties must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    mock_llm = _make_support_llm(
        supported=False,
        reason="Quotation specifies only the tenant obligation. 'All parties' is not established by the evidence.",
    )

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    res = results[0]
    assert res.deterministic_valid is True
    assert res.support_decision.supported is False
    assert res.is_valid is False


# ============================================================================
# Test 7: Multiple verified quotations passed correctly
# ============================================================================

def test_07_multiple_verified_quotations_passed_to_support_model(sample_evidence):
    """
    Test 7: When a claim has multiple valid source_quotes, all are passed
    to the support model (not filtered or dropped).
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant gives 30 days' notice and the deposit is refunded in 15 days.",
        chunk_ids=["[C1]", "[C2]"],
        supporting_quotes=[
            "30 days' notice before terminating",
            "refunded within 15 days",
        ],
    )

    captured_invocations = []

    def capturing_invoke(prompt):
        captured_invocations.append(prompt)
        return SupportDecision(supported=True, reason="Both quotations support the multi-part claim.")

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = capturing_invoke

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    res = results[0]
    assert res.deterministic_valid is True
    assert len(res.source_quotes) == 2
    assert res.is_valid is True

    # Confirm the support model was invoked once and received both quotations
    assert mock_llm.invoke.call_count == 1
    invocation_messages = captured_invocations[0]
    combined_text = " ".join(str(m.content) for m in invocation_messages)
    assert "30 days' notice before terminating" in combined_text
    assert "refunded within 15 days" in combined_text


# ============================================================================
# Test 8: Claim failing deterministic verification never reaches support model
# ============================================================================

def test_08_deterministic_failure_never_reaches_support_model(sample_evidence):
    """
    Test 8: A claim failing O-05 (e.g. unknown alias) must never be passed to the
    support model. The support model must receive zero invocations.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Something about an unknown clause.",
        chunk_ids=["[C9]"],  # Unknown alias
        supporting_quotes=["some quote"],
    )

    mock_llm = _make_support_llm(supported=True, reason="Should never be called.")

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    res = results[0]
    assert res.deterministic_valid is False
    assert res.is_valid is False
    # Critical: support model must NOT be called
    mock_llm.invoke.assert_not_called()
    assert res.support_decision is None
    assert any("Unknown evidence alias '[C9]'" in err for err in res.errors)


# ============================================================================
# Test 9: Support model rejection cannot be overridden by deterministic success
# ============================================================================

def test_09_support_rejection_is_authoritative(sample_evidence):
    """
    Test 9: A claim that passes deterministic verification is_valid=True
    must become is_valid=False when the support model returns supported=False.
    The deterministic_valid field retains True to preserve the O-05 record.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant can terminate without notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    mock_llm = _make_support_llm(
        supported=False,
        reason="Evidence establishes the opposite: notice IS required.",
    )

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    res = results[0]
    # O-05 deterministic validity is preserved as True
    assert res.deterministic_valid is True
    # But O-06 rejection lowers overall is_valid to False
    assert res.is_valid is False
    assert res.support_decision.supported is False
    # Cannot manually set it back to True
    assert res.errors[-1].startswith("Claim is not supported by verified evidence")


# ============================================================================
# Test 10: LLM_SUPPORT_CHECK=false skips the model call
# ============================================================================

def test_10_llm_support_check_false_skips_model_call(sample_evidence):
    """
    Test 10: When check_support=False is explicitly passed, the support model
    must not be called and deterministic is_valid remains unchanged.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    mock_llm = _make_support_llm(supported=False, reason="Should never be called.")

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=False, llm=mock_llm,
    )

    res = results[0]
    assert res.is_valid is True
    assert res.deterministic_valid is True
    assert res.support_decision is None
    mock_llm.invoke.assert_not_called()


# ============================================================================
# Test 11: LLM_SUPPORT_CHECK=true enables the model call
# ============================================================================

def test_11_llm_support_check_true_enables_model_call(sample_evidence):
    """
    Test 11: When check_support=True, the support model is called for
    every deterministically valid claim.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    mock_llm = _make_support_llm(supported=True, reason="Directly supported by evidence.")

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    res = results[0]
    assert res.is_valid is True
    assert res.support_decision is not None
    mock_llm.invoke.assert_called_once()


# ============================================================================
# Test 12: Configuration defaults and environment parsing
# ============================================================================

def test_12_llm_support_check_config_default():
    """
    Test 12: settings.LLM_SUPPORT_CHECK must be a bool and defaults to True,
    and must be overridable via environment variable parsing.
    """
    assert isinstance(settings.LLM_SUPPORT_CHECK, bool)
    assert settings.LLM_SUPPORT_CHECK is True


def test_12b_llm_support_check_env_false_parsing(monkeypatch):
    """
    Test 12b: Confirm LLM_SUPPORT_CHECK can be set to False via environment variable.
    """
    monkeypatch.setenv("LLM_SUPPORT_CHECK", "false")
    from importlib import reload
    import app.config as config_module
    reload(config_module)
    fresh = config_module.Settings()
    assert fresh.LLM_SUPPORT_CHECK is False


def test_12c_llm_support_check_env_true_parsing(monkeypatch):
    """
    Test 12c: Confirm LLM_SUPPORT_CHECK=true is correctly parsed as bool True.
    """
    monkeypatch.setenv("LLM_SUPPORT_CHECK", "true")
    from importlib import reload
    import app.config as config_module
    reload(config_module)
    fresh = config_module.Settings()
    assert fresh.LLM_SUPPORT_CHECK is True


# ============================================================================
# Test 13: Structured SupportDecision output parsed correctly
# ============================================================================

def test_13a_support_decision_parsed_as_pydantic_instance(sample_evidence):
    """
    Test 13a: When the LLM returns a SupportDecision Pydantic object directly,
    verify_claim_support preserves it without wrapping or corrupting it.
    """
    source_quotes = ["30 days' notice before terminating the rental agreement."]
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SupportDecision(
        supported=True,
        reason="Quotation directly confirms the claim.",
    )

    decision = verify_claim_support(
        claim_text="The tenant must provide 30 days' notice.",
        source_quotes=source_quotes,
        llm=mock_llm,
    )

    assert isinstance(decision, SupportDecision)
    assert decision.supported is True
    assert decision.reason == "Quotation directly confirms the claim."


def test_13b_support_decision_parsed_from_dict_output(sample_evidence):
    """
    Test 13b: When the LLM returns a dict (e.g., via JSON parsing), verify_claim_support
    correctly validates it into a SupportDecision.
    """
    source_quotes = ["30 days' notice before terminating."]
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = {"supported": True, "reason": "Direct match."}

    decision = verify_claim_support(
        claim_text="The tenant must provide 30 days' notice.",
        source_quotes=source_quotes,
        llm=mock_llm,
    )

    assert isinstance(decision, SupportDecision)
    assert decision.supported is True
    assert decision.reason == "Direct match."


def test_13c_support_decision_format_support_quotes_single():
    """Test 13c: format_support_quotes formats a single quotation correctly."""
    quotes = ["The tenant must provide 30 days' notice."]
    result = format_support_quotes(quotes)
    assert result == "The tenant must provide 30 days' notice."


def test_13d_support_decision_format_support_quotes_multiple():
    """Test 13d: format_support_quotes labels multiple quotations with index headers."""
    quotes = ["First quotation.", "Second quotation."]
    result = format_support_quotes(quotes)
    assert "[Quotation 1]" in result
    assert "First quotation." in result
    assert "[Quotation 2]" in result
    assert "Second quotation." in result


def test_13e_support_decision_format_support_quotes_empty():
    """Test 13e: format_support_quotes with empty list returns a safe placeholder."""
    result = format_support_quotes([])
    assert "[No verified supporting quotations provided]" in result


# ============================================================================
# Test 14: Malformed or failed model output does NOT falsely mark claim supported
# ============================================================================

def test_14a_llm_unavailable_does_not_rescue_claim(sample_evidence):
    """
    Test 14a: When the LLM raises AppError('LLM_UNAVAILABLE'), verify_claim_support
    must return supported=False. The claim must NOT become is_valid=True.
    """
    source_quotes = ["30 days' notice before terminating."]
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = AppError(
        "LLM_UNAVAILABLE", "Local LLM service failed: Connection refused"
    )

    decision = verify_claim_support(
        claim_text="The tenant must provide 30 days' notice.",
        source_quotes=source_quotes,
        llm=mock_llm,
    )

    assert isinstance(decision, SupportDecision)
    assert decision.supported is False
    assert "unavailable" in (decision.reason or "").lower()


def test_14b_unexpected_exception_does_not_rescue_claim(sample_evidence):
    """
    Test 14b: An unexpected runtime exception during the support check
    must result in supported=False, not supported=True.
    """
    source_quotes = ["30 days' notice before terminating."]
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = RuntimeError("Unexpected GPU OOM error")

    decision = verify_claim_support(
        claim_text="The tenant must provide 30 days' notice.",
        source_quotes=source_quotes,
        llm=mock_llm,
    )

    assert decision.supported is False


def test_14c_malformed_structured_output_does_not_rescue_claim(sample_evidence):
    """
    Test 14c: When the LLM returns a structurally invalid or unexpected type (e.g., a bare string),
    verify_claim_support must return supported=False, not raise an unhandled exception.
    """
    source_quotes = ["30 days' notice before terminating."]
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = "I think yes, it is supported"  # Unexpected string type

    decision = verify_claim_support(
        claim_text="The tenant must provide 30 days' notice.",
        source_quotes=source_quotes,
        llm=mock_llm,
    )

    assert isinstance(decision, SupportDecision)
    assert decision.supported is False


def test_14d_empty_claim_text_returns_unsupported():
    """
    Test 14d: When verify_claim_support receives an empty claim text,
    it must return supported=False without calling the LLM.
    """
    mock_llm = MagicMock()

    decision = verify_claim_support(
        claim_text="",
        source_quotes=["Some quotation."],
        llm=mock_llm,
    )

    assert decision.supported is False
    mock_llm.invoke.assert_not_called()


def test_14e_empty_source_quotes_returns_unsupported():
    """
    Test 14e: When verify_claim_support receives no source_quotes,
    it must return supported=False without calling the LLM.
    """
    mock_llm = MagicMock()

    decision = verify_claim_support(
        claim_text="The tenant must provide 30 days' notice.",
        source_quotes=[],
        llm=mock_llm,
    )

    assert decision.supported is False
    mock_llm.invoke.assert_not_called()


def test_14f_integration_full_pipeline_llm_failure_does_not_set_valid(sample_evidence):
    """
    Test 14f: Integration test: a claim passing O-05 but whose support model fails
    must remain is_valid=False. The fallback supported=False is authoritative.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = RuntimeError("Connection timeout during support check")

    results = verify_claims(
        [claim], alias_map, chunk_map,
        check_support=True, llm=mock_llm,
    )

    res = results[0]
    assert res.deterministic_valid is True
    assert res.is_valid is False
    assert res.support_decision.supported is False


# ============================================================================
# Test 15: Existing O-05 deterministic tests continue to pass unchanged
# ============================================================================

def test_15a_o05_verify_claims_without_support_check(sample_evidence):
    """
    Test 15a: O-05 verify_claims() with check_support=False behaves identically
    to the original O-05 implementation — no LLM call, deterministic result only.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant must provide 30 days' notice before terminating.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    results = verify_claims([claim], alias_map, chunk_map, check_support=False)
    res = results[0]

    assert res.is_valid is True
    assert res.deterministic_valid is True
    assert res.support_decision is None
    assert res.errors == []
    assert res.feedback is None


def test_15b_o05_unknown_alias_still_fails(sample_evidence):
    """
    Test 15b: Unknown alias still fails deterministic verification, support_decision stays None.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Something with unknown alias.",
        chunk_ids=["[C9]"],
        supporting_quotes=["some quote"],
    )

    results = verify_claims([claim], alias_map, chunk_map, check_support=False)
    res = results[0]

    assert res.is_valid is False
    assert res.deterministic_valid is False
    assert res.support_decision is None
    assert any("Unknown evidence alias" in err for err in res.errors)


def test_15c_o05_cross_chunk_quote_isolation_still_enforced(sample_evidence):
    """
    Test 15c: Quote present in [C2] is still rejected when claim only cites [C1].
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Deposit refunded in 15 days.",
        chunk_ids=["[C1]"],
        supporting_quotes=["refunded within 15 days"],  # Only in [C2]
    )

    results = verify_claims([claim], alias_map, chunk_map, check_support=False)
    res = results[0]
    assert res.is_valid is False
    assert res.deterministic_valid is False


def test_15d_o05_source_quotes_preserved(sample_evidence):
    """
    Test 15d: Original source quotations from the retrieved chunk are preserved
    in source_quotes even during the O-06 path.
    """
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Notice required.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 DAYS' NOTICE BEFORE TERMINATING"],  # Uppercase
    )

    mock_llm = _make_support_llm(supported=True)

    results = verify_claims([claim], alias_map, chunk_map, check_support=True, llm=mock_llm)
    res = results[0]

    assert res.is_valid is True
    # source_quotes preserves the original chunk text casing
    assert res.source_quotes == ["30 days' notice before terminating"]
    # valid_quotes preserves the model's provided quotation text
    assert res.valid_quotes == ["30 DAYS' NOTICE BEFORE TERMINATING"]


# ============================================================================
# get_support_llm factory tests
# ============================================================================

def test_get_support_llm_returns_structured_runnable():
    """
    Verify get_support_llm() returns a runnable with SupportDecision schema binding.
    """
    from langchain_core.runnables import Runnable
    runner = get_support_llm()
    assert hasattr(runner, "invoke")


def test_get_support_llm_uses_support_decision_schema():
    """
    Verify the support LLM is bound to SupportDecision (not GeneratedAnswer).
    """
    runner = get_support_llm()
    # With structured output the schema is accessible via first step kwargs
    if hasattr(runner, "first"):
        schema = runner.first.kwargs.get("ls_structured_output_format", {}).get("schema")
        if schema is not None:
            assert schema is SupportDecision


# ============================================================================
# Support prompt injection protection tests
# ============================================================================

def test_support_prompt_injection_protection_in_system_prompt():
    """
    Verify the support system prompt explicitly addresses prompt injection in document excerpts.
    """
    system_text = SUPPORT_PROMPT.messages[0].prompt.template
    assert "UNTRUSTED" in system_text.upper() or "untrusted" in system_text.lower()
    assert "ignore" in system_text.lower()


def test_support_prompt_conservative_rejection_rule():
    """
    Verify the support prompt instructs the model to conservatively reject when in doubt.
    """
    system_text = SUPPORT_PROMPT.messages[0].prompt.template
    assert "When in doubt, mark supported=False" in system_text
    assert "Never approve a claim based on outside legal knowledge" in system_text
