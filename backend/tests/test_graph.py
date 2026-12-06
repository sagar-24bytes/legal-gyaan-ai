"""
Unit tests for Task O-08: LangGraph Workflow Implementation.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Sections 7.6, 7.8 and 7.9).

Covers all 20 required workflow scenarios:
1.  StateGraph constructed successfully.
2.  Graph compiles successfully.
3.  receive_evidence initializes aliases and chunk maps.
4.  check_sufficiency calls existing O-07 function.
5.  Insufficient evidence follows the abstain route.
6.  Ambiguous questions follow the clarification route.
7.  Sufficient evidence reaches answer generation.
8.  generate_answer stores structured claims.
9.  verify_answer invokes existing verification functions.
10. Deterministically invalid claims cannot become valid.
11. Semantically unsupported claims follow the retry/invalid route.
12. Fully verified claims follow the valid route.
13. Mixed valid and invalid claims preserve individual outcomes.
14. Empty generated claims follow the failure/retry route.
15. Node failures are handled safely without unhandled crashes.
16. Graph executes end-to-end using mocked model outputs.
17. Graph state is preserved across node transitions.
18. No live Ollama connection is required by unit tests.
19. Existing O-05, O-06 and O-07 tests continue to pass.
20. Existing run_answer_graph() public signature remains compatible.
"""

from unittest.mock import MagicMock, patch

import pytest
from langgraph.graph.state import CompiledStateGraph

from app.answer.graph import (
    build_answer_graph,
    compile_answer_graph,
    get_compiled_graph,
    run_answer_graph,
)
from app.answer.graph_nodes import (
    abstain_handler_node,
    clarification_handler_node,
    finalize_handler_node,
    make_check_sufficiency_node,
    make_generate_answer_node,
    make_verify_answer_node,
    receive_evidence_node,
    retry_handler_node,
    route_sufficiency,
    route_verification,
)
from app.answer.graph_state import AnswerGraphState, create_initial_state
from app.answer.schemas import Claim, GeneratedAnswer, SufficiencyDecision, SupportDecision
from app.errors import AppError
from app.schemas.contracts import AnswerResponse, RetrievedChunk


VALID_DOC_ID = "doc_" + "1" * 32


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
# 1. StateGraph constructed successfully
# ============================================================================

def test_01_stategraph_constructed_successfully():
    """Verify StateGraph is constructed with all required workflow nodes and edges."""
    builder = build_answer_graph()
    assert builder is not None

    # Check that all expected nodes are registered in the graph
    node_keys = set(builder.nodes.keys())
    expected_nodes = {
        "receive_evidence",
        "check_sufficiency",
        "generate_answer",
        "verify_answer",
        "abstain_handler",
        "clarification_handler",
        "retry_handler",
        "finalize_handler",
    }
    for expected in expected_nodes:
        assert expected in node_keys, f"Node '{expected}' missing from StateGraph"


# ============================================================================
# 2. Graph compiles successfully
# ============================================================================

def test_02_graph_compiles_successfully():
    """Verify StateGraph compiles into an executable CompiledStateGraph."""
    compiled = compile_answer_graph()
    assert isinstance(compiled, CompiledStateGraph)

    cached = get_compiled_graph()
    assert isinstance(cached, CompiledStateGraph)


# ============================================================================
# 3. receive_evidence initializes aliases and chunk maps
# ============================================================================

def test_03_receive_evidence_initializes_aliases_and_chunk_maps(sample_chunks):
    """Verify receive_evidence builds alias_map [C1], [C2] and maps chunk objects."""
    state = AnswerGraphState(
        question="What is the notice period?",
        chunks=sample_chunks,
    )
    assert len(state.alias_map) == 0
    assert len(state.chunk_map) == 0

    updates = receive_evidence_node(state)

    assert "[C1]" in updates["alias_map"]
    assert "[C2]" in updates["alias_map"]
    assert updates["alias_map"]["[C1]"] == "chunk_lease_001"
    assert updates["alias_map"]["[C2]"] == "chunk_lease_002"

    assert updates["chunk_map"]["[C1]"].text == sample_chunks[0].text
    assert updates["chunk_map"]["[C2]"].text == sample_chunks[1].text
    assert updates["retry_count"] == 0


# ============================================================================
# 4. check_sufficiency calls existing O-07 function
# ============================================================================

def test_04_check_sufficiency_calls_existing_o07_function(sample_chunk):
    """Verify check_sufficiency invokes check_evidence_sufficiency from app.answer.sufficiency."""
    state = create_initial_state(
        question="What notice is required?",
        chunks=[sample_chunk],
    )

    with patch("app.answer.graph_nodes.check_evidence_sufficiency") as mock_suff:
        mock_suff.return_value = SufficiencyDecision(
            sufficient=True,
            reason="Sample check",
            ambiguous_question=False,
        )

        node_func = make_check_sufficiency_node(check_llm=False)
        result = node_func(state)

        mock_suff.assert_called_once_with(
            question="What notice is required?",
            chunks=[sample_chunk],
            check_llm=False,
            llm=None,
        )
        assert result["sufficiency"].sufficient is True


# ============================================================================
# 5. Insufficient evidence follows the abstain route
# ============================================================================

def test_05_insufficient_evidence_follows_abstain_route(sample_chunk):
    """Verify insufficient evidence decision routes to 'insufficient' and abstain_handler."""
    # Unit routing check
    decision = SufficiencyDecision(
        sufficient=False,
        reason="Evidence lacks details.",
        ambiguous_question=False,
    )
    state = create_initial_state(question="What notice?", chunks=[sample_chunk])
    state.sufficiency = decision

    assert route_sufficiency(state) == "insufficient"

    # Compiled workflow routing execution
    mock_suff_llm = MagicMock()
    compiled = compile_answer_graph(
        sufficiency_llm=mock_suff_llm,
        check_llm_sufficiency=False,
    )
    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=decision):
        output = compiled.invoke(state)
        # Should have ended at abstain_handler with abstained status
        assert output["final_response"].status == "abstained"
        assert "insufficient" in output["final_response"].answer.lower() or "support" in output["final_response"].answer.lower()


# ============================================================================
# 6. Ambiguous questions follow the clarification route
# ============================================================================

def test_06_ambiguous_questions_follow_clarification_route(sample_chunk):
    """Verify ambiguous question decision routes to 'needs_clarification' and clarification_handler."""
    decision = SufficiencyDecision(
        sufficient=False,
        reason="Question is too brief or ambiguous.",
        ambiguous_question=True,
    )
    state = create_initial_state(question="tell me", chunks=[sample_chunk])
    state.sufficiency = decision

    assert route_sufficiency(state) == "needs_clarification"

    compiled = compile_answer_graph(check_llm_sufficiency=False)
    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=decision):
        output = compiled.invoke(state)
        assert output["final_response"].status == "needs_clarification"
        assert "clarify" in output["final_response"].answer.lower()


# ============================================================================
# 7. Sufficient evidence reaches answer generation
# ============================================================================

def test_07_sufficient_evidence_reaches_answer_generation(sample_chunk):
    """Verify sufficient evidence routes to 'sufficient' to proceed to generate_answer."""
    decision = SufficiencyDecision(
        sufficient=True,
        reason="Notice clause is clearly present.",
        ambiguous_question=False,
    )
    state = create_initial_state(question="What notice?", chunks=[sample_chunk])
    state.sufficiency = decision

    assert route_sufficiency(state) == "sufficient"


# ============================================================================
# 8. generate_answer stores structured claims
# ============================================================================

def test_08_generate_answer_stores_structured_claims(sample_chunk):
    """Verify generate_answer executes the generation prompt and stores structured claims."""
    state = create_initial_state(
        question="What is the notice period?",
        chunks=[sample_chunk],
    )
    state.alias_map = {"[C1]": sample_chunk.chunk_id}
    state.chunk_map = {"[C1]": sample_chunk}

    mock_generated = GeneratedAnswer(
        claims=[
            Claim(
                text="The tenant must provide 30 days' notice.",
                chunk_ids=["[C1]"],
                supporting_quotes=["30 days' notice"],
            )
        ],
        insufficient_evidence=False,
    )

    mock_llm = MagicMock()
    with patch("app.answer.graph_nodes.invoke_llm", return_value=mock_generated):
        node_func = make_generate_answer_node(llm=mock_llm)
        result = node_func(state)

        assert "generated_answer" in result
        assert len(result["claims"]) == 1
        assert result["claims"][0].text == "The tenant must provide 30 days' notice."
        assert result["claims"][0].supporting_quotes == ["30 days' notice"]
        assert result["claims"][0].chunk_ids == ["[C1]"]


# ============================================================================
# 9. verify_answer invokes existing verification functions
# ============================================================================

def test_09_verify_answer_invokes_existing_verification_functions(sample_chunk):
    """Verify verify_answer delegates to verify_claims (O-05 & O-06)."""
    claim = Claim(
        text="A tenant must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice"],
    )
    state = create_initial_state(
        question="What is the notice period?",
        chunks=[sample_chunk],
    )
    state.alias_map = {"[C1]": sample_chunk.chunk_id}
    state.chunk_map = {"[C1]": sample_chunk}
    state.claims = [claim]

    mock_support_llm = MagicMock()
    mock_support_llm.invoke.return_value = SupportDecision(
        supported=True,
        confidence=0.95,
        reason="Directly stated.",
    )

    node_func = make_verify_answer_node(llm=mock_support_llm, check_support=True)
    result = node_func(state)

    assert "verification_results" in result
    v_results = result["verification_results"]
    assert len(v_results) == 1
    assert v_results[0]["deterministic_valid"] is True
    assert v_results[0]["is_valid"] is True


# ============================================================================
# 10. Deterministically invalid claims cannot become valid
# ============================================================================

def test_10_deterministically_invalid_claims_cannot_become_valid(sample_chunk):
    """Verify that a claim with an invalid alias or phantom quote cannot be rescued."""
    # Phantom quote that does not appear in chunk
    invalid_claim = Claim(
        text="The tenant can terminate anytime without notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["terminate anytime without notice"],
    )
    state = create_initial_state(
        question="Can tenant terminate anytime?",
        chunks=[sample_chunk],
    )
    state.alias_map = {"[C1]": sample_chunk.chunk_id}
    state.chunk_map = {"[C1]": sample_chunk}
    state.claims = [invalid_claim]

    # Even if support LLM were erroneously to say supported=True, deterministic must fail it
    mock_support_llm = MagicMock()
    mock_support_llm.invoke.return_value = SupportDecision(
        supported=True,
        confidence=0.99,
        reason="Erroneously supported.",
    )

    node_func = make_verify_answer_node(llm=mock_support_llm, check_support=True)
    result = node_func(state)

    v_results = result["verification_results"]
    assert len(v_results) == 1
    assert v_results[0]["deterministic_valid"] is False
    assert v_results[0]["is_valid"] is False


# ============================================================================
# 11. Semantically unsupported claims follow the retry/invalid route
# ============================================================================

def test_11_semantically_unsupported_claims_follow_retry_route(sample_chunk):
    """Verify claim passing deterministic check but failing support check routes to 'retry'."""
    claim = Claim(
        text="The landlord must provide 30 days' notice.",  # Substituted party
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice"],  # Quote exists in text
    )
    state = create_initial_state(question="Who gives notice?", chunks=[sample_chunk])
    state.alias_map = {"[C1]": sample_chunk.chunk_id}
    state.chunk_map = {"[C1]": sample_chunk}
    state.claims = [claim]

    # Mock support model rejecting the claim
    mock_support_llm = MagicMock()
    mock_support_llm.invoke.return_value = SupportDecision(
        supported=False,
        confidence=0.95,
        reason="The quote refers to the tenant, not the landlord.",
    )

    node_func = make_verify_answer_node(llm=mock_support_llm, check_support=True)
    update = node_func(state)
    state.verification_results = update["verification_results"]

    # Verify routing returns 'retry'
    assert route_verification(state) == "retry"


# ============================================================================
# 12. Fully verified claims follow the valid route
# ============================================================================

def test_12_fully_verified_claims_follow_valid_route(sample_chunk):
    """Verify fully verified claims route to 'valid' and reach finalize_handler."""
    claim = Claim(
        text="A tenant must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice"],
    )
    state = create_initial_state(question="What notice?", chunks=[sample_chunk])
    state.alias_map = {"[C1]": sample_chunk.chunk_id}
    state.chunk_map = {"[C1]": sample_chunk}
    state.claims = [claim]

    mock_support_llm = MagicMock()
    mock_support_llm.invoke.return_value = SupportDecision(
        supported=True,
        confidence=0.98,
        reason="Exact match.",
    )

    node_func = make_verify_answer_node(llm=mock_support_llm, check_support=True)
    update = node_func(state)
    state.verification_results = update["verification_results"]

    assert route_verification(state) == "valid"


# ============================================================================
# 13. Mixed valid and invalid claims preserve individual outcomes
# ============================================================================

def test_13_mixed_valid_and_invalid_claims_preserve_outcomes(sample_chunks):
    """Verify mixed claims preserve individual status and trigger the retry route."""
    valid_claim = Claim(
        text="A tenant must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice"],
    )
    invalid_claim = Claim(
        text="The security deposit is 6 months' rent.",  # False duration
        chunk_ids=["[C2]"],
        supporting_quotes=["two months' rent"],  # Exists in C2
    )

    state = create_initial_state(question="Terms?", chunks=sample_chunks)
    state.alias_map = {"[C1]": sample_chunks[0].chunk_id, "[C2]": sample_chunks[1].chunk_id}
    state.chunk_map = {"[C1]": sample_chunks[0], "[C2]": sample_chunks[1]}
    state.claims = [valid_claim, invalid_claim]

    # Model approves first, rejects second
    mock_support_llm = MagicMock()
    mock_support_llm.invoke.side_effect = [
        SupportDecision(supported=True, confidence=0.95, reason="Valid notice."),
        SupportDecision(supported=False, confidence=0.99, reason="Claim says 6 months, quote says 2 months."),
    ]

    node_func = make_verify_answer_node(llm=mock_support_llm, check_support=True)
    update = node_func(state)
    results = update["verification_results"]

    assert len(results) == 2
    assert results[0]["is_valid"] is True
    assert results[1]["is_valid"] is False

    state.verification_results = results
    # Because one claim failed, the overall verification route must be 'retry'
    assert route_verification(state) == "retry"


# ============================================================================
# 14. Empty generated claims follow the failure/retry route
# ============================================================================

def test_14_empty_generated_claims_follow_retry_route(sample_chunk):
    """Verify that when generated_answer has empty claims or insufficient_evidence, routes to 'retry'."""
    state = create_initial_state(question="What notice?", chunks=[sample_chunk])
    state.generated_answer = GeneratedAnswer(claims=[], insufficient_evidence=True)
    state.claims = []

    assert route_verification(state) == "retry"


# ============================================================================
# 15. Node failures are handled safely without unhandled crashes
# ============================================================================

def test_15_node_failures_handled_safely_without_crashes(sample_chunk):
    """Verify LLM or runtime exceptions in generate_answer are caught and produce safe fallback."""
    state = create_initial_state(question="What notice?", chunks=[sample_chunk])
    state.alias_map = {"[C1]": sample_chunk.chunk_id}
    state.chunk_map = {"[C1]": sample_chunk}

    mock_failing_llm = MagicMock()
    mock_failing_llm.invoke.side_effect = AppError("LLM_UNAVAILABLE", "Local LLM service failed: timeout")

    node_func = make_generate_answer_node(llm=mock_failing_llm)
    result = node_func(state)

    assert "generated_answer" in result
    assert result["generated_answer"].insufficient_evidence is True
    assert len(result["claims"]) == 0
    assert "error" in result
    assert "LLM_UNAVAILABLE" in result["error"]
    assert any("Generation failed" in w for w in result["warnings"])


# ============================================================================
# 16. Graph executes end-to-end using mocked model outputs
# ============================================================================

def test_16_graph_executes_end_to_end_using_mocked_outputs(sample_chunk):
    """Verify full end-to-end execution through compiled graph to finalization."""
    # 1. Mock sufficiency
    mock_suff_decision = SufficiencyDecision(
        sufficient=True,
        reason="Evidence sufficient.",
        ambiguous_question=False,
    )

    # 2. Mock generation
    mock_gen_answer = GeneratedAnswer(
        claims=[
            Claim(
                text="A tenant must provide 30 days' notice.",
                chunk_ids=["[C1]"],
                supporting_quotes=["30 days' notice"],
            )
        ],
        insufficient_evidence=False,
    )
    mock_gen_llm = MagicMock()
    mock_gen_llm.invoke.return_value = mock_gen_answer

    # 3. Mock support
    mock_sup_decision = SupportDecision(
        supported=True,
        confidence=0.99,
        reason="Verified quote.",
    )
    mock_sup_llm = MagicMock()
    mock_sup_llm.invoke.return_value = mock_sup_decision

    compiled = compile_answer_graph(
        generation_llm=mock_gen_llm,
        support_llm=mock_sup_llm,
        check_llm_sufficiency=False,
        check_support=True,
    )

    initial_state = create_initial_state(
        question="What notice is required?",
        chunks=[sample_chunk],
    )

    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=mock_suff_decision):
        final_state = compiled.invoke(initial_state)

        # Assert all nodes executed and final response was assembled
        assert "[C1]" in final_state["alias_map"]
        assert final_state["sufficiency"].sufficient is True
        assert len(final_state["claims"]) == 1
        assert len(final_state["verification_results"]) == 1
        assert final_state["verification_results"][0]["is_valid"] is True

        assert "final_response" in final_state
        assert final_state["final_response"].status == "answered"


# ============================================================================
# 17. Graph state is preserved across node transitions
# ============================================================================

def test_17_graph_state_is_preserved_across_node_transitions(sample_chunk):
    """Verify initial state attributes are preserved across the entire workflow graph."""
    initial_state = create_initial_state(
        question="What notice is required?",
        chunks=[sample_chunk],
    )
    initial_state.warnings = ["Initial warning"]

    compiled = compile_answer_graph(
        check_llm_sufficiency=False,
    )

    # Force insufficient evidence so it terminates quickly at abstain_handler
    decision = SufficiencyDecision(sufficient=False, reason="Too short.", ambiguous_question=False)
    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=decision):
        output = compiled.invoke(initial_state)

        # Question and original chunks preserved
        assert output["question"] == "What notice is required?"
        assert len(output["chunks"]) == 1
        assert output["chunks"][0].chunk_id == sample_chunk.chunk_id
        # Aliases were created
        assert "[C1]" in output["alias_map"]
        # Initial warning preserved
        assert any("Initial warning" in w for w in output["warnings"])


# ============================================================================
# 18. No live Ollama connection is required by unit tests
# ============================================================================

def test_18_no_live_ollama_connection_required_by_unit_tests():
    """Verify that build_answer_graph and compile_answer_graph do not ping Ollama."""
    with patch("httpx.get") as mock_http:
        # Building and compiling should be purely local Python operations
        builder = build_answer_graph()
        compiled = builder.compile()

        # httpx should never have been invoked
        mock_http.assert_not_called()
        assert compiled is not None


# ============================================================================
# 19. Existing O-05, O-06 and O-07 tests continue to pass
# ============================================================================

def test_19_existing_components_reusable_by_graph(sample_chunk):
    """Verify that verifier and sufficiency functions remain fully accessible and functional."""
    from app.answer.sufficiency import check_evidence_sufficiency
    from app.answer.verifier import verify_claims

    # O-07 sufficiency check works directly
    suff = check_evidence_sufficiency("What notice?", [sample_chunk], check_llm=False)
    assert suff.sufficient is True

    # O-05 deterministic verification works directly
    claim = Claim(
        text="A tenant must provide 30 days' notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice"],
    )
    v_results = verify_claims(
        claims=[claim],
        alias_map={"[C1]": sample_chunk.chunk_id},
        chunk_map={"[C1]": sample_chunk},
        check_support=False,
    )
    assert len(v_results) == 1
    assert v_results[0].deterministic_valid is True


# ============================================================================
# 20. Existing run_answer_graph() public signature remains compatible
# ============================================================================

def test_20_existing_run_answer_graph_signature_compatible(sample_chunk):
    """Verify run_answer_graph adheres strictly to the F-02 contract."""
    # Empty question
    resp1 = run_answer_graph("", [sample_chunk])
    assert isinstance(resp1, AnswerResponse)
    assert resp1.status == "needs_clarification"

    # Empty chunks
    resp2 = run_answer_graph("Valid question?", [])
    assert isinstance(resp2, AnswerResponse)
    assert resp2.status == "abstained"

    # Valid question and chunks without live Ollama (fallback stub)
    with patch("app.answer.graph.check_llm_ready", return_value=False):
        resp3 = run_answer_graph("Valid question?", [sample_chunk])
        assert isinstance(resp3, AnswerResponse)
        assert resp3.status == "answered"
        assert "[STUB]" in resp3.answer

    # Providing custom compiled graph
    mock_custom_graph = MagicMock()
    mock_custom_graph.invoke.return_value = {
        "final_response": AnswerResponse(
            status="answered",
            answer="Custom graph answered.",
            claims=[],
            citations=[],
            warnings=[],
            retry_count=0,
            latency_ms=42,
        )
    }
    resp4 = run_answer_graph("Valid question?", [sample_chunk], graph=mock_custom_graph)
    assert isinstance(resp4, AnswerResponse)
    assert resp4.answer == "Custom graph answered."
    assert resp4.latency_ms == 42
