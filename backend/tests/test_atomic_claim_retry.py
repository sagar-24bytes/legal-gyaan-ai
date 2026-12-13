"""
Regression tests for S-34: Atomic claim generation, contiguous verbatim quotes,
and retry decomposition across multi-chunk table evidence.

Uses the real deterministic verifier (`verify_claims`) and real LangGraph
`build_answer_graph()` workflow without weakening verification.
"""

from typing import Any

from langchain_core.runnables import RunnableLambda

from app.answer.graph import build_answer_graph
from app.answer.graph_nodes import (
    construct_retry_feedback,
    make_verify_answer_node,
    normalize_claims_for_verification,
)
from app.answer.graph_state import create_initial_state
from app.answer.schemas import Claim, GeneratedAnswer, SufficiencyDecision, SupportDecision
from app.answer.verifier import verify_claims
from app.schemas.contracts import RetrievedChunk

DOC_ID = "doc_" + "a" * 32


def _make_table_chunks() -> list[RetrievedChunk]:
    """Create two chunks containing table rows separated by explanatory sentences."""
    chunk_c1 = RetrievedChunk(
        chunk_id="hash_chunk_0001",
        document_id=DOC_ID,
        chunk_index=1,
        text=(
            "Section 1.2 Domains and weights\n"
            "1. Domain One: Data Preparation\n"
            "28%\n"
            "Collect, store, clean, transform, label, and secure input data.\n"
            "2. Domain Two: Model Development\n"
            "24%\n"
            "Select, train, tune, and evaluate models.\n"
            "3. Domain Three: Deployment and Orchestration\n"
            "24%"
        ),
        source_type="pdf",
        source_name="study_guide.pdf",
        page=3,
    )
    chunk_c2 = RetrievedChunk(
        chunk_id="hash_chunk_0002",
        document_id=DOC_ID,
        chunk_index=2,
        text=(
            "3. Domain Three: Deployment and Orchestration\n"
            "24%\n"
            "Put models and applications into service and automate their lifecycle.\n"
            "4. Domain Four: Operations, Monitoring and Security\n"
            "24%\n"
            "Observe quality and reliability, control security, and manage cost."
        ),
        source_type="pdf",
        source_name="study_guide.pdf",
        page=3,
    )
    return [chunk_c1, chunk_c2]


def test_deterministic_verifier_rejects_cross_chunk_and_noncontiguous_quotes():
    """Compound quotes skipping intermediate text or spanning chunks must be rejected."""
    chunks = _make_table_chunks()
    alias_map = {"[C1]": chunks[0].chunk_id, "[C2]": chunks[1].chunk_id}
    chunk_map = {"[C1]": chunks[0], "[C2]": chunks[1]}

    compound_claims = [
        Claim(
            text="The four domains are Data Preparation (28%), Model Development (24%), Deployment (24%), and Operations (24%).",
            chunk_ids=["[C1]"],
            supporting_quotes=[
                "1. Domain One: Data Preparation\n28%\n"
                "2. Domain Two: Model Development\n24%\n"
                "3. Domain Three: Deployment and Orchestration\n24%\n"
                "4. Domain Four: Operations, Monitoring and Security\n24%"
            ],
        )
    ]

    results = verify_claims(
        claims=compound_claims,
        alias_map=alias_map,
        chunk_map=chunk_map,
        check_support=False,
    )
    assert len(results) == 1
    assert results[0].is_valid is False
    assert len(results[0].invalid_quotes) == 1


def test_deterministic_verifier_accepts_atomic_per_row_claims_across_chunks():
    """Separate atomic claims with exact contiguous single-chunk quotes pass verification."""
    chunks = _make_table_chunks()
    alias_map = {"[C1]": chunks[0].chunk_id, "[C2]": chunks[1].chunk_id}
    chunk_map = {"[C1]": chunks[0], "[C2]": chunks[1]}

    atomic_claims = [
        Claim(
            text="Domain One: Data Preparation has an approximate weight of 28%.",
            chunk_ids=["[C1]"],
            supporting_quotes=["1. Domain One: Data Preparation\n28%"],
        ),
        Claim(
            text="Domain Two: Model Development has an approximate weight of 24%.",
            chunk_ids=["[C1]"],
            supporting_quotes=["2. Domain Two: Model Development\n24%"],
        ),
        Claim(
            text="Domain Three: Deployment and Orchestration has an approximate weight of 24%.",
            chunk_ids=["[C1]"],
            supporting_quotes=["3. Domain Three: Deployment and Orchestration\n24%"],
        ),
        Claim(
            text="Domain Four: Operations, Monitoring and Security has an approximate weight of 24%.",
            chunk_ids=["[C2]"],
            supporting_quotes=["4. Domain Four: Operations, Monitoring and Security\n24%"],
        ),
    ]

    results = verify_claims(
        claims=atomic_claims,
        alias_map=alias_map,
        chunk_map=chunk_map,
        check_support=False,
    )
    assert len(results) == 4
    assert all(r.is_valid for r in results)


def test_graph_retry_decomposes_compound_claim_into_atomic_verified_claims():
    """
    When Pass 1 fails deterministic verification with a compound non-contiguous quote,
    Pass 2 decomposes into atomic per-row claims across [C1] and [C2] and succeeds.
    """
    chunks = _make_table_chunks()
    calls: list[Any] = []

    def _fake_generation(prompt_input: Any) -> GeneratedAnswer:
        calls.append(prompt_input)
        if len(calls) == 1:
            return GeneratedAnswer(
                insufficient_evidence=False,
                claims=[
                    Claim(
                        text="All four domains are listed with weights 28%, 24%, 24%, 24%.",
                        chunk_ids=["[C1]"],
                        supporting_quotes=[
                            "1. Domain One: Data Preparation 28%\n"
                            "2. Domain Two: Model Development 24%\n"
                            "3. Domain Three: Deployment and Orchestration 24%\n"
                            "4. Domain Four: Operations, Monitoring and Security 24%"
                        ],
                    )
                ],
            )
        return GeneratedAnswer(
            insufficient_evidence=False,
            claims=[
                Claim(
                    text="Domain One: Data Preparation has a weight of 28%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["1. Domain One: Data Preparation\n28%"],
                ),
                Claim(
                    text="Domain Two: Model Development has a weight of 24%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["2. Domain Two: Model Development\n24%"],
                ),
                Claim(
                    text="Domain Three: Deployment and Orchestration has a weight of 24%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["3. Domain Three: Deployment and Orchestration\n24%"],
                ),
                Claim(
                    text="Domain Four: Operations, Monitoring and Security has a weight of 24%.",
                    chunk_ids=["[C2]"],
                    supporting_quotes=["4. Domain Four: Operations, Monitoring and Security\n24%"],
                ),
            ],
        )

    sufficiency_llm = RunnableLambda(
        lambda _: SufficiencyDecision(
            sufficient=True,
            ambiguous_question=False,
            reason="Chunks contain all four domains and weights.",
        )
    )
    generation_llm = RunnableLambda(_fake_generation)

    graph = build_answer_graph(
        generation_llm=generation_llm,
        sufficiency_llm=sufficiency_llm,
        check_llm_sufficiency=True,
        check_support=False,
    ).compile()

    final_state = graph.invoke(
        create_initial_state(
            question="What are the four domains and their weights?",
            chunks=chunks,
        )
    )
    response = final_state["final_response"]
    assert response.status == "answered"
    assert response.retry_count == 1
    assert len(response.claims) == 4
    assert len(response.citations) == 4
    assert len(final_state["failed_claims"]) == 1
    assert any("revision retry" in w.lower() for w in response.warnings)
    cited_chunk_ids = {c.chunk_id for c in response.citations}
    assert cited_chunk_ids == {"hash_chunk_0001", "hash_chunk_0002"}
    assert all(c.page == 3 for c in response.citations)


def _strict_support_evaluator(prompt_input: Any) -> SupportDecision:
    """Deterministic semantic-support check verifying percentage and scope alignment."""
    text = prompt_input[1].content if isinstance(prompt_input, list) and len(prompt_input) > 1 else str(prompt_input)
    claim_part = text.split("<claim>")[1].split("</claim>")[0] if "<claim>" in text else text.partition("<verified_supporting_quotations>")[0]
    quote_part = (
        text.split("<verified_supporting_quotations>")[1].split("</verified_supporting_quotations>")[0]
        if "<verified_supporting_quotations>" in text
        else text
    )
    # Reject if claim mentions a percentage not present in the quote
    for pct in ("28%", "24%"):
        if pct in claim_part and pct not in quote_part:
            return SupportDecision(
                supported=False,
                reason=f"Quotation does not include claimed weight {pct}.",
            )
    # Reject overbroad phrasing claiming all four domains from a single-row quote
    if "the four domains" in claim_part.lower() and "4." not in quote_part:
        return SupportDecision(
            supported=False,
            reason="Quotation only covers a single domain, not all four domains.",
        )
    return SupportDecision(supported=True, reason="Quotation directly supports the claim.")


def test_wrong_chunk_alias_fails_deterministic_verification():
    """A claim citing [C1] for a row that only exists in [C2] must fail deterministic verification."""
    chunks = _make_table_chunks()
    alias_map = {"[C1]": chunks[0].chunk_id, "[C2]": chunks[1].chunk_id}
    chunk_map = {"[C1]": chunks[0], "[C2]": chunks[1]}

    wrong_alias_claim = Claim(
        text="The fourth domain is Domain Four: Operations, Monitoring and Security, with a weight of 24%.",
        chunk_ids=["[C1]"],
        supporting_quotes=["4. Domain Four: Operations, Monitoring and Security\n24%"],
    )
    results = verify_claims(
        claims=[wrong_alias_claim],
        alias_map=alias_map,
        chunk_map=chunk_map,
        check_support=False,
    )
    assert len(results) == 1
    assert results[0].is_valid is False
    assert len(results[0].invalid_quotes) == 1


def test_quote_missing_claimed_percentage_fails_semantic_support():
    """A claim stating a domain and percentage whose quote omits the percentage must fail support."""
    chunks = _make_table_chunks()
    alias_map = {"[C1]": chunks[0].chunk_id, "[C2]": chunks[1].chunk_id}
    chunk_map = {"[C1]": chunks[0], "[C2]": chunks[1]}

    incomplete_quote_claim = Claim(
        text="The first domain is Domain One: Data Preparation, with a weight of 28%.",
        chunk_ids=["[C1]"],
        supporting_quotes=["1. Domain One: Data Preparation"],
    )
    results = verify_claims(
        claims=[incomplete_quote_claim],
        alias_map=alias_map,
        chunk_map=chunk_map,
        check_support=True,
        llm=RunnableLambda(_strict_support_evaluator),
    )
    assert len(results) == 1
    assert results[0].is_valid is False
    assert results[0].support_decision is not None
    assert results[0].support_decision.supported is False


def test_graph_retry_fixes_missing_percentage_and_wrong_alias_with_support_check():
    """
    Pass 1 omits percentage in quote for [C1] and cites [C1] instead of [C2] for Domain 4.
    Pass 2 uses feedback to produce scoped atomic claims with complete quotes and correct aliases.
    """
    chunks = _make_table_chunks()
    calls: list[Any] = []

    def _fake_generation(prompt_input: Any) -> GeneratedAnswer:
        calls.append(prompt_input)
        if len(calls) == 1:
            return GeneratedAnswer(
                insufficient_evidence=False,
                claims=[
                    Claim(
                        text="The first domain is Domain One: Data Preparation, with a weight of 28%.",
                        chunk_ids=["[C1]"],
                        supporting_quotes=["1. Domain One: Data Preparation"],
                    ),
                    Claim(
                        text="The fourth domain is Domain Four: Operations, Monitoring and Security, with a weight of 24%.",
                        chunk_ids=["[C1]"],
                        supporting_quotes=["4. Domain Four: Operations, Monitoring and Security\n24%"],
                    ),
                ],
            )
        return GeneratedAnswer(
            insufficient_evidence=False,
            claims=[
                Claim(
                    text="The first domain is Domain One: Data Preparation, with a weight of 28%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["1. Domain One: Data Preparation\n28%"],
                ),
                Claim(
                    text="The second domain is Domain Two: Model Development, with a weight of 24%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["2. Domain Two: Model Development\n24%"],
                ),
                Claim(
                    text="The third domain is Domain Three: Deployment and Orchestration, with a weight of 24%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["3. Domain Three: Deployment and Orchestration\n24%"],
                ),
                Claim(
                    text="The fourth domain is Domain Four: Operations, Monitoring and Security, with a weight of 24%.",
                    chunk_ids=["[C2]"],
                    supporting_quotes=["4. Domain Four: Operations, Monitoring and Security\n24%"],
                ),
            ],
        )

    graph = build_answer_graph(
        generation_llm=RunnableLambda(_fake_generation),
        sufficiency_llm=RunnableLambda(
            lambda _: SufficiencyDecision(
                sufficient=True,
                ambiguous_question=False,
                reason="Chunks contain all four domains and weights.",
            )
        ),
        support_llm=RunnableLambda(_strict_support_evaluator),
        check_llm_sufficiency=True,
        check_support=True,
    ).compile()

    final_state = graph.invoke(
        create_initial_state(
            question="What are the four domains and their weights?",
            chunks=chunks,
        )
    )
    response = final_state["final_response"]
    assert response.status == "answered"
    assert response.retry_count == 1
    assert len(response.claims) == 4
    assert len(response.citations) == 4
    assert len(final_state["failed_claims"]) == 1
    assert {c.chunk_id for c in response.citations} == {"hash_chunk_0001", "hash_chunk_0002"}
    assert all(c.page == 3 for c in response.citations)


def test_graph_partial_retry_returns_partially_answered_with_only_verified_citations():
    """When Pass 2 has 1 verified claim and 1 rejected claim, status is 'partially_answered' with only the verified citation."""
    chunks = _make_table_chunks()
    calls: list[Any] = []

    def _fake_generation(prompt_input: Any) -> GeneratedAnswer:
        calls.append(prompt_input)
        if len(calls) == 1:
            return GeneratedAnswer(
                insufficient_evidence=False,
                claims=[
                    Claim(
                        text="Bad initial claim.",
                        chunk_ids=["[C1]"],
                        supporting_quotes=["Nonexistent quote"],
                    )
                ],
            )
        return GeneratedAnswer(
            insufficient_evidence=False,
            claims=[
                Claim(
                    text="The first domain is Domain One: Data Preparation, with a weight of 28%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["1. Domain One: Data Preparation\n28%"],
                ),
                Claim(
                    text="The fifth domain is Domain Five, with a weight of 10%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["5. Domain Five\n10%"],
                ),
            ],
        )

    graph = build_answer_graph(
        generation_llm=RunnableLambda(_fake_generation),
        sufficiency_llm=RunnableLambda(
            lambda _: SufficiencyDecision(
                sufficient=True,
                ambiguous_question=False,
                reason="Chunks contain evidence.",
            )
        ),
        support_llm=RunnableLambda(_strict_support_evaluator),
        check_llm_sufficiency=True,
        check_support=True,
    ).compile()

    final_state = graph.invoke(
        create_initial_state(
            question="What are the domains and weights?",
            chunks=chunks,
        )
    )
    response = final_state["final_response"]
    assert response.status == "partially_answered"
    assert response.retry_count == 1
    assert len(response.claims) == 1
    assert len(response.citations) == 1
    assert len(final_state["failed_claims"]) == 1
    assert any("omitted" in w.lower() for w in response.warnings)


def test_clean_first_pass_atomic_claims_produce_answered_status():
    """When Pass 1 emits 4 scoped atomic claims with complete quotes and right aliases, status is 'answered'."""
    chunks = _make_table_chunks()
    generation_llm = RunnableLambda(
        lambda _: GeneratedAnswer(
            insufficient_evidence=False,
            claims=[
                Claim(
                    text="The first domain is Domain One: Data Preparation, with a weight of 28%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["1. Domain One: Data Preparation\n28%"],
                ),
                Claim(
                    text="The second domain is Domain Two: Model Development, with a weight of 24%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["2. Domain Two: Model Development\n24%"],
                ),
                Claim(
                    text="The third domain is Domain Three: Deployment and Orchestration, with a weight of 24%.",
                    chunk_ids=["[C1]"],
                    supporting_quotes=["3. Domain Three: Deployment and Orchestration\n24%"],
                ),
                Claim(
                    text="The fourth domain is Domain Four: Operations, Monitoring and Security, with a weight of 24%.",
                    chunk_ids=["[C2]"],
                    supporting_quotes=["4. Domain Four: Operations, Monitoring and Security\n24%"],
                ),
            ],
        )
    )

    graph = build_answer_graph(
        generation_llm=generation_llm,
        sufficiency_llm=RunnableLambda(
            lambda _: SufficiencyDecision(
                sufficient=True,
                ambiguous_question=False,
                reason="Chunks contain all four domains and weights.",
            )
        ),
        support_llm=RunnableLambda(_strict_support_evaluator),
        check_llm_sufficiency=True,
        check_support=True,
    ).compile()

    final_state = graph.invoke(
        create_initial_state(
            question="What are the four domains and their weights?",
            chunks=chunks,
        )
    )
    response = final_state["final_response"]
    assert response.status == "answered"
    assert response.retry_count == 0
    assert len(response.claims) == 4
    assert len(response.citations) == 4


def test_retry_feedback_identifies_fragments_across_two_chunks_and_missing_fragment():
    """Feedback locates fragments in cited and other chunks, reports missing ones, and lists all aliases."""
    chunks = _make_table_chunks()
    alias_map = {"[C1]": chunks[0].chunk_id, "[C2]": chunks[1].chunk_id}
    chunk_map = {"[C1]": chunks[0], "[C2]": chunks[1]}

    failed_quote = (
        "1. Domain One: Data Preparation\n"
        "4. Domain Four: Operations, Monitoring and Security\n"
        "5. Domain Five: Completely Fabricated Section"
    )
    failed_claims = [
        {
            "claim_index": 1,
            "claim_text": "All domains are listed.",
            "cited_aliases": ["[C1]"],
            "invalid_quotes": [failed_quote],
            "valid_quotes": [],
            "errors": ["Supporting quotation not found in ['[C1]']."],
        }
    ]
    original_snapshot = [dict(c) for c in failed_claims]

    feedback = construct_retry_feedback(failed_claims, alias_map=alias_map, chunk_map=chunk_map)

    assert "Currently cited aliases: [C1]" in feedback
    assert "Evidence-location result:" in feedback
    assert "Partial fragment match: 1 of 3 checked lines exist in [C1]" in feedback
    assert "Relevant passage located in [C2] rather than [C1]: 4. Domain Four: Operations, Monitoring and Security" in feedback
    assert "Passage not found in any retrieved chunk: 5. Domain Five: Completely Fabricated Section" in feedback
    assert "Available evidence aliases: [C1], [C2]" in feedback
    assert "do not copy diagnostic labels or alias annotations into supporting_quotes" in feedback
    # Diagnostic metadata must NOT use '(in [C1])' / '(in [C2])' source-like quote wrappers
    assert "(in [C1])" not in feedback
    assert "(in [C2])" not in feedback
    # Verify failed_claims input was not mutated/rewritten
    assert failed_claims == original_snapshot


def test_retry_feedback_normalizes_newlines_and_ignores_short_common_words():
    """Newline/whitespace differences match safely while short tokens like '24%' or 'and' are ignored."""
    chunks = _make_table_chunks()
    # Chunk [C2] has newline inside Domain Four; quote puts it on one line with extra spaces & trailing period
    alias_map = {"[C1]": chunks[0].chunk_id, "[C2]": chunks[1].chunk_id}
    chunk_map = {"[C1]": chunks[0], "[C2]": chunks[1]}

    # Split [C2] text across a newline to verify normalization
    chunks[1] = chunks[1].model_copy(
        update={
            "text": (
                "3. Domain Three: Deployment and Orchestration\n24%\n"
                "4. Domain Four: Operations, Monitoring\nand Security\n24%"
            )
        }
    )
    chunk_map["[C2]"] = chunks[1]

    failed_claims = [
        {
            "claim_index": 1,
            "claim_text": "Domain Four has weight 24%.",
            "cited_aliases": ["[C1]"],
            "invalid_quotes": ["and\n24%\n4. Domain Four: Operations,   Monitoring and Security."],
            "valid_quotes": [],
            "errors": [],
        }
    ]

    feedback = construct_retry_feedback(failed_claims, alias_map=alias_map, chunk_map=chunk_map)

    assert "Relevant passage located in [C2] rather than [C1]: 4. Domain Four: Operations,   Monitoring and Security." in feedback
    assert "(in [C2])" not in feedback
    # Short fragments 'and' and '24%' must NOT be reported as standalone fragment matches
    assert "and\n" not in feedback.split("Evidence-location result:")[1]
    assert "24%" not in feedback.split("Evidence-location result:")[1]


def test_normalization_preserves_unwrapped_quote_and_strips_single_balanced_wrapper():
    """Cases A, B, D, I: Unwrapped quotes stay unchanged; balanced outer wrappers strip only on exact match, preserving apostrophes."""
    chunks = _make_table_chunks()
    chunks[0] = chunks[0].model_copy(
        update={
            "text": (
                "The tenant's notice period is 30 days.\n"
                "1. Domain One: Data Preparation\n28%"
            )
        }
    )
    alias_map = {"[C1]": chunks[0].chunk_id, "[C2]": chunks[1].chunk_id}
    chunk_map = {"[C1]": chunks[0], "[C2]": chunks[1]}

    claims = [
        Claim(
            text="Domain One has weight 28%.",
            chunk_ids=["[C1]"],
            supporting_quotes=["1. Domain One: Data Preparation\n28%"],
        ),
        Claim(
            text="The tenant's notice period is 30 days.",
            chunk_ids=["[C1]"],
            supporting_quotes=["'The tenant's notice period is 30 days.'"],
        ),
    ]
    normalized, audit = normalize_claims_for_verification(claims, alias_map, chunk_map)

    # Case A: first claim unchanged
    assert normalized[0].supporting_quotes == ["1. Domain One: Data Preparation\n28%"]
    # Case B & D: outer single quotes removed while internal apostrophe preserved
    assert normalized[1].supporting_quotes == ["The tenant's notice period is 30 days."]
    assert len(audit) == 1
    assert audit[0]["claim_index"] == 2
    assert audit[0]["quote_changes"][0]["original"] == "'The tenant's notice period is 30 days.'"

    # Case I: corrected claims pass actual deterministic verifier
    results = verify_claims(normalized, alias_map=alias_map, chunk_map=chunk_map, check_support=False)
    assert all(r.is_valid for r in results)


def test_normalization_does_not_strip_wrappers_when_inner_text_mismatches():
    """Cases C, H: Wrappers are preserved and claim stays rejected when inner text does not match."""
    chunks = _make_table_chunks()
    alias_map = {"[C1]": chunks[0].chunk_id, "[C2]": chunks[1].chunk_id}
    chunk_map = {"[C1]": chunks[0], "[C2]": chunks[1]}

    bad_claim = Claim(
        text="Domain Five is 50%.",
        chunk_ids=["[C1]"],
        supporting_quotes=["'5. Domain Five: Nonexistent\n50%'"],
    )
    normalized, audit = normalize_claims_for_verification([bad_claim], alias_map, chunk_map)

    assert normalized[0].supporting_quotes == ["'5. Domain Five: Nonexistent\n50%'"]
    assert audit == []
    results = verify_claims(normalized, alias_map=alias_map, chunk_map=chunk_map, check_support=False)
    assert results[0].is_valid is False


def test_alias_reconciliation_only_corrects_unambiguous_exact_matches():
    """Cases E, F, G: Wrong alias corrected when 1 chunk matches; ambiguous or partial matches stay uncorrected."""
    chunks = _make_table_chunks()
    alias_map = {"[C1]": chunks[0].chunk_id, "[C2]": chunks[1].chunk_id}
    chunk_map = {"[C1]": chunks[0], "[C2]": chunks[1]}

    # Case E: Domain 4 exists ONLY in [C2], model cited [C1] with outer wrapper
    claim_e = Claim(
        text="Domain Four has weight 24%.",
        chunk_ids=["[C1]"],
        supporting_quotes=["'4. Domain Four: Operations, Monitoring and Security\n24%'"],
    )
    norm_e, audit_e = normalize_claims_for_verification([claim_e], alias_map, chunk_map)
    assert norm_e[0].chunk_ids == ["[C2]"]
    assert norm_e[0].supporting_quotes == ["4. Domain Four: Operations, Monitoring and Security\n24%"]
    assert audit_e[0]["alias_change"]["status"] == "corrected"
    assert audit_e[0]["alias_change"]["original_aliases"] == ["[C1]"]
    assert audit_e[0]["alias_change"]["corrected_aliases"] == ["[C2]"]

    # Case F: Domain 3 exists in BOTH [C1] and [C2]; if model cited an unrelated [C3], do not guess
    chunk_c3 = chunks[0].model_copy(update={"chunk_id": "hash_chunk_0003", "chunk_index": 3, "text": "Unrelated text."})
    alias_map_3 = {**alias_map, "[C3]": chunk_c3.chunk_id}
    chunk_map_3 = {**chunk_map, "[C3]": chunk_c3}
    claim_f = Claim(
        text="Domain Three has weight 24%.",
        chunk_ids=["[C3]"],
        supporting_quotes=["3. Domain Three: Deployment and Orchestration\n24%"],
    )
    norm_f, audit_f = normalize_claims_for_verification([claim_f], alias_map_3, chunk_map_3)
    assert norm_f[0].chunk_ids == ["[C3]"]
    assert audit_f[0]["alias_change"]["status"] == "ambiguous_not_corrected"
    assert set(audit_f[0]["alias_change"]["candidate_aliases"]) == {"[C1]", "[C2]"}

    # Case G: Partial fragment match (combined quote not wholly in [C2]) must NOT trigger alias correction
    claim_g = Claim(
        text="Combined claim.",
        chunk_ids=["[C1]"],
        supporting_quotes=["4. Domain Four: Operations, Monitoring and Security\nInvented extra line"],
    )
    norm_g, audit_g = normalize_claims_for_verification([claim_g], alias_map, chunk_map)
    assert norm_g[0].chunk_ids == ["[C1]"]
    assert audit_g == []


def test_semantic_support_still_rejects_unsupported_corrected_claim():
    """Case J: Semantic support check still runs after normalization/alias correction and rejects unsupported claims."""
    chunks = _make_table_chunks()
    alias_map = {"[C1]": chunks[0].chunk_id, "[C2]": chunks[1].chunk_id}
    chunk_map = {"[C1]": chunks[0], "[C2]": chunks[1]}

    # Quote is wrapped and in [C2], but claim asserts 28% (unsupported by the 24% quote)
    state = create_initial_state("What is Domain Four weight?", chunks)
    state.alias_map = alias_map
    state.chunk_map = chunk_map
    state.claims = [
        Claim(
            text="Domain Four has a weight of 28%.",
            chunk_ids=["[C1]"],
            supporting_quotes=["'4. Domain Four: Operations, Monitoring and Security\n24%'"],
        )
    ]

    verify_node = make_verify_answer_node(
        llm=RunnableLambda(_strict_support_evaluator),
        check_support=True,
    )
    out = verify_node(state)
    assert out["claims"][0].chunk_ids == ["[C2]"]
    assert out["claims"][0].supporting_quotes == ["4. Domain Four: Operations, Monitoring and Security\n24%"]
    assert out["verification_results"][0]["is_valid"] is False
    assert out["verification_results"][0]["support_decision"]["supported"] is False


def test_support_verification_receives_question_cited_context_and_split_structural_context():
    """
    Cases A, B, C, D, E, F:
    - Table header in [C1] clarifies a cited row in [C2] via <document_structural_context>.
    - <user_question> is passed to semantic verification.
    - Unsupported percentage is rejected even when unrelated context mentions that percentage.
    - Invalid quotation fails deterministic verification before semantic checking is ever called.
    """
    chunk_c1 = RetrievedChunk(
        chunk_id="hash_chunk_0001",
        document_id=DOC_ID,
        chunk_index=1,
        text=(
            "1.2 Domains and their weight\n"
            "Domain\nApproximate exam weight\n"
            "1. Data Preparation\n28%\n"
        ),
        source_type="pdf",
        source_name="guide.pdf",
        page=3,
    )
    chunk_c2 = RetrievedChunk(
        chunk_id="hash_chunk_0002",
        document_id=DOC_ID,
        chunk_index=2,
        text="4. Operating, Monitoring and Security\n24%",
        source_type="pdf",
        source_name="guide.pdf",
        page=3,
    )
    chunks = [chunk_c1, chunk_c2]
    alias_map = {"[C1]": chunk_c1.chunk_id, "[C2]": chunk_c2.chunk_id}
    chunk_map = {"[C1]": chunk_c1, "[C2]": chunk_c2}
    captured_prompts: list[str] = []

    def _context_aware_support(prompt_input: Any) -> SupportDecision:
        text = prompt_input[1].content if isinstance(prompt_input, list) and len(prompt_input) > 1 else str(prompt_input)
        captured_prompts.append(text)
        # Extract sections cleanly
        claim_sec = text.split("<claim>")[1].split("</claim>")[0]
        quote_sec = text.split("<verified_supporting_quotations>")[1].split("</verified_supporting_quotations>")[0]
        struct_sec = text.split("<document_structural_context>")[1].split("</document_structural_context>")[0]
        # Case B/E: reject if claimed percentage is absent from verified quotation itself
        if "28%" in claim_sec and "28%" not in quote_sec:
            return SupportDecision(supported=False, reason="Claimed 28% is not in the verified quotation.")
        # Case A/C: accept row when header in structural context clarifies 'domain' and 'approximate exam weight'
        if "24%" in claim_sec and "24%" in quote_sec and "Approximate exam weight" in struct_sec:
            return SupportDecision(supported=True, reason="Row and structural table header support claim.")
        return SupportDecision(supported=False, reason="Insufficient support.")

    question = "What are the domains and approximate exam weight?"
    # 1. Case A & C & D: Cited row in [C2] + header in [C1] structural context -> passes
    valid_claim = Claim(
        text="The domain of Operating, Monitoring and Security has an approximate exam weight of 24%.",
        chunk_ids=["[C2]"],
        supporting_quotes=["4. Operating, Monitoring and Security\n24%"],
    )
    res_valid = verify_claims(
        claims=[valid_claim],
        alias_map=alias_map,
        chunk_map=chunk_map,
        check_support=True,
        llm=RunnableLambda(_context_aware_support),
        question=question,
    )
    assert res_valid[0].is_valid is True
    assert "<user_question>" in captured_prompts[0]
    assert question in captured_prompts[0]
    assert "<cited_source_context>" in captured_prompts[0]
    assert "<document_structural_context>" in captured_prompts[0]
    assert "Approximate exam weight" in captured_prompts[0]

    # 2. Case B & E: Unrelated [C1] mentions 28%, but [C2] quote says 24% -> rejected
    unsupported_claim = Claim(
        text="The domain of Operating, Monitoring and Security has an approximate exam weight of 28%.",
        chunk_ids=["[C2]"],
        supporting_quotes=["4. Operating, Monitoring and Security\n24%"],
    )
    res_unsup = verify_claims(
        claims=[unsupported_claim],
        alias_map=alias_map,
        chunk_map=chunk_map,
        check_support=True,
        llm=RunnableLambda(_context_aware_support),
        question=question,
    )
    assert res_unsup[0].is_valid is False
    assert res_unsup[0].support_decision.supported is False

    # 3. Case F: Invalid quotation never invokes semantic support
    calls_before = len(captured_prompts)
    bad_quote_claim = Claim(
        text="The domain has weight 24%.",
        chunk_ids=["[C2]"],
        supporting_quotes=["Nonexistent fabricated quote 24%"],
    )
    res_bad = verify_claims(
        claims=[bad_quote_claim],
        alias_map=alias_map,
        chunk_map=chunk_map,
        check_support=True,
        llm=RunnableLambda(_context_aware_support),
        question=question,
    )
    assert res_bad[0].is_valid is False
    assert res_bad[0].support_decision is None
    assert len(captured_prompts) == calls_before
