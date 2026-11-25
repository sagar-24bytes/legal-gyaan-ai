"""
Unit tests for LangGraph state in backend/app/answer/graph_state.py (Task O-02).
"""

import pytest
from pydantic import ValidationError

from app.answer.graph_state import AnswerGraphState, GraphState, create_initial_state
from app.answer.schemas import (
    Claim,
    GeneratedAnswer,
    SufficiencyDecision,
)
from app.schemas.contracts import AnswerResponse, RetrievedChunk


VALID_DOC_ID = "doc_" + "f" * 32


def test_initial_graph_state_construction_minimal():
    """Verify basic AnswerGraphState construction with question."""
    state = AnswerGraphState(question="What is the rent amount?")
    assert state.question == "What is the rent amount?"
    assert state.chunks == []
    assert state.alias_map == {}
    assert state.chunk_map == {}
    assert state.sufficiency is None
    assert state.generated_answer is None
    assert state.claims == []
    assert state.verification_results == []
    assert state.retry_count == 0
    assert state.final_response is None
    assert state.warnings == []
    assert state.error is None


def test_graph_state_alias_equality():
    """Verify GraphState is an alias for AnswerGraphState."""
    assert GraphState is AnswerGraphState


def test_retrieved_chunk_compatibility_and_storage():
    """Verify storing actual F-02 RetrievedChunk objects in state."""
    chunk1 = RetrievedChunk(
        chunk_id="chunk_01",
        document_id=VALID_DOC_ID,
        text="The rent is $1500 per month.",
        source_type="pdf",
        source_name="lease.pdf",
        page=1,
        chunk_index=0,
        score=0.95,
    )
    chunk2 = RetrievedChunk(
        chunk_id="chunk_02",
        document_id=VALID_DOC_ID,
        text="Rent is payable on the 1st of every month.",
        source_type="pdf",
        source_name="lease.pdf",
        page=2,
        chunk_index=1,
        score=0.88,
    )

    state = AnswerGraphState(
        question="What is the rent?",
        chunks=[chunk1, chunk2],
    )
    assert len(state.chunks) == 2
    assert state.chunks[0].chunk_id == "chunk_01"
    assert state.chunks[1].chunk_id == "chunk_02"
    assert state.chunks[0].score == 0.95


def test_create_initial_state_alias_mapping():
    """Verify create_initial_state generates [C1], [C2] aliases correctly."""
    chunk1 = RetrievedChunk(
        chunk_id="real_doc_chunk_101",
        document_id=VALID_DOC_ID,
        text="Clause 1 text",
        source_type="txt",
        source_name="contract.txt",
        chunk_index=0,
    )
    chunk2 = RetrievedChunk(
        chunk_id="real_doc_chunk_102",
        document_id=VALID_DOC_ID,
        text="Clause 2 text",
        source_type="txt",
        source_name="contract.txt",
        chunk_index=1,
    )

    state = create_initial_state(
        question="Explain Clause 1 and 2.",
        chunks=[chunk1, chunk2],
    )

    assert state.question == "Explain Clause 1 and 2."
    assert len(state.chunks) == 2
    assert state.alias_map == {
        "[C1]": "real_doc_chunk_101",
        "[C2]": "real_doc_chunk_102",
    }
    assert "[C1]" in state.chunk_map
    assert "[C2]" in state.chunk_map
    assert state.chunk_map["[C1]"].text == "Clause 1 text"
    assert state.chunk_map["[C2]"].text == "Clause 2 text"
    assert state.retry_count == 0


def test_storage_of_intermediate_decisions():
    """Verify state stores sufficiency decision, generated answer and final response."""
    state = AnswerGraphState(question="What is the notice period?")

    # 1. Store sufficiency decision
    state.sufficiency = SufficiencyDecision(sufficient=True, reason="Evidence found")
    assert state.sufficiency.sufficient is True

    # 2. Store generated answer
    claim = Claim(
        text="30 days notice required.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days notice"],
    )
    state.generated_answer = GeneratedAnswer(claims=[claim], insufficient_evidence=False)
    assert len(state.generated_answer.claims) == 1

    # 3. Store final response
    state.final_response = AnswerResponse(
        status="answered",
        answer="The tenant must provide 30 days notice.",
        retry_count=0,
    )
    assert state.final_response.status == "answered"


def test_retry_count_boundaries():
    """Verify retry_count in graph state enforces 0 or 1 boundary."""
    # 0 is valid
    s0 = AnswerGraphState(question="Q", retry_count=0)
    assert s0.retry_count == 0

    # 1 is valid
    s1 = AnswerGraphState(question="Q", retry_count=1)
    assert s1.retry_count == 1

    # 2 is invalid
    with pytest.raises(ValidationError):
        AnswerGraphState(question="Q", retry_count=2)

    # -1 is invalid
    with pytest.raises(ValidationError):
        AnswerGraphState(question="Q", retry_count=-1)


def test_graph_state_independent_mutable_lists():
    """Verify default lists in graph state are independent per instance."""
    s1 = AnswerGraphState(question="Q1")
    s2 = AnswerGraphState(question="Q2")

    s1.warnings.append("Warning for s1")
    s1.verification_results.append({"claim_index": 0, "status": "verified"})

    assert len(s1.warnings) == 1
    assert len(s2.warnings) == 0
    assert len(s1.verification_results) == 1
    assert len(s2.verification_results) == 0
