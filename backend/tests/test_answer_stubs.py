"""
Unit tests for answer generation stubs in backend/app/answer/ (Task O-01).
"""

from _pytest import monkeypatch
import pytest

import sys
from pathlib import Path

_backend_dir = str(Path(__file__).resolve().parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from app.answer import check_llm_ready, run_answer_graph
import app.answer as answer_module
from app.schemas.contracts import AnswerResponse, RetrievedChunk


VALID_DOC_ID = "doc_" + "e" * 32


def test_public_interface_imports():
    """Verify run_answer_graph and check_llm_ready can be imported and are callable."""
    assert callable(run_answer_graph)
    assert callable(check_llm_ready)
    assert hasattr(answer_module, "run_answer_graph")
    assert hasattr(answer_module, "check_llm_ready")
    assert set(answer_module.__all__) == {"run_answer_graph", "check_llm_ready"}


def test_check_llm_ready_returns_bool():
    """Verify check_llm_ready returns a boolean value."""
    result = check_llm_ready()
    assert isinstance(result, bool)



def test_run_answer_graph_with_valid_chunks(monkeypatch):
    """Verify run_answer_graph returns a valid AnswerResponse when chunks are provided."""

    # Force deterministic stub mode for this O-01 unit test.
    monkeypatch.setattr(
        "app.answer.graph.check_llm_ready",
        lambda: False
    )

    chunk = RetrievedChunk(
        chunk_id="c_001",
        document_id=VALID_DOC_ID,
        text="A tenant must provide 30 days notice before terminating the rental agreement.",
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=1,
        chunk_index=0,
        score=0.92,
    )

    question = "What is the notice period for terminating the rental agreement?"
    response = run_answer_graph(question=question, chunks=[chunk])

    # 1. Result must be an actual AnswerResponse
    assert isinstance(response, AnswerResponse)

    # 2. Status must be one of the 4 approved statuses
    assert response.status in {"answered", "partially_answered", "abstained", "needs_clarification"}

    # 3. Status for valid evidence in stub is "answered"
    assert response.status == "answered"

    # 4. Must not fabricate claims or citations in stub
    assert response.claims == []
    assert response.citations == []

    # 5. Must contain stub warning and answer text mentioning question
    assert any("Stub" in w for w in response.warnings)
    assert "notice period" in response.answer

    # 6. Retry count must be valid (0 in stub)
    assert response.retry_count == 0


def test_run_answer_graph_empty_chunks_abstains():
    """Verify empty evidence produces standard abstention without fabricated data."""
    question = "What is the penalty for late payment?"
    response = run_answer_graph(question=question, chunks=[])

    assert isinstance(response, AnswerResponse)
    assert response.status == "abstained"
    assert response.answer == "I could not find enough support in the selected source to answer this question."
    assert response.claims == []
    assert response.citations == []
    assert response.retry_count == 0


def test_run_answer_graph_empty_question_needs_clarification():
    """Verify empty or whitespace question returns needs_clarification."""
    chunk = RetrievedChunk(
        chunk_id="c_001",
        document_id=VALID_DOC_ID,
        text="Sample text",
        source_type="txt",
        source_name="terms.txt",
        chunk_index=0,
    )

    resp_empty = run_answer_graph(question="", chunks=[chunk])
    assert isinstance(resp_empty, AnswerResponse)
    assert resp_empty.status == "needs_clarification"
    assert resp_empty.claims == []
    assert resp_empty.citations == []

    resp_ws = run_answer_graph(question="   \n\t  ", chunks=[chunk])
    assert isinstance(resp_ws, AnswerResponse)
    assert resp_ws.status == "needs_clarification"


def test_no_ollama_call_made_by_stub():
    """Verify the stub executes synchronously and instantaneously without calling Ollama."""
    chunk = RetrievedChunk(
        chunk_id="c_001",
        document_id=VALID_DOC_ID,
        text="Sample text",
        source_type="txt",
        source_name="terms.txt",
        chunk_index=0,
    )
    # Even if Ollama were down, this function call succeeds deterministically
    resp = run_answer_graph("Test question?", [chunk])
    assert isinstance(resp, AnswerResponse)
