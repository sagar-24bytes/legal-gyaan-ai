"""
LangGraph Answer Generation Workflow for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Sections 7.6, 7.8 and 7.9).

Owned by Ojasvi.

Assembles and compiles the StateGraph workflow connecting:
- receive_evidence (alias & chunk map initialization)
- check_sufficiency (O-07 evidence sufficiency evaluation)
- generate_answer (O-04 prompt & structured LLM answer generation)
- verify_answer (O-05 deterministic & O-06 semantic verification)
- conditional routing (route_sufficiency, route_verification)
- temporary boundaries for O-09 (retry/abstention) and O-10 (final response assembly)
"""

import logging
import sys
from pathlib import Path
from typing import Any

# Ensure 'backend' directory is in sys.path
_backend_dir = str(Path(__file__).resolve().parent.parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from langgraph.graph import END, START, StateGraph

from app.answer.graph_nodes import (
    abstain_handler_node,
    clarification_handler_node,
    error_handler_node,
    finalize_handler_node,
    make_check_sufficiency_node,
    make_generate_answer_node,
    make_verify_answer_node,
    receive_evidence_node,
    retry_answer_node,
    retry_handler_node,
    route_sufficiency,
    route_verification,
)
from app.answer.graph_state import AnswerGraphState, create_initial_state
from app.answer.model import check_llm_ready
from app.schemas.contracts import AnswerResponse, RetrievedChunk

logger = logging.getLogger(__name__)

# Cached default compiled graph
_COMPILED_GRAPH = None


def build_answer_graph(
    generation_llm: Any = None,
    sufficiency_llm: Any = None,
    support_llm: Any = None,
    check_llm_sufficiency: bool | None = None,
    check_support: bool | None = None,
) -> StateGraph:
    """
    Construct the LangGraph StateGraph workflow according to Master Plan Section 7.6.

    Args:
        generation_llm: Optional custom Runnable for generate_answer.
        sufficiency_llm: Optional custom Runnable for check_sufficiency.
        support_llm: Optional custom Runnable for verify_answer.
        check_llm_sufficiency: Optional override for sufficiency LLM toggle.
        check_support: Optional override for support verification toggle.

    Returns:
        StateGraph instance ready for compilation.
    """
    builder = StateGraph(AnswerGraphState)

    # 1. Primary Workflow Nodes
    builder.add_node("receive_evidence", receive_evidence_node)
    builder.add_node(
        "check_sufficiency",
        make_check_sufficiency_node(llm=sufficiency_llm, check_llm=check_llm_sufficiency),
    )
    builder.add_node(
        "generate_answer",
        make_generate_answer_node(llm=generation_llm),
    )
    builder.add_node(
        "verify_answer",
        make_verify_answer_node(llm=support_llm, check_support=check_support),
    )
    builder.add_node("retry_answer", retry_answer_node)
    builder.add_node("retry_handler", retry_handler_node)

    # 2. Terminal Handlers (O-09 / O-10 Boundaries)
    builder.add_node("abstain_handler", abstain_handler_node)
    builder.add_node("clarification_handler", clarification_handler_node)
    builder.add_node("finalize_handler", finalize_handler_node)
    builder.add_node("error_handler", error_handler_node)

    # 3. Transitions & Edges
    builder.add_edge(START, "receive_evidence")
    builder.add_edge("receive_evidence", "check_sufficiency")

    # Conditional routing from check_sufficiency
    builder.add_conditional_edges(
        "check_sufficiency",
        route_sufficiency,
        {
            "sufficient": "generate_answer",
            "insufficient": "abstain_handler",
            "needs_clarification": "clarification_handler",
            "error": "error_handler",
        },
    )

    builder.add_edge("generate_answer", "verify_answer")

    # Conditional routing from verify_answer
    builder.add_conditional_edges(
        "verify_answer",
        route_verification,
        {
            "valid": "finalize_handler",
            "retry": "retry_answer",
            "partial": "finalize_handler",
            "abstain": "abstain_handler",
            "error": "error_handler",
        },
    )

    # Retry loop: retry_answer routes back into generate_answer (Master Plan §7.6)
    builder.add_edge("retry_answer", "generate_answer")
    builder.add_edge("retry_handler", "generate_answer")

    # Terminal transitions to END
    builder.add_edge("abstain_handler", END)
    builder.add_edge("clarification_handler", END)
    builder.add_edge("finalize_handler", END)
    builder.add_edge("error_handler", END)

    return builder


def compile_answer_graph(
    generation_llm: Any = None,
    sufficiency_llm: Any = None,
    support_llm: Any = None,
    check_llm_sufficiency: bool | None = None,
    check_support: bool | None = None,
):
    """
    Construct and compile the LangGraph StateGraph workflow.

    Returns:
        CompiledStateGraph runnable.
    """
    builder = build_answer_graph(
        generation_llm=generation_llm,
        sufficiency_llm=sufficiency_llm,
        support_llm=support_llm,
        check_llm_sufficiency=check_llm_sufficiency,
        check_support=check_support,
    )
    return builder.compile()


def get_compiled_graph():
    """Return the cached default compiled StateGraph instance."""
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = compile_answer_graph()
    return _COMPILED_GRAPH


def run_answer_graph(
    question: str,
    chunks: list[RetrievedChunk],
    graph: Any = None,
) -> AnswerResponse:
    """
    Execute the answer generation workflow over retrieved evidence chunks.

    In accordance with Master Plan Version 2.0 §5.8 and §7.6:
    - If empty question: returns needs_clarification.
    - If empty chunks: returns standard abstention.
    - Executes the compiled LangGraph workflow when a graph or live Ollama is available.
    - In testing/stub environments without live Ollama, produces the documented
      temporary stub response.

    Args:
        question: User query string.
        chunks: List of RetrievedChunk objects retrieved by Sagar's RAG pipeline.
        graph: Optional compiled LangGraph runnable (defaults to get_compiled_graph()).

    Returns:
        AnswerResponse conforming to the approved shared Pydantic contract.
    """
    clean_q = (question or "").strip()

    # 1. Deterministic handling for empty or whitespace-only question
    if not clean_q:
        return AnswerResponse(
            status="needs_clarification",
            answer="The provided question is empty. Please provide a specific question.",
            claims=[],
            citations=[],
            warnings=["Stub implementation: empty question received."],
            retry_count=0,
            latency_ms=0,
        )

    # 2. Deterministic handling for empty evidence chunks
    if not chunks:
        return AnswerResponse(
            status="abstained",
            answer="I could not find enough support in the selected source to answer this question.",
            claims=[],
            citations=[],
            warnings=["Stub implementation: no evidence chunks provided."],
            retry_count=0,
            latency_ms=0,
        )

    # 3. If custom graph is provided (e.g., in unit tests with mocked LLMs), invoke it
    if graph is not None:
        initial_state = create_initial_state(question=clean_q, chunks=chunks)
        raw_output = graph.invoke(initial_state)

        if isinstance(raw_output, dict) and "final_response" in raw_output and raw_output["final_response"]:
            return raw_output["final_response"]
        if hasattr(raw_output, "final_response") and raw_output.final_response:
            return raw_output.final_response

    # 4. If live Ollama is ready, execute through compiled workflow
    if check_llm_ready():
        initial_state = create_initial_state(question=clean_q, chunks=chunks)
        compiled = get_compiled_graph()
        raw_output = compiled.invoke(initial_state)

        if isinstance(raw_output, dict) and "final_response" in raw_output and raw_output["final_response"]:
            return raw_output["final_response"]
        if hasattr(raw_output, "final_response") and raw_output.final_response:
            return raw_output.final_response

    # 5. Deterministic placeholder for valid chunks when live Ollama is unavailable
    # Preserves O-01 / O-08 test contract without fabricating factual claims
    return AnswerResponse(
        status="answered",
        answer=f"[STUB] Answer generation stub received question: '{clean_q}' with {len(chunks)} evidence chunk(s).",
        claims=[],
        citations=[],
        warnings=["Stub implementation: LangGraph workflow pending (O-04 to O-09)."],
        retry_count=0,
        latency_ms=0,
    )


# check_llm_ready is re-exported from app.answer.model
__all__ = [
    "run_answer_graph",
    "check_llm_ready",
    "build_answer_graph",
    "compile_answer_graph",
    "get_compiled_graph",
]
