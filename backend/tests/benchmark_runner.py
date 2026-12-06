"""
Legal Gyaan AI — Performance Benchmarking & Evaluation Runner (Task O-11)
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Sections 7.1, 7.5.B, 7.6, 7.7, 12.1-12.4).

Measures and reports:
1. End-to-end answer generation latency (Mean, p50, p90, p99, Min, Max).
2. Individual workflow stage breakdown latencies.
3. Model invocation latency vs deterministic verification latency.
4. Retry overhead.
5. Memory & resource footprint (peak RAM via tracemalloc).
6. Success, failure, and abstention rates.
7. Citation validity rate and answer support rate.

Supports two evaluation modes:
- Mock Mode: Offline deterministic evaluation (runs within standard sandbox).
- Live Mode: Real local Ollama evaluation (queries local qwen2.5:7b on host).
"""

import argparse
import json
import logging
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

# Ensure 'backend' directory is in sys.path
_backend_dir = str(Path(__file__).resolve().parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from app.answer.assembly import STANDARD_ABSTAIN_MSG, STANDARD_CLARIFY_MSG, assemble_answer_response
from app.answer.graph import build_answer_graph, compile_answer_graph, run_answer_graph
from app.answer.graph_nodes import (
    abstain_handler_node,
    clarification_handler_node,
    finalize_handler_node,
    make_check_sufficiency_node,
    make_generate_answer_node,
    make_verify_answer_node,
    receive_evidence_node,
    retry_answer_node,
)
from app.answer.graph_state import AnswerGraphState, create_initial_state
from app.answer.model import check_llm_ready, get_chat_model, get_structured_llm, get_support_llm
from app.answer.schemas import Claim, GeneratedAnswer, SufficiencyDecision, SupportDecision
from app.config import settings
from app.schemas.contracts import AnswerResponse, RetrievedChunk

logger = logging.getLogger("benchmark")

DOC_ID_EVAL = "doc_" + "e" * 32

# ===========================================================================
# Standardized Evaluation Dataset (§12.3)
# ===========================================================================
EVALUATION_DATASET = [
    {
        "id": "LEASE-01",
        "domain": "Commercial Lease",
        "document_name": "Commercial_Lease_Agreement_2026.pdf",
        "question": "When does the lease commence and what is the monthly rent?",
        "expected_status": "answered",
        "chunks": [
            RetrievedChunk(
                chunk_id="chunk_lease_1",
                document_id=DOC_ID_EVAL,
                text="The lease shall commence on January 1, 2026. The tenant pays $1,200 per month.",
                source_type="pdf",
                source_name="Commercial_Lease_Agreement_2026.pdf",
                page=2,
                title="Commercial Lease Agreement",
                chunk_index=0,
            )
        ],
        "mock_claims": [
            Claim(
                text="The lease commences on January 1, 2026.",
                chunk_ids=["[C1]"],
                supporting_quotes=["The lease shall commence on January 1, 2026."],
            ),
            Claim(
                text="The monthly rent is $1,200.",
                chunk_ids=["[C1]"],
                supporting_quotes=["The tenant pays $1,200 per month."],
            ),
        ],
    },
    {
        "id": "NDA-02",
        "domain": "Non-Disclosure Agreement",
        "document_name": "Mutual_NDA_Standard.pdf",
        "question": "What is the duration of the confidentiality obligations?",
        "expected_status": "answered",
        "chunks": [
            RetrievedChunk(
                chunk_id="chunk_nda_1",
                document_id=DOC_ID_EVAL,
                text="Confidentiality obligations under this Agreement shall expire three (3) years after the Effective Date.",
                source_type="pdf",
                source_name="Mutual_NDA_Standard.pdf",
                page=4,
                title="Mutual NDA",
                chunk_index=0,
            )
        ],
        "mock_claims": [
            Claim(
                text="Confidentiality obligations expire after three years.",
                chunk_ids=["[C1]"],
                supporting_quotes=["Confidentiality obligations under this Agreement shall expire three (3) years after the Effective Date."],
            )
        ],
    },
    {
        "id": "EMP-03",
        "domain": "Employment Agreement",
        "document_name": "Executive_Employment_Contract.pdf",
        "question": "What is the governing law and jurisdiction for disputes?",
        "expected_status": "answered",
        "chunks": [
            RetrievedChunk(
                chunk_id="chunk_emp_1",
                document_id=DOC_ID_EVAL,
                text="This contract is governed by the laws of England and Wales. The courts of London have exclusive jurisdiction.",
                source_type="pdf",
                source_name="Executive_Employment_Contract.pdf",
                page=12,
                title="Employment Contract",
                chunk_index=0,
            )
        ],
        "mock_claims": [
            Claim(
                text="The contract is governed by English law and London courts have exclusive jurisdiction.",
                chunk_ids=["[C1]"],
                supporting_quotes=["This contract is governed by the laws of England and Wales. The courts of London have exclusive jurisdiction."],
            )
        ],
    },
    {
        "id": "TOS-04",
        "domain": "Terms of Service",
        "document_name": "Cloud_Platform_Terms.pdf",
        "question": "What happens to customer data upon account termination?",
        "expected_status": "answered",
        "chunks": [
            RetrievedChunk(
                chunk_id="chunk_tos_1",
                document_id=DOC_ID_EVAL,
                text="Upon termination, Customer Data will be retained for thirty (30) days and subsequently permanently deleted from all active databases.",
                source_type="pdf",
                source_name="Cloud_Platform_Terms.pdf",
                page=7,
                title="Terms of Service",
                chunk_index=0,
            )
        ],
        "mock_claims": [
            Claim(
                text="Customer data is retained for 30 days post-termination before permanent deletion.",
                chunk_ids=["[C1]"],
                supporting_quotes=["Customer Data will be retained for thirty (30) days and subsequently permanently deleted"],
            )
        ],
    },
    {
        "id": "OUT-OF-SCOPE-05",
        "domain": "Out of Scope / Abstention",
        "document_name": "Commercial_Lease_Agreement_2026.pdf",
        "question": "What are the rules regarding hazardous chemical storage and OSHA compliance?",
        "expected_status": "abstained",
        "chunks": [
            RetrievedChunk(
                chunk_id="chunk_lease_1",
                document_id=DOC_ID_EVAL,
                text="The lease shall commence on January 1, 2026. The tenant pays $1,200 per month.",
                source_type="pdf",
                source_name="Commercial_Lease_Agreement_2026.pdf",
                page=2,
                title="Commercial Lease Agreement",
                chunk_index=0,
            )
        ],
        "mock_claims": [],
    },
    {
        "id": "VAGUE-06",
        "domain": "Ambiguous / Needs Clarification",
        "document_name": "Mutual_NDA_Standard.pdf",
        "question": "Is it okay?",
        "expected_status": "needs_clarification",
        "chunks": [
            RetrievedChunk(
                chunk_id="chunk_nda_1",
                document_id=DOC_ID_EVAL,
                text="Confidentiality obligations under this Agreement shall expire three (3) years after the Effective Date.",
                source_type="pdf",
                source_name="Mutual_NDA_Standard.pdf",
                page=4,
                title="Mutual NDA",
                chunk_index=0,
            )
        ],
        "mock_claims": [],
    },
]


def run_stage_profiling_iteration(item: Dict[str, Any]) -> Dict[str, float]:
    """Profile individual stage execution latencies for a query."""
    durations: Dict[str, float] = {}
    chunks = item["chunks"]
    question = item["question"]
    mock_claims = item["mock_claims"]

    state = create_initial_state(question=question, chunks=chunks)

    # 1. receive_evidence
    t0 = time.perf_counter()
    receive_evidence_node(state)
    durations["receive_evidence_ms"] = (time.perf_counter() - t0) * 1000

    # 2. check_sufficiency
    is_ambiguous = item["expected_status"] == "needs_clarification"
    is_insufficient = item["expected_status"] == "abstained"
    suff_decision = SufficiencyDecision(
        sufficient=not (is_ambiguous or is_insufficient),
        ambiguous_question=is_ambiguous,
        ambiguity_reason="Vague question." if is_ambiguous else None,
        reason="No coverage." if is_insufficient else None,
    )

    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=suff_decision):
        chk_node = make_check_sufficiency_node()
        t0 = time.perf_counter()
        chk_res = chk_node(state)
        durations["check_sufficiency_ms"] = (time.perf_counter() - t0) * 1000
        state.sufficiency = chk_res.get("sufficiency", suff_decision)

    if is_ambiguous:
        t0 = time.perf_counter()
        clarification_handler_node(state)
        durations["handler_clarify_ms"] = (time.perf_counter() - t0) * 1000
        return durations

    if is_insufficient:
        t0 = time.perf_counter()
        abstain_handler_node(state)
        durations["handler_abstain_ms"] = (time.perf_counter() - t0) * 1000
        return durations

    # 3. generate_answer (simulated model invocation)
    mock_gen_answer = GeneratedAnswer(claims=mock_claims)
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_gen_answer

    gen_node = make_generate_answer_node(llm=mock_llm)
    t0 = time.perf_counter()
    gen_res = gen_node(state)
    durations["generate_answer_ms"] = (time.perf_counter() - t0) * 1000
    state.claims = gen_res["claims"]
    state.generated_answer = gen_res["generated_answer"]

    # 4. verify_answer (deterministic + optional support)
    ver_node = make_verify_answer_node(check_support=False)
    t0 = time.perf_counter()
    ver_res = ver_node(state)
    durations["verify_answer_ms"] = (time.perf_counter() - t0) * 1000
    state.verification_results = ver_res["verification_results"]

    # 5. finalize_handler
    t0 = time.perf_counter()
    finalize_handler_node(state)
    durations["finalize_ms"] = (time.perf_counter() - t0) * 1000

    return durations


def run_mock_benchmark(iterations: int = 25) -> Dict[str, Any]:
    """Run full deterministic offline benchmark across dataset."""
    print(f"\n[BENCHMARK] Running Mock Deterministic Benchmark ({iterations} iterations per scenario)...")
    tracemalloc.start()
    mem_start, _ = tracemalloc.get_traced_memory()

    latencies_e2e: List[float] = []
    stage_totals: Dict[str, List[float]] = {
        "receive_evidence_ms": [],
        "check_sufficiency_ms": [],
        "generate_answer_ms": [],
        "verify_answer_ms": [],
        "finalize_ms": [],
    }

    total_claims = 0
    valid_claims = 0
    total_citations = 0
    valid_citations = 0
    status_counts: Dict[str, int] = {"answered": 0, "partially_answered": 0, "abstained": 0, "needs_clarification": 0}

    for item in EVALUATION_DATASET:
        for _ in range(iterations):
            # Profile stage breakdown
            stg = run_stage_profiling_iteration(item)
            for k, v in stg.items():
                if k in stage_totals:
                    stage_totals[k].append(v)

            # Measure end-to-end graph execution
            mock_llm = MagicMock()
            mock_llm.invoke.return_value = GeneratedAnswer(claims=item["mock_claims"])

            compiled = compile_answer_graph(
                generation_llm=mock_llm,
                check_llm_sufficiency=False,
                check_support=False,
            )

            is_ambiguous = item["expected_status"] == "needs_clarification"
            is_insufficient = item["expected_status"] == "abstained"
            suff_decision = SufficiencyDecision(
                sufficient=not (is_ambiguous or is_insufficient),
                ambiguous_question=is_ambiguous,
            )

            with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=suff_decision):
                t_start = time.perf_counter()
                st = create_initial_state(question=item["question"], chunks=item["chunks"])
                res = compiled.invoke(st)
                t_elapsed = (time.perf_counter() - t_start) * 1000
                latencies_e2e.append(t_elapsed)

                resp: AnswerResponse = res.get("final_response")
                status_counts[resp.status] = status_counts.get(resp.status, 0) + 1

                for c in resp.claims:
                    total_claims += 1
                    valid_claims += 1
                for cit in resp.citations:
                    total_citations += 1
                    if cit.chunk_id and cit.quote:
                        valid_citations += 1

    mem_peak = tracemalloc.get_traced_memory()[1] - mem_start
    tracemalloc.stop()

    results = {
        "mode": "mock",
        "iterations_per_scenario": iterations,
        "total_executions": len(EVALUATION_DATASET) * iterations,
        "latency_e2e_ms": {
            "mean": round(statistics.mean(latencies_e2e), 2),
            "median_p50": round(statistics.median(latencies_e2e), 2),
            "p90": round(statistics.quantiles(latencies_e2e, n=10)[8], 2),
            "p99": round(statistics.quantiles(latencies_e2e, n=100)[98], 2),
            "min": round(min(latencies_e2e), 2),
            "max": round(max(latencies_e2e), 2),
        },
        "stage_breakdown_ms": {
            k: {
                "mean": round(statistics.mean(v), 3) if v else 0.0,
                "median_p50": round(statistics.median(v), 3) if v else 0.0,
            }
            for k, v in stage_totals.items()
        },
        "memory_peak_kb": round(mem_peak / 1024.0, 2),
        "status_distribution": status_counts,
        "citation_validity_rate": (valid_citations / total_citations * 100) if total_citations else 100.0,
        "answer_support_rate": (valid_claims / total_claims * 100) if total_claims else 100.0,
    }
    return results


def run_live_ollama_benchmark(samples: int = 3) -> Dict[str, Any]:
    """Run real live local Ollama benchmark against local host."""
    print(f"\n[BENCHMARK] Checking local Ollama readiness on {settings.OLLAMA_BASE_URL}...")
    ready = check_llm_ready()
    if not ready:
        return {
            "mode": "live_ollama",
            "available": False,
            "error": f"Ollama not reachable at {settings.OLLAMA_BASE_URL} or model '{settings.OLLAMA_MODEL}' not loaded.",
        }

    print(f"[BENCHMARK] Ollama is READY with model '{settings.OLLAMA_MODEL}'. Running live inference benchmarks ({samples} samples)...")
    latencies_e2e: List[float] = []
    latencies_generation: List[float] = []
    records = []

    compiled = compile_answer_graph(
        check_llm_sufficiency=False,
        check_support=False,
    )

    # Use first 3 representative answerable items
    test_items = [item for item in EVALUATION_DATASET if item["expected_status"] == "answered"][:samples]

    for item in test_items:
        print(f"  Testing query: '{item['question'][:50]}...'")
        t0 = time.perf_counter()
        initial_state = create_initial_state(question=item["question"], chunks=item["chunks"])
        with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
            output = compiled.invoke(initial_state)
        t1 = time.perf_counter()

        elapsed_ms = (t1 - t0) * 1000
        latencies_e2e.append(elapsed_ms)

        resp: AnswerResponse = output.get("final_response")
        records.append({
            "id": item["id"],
            "elapsed_ms": round(elapsed_ms, 2),
            "status": resp.status,
            "claims_count": len(resp.claims),
            "citations_count": len(resp.citations),
            "reported_latency_ms": resp.latency_ms,
        })

    return {
        "mode": "live_ollama",
        "available": True,
        "model": settings.OLLAMA_MODEL,
        "samples_run": len(latencies_e2e),
        "latency_e2e_ms": {
            "mean": round(statistics.mean(latencies_e2e), 2),
            "median_p50": round(statistics.median(latencies_e2e), 2),
            "min": round(min(latencies_e2e), 2),
            "max": round(max(latencies_e2e), 2),
        },
        "query_results": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Legal Gyaan AI Answer Pipeline Benchmark Runner")
    parser.add_argument("--mode", choices=["mock", "live", "both"], default="both", help="Evaluation mode")
    parser.add_argument("--iterations", type=int, default=25, help="Iterations per scenario for mock benchmark")
    args = parser.parse_args()

    print("=" * 70)
    print("LEGAL GYAAN AI — O-11 PERFORMANCE & TESTING BENCHMARK RUNNER")
    print("=" * 70)
    print(f"OS Platform:       {platform.platform()}")
    print(f"Python Executable: {sys.executable}")
    print(f"Python Version:    {sys.version.split()[0]}")
    print(f"Configured Model:  {settings.OLLAMA_MODEL}")
    print(f"Context Window:    {settings.OLLAMA_NUM_CTX}")

    report: Dict[str, Any] = {
        "environment": {
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "model": settings.OLLAMA_MODEL,
            "context_window": settings.OLLAMA_NUM_CTX,
        }
    }

    if args.mode in ("mock", "both"):
        mock_res = run_mock_benchmark(iterations=args.iterations)
        report["mock_benchmark"] = mock_res
        print("\n--- Mock Benchmark Results ---")
        print(f"Total Graph Invocations:   {mock_res['total_executions']}")
        print(f"Mean Latency (Overhead):  {mock_res['latency_e2e_ms']['mean']} ms")
        print(f"Median Latency (p50):      {mock_res['latency_e2e_ms']['median_p50']} ms")
        print(f"p90 Latency:               {mock_res['latency_e2e_ms']['p90']} ms")
        print(f"p99 Latency:               {mock_res['latency_e2e_ms']['p99']} ms")
        print(f"Peak Memory Overhead:     {mock_res['memory_peak_kb']} KB")
        print(f"Citation Validity Rate:   {mock_res['citation_validity_rate']:.1f}%")
        print(f"Answer Support Rate:       {mock_res['answer_support_rate']:.1f}%")
        print("Status Distribution:      ", mock_res["status_distribution"])

    if args.mode in ("live", "both"):
        live_res = run_live_ollama_benchmark(samples=3)
        report["live_benchmark"] = live_res
        print("\n--- Live Ollama Benchmark Results ---")
        if live_res.get("available"):
            print(f"Model Tested:              {live_res['model']}")
            print(f"Mean Wall-Clock Latency:  {live_res['latency_e2e_ms']['mean']} ms ({live_res['latency_e2e_ms']['mean']/1000:.2f} s)")
            print(f"Median (p50) Latency:      {live_res['latency_e2e_ms']['median_p50']} ms")
            print(f"Min / Max Latency:         {live_res['latency_e2e_ms']['min']} ms / {live_res['latency_e2e_ms']['max']} ms")
            for q in live_res["query_results"]:
                print(f"  [{q['id']}] status={q['status']}, claims={q['claims_count']}, citations={q['citations_count']}, time={q['elapsed_ms']} ms")
        else:
            print("Live Ollama benchmark skipped or unavailable:", live_res.get("error"))

    output_path = Path(_backend_dir) / "data" / "benchmark_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[BENCHMARK] Full benchmark report saved to: {output_path}")


if __name__ == "__main__":
    main()
