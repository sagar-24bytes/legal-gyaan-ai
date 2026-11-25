"""
LangGraph Workflow Nodes and Routing Functions for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Sections 7.5, 7.6, 7.7, 7.8, and 7.9).

Owned by Ojasvi.

Contains individual node implementations and conditional edge routers for the
answer generation, verification, retry, and abstention StateGraph:
- Node 1: receive_evidence (alias & chunk map initialization)
- Node 2: check_sufficiency (O-07 evidence sufficiency pre-checks & model check)
- Node 3: generate_answer (O-04 prompt & local Ollama structured answer generation)
- Node 4: verify_answer (O-05 deterministic & O-06 semantic support verification)
- Node 5: retry_answer (O-09 corrective feedback, claim partitioning & retry loop)
- Routing: route_sufficiency, route_verification (strictly enforces MAX_RETRIES=1)
- Terminal Handlers: finalize_handler, abstain_handler, clarification_handler, error_handler
"""

import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable

# Ensure 'backend' directory is in sys.path
_backend_dir = str(Path(__file__).resolve().parent.parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from app.answer.assembly import assemble_answer_response

from app.answer.graph_state import AnswerGraphState
from app.answer.model import get_structured_llm, get_support_llm, invoke_llm
from app.answer.prompts import (
    format_claims_for_retry,
    format_evidence_chunks,
    get_generation_prompt,
    get_retry_prompt,
)
from app.answer.schemas import Claim, GeneratedAnswer
from app.answer.sufficiency import check_evidence_sufficiency
from app.answer.verifier import normalize_text_for_matching, verify_claims
from app.config import settings
from app.errors import AppError
from app.schemas.contracts import AnswerResponse, RetrievedChunk

logger = logging.getLogger(__name__)


# ============================================================================
# Helper Functions: Claim Deduplication & Corrective Feedback
# ============================================================================

def deduplicate_claims(claims: list[Claim]) -> list[Claim]:
    """
    Deduplicate a list of Claim objects while preserving order.
    Normalizes claim text and compares sorted cited chunk aliases.
    Does not merge materially different claims.
    """
    seen_keys: set[tuple[str, tuple[str, ...]]] = set()
    deduped: list[Claim] = []
    for c in claims:
        norm_text = normalize_text_for_matching(c.text)
        sorted_aliases = tuple(sorted(str(a) for a in c.chunk_ids))
        key = (norm_text, sorted_aliases)
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(c)
    return deduped


def construct_retry_feedback(
    failed_claims: list[dict[str, Any]],
    alias_map: dict[str, str],
) -> str:
    """
    Construct clear, actionable, per-claim corrective feedback for the retry prompt.

    In accordance with Master Plan §7.6.5 and Task O-09:
    - Identifies invalid or missing aliases.
    - Identifies missing or fabricated quotations.
    - Identifies claims rejected by semantic support check.
    - Instructs the model to remove unsupported assertions or generate narrower,
      strictly supported replacement claims.
    - Avoids generic instructions.
    """
    if not failed_claims:
        return "All claims passed verification."

    valid_aliases_str = ", ".join(alias_map.keys()) if alias_map else "[none]"
    feedback_lines: list[str] = []

    for idx, r in enumerate(failed_claims, start=1):
        c_idx = r.get("claim_index", idx)
        c_text = r.get("claim_text", "")
        sup = r.get("support_decision") or {}
        errs = r.get("errors", [])
        invalid_quotes = r.get("invalid_quotes", [])
        cited_aliases = r.get("cited_aliases", [])

        specific_issues: list[str] = []

        # 1. Alias issues
        for a in cited_aliases:
            if a not in alias_map:
                specific_issues.append(
                    f"Referenced alias '{a}' does not exist in the evidence. Valid aliases are: {valid_aliases_str}."
                )

        # 2. Quotation issues
        if invalid_quotes:
            for q in invalid_quotes:
                specific_issues.append(
                    f"Quotation '{q}' was NOT found verbatim in the cited excerpt(s). Supporting quotations must be exact, verbatim substrings."
                )
        elif not r.get("valid_quotes"):
            specific_issues.append("No valid supporting quotation from the cited excerpt was provided.")

        # 3. Semantic support issues
        if sup and not sup.get("supported", True):
            reason = sup.get("reason", "Quotation does not directly support the claim assertion.")
            specific_issues.append(
                f"Semantic support check failed: {reason}. Do not extrapolate or assert facts beyond what the quotation explicitly establishes."
            )

        # 4. Other structural errors
        for err in errs:
            if err not in " ".join(specific_issues):
                specific_issues.append(err)

        issue_desc = "; ".join(specific_issues) if specific_issues else "Claim is not supported by the cited evidence."
        feedback_lines.append(
            f"Failed Claim {c_idx} ('{c_text}'):\n"
            f"  Specific Issues: {issue_desc}\n"
            f"  Action Required: Either remove this claim entirely, or revise it to state ONLY what is strictly, directly, and verbatim established by the available evidence excerpts."
        )

    return "\n\n".join(feedback_lines)


# ============================================================================
# 1. Node: receive_evidence
# ============================================================================

def receive_evidence_node(state: AnswerGraphState) -> dict[str, Any]:
    """
    Receive the question and retrieved chunks.
    Construct the evidence alias map ([C1], [C2], etc.) and chunk map if not already present.
    Preserves original retrieved chunks and initializes state counters.
    """
    alias_map = dict(state.alias_map)
    chunk_map = dict(state.chunk_map)

    # Initialize mappings if empty
    if not alias_map or not chunk_map:
        for idx, chunk in enumerate(state.chunks, start=1):
            alias = f"[C{idx}]"
            alias_map[alias] = chunk.chunk_id
            chunk_map[alias] = chunk

    start_time = state.start_time if state.start_time is not None else time.perf_counter()

    return {
        "alias_map": alias_map,
        "chunk_map": chunk_map,
        "retry_count": state.retry_count or 0,
        "warnings": list(state.warnings),
        "valid_claims": list(state.valid_claims),
        "start_time": start_time,
    }


# ============================================================================
# 2. Node: check_sufficiency
# ============================================================================

def make_check_sufficiency_node(
    llm: Any = None,
    check_llm: bool | None = None,
) -> Callable[[AnswerGraphState], dict[str, Any]]:
    """Factory creating a check_sufficiency node with optional injected LLM."""
    def node(state: AnswerGraphState) -> dict[str, Any]:
        try:
            decision = check_evidence_sufficiency(
                question=state.question,
                chunks=state.chunks,
                check_llm=check_llm,
                llm=llm,
            )
            # Detect infrastructure failure from sufficiency check without masking
            if decision.reason and ("local LLM service is unavailable" in decision.reason or "Sufficiency evaluation failed" in decision.reason):
                return {
                    "error": decision.reason,
                    "error_code": "LLM_UNAVAILABLE",
                    "error_stage": "sufficiency",
                    "warnings": state.warnings + [f"Sufficiency check error: {decision.reason}"],
                }
            return {"sufficiency": decision}
        except AppError as exc:
            logger.warning("check_sufficiency LLM error: %s", exc)
            return {
                "error": str(exc),
                "error_code": getattr(exc, "code", "LLM_UNAVAILABLE"),
                "error_stage": "sufficiency",
                "warnings": state.warnings + [f"Sufficiency check error: {str(exc)}"],
            }
        except Exception as exc:
            logger.error("Unexpected check_sufficiency error: %s", exc)
            return {
                "error": str(exc),
                "error_code": "LLM_UNAVAILABLE",
                "error_stage": "sufficiency",
                "warnings": state.warnings + [f"Sufficiency check exception: {str(exc)}"],
            }

    return node


check_sufficiency_node = make_check_sufficiency_node()


# ============================================================================
# 3. Node: generate_answer
# ============================================================================

def make_generate_answer_node(
    llm: Any = None,
) -> Callable[[AnswerGraphState], dict[str, Any]]:
    """Factory creating a generate_answer node with optional injected LLM."""
    def node(state: AnswerGraphState) -> dict[str, Any]:
        clean_q = (state.question or "").strip()
        evidence_text = format_evidence_chunks(state.chunks)

        # In O-09, if retry_count > 0, execute revision pass with RETRY_PROMPT
        if state.retry_count > 0 and state.retry_feedback:
            prev_claims = (
                state.first_generated_answer.claims
                if state.first_generated_answer
                else state.claims
            )
            formatted_prev = format_claims_for_retry(prev_claims)
            prompt_messages = get_retry_prompt().format_messages(
                question=clean_q,
                evidence=evidence_text,
                previous_claims=formatted_prev,
                feedback=state.retry_feedback,
            )
        else:
            prompt_messages = get_generation_prompt().format_messages(
                question=clean_q,
                evidence=evidence_text,
            )

        runner = llm if llm is not None else get_structured_llm(schema=GeneratedAnswer)

        try:
            raw_answer = invoke_llm(runner, prompt_messages)
            if isinstance(raw_answer, GeneratedAnswer):
                answer_obj = raw_answer
            elif isinstance(raw_answer, dict):
                answer_obj = GeneratedAnswer.model_validate(raw_answer)
            elif isinstance(raw_answer, list):
                # Handle edge case where local model outputs a raw list of claim items
                parsed_claims = []
                for item in raw_answer:
                    if isinstance(item, dict):
                        text = item.get("text") or item.get("claim") or ""
                        chunk_ids = item.get("chunk_ids") or item.get("evidence") or []
                        if isinstance(chunk_ids, str):
                            chunk_ids = [chunk_ids]
                        quotes = item.get("supporting_quotes") or item.get("quote") or []
                        if isinstance(quotes, str):
                            quotes = [quotes]
                        if text:
                            parsed_claims.append(Claim(text=text, chunk_ids=chunk_ids, supporting_quotes=quotes))
                answer_obj = GeneratedAnswer(claims=parsed_claims, insufficient_evidence=not bool(parsed_claims))
            else:
                answer_obj = GeneratedAnswer(claims=[], insufficient_evidence=True)

            return {
                "generated_answer": answer_obj,
                "claims": list(answer_obj.claims),
            }
        except AppError as exc:
            logger.warning("generate_answer LLM error: %s", exc)
            fallback = GeneratedAnswer(claims=[], insufficient_evidence=True)
            return {
                "generated_answer": fallback,
                "claims": [],
                "error": str(exc),
                "error_code": getattr(exc, "code", "LLM_UNAVAILABLE"),
                "error_stage": "generation",
                "warnings": state.warnings + [f"Generation failed: {str(exc)}"],
            }
        except Exception as exc:
            logger.error("Unexpected generate_answer error: %s", exc)
            fallback = GeneratedAnswer(claims=[], insufficient_evidence=True)
            return {
                "generated_answer": fallback,
                "claims": [],
                "error": str(exc),
                "error_code": "LLM_UNAVAILABLE",
                "error_stage": "generation",
                "warnings": state.warnings + [f"Generation exception: {str(exc)}"],
            }

    return node


generate_answer_node = make_generate_answer_node()


# ============================================================================
# 4. Node: verify_answer
# ============================================================================

def make_verify_answer_node(
    llm: Any = None,
    check_support: bool | None = None,
) -> Callable[[AnswerGraphState], dict[str, Any]]:
    """Factory creating a verify_answer node with optional injected support LLM."""
    def node(state: AnswerGraphState) -> dict[str, Any]:
        should_support = (
            check_support
            if check_support is not None
            else getattr(settings, "LLM_SUPPORT_CHECK", True)
        )

        results = verify_claims(
            claims=state.claims,
            alias_map=state.alias_map,
            chunk_map=state.chunk_map,
            check_support=should_support,
            llm=llm,
        )

        serialized_results = [r.to_dict() for r in results]
        return {"verification_results": serialized_results}

    return node


verify_answer_node = make_verify_answer_node()


# ============================================================================
# 5. Node: retry_answer (Task O-09)
# ============================================================================

def retry_answer_node(state: AnswerGraphState) -> dict[str, Any]:
    """
    Prepare corrective feedback and archive Generation 1 state for the retry pass.

    In accordance with Master Plan Version 2.0 §7.6.5:
    - Strictly enforces MAX_RETRIES = 1.
    - Partitions Generation 1 claims into valid and failed.
    - Preserves independently verified claims in state.valid_claims.
    - Constructs clear, actionable failure feedback for unsupported claims.
    - Archives Generation 1 outputs (first_generated_answer, first_verification_results).
    - Transitions to generate_answer with retry_count incremented to 1.
    """
    # Defensive guard: never allow more than one retry
    if state.retry_count >= settings.MAX_RETRIES:
        logger.warning(
            "retry_answer_node called but retry_count is already %d (MAX_RETRIES=%d).",
            state.retry_count,
            settings.MAX_RETRIES,
        )
        return {}

    new_retry_count = state.retry_count + 1

    # 1. Partition Generation 1 claims
    gen1_valid_claims: list[Claim] = []
    failed_claims: list[dict[str, Any]] = []

    for idx, r in enumerate(state.verification_results):
        if r.get("is_valid") is True:
            c_idx = r.get("claim_index", -1) - 1
            if 0 <= c_idx < len(state.claims):
                gen1_valid_claims.append(state.claims[c_idx])
            else:
                gen1_valid_claims.append(
                    Claim(
                        text=r.get("claim_text", ""),
                        chunk_ids=r.get("cited_aliases", []),
                        supporting_quotes=r.get("source_quotes", []) or r.get("valid_quotes", []),
                    )
                )
        else:
            failed_claims.append(r)

    # 2. Preserve valid claims across attempts
    accumulated_valid = deduplicate_claims(state.valid_claims + gen1_valid_claims)

    # 3. Construct specific corrective feedback
    feedback_text = construct_retry_feedback(
        failed_claims=failed_claims,
        alias_map=state.alias_map,
    )

    # 4. Archive Generation 1 state
    first_gen_ans = state.first_generated_answer or state.generated_answer
    first_v_res = list(state.first_verification_results or state.verification_results)

    return {
        "retry_count": new_retry_count,
        "first_generated_answer": first_gen_ans,
        "first_verification_results": first_v_res,
        "valid_claims": accumulated_valid,
        "failed_claims": failed_claims,
        "retry_feedback": feedback_text,
        "warnings": state.warnings + [f"Executing retry revision pass (attempt {new_retry_count})."],
    }


# Backward-compatibility alias for O-08 test fixtures
retry_handler_node = retry_answer_node


# ============================================================================
# 6. Conditional Edge Routers
# ============================================================================

def route_sufficiency(state: AnswerGraphState | dict[str, Any]) -> str:
    """
    Route after check_sufficiency node:
    - 'error' if an infrastructure failure occurred (e.g. LLM_UNAVAILABLE).
    - 'needs_clarification' if question is ambiguous.
    - 'insufficient' if evidence is inadequate to answer.
    - 'sufficient' to proceed to generate_answer.
    """
    err = state.error if isinstance(state, AnswerGraphState) else state.get("error")
    if err:
        return "error"

    suff = state.sufficiency if isinstance(state, AnswerGraphState) else state.get("sufficiency")
    if suff is None:
        return "insufficient"
    if getattr(suff, "ambiguous_question", False):
        return "needs_clarification"
    if not getattr(suff, "sufficient", False):
        return "insufficient"
    return "sufficient"


def route_verification(state: AnswerGraphState | dict[str, Any]) -> str:
    """
    Route after verify_answer node:
    - 'error' if an infrastructure error occurred.
    - 'valid' if all claims are verified.
    - 'retry' if any claim failed and retry_count < MAX_RETRIES (1).
    - 'partial' if retry pass completed and some valid claims survived.
    - 'abstain' if retry pass completed and zero valid claims survived.
    """
    err = state.error if isinstance(state, AnswerGraphState) else state.get("error")
    if err:
        return "error"

    retry_count = state.retry_count if isinstance(state, AnswerGraphState) else state.get("retry_count", 0)
    gen_ans = state.generated_answer if isinstance(state, AnswerGraphState) else state.get("generated_answer")
    claims = state.claims if isinstance(state, AnswerGraphState) else state.get("claims", [])
    v_results = state.verification_results if isinstance(state, AnswerGraphState) else state.get("verification_results", [])

    all_valid = (
        bool(claims)
        and bool(v_results)
        and (not (gen_ans and getattr(gen_ans, "insufficient_evidence", False)))
        and all(r.get("is_valid") is True for r in v_results)
    )

    if all_valid:
        return "valid"

    # If any claims failed or evidence was marked insufficient:
    if retry_count < settings.MAX_RETRIES:
        return "retry"

    # Retry count >= MAX_RETRIES: strictly prohibit further retries
    valid_claims = state.valid_claims if isinstance(state, AnswerGraphState) else state.get("valid_claims", [])
    has_any_valid = bool(valid_claims) or any(r.get("is_valid") is True for r in v_results)
    if has_any_valid:
        return "partial"
    return "abstain"


# ============================================================================
# 7. Terminal Handlers
# ============================================================================

def abstain_handler_node(state: AnswerGraphState) -> dict[str, Any]:
    """
    Terminal node for genuine evidence abstention.
    Returns the exact Master Plan Version 2.0 §7.6 standard abstention message.
    """
    latency_ms = 0
    if state.start_time is not None:
        latency_ms = max(0, int((time.perf_counter() - state.start_time) * 1000))

    response = AnswerResponse(
        status="abstained",
        answer="I could not find enough support in the selected source to answer this question.",
        claims=[],
        citations=[],
        warnings=list(state.warnings) + ["Evidence deemed insufficient."],
        retry_count=state.retry_count,
        latency_ms=latency_ms,
    )
    return {"final_response": response}


def clarification_handler_node(state: AnswerGraphState) -> dict[str, Any]:
    """Terminal node for ambiguous questions requiring user clarification."""
    latency_ms = 0
    if state.start_time is not None:
        latency_ms = max(0, int((time.perf_counter() - state.start_time) * 1000))

    response = AnswerResponse(
        status="needs_clarification",
        answer="The provided question is too vague or ambiguous to identify the relevant clause. Please clarify your question.",
        claims=[],
        citations=[],
        warnings=list(state.warnings) + ["Question flagged as ambiguous."],
        retry_count=state.retry_count,
        latency_ms=latency_ms,
    )
    return {"final_response": response}


def finalize_handler_node(state: AnswerGraphState) -> dict[str, Any]:
    """
    Terminal node for answer finalization (O-10).
    Delegates to assemble_answer_response to construct the final validated AnswerResponse.
    """
    # Collect newly verified claims from current attempt
    newly_verified: list[Claim] = [
        state.claims[i]
        for i, r in enumerate(state.verification_results)
        if r.get("is_valid") and i < len(state.claims)
    ]
    # Deduplicate verified claims across attempts while preserving order
    all_verified: list[Claim] = []
    seen_texts: set[str] = set()
    for c in list(state.valid_claims) + newly_verified:
        norm = c.text.strip().lower()
        if norm not in seen_texts:
            seen_texts.add(norm)
            all_verified.append(c)

    response = assemble_answer_response(state)
    return {
        "final_response": response,
        "valid_claims": all_verified,
    }


def error_handler_node(state: AnswerGraphState) -> dict[str, Any]:
    """
    Terminal node handling infrastructure errors (e.g. LLM_UNAVAILABLE).
    Raises AppError so infrastructure failures bubble cleanly without masking.
    """
    code = state.error_code or "LLM_UNAVAILABLE"
    msg = state.error or "Local LLM service is unavailable. Please verify Ollama is running."
    raise AppError(code=code, message=msg)
