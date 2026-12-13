"""
Deterministic Final Response Assembly Module for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Sections 5.4-5.7, 7.5-7.9, 8.1).

Owned by Ojasvi.

Transforms verified claims, retrieved evidence, and verification records into
the approved frozen shared contracts:
- Citation (metadata derived exclusively from original RetrievedChunk)
- AnswerClaim (with accurate zero-based citation_indices)
- AnswerResponse (with bracketed [1] markers, deduplicated citations, latency, and status)

CRITICAL RULES:
1. Grounded only in verified claims; unverified or rejected claims are never included.
2. Metadata (source_name, page, url, title) comes exclusively from original RetrievedChunk.
3. Quotations use the exact original source text recovered during deterministic verification.
4. Deterministic citation deduplication based on (chunk_id, exact_source_quote).
5. Accurate zero-based citation_indices; human-readable one-based [1], [2] markers.
6. Pure deterministic execution; no LLM calls for response formatting.
"""

import logging
import sys
import time
from pathlib import Path
from typing import Any

# Ensure 'backend' directory is in sys.path
_backend_dir = str(Path(__file__).resolve().parent.parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from app.answer.graph_state import AnswerGraphState
from app.answer.schemas import Claim
from app.answer.verifier import find_quote_in_text, normalize_text_for_matching
from app.schemas.contracts import AnswerClaim, AnswerResponse, Citation, RetrievedChunk

logger = logging.getLogger(__name__)

STANDARD_ABSTAIN_MSG = (
    "I could not find enough support in the selected source to answer this question."
)
STANDARD_CLARIFY_MSG = (
    "The provided question is too vague or ambiguous to identify the relevant clause. "
    "Please clarify your question."
)


def deduplicate_warnings(warnings: list[str]) -> list[str]:
    """Deduplicate warning strings while preserving chronological order."""
    seen: set[str] = set()
    deduped: list[str] = []
    for w in warnings:
        w_clean = w.strip()
        if w_clean and w_clean not in seen:
            seen.add(w_clean)
            deduped.append(w_clean)
    return deduped


def format_claim_with_citations(claim_text: str, citation_indices: list[int]) -> str:
    """
    Format an atomic claim text with one-based bracketed citation markers.

    Example:
    claim_text = "The agreement begins on 1 January 2026."
    citation_indices = [0]
    Output: "The agreement begins on 1 January 2026 [1]."

    citation_indices = [0, 1]
    Output: "The agreement begins on 1 January 2026 [1][2]."
    """
    clean_text = (claim_text or "").strip()
    if not clean_text:
        return ""

    # Generate one-based bracketed display markers, e.g. [1], [2]
    markers = ", ".join(f"[{idx + 1}]" for idx in citation_indices)

    # Strip any trailing sentence punctuation to insert citation markers before terminal period
    stripped = clean_text.rstrip(".?! \t")
    if markers:
        return f"{stripped} {markers}."
    return f"{stripped}."


def assemble_answer_response(state: AnswerGraphState) -> AnswerResponse:
    """
    Deterministically assemble the final AnswerResponse adhering to shared contracts.

    In accordance with Master Plan Version 2.0 §7.7 and §8.1:
    - Gathers verified claims across attempts (Gen 1 valid_claims + Gen 2 verified claims).
    - Resolves evidence aliases [C1], [C2] into original RetrievedChunk metadata.
    - Preserves exact source quotations from deterministic verification.
    - Deduplicates Citation objects by (chunk_id, exact_quote).
    - Maps 0-based citation_indices into AnswerClaim objects.
    - Assembles human-readable answer text with bracketed [1] markers.
    - Computes end-to-end execution latency in integer milliseconds.
    - Determines final status: 'answered', 'partially_answered', 'abstained', 'needs_clarification'.

    Args:
        state: Final AnswerGraphState populated by LangGraph execution.

    Returns:
        Validated Pydantic AnswerResponse instance.
    """
    # Calculate end-to-end latency in integer milliseconds
    latency_ms: int = 0
    if state.start_time is not None:
        latency_ms = max(0, int((time.perf_counter() - state.start_time) * 1000))

    accumulated_warnings = list(state.warnings)

    # -------------------------------------------------------------------------
    # 1. Ambiguous Question Path -> needs_clarification
    # -------------------------------------------------------------------------
    if state.sufficiency and state.sufficiency.ambiguous_question:
        return AnswerResponse(
            status="needs_clarification",
            answer=STANDARD_CLARIFY_MSG,
            claims=[],
            citations=[],
            warnings=deduplicate_warnings(
                accumulated_warnings + ["Question flagged as ambiguous."]
            ),
            retry_count=state.retry_count,
            latency_ms=latency_ms,
        )

    # -------------------------------------------------------------------------
    # 2. Insufficient Evidence Before Generation -> abstained
    # -------------------------------------------------------------------------
    if state.sufficiency and not state.sufficiency.sufficient:
        return AnswerResponse(
            status="abstained",
            answer=STANDARD_ABSTAIN_MSG,
            claims=[],
            citations=[],
            warnings=deduplicate_warnings(
                accumulated_warnings + ["Evidence deemed insufficient before generation."]
            ),
            retry_count=state.retry_count,
            latency_ms=latency_ms,
        )

    # -------------------------------------------------------------------------
    # 3. Gather Verified Claims and Align with Verification Records
    # -------------------------------------------------------------------------
    verified_pairs: list[tuple[Claim, dict[str, Any] | None]] = []
    seen_claim_keys: set[tuple[str, tuple[str, ...]]] = set()

    # A. Include preserved verified claims from Generation 1 (if retry occurred)
    if state.first_verification_results:
        for r in state.first_verification_results:
            if r.get("is_valid") is True:
                c_text = r.get("claim_text", "")
                matching_claim = next(
                    (c for c in state.valid_claims if c.text == c_text),
                    None,
                )
                if not matching_claim:
                    matching_claim = Claim(
                        text=c_text,
                        chunk_ids=r.get("cited_aliases", []),
                        supporting_quotes=r.get("source_quotes", []) or r.get("valid_quotes", []),
                    )
                claim_key = (
                    normalize_text_for_matching(matching_claim.text),
                    tuple(sorted(matching_claim.chunk_ids)),
                )
                if claim_key not in seen_claim_keys:
                    seen_claim_keys.add(claim_key)
                    verified_pairs.append((matching_claim, r))
    elif state.valid_claims:
        # State populated with valid_claims directly (e.g. fixtures or preserved state)
        for c in state.valid_claims:
            claim_key = (
                normalize_text_for_matching(c.text),
                tuple(sorted(c.chunk_ids)),
            )
            if claim_key not in seen_claim_keys:
                seen_claim_keys.add(claim_key)
                verified_pairs.append((c, None))

    # B. Include newly verified claims from current attempt (Gen 2 or Gen 1 if no retry)
    for idx, r in enumerate(state.verification_results):
        if r.get("is_valid") is True and idx < len(state.claims):
            claim_obj = state.claims[idx]
            claim_key = (
                normalize_text_for_matching(claim_obj.text),
                tuple(sorted(claim_obj.chunk_ids)),
            )
            if claim_key not in seen_claim_keys:
                seen_claim_keys.add(claim_key)
                verified_pairs.append((claim_obj, r))

    # -------------------------------------------------------------------------
    # 4. Check for Empty Verified Claims -> abstained
    # -------------------------------------------------------------------------
    if not verified_pairs:
        return AnswerResponse(
            status="abstained",
            answer=STANDARD_ABSTAIN_MSG,
            claims=[],
            citations=[],
            warnings=deduplicate_warnings(
                accumulated_warnings
                + ["No factual claims survived deterministic and semantic verification."]
            ),
            retry_count=state.retry_count,
            latency_ms=latency_ms,
        )

    # -------------------------------------------------------------------------
    # 5. Build Deduplicated Citations and AnswerClaims
    # -------------------------------------------------------------------------
    citations_list: list[Citation] = []
    citation_index_map: dict[tuple[str, str], int] = {}
    assembled_claims: list[AnswerClaim] = []
    formatted_sentences: list[str] = []

    for claim_obj, v_record in verified_pairs:
        claim_citation_indices: list[int] = []

        # Extract verified quote results from verification record
        valid_quote_entries: list[dict[str, Any]] = []
        if v_record and v_record.get("quote_results"):
            valid_quote_entries = [
                q for q in v_record["quote_results"] if q.get("is_valid")
            ]

        # If verification record exists with quote_results, use them
        if valid_quote_entries:
            for q_entry in valid_quote_entries:
                alias = q_entry.get("chunk_alias") or ""
                chunk_id = q_entry.get("chunk_id")
                quote_text = q_entry.get("source_quote") or q_entry.get("quote") or ""

                # Resolve original chunk object
                chunk_obj = state.chunk_map.get(alias)
                if not chunk_obj and chunk_id:
                    # Find by real chunk_id in chunks
                    chunk_obj = next(
                        (c for c in state.chunks if c.chunk_id == chunk_id),
                        None,
                    )

                if not chunk_obj or not quote_text:
                    accumulated_warnings.append(
                        f"Could not resolve chunk metadata for alias '{alias}'."
                    )
                    continue

                # Deduplicate citation by (chunk_id, exact_source_quote)
                dedup_key = (chunk_obj.chunk_id, quote_text)
                if dedup_key not in citation_index_map:
                    new_idx = len(citations_list)
                    citation = Citation(
                        chunk_id=chunk_obj.chunk_id,
                        quote=quote_text,
                        source_type=chunk_obj.source_type,
                        source_name=chunk_obj.source_name,
                        page=chunk_obj.page,
                        url=chunk_obj.url,
                        title=chunk_obj.title,
                    )
                    citations_list.append(citation)
                    citation_index_map[dedup_key] = new_idx

                c_idx = citation_index_map[dedup_key]
                if c_idx not in claim_citation_indices:
                    claim_citation_indices.append(c_idx)

        # Fallback if quote_results was not available (e.g. from valid_claims directly)
        if not claim_citation_indices:
            for alias in claim_obj.chunk_ids:
                chunk_obj = state.chunk_map.get(alias)
                if not chunk_obj:
                    accumulated_warnings.append(
                        f"Could not resolve evidence alias '{alias}' for claim '{claim_obj.text}'."
                    )
                    continue

                # Locate quote within chunk
                for raw_quote in claim_obj.supporting_quotes:
                    found, src_quote = find_quote_in_text(raw_quote, chunk_obj.text)
                    if found and src_quote:
                        dedup_key = (chunk_obj.chunk_id, src_quote)
                        if dedup_key not in citation_index_map:
                            new_idx = len(citations_list)
                            citation = Citation(
                                chunk_id=chunk_obj.chunk_id,
                                quote=src_quote,
                                source_type=chunk_obj.source_type,
                                source_name=chunk_obj.source_name,
                                page=chunk_obj.page,
                                url=chunk_obj.url,
                                title=chunk_obj.title,
                            )
                            citations_list.append(citation)
                            citation_index_map[dedup_key] = new_idx

                        c_idx = citation_index_map[dedup_key]
                        if c_idx not in claim_citation_indices:
                            claim_citation_indices.append(c_idx)

        # Ensure every accepted claim has at least one valid citation
        if not claim_citation_indices:
            accumulated_warnings.append(
                f"Claim '{claim_obj.text}' had no resolvable citations and was omitted from final output."
            )
            continue

        claim_citation_indices.sort()
        assembled_claim = AnswerClaim(
            text=claim_obj.text,
            citation_indices=claim_citation_indices,
        )
        assembled_claims.append(assembled_claim)

        # Format natural-language sentence with citation markers [1], [2]
        formatted_sentence = format_claim_with_citations(
            claim_text=claim_obj.text,
            citation_indices=claim_citation_indices,
        )
        if formatted_sentence:
            formatted_sentences.append(formatted_sentence)

    # If all claims failed citation resolution -> abstained
    if not assembled_claims:
        return AnswerResponse(
            status="abstained",
            answer=STANDARD_ABSTAIN_MSG,
            claims=[],
            citations=[],
            warnings=deduplicate_warnings(
                accumulated_warnings
                + ["All claims failed citation metadata resolution."]
            ),
            retry_count=state.retry_count,
            latency_ms=latency_ms,
        )

    # -------------------------------------------------------------------------
    # 6. Assemble Final Natural Language Text & Determine Status
    # -------------------------------------------------------------------------
    final_answer_text = " ".join(formatted_sentences)

    # Determine whether any claims in the final answer attempt failed or were omitted.
    # Historical failures from Pass 1 (state.failed_claims) remain preserved in state
    # for diagnostics, but do not downgrade status to 'partially_answered' when Pass 2
    # successfully replaces them with fully verified claims.
    has_current_failures = any(not r.get("is_valid") for r in state.verification_results)
    had_omitted_final_claims = len(assembled_claims) < len(state.claims)
    empty_retry_with_prior_failures = (
        state.retry_count > 0 and not state.claims and bool(state.failed_claims)
    )
    insufficient_flag = bool(
        state.generated_answer and state.generated_answer.insufficient_evidence
    )

    any_claim_rejected = (
        has_current_failures
        or had_omitted_final_claims
        or empty_retry_with_prior_failures
        or insufficient_flag
    )

    if any_claim_rejected:
        status = "partially_answered"
        accumulated_warnings.append(
            "Some claims failed verification or could not be supported and were omitted."
        )
    else:
        status = "answered"

    if state.retry_count > 0:
        accumulated_warnings.append(
            f"Answer refined after {state.retry_count} revision retry."
        )

    return AnswerResponse(
        status=status,
        answer=final_answer_text,
        claims=assembled_claims,
        citations=citations_list,
        warnings=deduplicate_warnings(accumulated_warnings),
        retry_count=state.retry_count,
        latency_ms=latency_ms,
    )
