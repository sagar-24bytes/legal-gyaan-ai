"""
Deterministic & Semantic Verification Module for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 7.5.A & Section 7.5.B).

Owned by Ojasvi.

Performs two-phase verification of generated claims:
Phase 1 (O-05): Deterministic Verification (always runs, non-LLM)
- Validates that every cited alias exists in alias_map and chunk_map.
- Validates that every supporting quotation appears verbatim in the referenced chunk text
  (allowing normalization of case, whitespace, quotation marks, and dashes).
- Preserves original source quotations for final evidence presentation.
- Validates that every claim contains meaningful text and at least one valid citation.
- Produces structured, actionable failure feedback suitable for the O-04 retry prompt.
- No arbitrary quotation length restrictions.

Phase 2 (O-06): Model-Based Support Verification (conservative semantic check)
- Evaluates whether deterministically verified quotations semantically support the candidate claim.
- CRITICAL RULE: Model-based verification may reject a claim, but must NEVER rescue
  a claim that failed deterministic verification.
- Controlled by configuration setting LLM_SUPPORT_CHECK (can be skipped when disabled).
- Evaluates against recovered original source quotations, never unverified model quotes.
"""

import logging
import re
import sys
from pathlib import Path
from typing import Any

# Ensure 'backend' directory is in sys.path
_backend_dir = str(Path(__file__).resolve().parent.parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from pydantic import BaseModel, Field

from app.answer.model import get_support_llm, invoke_llm
from app.answer.prompts import SUPPORT_PROMPT, format_support_quotes
from app.answer.schemas import Claim, SupportDecision
from app.config import settings
from app.errors import AppError
from app.schemas.contracts import RetrievedChunk

logger = logging.getLogger(__name__)

# Punctuation equivalents for flexible quotation matching
_SINGLE_QUOTES = "['\u2018\u2019\u0060\u201a]"
_DOUBLE_QUOTES = '["\u201c\u201d\u201e]'
_DASHES = "[-\u2010\u2011\u2012\u2013\u2014\u2015\u2212]"


def normalize_text_for_matching(text: str) -> str:
    """
    Normalize case, whitespace, quotation marks, and dashes for safe comparison.
    Preserves all words and meaningful characters without aggressive alterations.
    """
    if not text:
        return ""
    # Normalize typographic and smart quotation marks to straight counterparts
    t = text.replace("“", '"').replace("”", '"').replace("„", '"')
    t = t.replace("‘", "'").replace("’", "'").replace("`", "'").replace("‚", "'")
    # Normalize dash variants (hyphen, en-dash, em-dash, horizontal bar, minus) to hyphen-minus
    t = (
        t.replace("—", "-")
        .replace("–", "-")
        .replace("―", "-")
        .replace("‒", "-")
        .replace("−", "-")
        .replace("‐", "-")
        .replace("‑", "-")
    )
    # Collapse multiple whitespace characters (including newlines and tabs) to a single space
    t = " ".join(t.split())
    return t.lower()


def _build_flexible_regex_pattern(quote: str) -> str:
    """
    Build a regex pattern that matches the quote inside chunk text tolerating:
    - Multiple whitespace / line breaks (\\s+)
    - Straight vs typographic single quotes
    - Straight vs typographic double quotes
    - Dash variants
    - Special regex characters safely escaped
    """
    clean = quote.strip()
    tokens = clean.split()
    if not tokens:
        return ""

    token_patterns = []
    for token in tokens:
        chars = []
        for ch in token:
            if ch in "'\u2018\u2019`\u201a":
                chars.append(_SINGLE_QUOTES)
            elif ch in '"\u201c\u201d\u201e':
                chars.append(_DOUBLE_QUOTES)
            elif ch in "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212":
                chars.append(_DASHES)
            else:
                chars.append(re.escape(ch))
        token_patterns.append("".join(chars))

    return r"\s+".join(token_patterns)


def find_quote_in_text(quote: str, chunk_text: str) -> tuple[bool, str | None]:
    """
    Check whether a quotation appears in chunk text and extract the exact original source text.

    Returns:
        (is_found, source_quote)
        If found, source_quote is the exact substring as it appears in chunk_text,
        preserving the original casing, whitespace, and punctuation from the document.
        If not found, returns (False, None).
    """
    clean_quote = (quote or "").strip()
    if not clean_quote or not chunk_text:
        return False, None

    # 1. Direct exact substring match
    start_pos = chunk_text.find(clean_quote)
    if start_pos != -1:
        return True, chunk_text[start_pos : start_pos + len(clean_quote)]

    # 2. Flexible regex match (recovers exact slice from chunk_text)
    pattern = _build_flexible_regex_pattern(clean_quote)
    if pattern:
        try:
            match = re.search(pattern, chunk_text, re.IGNORECASE)
            if match:
                return True, match.group(0)
        except re.error:
            pass

    # 3. Fallback normalized comparison
    norm_quote = normalize_text_for_matching(clean_quote)
    norm_chunk = normalize_text_for_matching(chunk_text)
    if norm_quote and norm_quote in norm_chunk:
        return True, clean_quote

    return False, None


def check_quote_in_text(quote: str, chunk_text: str) -> bool:
    """
    Boolean helper to check whether a quotation appears within chunk text.
    Permits normalization of case, whitespace, quotation marks, and dashes.
    """
    is_found, _ = find_quote_in_text(quote, chunk_text)
    return is_found


class QuoteVerification(BaseModel):
    """Result of verifying an individual quotation."""
    quote: str
    source_quote: str | None = None
    chunk_alias: str
    chunk_id: str | None = None
    is_valid: bool
    error: str | None = None


class ClaimVerificationResult(BaseModel):
    """
    Detailed verification outcome for an individual factual claim.
    Supports both object attribute access and dict-like key access.
    """
    claim_index: int
    claim_text: str
    is_valid: bool
    deterministic_valid: bool | None = None
    support_decision: SupportDecision | None = None
    cited_aliases: list[str] = Field(default_factory=list)
    resolved_chunk_ids: list[str] = Field(default_factory=list)
    valid_quotes: list[str] = Field(default_factory=list)
    source_quotes: list[str] = Field(default_factory=list)
    invalid_quotes: list[str] = Field(default_factory=list)
    quote_results: list[QuoteVerification] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    feedback: str | None = None

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)

    def get(self, item: str, default: Any = None) -> Any:
        return getattr(self, item, default)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


def verify_claims(
    claims: list[Claim],
    alias_map: dict[str, str],
    chunk_map: dict[str, RetrievedChunk],
    check_support: bool = False,
    llm: Any = None,
    raise_on_error: bool = False,
    question: str | None = None,
) -> list[ClaimVerificationResult]:
    """
    Deterministically verify structural and textual integrity of claims against evidence,
    and optionally run semantic support verification (O-06).

    In accordance with Master Plan Version 2.0 §7.5.A & §7.5.B:
    - Phase 1 (Deterministic): Validates aliases, quotations, meaningful text, citations.
    - Phase 2 (Optional Support Check): When check_support=True, evaluates deterministically
      valid claims using the conservative local support LLM.
    - CRITICAL RULE: Support check may reject a claim, but NEVER rescues a deterministic failure.

    Args:
        claims: List of candidate Claim objects from the LLM.
        alias_map: Mapping from alias (e.g. '[C1]') to internal chunk_id.
        chunk_map: Mapping from alias (e.g. '[C1]') to RetrievedChunk object.
        check_support: If True, executes O-06 model-based support verification on valid claims.
        llm: Optional Runnable/LLM instance for support evaluation (defaults to get_support_llm()).
        raise_on_error: If True, raises AppError on model failure instead of rejecting.

    Returns:
        List of ClaimVerificationResult objects, one per input claim.
    """
    results: list[ClaimVerificationResult] = []

    for idx, claim in enumerate(claims, start=1):
        claim_errors: list[str] = []
        cited_aliases: list[str] = []
        resolved_chunk_ids: list[str] = []
        valid_quotes: list[str] = []
        source_quotes: list[str] = []
        invalid_quotes: list[str] = []
        quote_results: list[QuoteVerification] = []

        # 1. Validate claim text
        clean_claim_text = (claim.text or "").strip()
        if not clean_claim_text:
            claim_errors.append("Claim contains no meaningful text.")

        # 2. Validate chunk aliases
        if not claim.chunk_ids:
            claim_errors.append("Claim has no chunk references.")
        else:
            seen_aliases = set()
            for alias in claim.chunk_ids:
                alias_str = str(alias).strip()
                if not alias_str:
                    claim_errors.append("Claim contains an empty or malformed chunk alias.")
                    continue

                if alias_str in seen_aliases:
                    continue
                seen_aliases.add(alias_str)
                cited_aliases.append(alias_str)

                # Check existence in alias_map
                if alias_str not in alias_map:
                    claim_errors.append(f"Unknown evidence alias '{alias_str}'.")
                    continue

                # Check existence in chunk_map
                if alias_str not in chunk_map:
                    claim_errors.append(f"Referenced chunk '{alias_str}' is unavailable.")
                    continue

                real_id = alias_map[alias_str]
                if real_id not in resolved_chunk_ids:
                    resolved_chunk_ids.append(real_id)

        # 3. Validate supporting quotations
        if not claim.supporting_quotes:
            claim_errors.append("Claim has no supporting quotations.")
        else:
            seen_quotes = set()
            for quote in claim.supporting_quotes:
                quote_str = (quote or "").strip()
                if not quote_str:
                    claim_errors.append("Empty supporting quotation supplied.")
                    continue

                if quote_str in seen_quotes:
                    continue
                seen_quotes.add(quote_str)

                # Locate quote within the specific chunks cited by this claim
                located_in_alias: str | None = None
                located_in_chunk_id: str | None = None
                located_source_quote: str | None = None

                for alias in cited_aliases:
                    if alias in chunk_map:
                        chunk_obj = chunk_map[alias]
                        found, src_quote = find_quote_in_text(quote_str, chunk_obj.text)
                        if found:
                            located_in_alias = alias
                            located_in_chunk_id = chunk_obj.chunk_id
                            located_source_quote = src_quote
                            break

                if located_in_alias is not None:
                    valid_quotes.append(quote_str)
                    source_quotes.append(located_source_quote or quote_str)
                    quote_results.append(
                        QuoteVerification(
                            quote=quote_str,
                            source_quote=located_source_quote or quote_str,
                            chunk_alias=located_in_alias,
                            chunk_id=located_in_chunk_id,
                            is_valid=True,
                        )
                    )
                else:
                    invalid_quotes.append(quote_str)
                    quote_err = (
                        f"Supporting quotation '{quote_str}' not found in the cited chunk: {cited_aliases}."
                    )
                    claim_errors.append(quote_err)
                    quote_results.append(
                        QuoteVerification(
                            quote=quote_str,
                            source_quote=None,
                            chunk_alias="unknown",
                            chunk_id=None,
                            is_valid=False,
                            error=quote_err,
                        )
                    )

        # 4. Enforce at least one valid citation (valid alias + resolved chunk ID + valid quote)
        if (len(resolved_chunk_ids) == 0 or len(valid_quotes) == 0) and "Claim has no valid citation." not in claim_errors:
            claim_errors.append("Claim has no valid citation.")

        # 5. Determine overall deterministic claim validity
        deterministic_is_valid = (
            len(claim_errors) == 0
            and len(resolved_chunk_ids) > 0
            and len(valid_quotes) > 0
            and len(invalid_quotes) == 0
        )

        # 6. Build actionable failure feedback for retry prompt
        feedback: str | None = None
        if not deterministic_is_valid:
            feedback = f"Claim {idx} ('{clean_claim_text}'): " + "; ".join(claim_errors)

        results.append(
            ClaimVerificationResult(
                claim_index=idx,
                claim_text=clean_claim_text,
                is_valid=deterministic_is_valid,
                deterministic_valid=deterministic_is_valid,
                support_decision=None,
                cited_aliases=cited_aliases,
                resolved_chunk_ids=resolved_chunk_ids,
                valid_quotes=valid_quotes,
                source_quotes=source_quotes,
                invalid_quotes=invalid_quotes,
                quote_results=quote_results,
                errors=claim_errors,
                feedback=feedback,
            )
        )

    # Phase 2: If support check requested, run O-06 model-based verification
    if check_support:
        verify_claims_support(
            results,
            llm=llm,
            check_support=True,
            raise_on_error=raise_on_error,
            chunk_map=chunk_map,
            question=question,
        )

    return results


def _build_support_contexts(
    cited_aliases: list[str],
    chunk_map: dict[str, RetrievedChunk] | None,
) -> tuple[str, str]:
    """
    Build <cited_source_context> and <document_structural_context> from chunk_map
    for the cited aliases without altering deterministic quotations.
    """
    if not chunk_map:
        return "[No cited source context provided]", "[No additional document structural context provided]"

    cited_set = set(cited_aliases)
    cited_doc_ids = {
        getattr(chunk_map[a], "document_id", None)
        for a in cited_aliases
        if a in chunk_map
    }
    cited_parts: list[str] = []
    structural_parts: list[str] = []

    for alias, chunk in chunk_map.items():
        text = (getattr(chunk, "text", None) or "").strip()
        if not text:
            continue
        if alias in cited_set:
            cited_parts.append(f"{alias}\n{text}")
        else:
            doc_id = getattr(chunk, "document_id", None)
            if not cited_doc_ids or doc_id in cited_doc_ids:
                structural_parts.append(f"{alias}\n{text}")

    cited_ctx = "\n\n".join(cited_parts) if cited_parts else "[No cited source context provided]"
    structural_ctx = (
        "\n\n".join(structural_parts)
        if structural_parts
        else "[No additional document structural context provided]"
    )
    return cited_ctx, structural_ctx


def verify_claim_support(
    claim_text: str,
    source_quotes: list[str],
    llm: Any = None,
    raise_on_error: bool = False,
    question: str | None = None,
    cited_source_context: str | None = None,
    document_structural_context: str | None = None,
) -> SupportDecision:
    """
    Evaluate whether a candidate factual claim is semantically supported by verified source quotations.

    In accordance with Master Plan Version 2.0 §7.5.B:
    - Receives the claim text and verified source quotations recovered by O-05,
      along with optional user question and retrieved chunk/structural context.
    - Evaluates using conservative semantic reasoning (rejects extrapolation, distortion, contradiction).
    - Uses local structured Qwen2.5 7B model.
    - Does not mark uncertain or failing LLM output as supported.
    """
    clean_claim = (claim_text or "").strip()
    if not clean_claim:
        return SupportDecision(
            supported=False,
            reason="Claim contains no meaningful text to evaluate.",
        )

    if not source_quotes:
        return SupportDecision(
            supported=False,
            reason="No verified supporting quotations provided for semantic evaluation.",
        )

    # Format the verified source quotations and optional structural contexts
    formatted_quotes = format_support_quotes(source_quotes)
    prompt_kwargs: dict[str, Any] = {
        "claim_text": clean_claim,
        "quote": formatted_quotes,
    }
    if question and question.strip():
        prompt_kwargs["user_question"] = question.strip()
    if cited_source_context and cited_source_context.strip():
        prompt_kwargs["cited_source_context"] = cited_source_context.strip()
    if document_structural_context and document_structural_context.strip():
        prompt_kwargs["document_structural_context"] = document_structural_context.strip()

    prompt_messages = SUPPORT_PROMPT.format_messages(**prompt_kwargs)

    runner = llm if llm is not None else get_support_llm()

    try:
        raw_decision = invoke_llm(runner, prompt_messages)
        if isinstance(raw_decision, SupportDecision):
            return raw_decision
        if isinstance(raw_decision, dict):
            return SupportDecision.model_validate(raw_decision)
        if hasattr(raw_decision, "supported"):
            return SupportDecision(
                supported=bool(raw_decision.supported),
                reason=getattr(raw_decision, "reason", None),
            )
        # If output cannot be parsed
        logger.warning("Support model returned unparsable decision: %s", raw_decision)
        if raise_on_error:
            raise AppError("LLM_UNAVAILABLE", "Support model returned invalid structured output format.")
        return SupportDecision(
            supported=False,
            reason="Support verification model returned invalid structured output format.",
        )
    except AppError:
        if raise_on_error:
            raise
        logger.warning("Support verification LLM unavailable.")
        return SupportDecision(
            supported=False,
            reason="Support verification failed: local LLM service is unavailable.",
        )
    except Exception as exc:
        logger.warning("Support verification failed: %s", exc)
        if raise_on_error:
            raise AppError("LLM_UNAVAILABLE", f"Support verification error: {str(exc)}") from exc
        return SupportDecision(
            supported=False,
            reason=f"Support verification failed: {str(exc)}",
        )


def verify_claims_support(
    results: list[ClaimVerificationResult],
    llm: Any = None,
    check_support: bool | None = None,
    raise_on_error: bool = False,
    chunk_map: dict[str, RetrievedChunk] | None = None,
    question: str | None = None,
) -> list[ClaimVerificationResult]:
    """
    Run model-based support verification (O-06) on deterministically verified claims.

    Critical rules (Master Plan §7.5.B):
    1. Deterministic verification remains authoritative: claims failing deterministic verification
       (is_valid=False) are NEVER sent to the support model and are NEVER rescued.
    2. Only deterministically valid claims are evaluated.
    3. If the support model rejects a claim (supported=False), the claim is marked is_valid=False.
    4. If check_support is False or settings.LLM_SUPPORT_CHECK is False, this step is skipped entirely.
    """
    should_run = (
        check_support
        if check_support is not None
        else getattr(settings, "LLM_SUPPORT_CHECK", True)
    )

    for r in results:
        # Ensure deterministic_valid reflects O-05 outcome
        if r.deterministic_valid is None:
            r.deterministic_valid = r.is_valid

        # CRITICAL RULE: If deterministic verification failed, NEVER evaluate or rescue
        if not r.deterministic_valid:
            continue

        # If support checking is disabled, preserve deterministic validity
        if not should_run:
            continue

        # Evaluate semantic support against verified source_quotes with chunk structural context
        cited_ctx, structural_ctx = _build_support_contexts(r.cited_aliases, chunk_map)
        decision = verify_claim_support(
            claim_text=r.claim_text,
            source_quotes=r.source_quotes,
            llm=llm,
            raise_on_error=raise_on_error,
            question=question,
            cited_source_context=cited_ctx,
            document_structural_context=structural_ctx,
        )
        r.support_decision = decision

        if not decision.supported:
            r.is_valid = False
            reason_text = decision.reason or "Semantic support verification failed."
            err_msg = f"Claim is not supported by verified evidence: {reason_text}"
            r.errors.append(err_msg)
            r.feedback = f"Claim {r.claim_index} ('{r.claim_text}'): " + "; ".join(r.errors)

    return results


def format_verification_feedback(
    results: list[ClaimVerificationResult] | list[dict[str, Any]],
) -> str:
    """
    Format verification results into an actionable feedback string
    to be passed directly into O-04's RETRY_PROMPT ({feedback}).
    """
    failed_items = []
    for r in results:
        is_valid = r.get("is_valid") if isinstance(r, dict) else r.is_valid
        if not is_valid:
            fb = r.get("feedback") if isinstance(r, dict) else r.feedback
            if fb:
                failed_items.append(f"- {fb}")

    if not failed_items:
        return "All claims passed verification."

    return "Verification identified the following issues in the previous attempt:\n" + "\n".join(failed_items)
