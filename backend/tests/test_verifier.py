"""
Unit tests for deterministic verification in backend/app/answer/verifier.py (Task O-05).
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Section 7.5.A).

Covers all 26 required verification rules and regressions:
- Alias tests (1-5)
- Quotation tests (6-14)
- Claim and citation tests (15-24)
- Length-rule regressions (25-26)
- Result dict-like access and serialization (27)
"""

import pytest

from app.answer.schemas import Claim
from app.answer.verifier import (
    ClaimVerificationResult,
    QuoteVerification,
    check_quote_in_text,
    find_quote_in_text,
    format_verification_feedback,
    normalize_text_for_matching,
    verify_claims,
)
from app.schemas.contracts import RetrievedChunk


VALID_DOC_ID = "doc_" + "1" * 32

LONG_LEGAL_CLAUSE = (
    "In the event of any default or breach by the Tenant in the due and punctual performance "
    "or observance of any covenant, condition, or agreement contained herein, the Landlord shall "
    "have the immediate right, without prior notice or demand, to re-enter the Leased Premises and "
    "take possession thereof, and thereupon this Lease shall terminate absolutely, but without prejudice "
    "to the rights of the Landlord to recover any arrears of rent or damages for any preceding breach."
)


@pytest.fixture
def sample_evidence():
    """Provides a synthetic multi-chunk evidence map for testing."""
    chunk1 = RetrievedChunk(
        chunk_id="chunk_lease_001",
        document_id=VALID_DOC_ID,
        text=(
            "A tenant must provide 30 days' notice before terminating the rental agreement. "
            "All pre-termination inspections must be scheduled in advance."
        ),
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
    chunk3_long = RetrievedChunk(
        chunk_id="chunk_lease_003",
        document_id=VALID_DOC_ID,
        text=LONG_LEGAL_CLAUSE,
        source_type="pdf",
        source_name="rental_agreement.pdf",
        page=3,
        chunk_index=2,
    )

    alias_map = {
        "[C1]": "chunk_lease_001",
        "[C2]": "chunk_lease_002",
        "[C3]": "chunk_lease_003",
    }
    chunk_map = {
        "[C1]": chunk1,
        "[C2]": chunk2,
        "[C3]": chunk3_long,
    }
    return alias_map, chunk_map


# ============================================================================
# ALIAS TESTS (1-5)
# ============================================================================

def test_01_valid_alias(sample_evidence):
    """Test 1: Valid alias [C1] exists and resolves correctly to chunk_lease_001."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant has to provide 30 days notice to terminate.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    results = verify_claims([claim], alias_map, chunk_map)

    assert len(results) == 1
    res = results[0]
    assert res.is_valid is True
    assert res.cited_aliases == ["[C1]"]
    assert res.resolved_chunk_ids == ["chunk_lease_001"]
    assert res.errors == []


def test_02_unknown_alias(sample_evidence):
    """Test 2: Unknown alias [C9] not present in alias_map fails verification."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The agreement specifies notice terms.",
        chunk_ids=["[C9]"],
        supporting_quotes=["30 days' notice"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is False
    assert any("Unknown evidence alias '[C9]'" in err for err in res.errors)
    assert res.feedback is not None
    assert "[C9]" in res.feedback


def test_03_alias_resolving_to_missing_chunk(sample_evidence):
    """Test 3: Alias present in alias_map but pointing to missing chunk in chunk_map fails."""
    alias_map, chunk_map = sample_evidence
    broken_alias_map = dict(alias_map)
    broken_alias_map["[C4]"] = "missing_chunk_id"
    # Note: chunk_map does NOT contain [C4]

    claim = Claim(
        text="Clause text from unindexed chunk.",
        chunk_ids=["[C4]"],
        supporting_quotes=["some quote"],
    )

    results = verify_claims([claim], broken_alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is False
    assert any("Referenced chunk '[C4]' is unavailable" in err for err in res.errors)


def test_04_multiple_aliases(sample_evidence):
    """Test 4: Multiple valid aliases [C1] and [C2] resolved and verified."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Termination requires notice and deposit will be refunded in 15 days.",
        chunk_ids=["[C1]", "[C2]"],
        supporting_quotes=[
            "30 days' notice before terminating",
            "refunded within 15 days",
        ],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert set(res.cited_aliases) == {"[C1]", "[C2]"}
    assert set(res.resolved_chunk_ids) == {"chunk_lease_001", "chunk_lease_002"}
    assert len(res.valid_quotes) == 2


def test_05_inconsistent_alias_chunk_mappings(sample_evidence):
    """Test 5: Claim with one valid alias [C1] and one unknown alias [C9] fails verification."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Notice is required and arbitrary condition applies.",
        chunk_ids=["[C1]", "[C9]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is False
    assert any("Unknown evidence alias '[C9]'" in err for err in res.errors)


# ============================================================================
# QUOTATION TESTS (6-14)
# ============================================================================

def test_06_exact_quotation_match(sample_evidence):
    """Test 6: Exact verbatim quotation matches chunk text directly."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Notice required.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating the rental agreement."],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert res.valid_quotes == ["30 days' notice before terminating the rental agreement."]


def test_07_case_insensitive_match(sample_evidence):
    """Test 7: Quotation matching tolerates uppercase and lowercase differences."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Notice required.",
        chunk_ids=["[C1]"],
        supporting_quotes=["A TENANT MUST PROVIDE 30 DAYS' NOTICE"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert len(res.valid_quotes) == 1


def test_08_leading_trailing_whitespace(sample_evidence):
    """Test 8: Quotation matching tolerates leading and trailing whitespace and newlines."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Notice required.",
        chunk_ids=["[C1]"],
        supporting_quotes=["  \n\t  30 days' notice before terminating  \n  "],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert len(res.valid_quotes) == 1


def test_09_multiple_spaces_and_line_breaks(sample_evidence):
    """Test 9: Quotation matching tolerates internal multiple spaces, tabs, and line wraps."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Notice required.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30   days'\n\nnotice   before\tterminating"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert len(res.valid_quotes) == 1


def test_10_straight_versus_typographic_quotation_marks(sample_evidence):
    """Test 10: Straight apostrophe in chunk text matches typographic curly apostrophe in quote."""
    alias_map, chunk_map = sample_evidence
    # Chunk text has straight apostrophe: 30 days' notice
    # Quote provides curly apostrophe: 30 days’ notice
    claim = Claim(
        text="Notice required.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days’ notice before terminating"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert len(res.valid_quotes) == 1


def test_11_equivalent_dash_characters(sample_evidence):
    """Test 11: Hyphen in chunk text matches em-dash or en-dash in quote."""
    alias_map, chunk_map = sample_evidence
    # Chunk text has hyphen: pre-termination
    # Quote provides em-dash: pre—termination
    claim = Claim(
        text="Inspections must be scheduled.",
        chunk_ids=["[C1]"],
        supporting_quotes=["pre—termination inspections"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert len(res.valid_quotes) == 1


def test_12_quotation_missing_from_referenced_chunk(sample_evidence):
    """Test 12: Fabricated quotation missing from cited chunk fails verification."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Termination can occur without notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=["tenant may terminate immediately without any notice whatsoever"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is False
    assert len(res.invalid_quotes) == 1
    assert any("Supporting quotation" in err and "not found in the cited chunk" in err for err in res.errors)


def test_13_quotation_existing_only_in_unrelated_chunk(sample_evidence):
    """Test 13: Quotation existing in [C2] is rejected if claim only cites [C1]."""
    alias_map, chunk_map = sample_evidence
    # "refunded within 15 days" is in [C2], but claim cites ONLY [C1]
    claim = Claim(
        text="Deposit refund timeline.",
        chunk_ids=["[C1]"],
        supporting_quotes=["refunded within 15 days"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is False
    assert len(res.invalid_quotes) == 1
    assert any("Supporting quotation" in err and "not found in the cited chunk" in err for err in res.errors)


def test_14_original_source_quotation_preserved_in_result(sample_evidence):
    """
    Test 14: Quotation matching normalizes for comparison, but the original source text
    from the retrieved chunk is preserved in source_quote / source_quotes for display.
    """
    alias_map, chunk_map = sample_evidence
    # Model sends quote with curly quote and all-caps
    claim = Claim(
        text="Notice required.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 DAYS’ NOTICE BEFORE TERMINATING"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True

    # Check QuoteVerification item
    quote_res = res.quote_results[0]
    assert quote_res.is_valid is True
    # The source_quote preserves the exact casing and punctuation from chunk1
    assert quote_res.source_quote == "30 days' notice before terminating"
    # The original model quotation is preserved un-lowercased in quote
    assert quote_res.quote == "30 DAYS’ NOTICE BEFORE TERMINATING"
    # ClaimVerificationResult preserves both
    assert res.source_quotes == ["30 days' notice before terminating"]
    assert res.valid_quotes == ["30 DAYS’ NOTICE BEFORE TERMINATING"]


# ============================================================================
# CLAIM AND CITATION TESTS (15-24)
# ============================================================================

def test_15_valid_meaningful_claim_with_valid_evidence(sample_evidence):
    """Test 15: Valid meaningful legal claim backed by valid evidence passes."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="A tenant is legally obligated to give 30 days notice to end the lease.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert res.claim_index == 1
    assert res.claim_text == "A tenant is legally obligated to give 30 days notice to end the lease."
    assert res.errors == []
    assert res.feedback is None


def test_16_empty_claim_rejected(sample_evidence):
    """Test 16: Claim with empty text is rejected as having no meaningful content."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is False
    assert any("Claim contains no meaningful text." in err for err in res.errors)


def test_17_whitespace_only_claim_rejected(sample_evidence):
    """Test 17: Claim with whitespace-only text is rejected."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="   \n\t  ",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is False
    assert any("Claim contains no meaningful text." in err for err in res.errors)


def test_18_claim_with_no_references_rejected(sample_evidence):
    """Test 18: Claim with empty chunk_ids list is rejected."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant has to provide 30 days notice.",
        chunk_ids=[],
        supporting_quotes=["30 days' notice before terminating"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is False
    assert any("Claim has no chunk references." in err for err in res.errors)
    assert any("Claim has no valid citation." in err for err in res.errors)


def test_19_claim_with_no_supporting_quotes_rejected(sample_evidence):
    """Test 19: Claim citing an alias but providing no supporting quotations is rejected."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The tenant has to provide 30 days notice.",
        chunk_ids=["[C1]"],
        supporting_quotes=[],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is False
    assert any("Claim has no supporting quotations." in err for err in res.errors)
    assert any("Claim has no valid citation." in err for err in res.errors)


def test_20_claim_without_any_valid_citation_rejected(sample_evidence):
    """Test 20: Claim with citations that all fail quote matching has 0 valid citations and is rejected."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="The agreement specifies immediate termination.",
        chunk_ids=["[C1]"],
        supporting_quotes=["fabricated quote that does not exist"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is False
    assert len(res.valid_quotes) == 0
    assert any("Claim has no valid citation." in err for err in res.errors)


def test_21_multiple_claims_independent_outcomes(sample_evidence):
    """Test 21: In a multi-claim answer, valid claims pass and invalid claims fail independently."""
    alias_map, chunk_map = sample_evidence
    valid_claim = Claim(
        text="Notice required is 30 days.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )
    invalid_claim = Claim(
        text="Deposit penalty is $500.",
        chunk_ids=["[C1]"],
        supporting_quotes=["penalty of $500"],  # Not in [C1]
    )

    results = verify_claims([valid_claim, invalid_claim], alias_map, chunk_map)
    assert len(results) == 2
    assert results[0].is_valid is True
    assert results[0].feedback is None
    assert results[1].is_valid is False
    assert results[1].feedback is not None


def test_22_empty_claims_list(sample_evidence):
    """Test 22: Empty claims list returns empty verification results safely."""
    alias_map, chunk_map = sample_evidence
    results = verify_claims([], alias_map, chunk_map)
    assert results == []


def test_23_duplicate_references_handled_consistently(sample_evidence):
    """Test 23: Duplicate aliases and duplicate quotations are deduplicated cleanly without errors."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Notice required.",
        chunk_ids=["[C1]", "[C1]"],
        supporting_quotes=[
            "30 days' notice before terminating",
            "30 days' notice before terminating",
        ],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert res.cited_aliases == ["[C1]"]
    assert len(res.valid_quotes) == 1


def test_24_actionable_and_stable_failure_feedback(sample_evidence):
    """Test 24: format_verification_feedback produces actionable, structured feedback for retry prompt."""
    alias_map, chunk_map = sample_evidence
    claim1 = Claim(
        text="Notice required.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )
    claim2 = Claim(
        text="Unknown clause asserted.",
        chunk_ids=["[C99]"],
        supporting_quotes=["some quotation"],
    )

    results = verify_claims([claim1, claim2], alias_map, chunk_map)
    feedback_str = format_verification_feedback(results)

    assert "Claim 2 ('Unknown clause asserted.')" in feedback_str
    assert "Unknown evidence alias '[C99]'" in feedback_str
    assert "Claim 1" not in feedback_str  # Claim 1 passed, must not appear in retry feedback


# ============================================================================
# LENGTH-RULE REGRESSION TESTS (25-26)
# ============================================================================

def test_25_no_arbitrary_15_character_minimum_restriction(sample_evidence):
    """
    Test 25: Master Plan Version 2.0 does not specify a 15-character minimum for quotations.
    Short quotations (e.g. 7 characters: '30 days') must be accepted if present in the chunk.
    """
    alias_map, chunk_map = sample_evidence
    short_quote = "30 days"  # exactly 7 characters < 15
    claim = Claim(
        text="The notice period is 30 days.",
        chunk_ids=["[C1]"],
        supporting_quotes=[short_quote],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert short_quote in res.valid_quotes
    assert res.errors == []


def test_26_no_arbitrary_400_character_maximum_restriction(sample_evidence):
    """
    Test 26: Master Plan Version 2.0 does not specify a 400-character maximum for quotations.
    Long quotations (> 400 characters) must be accepted if present verbatim in the chunk.
    """
    alias_map, chunk_map = sample_evidence
    long_quote = LONG_LEGAL_CLAUSE  # 448 characters > 400
    assert len(long_quote) > 400

    claim = Claim(
        text="Landlord possesses immediate re-entry rights upon breach.",
        chunk_ids=["[C3]"],
        supporting_quotes=[long_quote],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]
    assert res.is_valid is True
    assert long_quote in res.valid_quotes
    assert res.errors == []


# ============================================================================
# RESULT MODEL ACCESS AND SERIALIZATION (27)
# ============================================================================

def test_27_result_dict_like_access_and_serialization(sample_evidence):
    """Test 27: ClaimVerificationResult supports both attribute access, dict key access, and model_dump."""
    alias_map, chunk_map = sample_evidence
    claim = Claim(
        text="Notice required.",
        chunk_ids=["[C1]"],
        supporting_quotes=["30 days' notice before terminating"],
    )

    results = verify_claims([claim], alias_map, chunk_map)
    res = results[0]

    # Object attribute access
    assert res.is_valid is True
    assert res.claim_index == 1

    # Dict-like item and get access
    assert res["is_valid"] is True
    assert res["claim_index"] == 1
    assert res.get("is_valid") is True
    assert res.get("nonexistent_key", "default_val") == "default_val"

    # Serialization to dict
    d = res.to_dict()
    assert isinstance(d, dict)
    assert d["is_valid"] is True
    assert d["resolved_chunk_ids"] == ["chunk_lease_001"]
    assert "source_quotes" in d
    assert d["source_quotes"] == ["30 days' notice before terminating"]
