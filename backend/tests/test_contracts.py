"""
Unit tests for shared contracts in backend/app/schemas/contracts.py (Task F-02).
"""

import pytest
from pydantic import ValidationError

from backend.app.schemas.contracts import (
    SourceType,
    IngestResult,
    RetrievedChunk,
    Citation,
    AnswerClaim,
    AnswerResponse,
)


VALID_DOC_ID = "doc_" + "a" * 32
ANOTHER_VALID_DOC_ID = "doc_" + "0123456789abcdef0123456789abcdef"


# ============================================================================
# SourceType Tests
# ============================================================================

def test_source_type_values():
    """Verify all 5 permitted source types construct valid IngestResult/RetrievedChunk."""
    valid_types = ["pdf", "txt", "text", "image", "url"]
    for st in valid_types:
        ingest = IngestResult(
            document_id=VALID_DOC_ID,
            source_type=st,
            source_name="test_file",
            num_chunks=1,
            content_hash="abc123hash",
        )
        assert ingest.source_type == st


def test_source_type_invalid():
    """Verify unapproved source types are rejected."""
    with pytest.raises(ValidationError):
        IngestResult(
            document_id=VALID_DOC_ID,
            source_type="docx",  # invalid
            source_name="test_file",
            num_chunks=1,
            content_hash="abc123hash",
        )


# ============================================================================
# IngestResult Tests
# ============================================================================

def test_ingest_result_valid_minimal():
    """Verify valid construction with only required fields."""
    res = IngestResult(
        document_id=VALID_DOC_ID,
        source_type="pdf",
        source_name="lease.pdf",
        num_chunks=3,
        content_hash="hash_value",
    )
    assert res.document_id == VALID_DOC_ID
    assert res.source_type == "pdf"
    assert res.source_name == "lease.pdf"
    assert res.num_chunks == 3
    assert res.content_hash == "hash_value"
    assert res.title is None
    assert res.url is None
    assert res.num_pages is None
    assert res.duplicate_of is None
    assert res.warnings == []


def test_ingest_result_valid_all_fields():
    """Verify valid construction with all optional fields provided."""
    res = IngestResult(
        document_id=VALID_DOC_ID,
        source_type="url",
        source_name="https://example.com/terms",
        title="Terms of Service",
        url="https://example.com/terms",
        num_pages=5,
        num_chunks=10,
        content_hash="hash_full",
        duplicate_of=ANOTHER_VALID_DOC_ID,
        warnings=["Duplicate detected", "OCR fallback used"],
    )
    assert res.title == "Terms of Service"
    assert res.url == "https://example.com/terms"
    assert res.num_pages == 5
    assert res.duplicate_of == ANOTHER_VALID_DOC_ID
    assert len(res.warnings) == 2


def test_ingest_result_document_id_pattern():
    """Verify document_id must follow 'doc_' + 32 hex characters."""
    # Invalid: missing prefix
    with pytest.raises(ValidationError):
        IngestResult(
            document_id="a" * 32,
            source_type="txt",
            source_name="doc.txt",
            num_chunks=1,
            content_hash="h",
        )

    # Invalid: non-hex characters
    with pytest.raises(ValidationError):
        IngestResult(
            document_id="doc_" + "z" * 32,
            source_type="txt",
            source_name="doc.txt",
            num_chunks=1,
            content_hash="h",
        )

    # Invalid: wrong length
    with pytest.raises(ValidationError):
        IngestResult(
            document_id="doc_" + "a" * 31,
            source_type="txt",
            source_name="doc.txt",
            num_chunks=1,
            content_hash="h",
        )


def test_ingest_result_num_chunks_validation():
    """Verify num_chunks must be >= 1 for a successful ingestion."""
    # num_chunks = 0 must fail
    with pytest.raises(ValidationError):
        IngestResult(
            document_id=VALID_DOC_ID,
            source_type="pdf",
            source_name="empty.pdf",
            num_chunks=0,
            content_hash="h",
        )

    # num_chunks = -1 must fail
    with pytest.raises(ValidationError):
        IngestResult(
            document_id=VALID_DOC_ID,
            source_type="pdf",
            source_name="empty.pdf",
            num_chunks=-1,
            content_hash="h",
        )

    # num_chunks = 1 must pass
    res = IngestResult(
        document_id=VALID_DOC_ID,
        source_type="pdf",
        source_name="valid.pdf",
        num_chunks=1,
        content_hash="h",
    )
    assert res.num_chunks == 1


def test_ingest_result_independent_warnings_list():
    """Verify default warnings list is an independent instance per model."""
    res1 = IngestResult(
        document_id=VALID_DOC_ID,
        source_type="pdf",
        source_name="file1.pdf",
        num_chunks=1,
        content_hash="h1",
    )
    res2 = IngestResult(
        document_id=ANOTHER_VALID_DOC_ID,
        source_type="pdf",
        source_name="file2.pdf",
        num_chunks=1,
        content_hash="h2",
    )
    res1.warnings.append("Warning 1")
    assert "Warning 1" in res1.warnings
    assert "Warning 1" not in res2.warnings


# ============================================================================
# RetrievedChunk Tests
# ============================================================================

def test_retrieved_chunk_valid_minimal():
    """Verify RetrievedChunk valid construction with required fields."""
    chunk = RetrievedChunk(
        chunk_id="chunk_001",
        document_id=VALID_DOC_ID,
        text="A tenant must provide 30 days notice.",
        source_type="pdf",
        source_name="lease.pdf",
        chunk_index=0,
    )
    assert chunk.chunk_id == "chunk_001"
    assert chunk.document_id == VALID_DOC_ID
    assert chunk.page is None
    assert chunk.score is None
    assert chunk.section_heading is None


def test_retrieved_chunk_score_bounds():
    """Verify retrieval score must be between -1.0 and 1.0 inclusive when supplied."""
    # Boundary values: -1.0 and 1.0
    c_min = RetrievedChunk(
        chunk_id="c1",
        document_id=VALID_DOC_ID,
        text="Sample text",
        source_type="txt",
        source_name="terms.txt",
        chunk_index=0,
        score=-1.0,
    )
    assert c_min.score == -1.0

    c_max = RetrievedChunk(
        chunk_id="c2",
        document_id=VALID_DOC_ID,
        text="Sample text",
        source_type="txt",
        source_name="terms.txt",
        chunk_index=1,
        score=1.0,
    )
    assert c_max.score == 1.0

    # Intermediate value
    c_mid = RetrievedChunk(
        chunk_id="c3",
        document_id=VALID_DOC_ID,
        text="Sample text",
        source_type="txt",
        source_name="terms.txt",
        chunk_index=2,
        score=0.825,
    )
    assert c_mid.score == 0.825

    # Invalid: > 1.0
    with pytest.raises(ValidationError):
        RetrievedChunk(
            chunk_id="c4",
            document_id=VALID_DOC_ID,
            text="Sample text",
            source_type="txt",
            source_name="terms.txt",
            chunk_index=3,
            score=1.001,
        )

    # Invalid: < -1.0
    with pytest.raises(ValidationError):
        RetrievedChunk(
            chunk_id="c5",
            document_id=VALID_DOC_ID,
            text="Sample text",
            source_type="txt",
            source_name="terms.txt",
            chunk_index=4,
            score=-1.001,
        )


# ============================================================================
# Citation & AnswerClaim Tests
# ============================================================================

def test_citation_construction():
    """Verify valid Citation construction and metadata preservation."""
    cit = Citation(
        chunk_id="c_001",
        quote="30 days notice before terminating",
        source_type="pdf",
        source_name="agreement.pdf",
        page=2,
        title="Termination Clause",
    )
    assert cit.chunk_id == "c_001"
    assert cit.quote == "30 days notice before terminating"
    assert cit.page == 2
    assert cit.url is None


def test_answer_claim_construction():
    """Verify AnswerClaim construction with valid citation indices."""
    claim = AnswerClaim(
        text="The tenant has to give 30 days notice.",
        citation_indices=[0, 1],
    )
    assert claim.text == "The tenant has to give 30 days notice."
    assert claim.citation_indices == [0, 1]


def test_answer_claim_default_empty_indices():
    """Verify citation_indices defaults to an empty list."""
    claim = AnswerClaim(text="General statement.")
    assert claim.citation_indices == []


# ============================================================================
# AnswerResponse Tests
# ============================================================================

def test_answer_response_supported_statuses():
    """Verify all 4 supported answer statuses."""
    valid_statuses = ["answered", "partially_answered", "abstained", "needs_clarification"]
    for st in valid_statuses:
        resp = AnswerResponse(
            status=st,
            answer="Test answer",
        )
        assert resp.status == st


def test_answer_response_invalid_status():
    """Verify unsupported status raises ValidationError."""
    with pytest.raises(ValidationError):
        AnswerResponse(
            status="unknown_status",  # invalid
            answer="Test answer",
        )


def test_answer_response_retry_count_validation():
    """Verify retry_count must be 0 or 1."""
    # 0 is valid
    r0 = AnswerResponse(status="answered", answer="Ans", retry_count=0)
    assert r0.retry_count == 0

    # 1 is valid
    r1 = AnswerResponse(status="answered", answer="Ans", retry_count=1)
    assert r1.retry_count == 1

    # 2 is invalid
    with pytest.raises(ValidationError):
        AnswerResponse(status="answered", answer="Ans", retry_count=2)

    # -1 is invalid
    with pytest.raises(ValidationError):
        AnswerResponse(status="answered", answer="Ans", retry_count=-1)


def test_answer_response_citation_indices_validation_success():
    """Verify valid citation indices resolve to citations."""
    cit0 = Citation(
        chunk_id="c0",
        quote="Quote 0",
        source_type="txt",
        source_name="file.txt",
    )
    cit1 = Citation(
        chunk_id="c1",
        quote="Quote 1",
        source_type="txt",
        source_name="file.txt",
    )
    claims = [
        AnswerClaim(text="Claim 1", citation_indices=[0]),
        AnswerClaim(text="Claim 2", citation_indices=[0, 1]),
    ]

    resp = AnswerResponse(
        status="answered",
        answer="Valid answer",
        claims=claims,
        citations=[cit0, cit1],
    )
    assert len(resp.claims) == 2
    assert len(resp.citations) == 2


def test_answer_response_citation_indices_out_of_bounds():
    """Verify out-of-bounds citation indices trigger ValidationError."""
    cit0 = Citation(
        chunk_id="c0",
        quote="Quote 0",
        source_type="txt",
        source_name="file.txt",
    )
    # Only 1 citation (index 0). Index 1 is out of bounds.
    claims = [
        AnswerClaim(text="Claim with out of bounds index", citation_indices=[1]),
    ]
    with pytest.raises(ValidationError):
        AnswerResponse(
            status="answered",
            answer="Invalid answer",
            claims=claims,
            citations=[cit0],
        )

    # Negative index is out of bounds
    claims_neg = [
        AnswerClaim(text="Claim with negative index", citation_indices=[-1]),
    ]
    with pytest.raises(ValidationError):
        AnswerResponse(
            status="answered",
            answer="Invalid answer",
            claims=claims_neg,
            citations=[cit0],
        )


def test_answer_response_independent_mutable_lists():
    """Verify claims, citations, and warnings are independent list instances."""
    resp1 = AnswerResponse(status="abstained", answer="No evidence")
    resp2 = AnswerResponse(status="abstained", answer="No evidence")

    resp1.warnings.append("Warning from resp1")
    assert "Warning from resp1" in resp1.warnings
    assert "Warning from resp1" not in resp2.warnings
