"""
Unit tests for Task O-10: Final Response Assembly.
Authoritative source: docs/MASTER_PLAN.pdf (Version 2.0, Sections 5.4-5.7, 7.5-7.9, 8.1).

Covers all 55 required scenarios across 7 test suites:
Suite A: Citation Construction (Tests 1-9)
Suite B: Citation Deduplication (Tests 10-15)
Suite C: Citation Index Mapping (Tests 16-22)
Suite D: Answer Text Assembly (Tests 23-30)
Suite E: Status Mapping (Tests 31-39)
Suite F: Latency, Warnings, and Edge Cases (Tests 40-47)
Suite G: Shared Contract and Graph Integration (Tests 48-55)

All tests execute completely offline without live Ollama.
"""

import json
import time
from unittest.mock import MagicMock, patch
import pytest

from app.answer.assembly import (
    STANDARD_ABSTAIN_MSG,
    STANDARD_CLARIFY_MSG,
    assemble_answer_response,
    deduplicate_warnings,
    format_claim_with_citations,
)
from app.answer.graph import (
    build_answer_graph,
    compile_answer_graph,
    run_answer_graph,
)
from app.answer.graph_nodes import (
    abstain_handler_node,
    clarification_handler_node,
    finalize_handler_node,
)
from app.answer.graph_state import AnswerGraphState, create_initial_state
from app.answer.schemas import (
    Claim,
    GeneratedAnswer,
    SufficiencyDecision,
)
from app.schemas.contracts import (
    AnswerClaim,
    AnswerResponse,
    Citation,
    RetrievedChunk,
)

VALID_DOC_ID = "doc_" + "1" * 32


# ---------------------------------------------------------------------------
# Fixture Helpers
# ---------------------------------------------------------------------------
def make_chunk(
    chunk_id: str = "chunk_001",
    text: str = "The lease shall commence on January 1, 2026. The tenant pays $1,200 per month.",
    source_type: str = "pdf",
    source_name: str = "Lease_Agreement_2026.pdf",
    page: int | None = 4,
    url: str | None = "https://example.com/docs/lease.pdf",
    title: str | None = "Commercial Lease Agreement",
    chunk_index: int = 0,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=VALID_DOC_ID,
        text=text,
        source_type=source_type,
        source_name=source_name,
        page=page,
        url=url,
        title=title,
        chunk_index=chunk_index,
    )


def make_test_state(
    chunks: list[RetrievedChunk] | None = None,
    question: str = "When does the lease commence and what is the rent?",
) -> AnswerGraphState:
    if chunks is None:
        chunks = [make_chunk()]
    state = create_initial_state(question=question, chunks=chunks)
    # create_initial_state initializes start_time, alias_map, chunk_map
    return state


# ===========================================================================
# Suite A: Citation Construction (Tests 1-9)
# ===========================================================================

def test_01_citation_derives_source_name_from_retrieved_chunk():
    """Test 1: Citation derives source_name from original RetrievedChunk, not LLM."""
    chunk = make_chunk(source_name="Official_Statute_2026.pdf")
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(
            text="The lease starts in 2026.",
            chunk_ids=["[C1]"],
            supporting_quotes=["The lease shall commence on January 1, 2026."],
        )
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "The lease starts in 2026.",
            "cited_aliases": ["[C1]"],
            "source_quotes": ["The lease shall commence on January 1, 2026."],
            "quote_results": [
                {
                    "is_valid": True,
                    "chunk_alias": "[C1]",
                    "chunk_id": chunk.chunk_id,
                    "source_quote": "The lease shall commence on January 1, 2026.",
                }
            ],
        }
    ]

    response = assemble_answer_response(state)
    assert len(response.citations) == 1
    assert response.citations[0].source_name == "Official_Statute_2026.pdf"


def test_02_citation_derives_page_number_from_retrieved_chunk():
    """Test 2: Citation derives page number from original RetrievedChunk."""
    chunk = make_chunk(page=42)
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(
            text="Rent is $1,200.",
            chunk_ids=["[C1]"],
            supporting_quotes=["The tenant pays $1,200 per month."],
        )
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Rent is $1,200.",
            "cited_aliases": ["[C1]"],
            "quote_results": [
                {
                    "is_valid": True,
                    "chunk_alias": "[C1]",
                    "chunk_id": chunk.chunk_id,
                    "source_quote": "The tenant pays $1,200 per month.",
                }
            ],
        }
    ]

    response = assemble_answer_response(state)
    assert response.citations[0].page == 42


def test_03_citation_derives_url_from_retrieved_chunk():
    """Test 3: Citation derives url from original RetrievedChunk."""
    chunk = make_chunk(url="https://legal-gyaan.ai/agreements/2026.pdf")
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(
            text="Rent is $1,200.",
            chunk_ids=["[C1]"],
            supporting_quotes=["The tenant pays $1,200 per month."],
        )
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Rent is $1,200.",
            "quote_results": [
                {
                    "is_valid": True,
                    "chunk_alias": "[C1]",
                    "chunk_id": chunk.chunk_id,
                    "source_quote": "The tenant pays $1,200 per month.",
                }
            ],
        }
    ]

    response = assemble_answer_response(state)
    assert response.citations[0].url == "https://legal-gyaan.ai/agreements/2026.pdf"


def test_04_citation_derives_title_from_retrieved_chunk():
    """Test 4: Citation derives title from original RetrievedChunk."""
    chunk = make_chunk(title="Commercial Tenancy Master Agreement")
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(
            text="Rent is $1,200.",
            chunk_ids=["[C1]"],
            supporting_quotes=["The tenant pays $1,200 per month."],
        )
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Rent is $1,200.",
            "quote_results": [
                {
                    "is_valid": True,
                    "chunk_alias": "[C1]",
                    "chunk_id": chunk.chunk_id,
                    "source_quote": "The tenant pays $1,200 per month.",
                }
            ],
        }
    ]

    response = assemble_answer_response(state)
    assert response.citations[0].title == "Commercial Tenancy Master Agreement"


def test_05_citation_derives_source_type_from_retrieved_chunk():
    """Test 5: Citation derives source_type from original RetrievedChunk."""
    chunk = make_chunk(source_type="txt")
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(
            text="Rent is $1,200.",
            chunk_ids=["[C1]"],
            supporting_quotes=["The tenant pays $1,200 per month."],
        )
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Rent is $1,200.",
            "quote_results": [
                {
                    "is_valid": True,
                    "chunk_alias": "[C1]",
                    "chunk_id": chunk.chunk_id,
                    "source_quote": "The tenant pays $1,200 per month.",
                }
            ],
        }
    ]

    response = assemble_answer_response(state)
    assert response.citations[0].source_type == "txt"


def test_06_citation_quote_preserves_exact_source_text():
    """Test 6: Citation quote preserves exact original source text from verification."""
    chunk = make_chunk(text="The tenant shall pay twelve hundred dollars ($1,200) strictly in advance.")
    state = make_test_state(chunks=[chunk])
    # LLM had a slight variation in casing or spacing
    state.claims = [
        Claim(
            text="The tenant pays in advance.",
            chunk_ids=["[C1]"],
            supporting_quotes=["The tenant shall pay twelve hundred dollars ($1,200) strictly in advance."],
        )
    ]
    exact_quote = "The tenant shall pay twelve hundred dollars ($1,200) strictly in advance."
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "The tenant pays in advance.",
            "quote_results": [
                {
                    "is_valid": True,
                    "chunk_alias": "[C1]",
                    "chunk_id": chunk.chunk_id,
                    "source_quote": exact_quote,
                }
            ],
        }
    ]

    response = assemble_answer_response(state)
    assert response.citations[0].quote == exact_quote


def test_07_citation_quote_never_paraphrased():
    """Test 7: Citation quote is never the LLM's paraphrased quote when original source quote is found."""
    chunk = make_chunk(text="Notice period: 30 consecutive calendar days.")
    state = make_test_state(chunks=[chunk])
    # LLM hallucinated paraphrase "notice period 30 days"
    state.claims = [
        Claim(
            text="Notice period is 30 days.",
            chunk_ids=["[C1]"],
            supporting_quotes=["notice period 30 days"],
        )
    ]
    # Verifier recovered exact source text
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Notice period is 30 days.",
            "quote_results": [
                {
                    "is_valid": True,
                    "chunk_alias": "[C1]",
                    "chunk_id": chunk.chunk_id,
                    "source_quote": "Notice period: 30 consecutive calendar days.",
                }
            ],
        }
    ]

    response = assemble_answer_response(state)
    assert response.citations[0].quote == "Notice period: 30 consecutive calendar days."
    assert response.citations[0].quote != "notice period 30 days"


def test_08_multiple_citations_different_chunks_metadata():
    """Test 8: Multiple citations from different chunks have their respective original metadata."""
    chunk1 = make_chunk(chunk_id="chk_01", source_name="File1.pdf", page=10, text="Section 1 details.")
    chunk2 = make_chunk(chunk_id="chk_02", source_name="File2.docx", page=20, text="Section 2 details.")
    state = make_test_state(chunks=[chunk1, chunk2])
    state.claims = [
        Claim(text="Claim one.", chunk_ids=["[C1]"], supporting_quotes=["Section 1 details."]),
        Claim(text="Claim two.", chunk_ids=["[C2]"], supporting_quotes=["Section 2 details."]),
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Claim one.",
            "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "chk_01", "source_quote": "Section 1 details."}],
        },
        {
            "is_valid": True,
            "claim_text": "Claim two.",
            "quote_results": [{"is_valid": True, "chunk_alias": "[C2]", "chunk_id": "chk_02", "source_quote": "Section 2 details."}],
        },
    ]

    response = assemble_answer_response(state)
    assert len(response.citations) == 2
    assert response.citations[0].chunk_id == "chk_01"
    assert response.citations[0].source_name == "File1.pdf"
    assert response.citations[0].page == 10

    assert response.citations[1].chunk_id == "chk_02"
    assert response.citations[1].source_name == "File2.docx"
    assert response.citations[1].page == 20


def test_09_citations_with_missing_optional_fields_preserve_none():
    """Test 9: Citations with missing optional fields (page=None, url=None) preserve None."""
    chunk = make_chunk(page=None, url=None, title=None, text="Plain unformatted text chunk.")
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Unformatted claim.", chunk_ids=["[C1]"], supporting_quotes=["Plain unformatted text chunk."])
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Unformatted claim.",
            "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "Plain unformatted text chunk."}],
        }
    ]

    response = assemble_answer_response(state)
    cit = response.citations[0]
    assert cit.page is None
    assert cit.url is None
    assert cit.title is None


# ===========================================================================
# Suite B: Citation Deduplication (Tests 10-15)
# ===========================================================================

def test_10_same_chunk_same_quote_produces_single_citation():
    """Test 10: Two claims citing same chunk and identical quote produce only ONE Citation."""
    chunk = make_chunk(chunk_id="chk_same", text="The governing law is English law.")
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="English law governs.", chunk_ids=["[C1]"], supporting_quotes=["The governing law is English law."]),
        Claim(text="The contract is subject to English courts.", chunk_ids=["[C1]"], supporting_quotes=["The governing law is English law."]),
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "English law governs.",
            "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "chk_same", "source_quote": "The governing law is English law."}],
        },
        {
            "is_valid": True,
            "claim_text": "The contract is subject to English courts.",
            "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "chk_same", "source_quote": "The governing law is English law."}],
        },
    ]

    response = assemble_answer_response(state)
    assert len(response.citations) == 1
    assert response.citations[0].quote == "The governing law is English law."
    assert len(response.claims) == 2
    assert response.claims[0].citation_indices == [0]
    assert response.claims[1].citation_indices == [0]


def test_11_same_chunk_different_quotes_produce_two_citations():
    """Test 11: Two claims citing the same chunk but DIFFERENT quotes produce TWO distinct Citations."""
    chunk = make_chunk(chunk_id="chk_multi", text="Sentence one says alpha. Sentence two says beta.")
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Alpha stated.", chunk_ids=["[C1]"], supporting_quotes=["Sentence one says alpha."]),
        Claim(text="Beta stated.", chunk_ids=["[C1]"], supporting_quotes=["Sentence two says beta."]),
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Alpha stated.",
            "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "chk_multi", "source_quote": "Sentence one says alpha."}],
        },
        {
            "is_valid": True,
            "claim_text": "Beta stated.",
            "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "chk_multi", "source_quote": "Sentence two says beta."}],
        },
    ]

    response = assemble_answer_response(state)
    assert len(response.citations) == 2
    assert response.citations[0].quote == "Sentence one says alpha."
    assert response.citations[1].quote == "Sentence two says beta."


def test_12_different_chunks_same_quote_produce_two_citations():
    """Test 12: Two claims citing DIFFERENT chunks with the same quote text produce TWO distinct Citations."""
    chunk1 = make_chunk(chunk_id="chunk_A", text="Standard confidentiality clause applies.")
    chunk2 = make_chunk(chunk_id="chunk_B", text="Standard confidentiality clause applies.")
    state = make_test_state(chunks=[chunk1, chunk2])
    state.claims = [
        Claim(text="Claim A.", chunk_ids=["[C1]"], supporting_quotes=["Standard confidentiality clause applies."]),
        Claim(text="Claim B.", chunk_ids=["[C2]"], supporting_quotes=["Standard confidentiality clause applies."]),
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Claim A.",
            "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "chunk_A", "source_quote": "Standard confidentiality clause applies."}],
        },
        {
            "is_valid": True,
            "claim_text": "Claim B.",
            "quote_results": [{"is_valid": True, "chunk_alias": "[C2]", "chunk_id": "chunk_B", "source_quote": "Standard confidentiality clause applies."}],
        },
    ]

    response = assemble_answer_response(state)
    assert len(response.citations) == 2
    assert response.citations[0].chunk_id == "chunk_A"
    assert response.citations[1].chunk_id == "chunk_B"


def test_13_deduplication_key_is_chunk_id_and_exact_source_quote():
    """Test 13: Deduplication key is strictly (chunk_id, exact_source_quote)."""
    chunk = make_chunk(chunk_id="c_dedup", text="Identical clause in chunk.")
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="First claim.", chunk_ids=["[C1]"], supporting_quotes=["Identical clause in chunk."]),
        Claim(text="Second claim.", chunk_ids=["[C1]"], supporting_quotes=["Identical clause in chunk."]),
        Claim(text="Third claim.", chunk_ids=["[C1]"], supporting_quotes=["Identical clause in chunk."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "First claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "c_dedup", "source_quote": "Identical clause in chunk."}]},
        {"is_valid": True, "claim_text": "Second claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "c_dedup", "source_quote": "Identical clause in chunk."}]},
        {"is_valid": True, "claim_text": "Third claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "c_dedup", "source_quote": "Identical clause in chunk."}]},
    ]

    response = assemble_answer_response(state)
    assert len(response.citations) == 1
    for cl in response.claims:
        assert cl.citation_indices == [0]


def test_14_deduplicated_citations_appear_in_order_of_first_reference():
    """Test 14: Deduplicated citations appear in order of first reference."""
    chunk1 = make_chunk(chunk_id="chk_1", text="First quote appears here.")
    chunk2 = make_chunk(chunk_id="chk_2", text="Second quote appears here.")
    chunk3 = make_chunk(chunk_id="chk_3", text="Third quote appears here.")
    state = make_test_state(chunks=[chunk1, chunk2, chunk3])

    state.claims = [
        Claim(text="Citing 2 first.", chunk_ids=["[C2]"], supporting_quotes=["Second quote appears here."]),
        Claim(text="Citing 1 next.", chunk_ids=["[C1]"], supporting_quotes=["First quote appears here."]),
        Claim(text="Citing 3 last.", chunk_ids=["[C3]"], supporting_quotes=["Third quote appears here."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Citing 2 first.", "quote_results": [{"is_valid": True, "chunk_alias": "[C2]", "chunk_id": "chk_2", "source_quote": "Second quote appears here."}]},
        {"is_valid": True, "claim_text": "Citing 1 next.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "chk_1", "source_quote": "First quote appears here."}]},
        {"is_valid": True, "claim_text": "Citing 3 last.", "quote_results": [{"is_valid": True, "chunk_alias": "[C3]", "chunk_id": "chk_3", "source_quote": "Third quote appears here."}]},
    ]

    response = assemble_answer_response(state)
    assert len(response.citations) == 3
    assert response.citations[0].chunk_id == "chk_2"
    assert response.citations[1].chunk_id == "chk_1"
    assert response.citations[2].chunk_id == "chk_3"


def test_15_deduplication_preserves_exact_original_source_quote():
    """Test 15: Deduplication preserves exact original source quote text in the single Citation."""
    chunk = make_chunk(text="Arbitration must be seated in Singapore under SIAC rules.")
    state = make_test_state(chunks=[chunk])
    exact_q = "Arbitration must be seated in Singapore under SIAC rules."

    state.claims = [
        Claim(text="Arbitration in Singapore.", chunk_ids=["[C1]"], supporting_quotes=[exact_q]),
        Claim(text="SIAC rules govern dispute resolution.", chunk_ids=["[C1]"], supporting_quotes=[exact_q]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Arbitration in Singapore.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": exact_q}]},
        {"is_valid": True, "claim_text": "SIAC rules govern dispute resolution.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": exact_q}]},
    ]

    response = assemble_answer_response(state)
    assert len(response.citations) == 1
    assert response.citations[0].quote == exact_q


# ===========================================================================
# Suite C: Citation Index Mapping (Tests 16-22)
# ===========================================================================

def test_16_claim_citation_indices_valid_zero_based_integers():
    """Test 16: AnswerClaim citation_indices contains valid zero-based integers (0 <= index < len(citations))."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="The agreement is valid.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "The agreement is valid.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    response = assemble_answer_response(state)
    assert len(response.claims) == 1
    for idx in response.claims[0].citation_indices:
        assert isinstance(idx, int)
        assert 0 <= idx < len(response.citations)


def test_17_shared_citation_same_index_on_both_claims():
    """Test 17: When two claims share a citation, both AnswerClaim.citation_indices reference the same index."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    quote = "The lease shall commence on January 1, 2026."
    state.claims = [
        Claim(text="Claim A.", chunk_ids=["[C1]"], supporting_quotes=[quote]),
        Claim(text="Claim B.", chunk_ids=["[C1]"], supporting_quotes=[quote]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Claim A.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": quote}]},
        {"is_valid": True, "claim_text": "Claim B.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": quote}]},
    ]

    response = assemble_answer_response(state)
    assert response.claims[0].citation_indices == [0]
    assert response.claims[1].citation_indices == [0]


def test_18_multiple_citations_on_claim_maps_all_indices():
    """Test 18: When claims have multiple citations, citation_indices contains all corresponding indices."""
    chunk1 = make_chunk(chunk_id="c1", text="Clause 1 text.")
    chunk2 = make_chunk(chunk_id="c2", text="Clause 2 text.")
    state = make_test_state(chunks=[chunk1, chunk2])
    state.claims = [
        Claim(text="Synthesized claim across clauses.", chunk_ids=["[C1]", "[C2]"], supporting_quotes=["Clause 1 text.", "Clause 2 text."])
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Synthesized claim across clauses.",
            "quote_results": [
                {"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "c1", "source_quote": "Clause 1 text."},
                {"is_valid": True, "chunk_alias": "[C2]", "chunk_id": "c2", "source_quote": "Clause 2 text."},
            ],
        }
    ]

    response = assemble_answer_response(state)
    assert len(response.citations) == 2
    assert response.claims[0].citation_indices == [0, 1]


def test_19_citation_indices_are_sorted_ascending():
    """Test 19: citation_indices are sorted in ascending order."""
    chunk1 = make_chunk(chunk_id="c1", text="First quote.")
    chunk2 = make_chunk(chunk_id="c2", text="Second quote.")
    state = make_test_state(chunks=[chunk1, chunk2])
    state.claims = [
        # Give quotes in reverse order in verification record
        Claim(text="Multi-cited claim.", chunk_ids=["[C2]", "[C1]"], supporting_quotes=["Second quote.", "First quote."])
    ]
    state.verification_results = [
        {
            "is_valid": True,
            "claim_text": "Multi-cited claim.",
            "quote_results": [
                {"is_valid": True, "chunk_alias": "[C2]", "chunk_id": "c2", "source_quote": "Second quote."},
                {"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "c1", "source_quote": "First quote."},
            ],
        }
    ]

    response = assemble_answer_response(state)
    indices = response.claims[0].citation_indices
    assert indices == sorted(indices)


def test_20_no_out_of_bounds_indices():
    """Test 20: No out-of-bounds indices exist in any AnswerClaim.citation_indices."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Valid claim.", chunk_ids=["[C1]"], supporting_quotes=["The tenant pays $1,200 per month."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Valid claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The tenant pays $1,200 per month."}]}
    ]

    response = assemble_answer_response(state)
    for cl in response.claims:
        for idx in cl.citation_indices:
            assert idx >= 0
            assert idx < len(response.citations)


def test_21_claim_with_no_valid_quotes_omitted_or_empty_indices():
    """Test 21: Claims with no valid quotes are omitted from verified output and do not produce ghost citations."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Unsupported claim.", chunk_ids=["[C1]"], supporting_quotes=["Nonexistent text in document."]),
        Claim(text="Supported claim.", chunk_ids=["[C1]"], supporting_quotes=["The tenant pays $1,200 per month."]),
    ]
    state.verification_results = [
        {"is_valid": False, "claim_text": "Unsupported claim.", "failure_reason": "No match found."},
        {"is_valid": True, "claim_text": "Supported claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The tenant pays $1,200 per month."}]},
    ]

    response = assemble_answer_response(state)
    assert len(response.claims) == 1
    assert response.claims[0].text == "Supported claim."
    assert response.claims[0].citation_indices == [0]


def test_22_index_mapping_remains_correct_after_deduplication():
    """Test 22: Index mapping remains correct after citation deduplication across 3 claims."""
    chunk1 = make_chunk(chunk_id="c1", text="Quote Alpha here.")
    chunk2 = make_chunk(chunk_id="c2", text="Quote Beta here.")
    state = make_test_state(chunks=[chunk1, chunk2])
    state.claims = [
        Claim(text="Claim 1 refers to Alpha.", chunk_ids=["[C1]"], supporting_quotes=["Quote Alpha here."]),
        Claim(text="Claim 2 refers to Beta.", chunk_ids=["[C2]"], supporting_quotes=["Quote Beta here."]),
        Claim(text="Claim 3 refers to both Alpha and Beta.", chunk_ids=["[C1]", "[C2]"], supporting_quotes=["Quote Alpha here.", "Quote Beta here."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Claim 1 refers to Alpha.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "c1", "source_quote": "Quote Alpha here."}]},
        {"is_valid": True, "claim_text": "Claim 2 refers to Beta.", "quote_results": [{"is_valid": True, "chunk_alias": "[C2]", "chunk_id": "c2", "source_quote": "Quote Beta here."}]},
        {
            "is_valid": True,
            "claim_text": "Claim 3 refers to both Alpha and Beta.",
            "quote_results": [
                {"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "c1", "source_quote": "Quote Alpha here."},
                {"is_valid": True, "chunk_alias": "[C2]", "chunk_id": "c2", "source_quote": "Quote Beta here."},
            ],
        },
    ]

    response = assemble_answer_response(state)
    assert len(response.citations) == 2
    assert response.claims[0].citation_indices == [0]
    assert response.claims[1].citation_indices == [1]
    assert response.claims[2].citation_indices == [0, 1]


# ===========================================================================
# Suite D: Answer Text Assembly (Tests 23-30)
# ===========================================================================

def test_23_human_readable_answer_appends_one_based_bracketed_citations():
    """Test 23: Human-readable answer text appends 1-based bracketed citations ([1], [2])."""
    formatted = format_claim_with_citations("The lease begins on January 1, 2026.", [0])
    assert formatted == "The lease begins on January 1, 2026 [1]."


def test_24_bracketed_citation_marker_n_corresponds_to_citations_n_minus_1():
    """Test 24: Bracketed citation marker [N] corresponds to citations[N-1]."""
    chunk1 = make_chunk(chunk_id="c1", text="First quote.")
    chunk2 = make_chunk(chunk_id="c2", text="Second quote.")
    state = make_test_state(chunks=[chunk1, chunk2])
    state.claims = [
        Claim(text="Claim A.", chunk_ids=["[C1]"], supporting_quotes=["First quote."]),
        Claim(text="Claim B.", chunk_ids=["[C2]"], supporting_quotes=["Second quote."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Claim A.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "c1", "source_quote": "First quote."}]},
        {"is_valid": True, "claim_text": "Claim B.", "quote_results": [{"is_valid": True, "chunk_alias": "[C2]", "chunk_id": "c2", "source_quote": "Second quote."}]},
    ]

    response = assemble_answer_response(state)
    assert "[1]" in response.answer
    assert "[2]" in response.answer
    # [1] corresponds to citations[0], [2] to citations[1]
    assert response.citations[0].quote == "First quote."
    assert response.citations[1].quote == "Second quote."


def test_25_multiple_citations_formatted_properly():
    """Test 25: Multiple citations on a claim are formatted as [1], [2]."""
    formatted = format_claim_with_citations("Payment terms apply.", [0, 1])
    assert "[1], [2]" in formatted
    assert formatted == "Payment terms apply [1], [2]."


def test_26_sentences_joined_with_proper_spacing():
    """Test 26: Sentences are joined with proper spacing."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="First claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."]),
        Claim(text="Second claim.", chunk_ids=["[C1]"], supporting_quotes=["The tenant pays $1,200 per month."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "First claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]},
        {"is_valid": True, "claim_text": "Second claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The tenant pays $1,200 per month."}]},
    ]

    response = assemble_answer_response(state)
    assert ". " in response.answer
    assert response.answer == "First claim [1]. Second claim [2]."


def test_27_rejected_claims_do_not_appear_in_answer_text():
    """Test 27: Rejected claims do NOT appear in the final answer text."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Valid claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."]),
        Claim(text="Completely fake hallucinated claim.", chunk_ids=["[C1]"], supporting_quotes=["No such quote."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Valid claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]},
        {"is_valid": False, "claim_text": "Completely fake hallucinated claim.", "failure_reason": "No match found."},
    ]

    response = assemble_answer_response(state)
    assert "Valid claim" in response.answer
    assert "Completely fake hallucinated claim" not in response.answer


def test_28_answer_text_preserves_verified_claim_text():
    """Test 28: Answer text preserves the original text of verified claims."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="The tenant is responsible for minor repairs.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "The tenant is responsible for minor repairs.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    response = assemble_answer_response(state)
    assert "The tenant is responsible for minor repairs" in response.answer


def test_29_all_claims_rejected_yields_standard_abstention_message():
    """Test 29: When all claims are rejected, answer text is standard abstention message."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="False claim.", chunk_ids=["[C1]"], supporting_quotes=["Fake quote."])
    ]
    state.verification_results = [
        {"is_valid": False, "claim_text": "False claim.", "failure_reason": "Failed deterministic verification."}
    ]

    response = assemble_answer_response(state)
    assert response.status == "abstained"
    assert response.answer == STANDARD_ABSTAIN_MSG


def test_30_ambiguous_question_yields_standard_clarification_message():
    """Test 30: When ambiguous question, answer text is standard clarification message."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.sufficiency = SufficiencyDecision(
        sufficient=False,
        ambiguous_question=True,
        ambiguity_reason="Question 'What is it?' is too vague.",
    )

    response = assemble_answer_response(state)
    assert response.status == "needs_clarification"
    assert response.answer == STANDARD_CLARIFY_MSG


# ===========================================================================
# Suite E: Status Mapping (Tests 31-39)
# ===========================================================================

def test_31_all_claims_verified_status_is_answered():
    """Test 31: All generated claims verified -> status is 'answered'."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Valid claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Valid claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    response = assemble_answer_response(state)
    assert response.status == "answered"


def test_32_some_claims_verified_status_is_partially_answered():
    """Test 32: Some claims verified, some rejected -> status is 'partially_answered'."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Valid claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."]),
        Claim(text="Invalid claim.", chunk_ids=["[C1]"], supporting_quotes=["Fake quote."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Valid claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]},
        {"is_valid": False, "claim_text": "Invalid claim.", "failure_reason": "No match."},
    ]

    response = assemble_answer_response(state)
    assert response.status == "partially_answered"


def test_33_all_claims_rejected_retry_fails_status_is_abstained():
    """Test 33: All claims rejected on first attempt, retry also fails -> status is 'abstained'."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.retry_count = 1
    state.first_generated_answer = GeneratedAnswer(
        claims=[Claim(text="Attempt 1 claim.", chunk_ids=["[C1]"], supporting_quotes=["Bad quote 1."])]
    )
    state.first_verification_results = [{"is_valid": False, "claim_text": "Attempt 1 claim."}]
    state.claims = [Claim(text="Attempt 2 claim.", chunk_ids=["[C1]"], supporting_quotes=["Bad quote 2."])]
    state.verification_results = [{"is_valid": False, "claim_text": "Attempt 2 claim."}]

    response = assemble_answer_response(state)
    assert response.status == "abstained"
    assert response.answer == STANDARD_ABSTAIN_MSG


def test_34_retry_produces_valid_claims_status_is_answered():
    """Test 34: All claims rejected in Gen 1, retry replaces with valid claims -> status is 'answered'."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.retry_count = 1
    state.failed_claims = [Claim(text="Bad claim in Gen 1.", chunk_ids=["[C1]"], supporting_quotes=["Bad."])]
    state.first_generated_answer = GeneratedAnswer(claims=state.failed_claims)
    state.first_verification_results = [{"is_valid": False, "claim_text": "Bad claim in Gen 1."}]

    state.claims = [
        Claim(text="Refined good claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Refined good claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    response = assemble_answer_response(state)
    assert response.status == "answered"
    assert len(response.claims) == 1
    assert response.claims[0].text == "Refined good claim."
    assert any("revision retry" in w.lower() for w in response.warnings)
    assert len(state.failed_claims) == 1


def test_35_insufficient_evidence_before_generation_status_is_abstained():
    """Test 35: Evidence insufficient before generation -> status is 'abstained'."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.sufficiency = SufficiencyDecision(
        sufficient=False,
        ambiguous_question=False,
        ambiguity_reason=None,
    )

    response = assemble_answer_response(state)
    assert response.status == "abstained"
    assert response.answer == STANDARD_ABSTAIN_MSG


def test_36_ambiguous_question_status_is_needs_clarification():
    """Test 36: Question ambiguous -> status is 'needs_clarification'."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.sufficiency = SufficiencyDecision(
        sufficient=False,
        ambiguous_question=True,
        ambiguity_reason="Ambiguous request.",
    )

    response = assemble_answer_response(state)
    assert response.status == "needs_clarification"
    assert response.answer == STANDARD_CLARIFY_MSG


def test_37_partially_answered_includes_failure_warnings():
    """Test 37: Partially answered response includes warnings detailing rejected claims."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Good claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."]),
        Claim(text="Bad claim.", chunk_ids=["[C1]"], supporting_quotes=["Hallucination."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Good claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]},
        {"is_valid": False, "claim_text": "Bad claim.", "failure_reason": "No match."},
    ]

    response = assemble_answer_response(state)
    assert response.status == "partially_answered"
    assert any("omitted" in w.lower() or "failed" in w.lower() for w in response.warnings)


def test_38_abstained_response_has_empty_claims_and_citations():
    """Test 38: Abstained response has empty claims: [] and empty citations: []."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.sufficiency = SufficiencyDecision(sufficient=False, ambiguous_question=False)

    response = assemble_answer_response(state)
    assert response.claims == []
    assert response.citations == []


def test_39_needs_clarification_has_empty_claims_and_citations():
    """Test 39: Needs clarification response has empty claims: [] and empty citations: []."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.sufficiency = SufficiencyDecision(sufficient=False, ambiguous_question=True)

    response = assemble_answer_response(state)
    assert response.claims == []
    assert response.citations == []


# ===========================================================================
# Suite F: Latency, Warnings, and Edge Cases (Tests 40-47)
# ===========================================================================

def test_40_latency_ms_is_non_negative_integer_from_start_time():
    """Test 40: latency_ms is a non-negative integer calculated from workflow start time."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    # Simulate workflow started 50ms ago
    state.start_time = time.perf_counter() - 0.05
    state.claims = [
        Claim(text="Claim with latency.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Claim with latency.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    response = assemble_answer_response(state)
    assert isinstance(response.latency_ms, int)
    assert response.latency_ms >= 40


def test_41_warnings_preserved_and_deduplicated():
    """Test 41: Warnings from all stages are preserved and deduplicated."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.warnings = [
        "First warning from sufficiency.",
        "Second warning from verification.",
        "First warning from sufficiency.",  # Duplicate
    ]
    state.claims = [
        Claim(text="Valid claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Valid claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    response = assemble_answer_response(state)
    assert response.warnings.count("First warning from sufficiency.") == 1
    assert "Second warning from verification." in response.warnings


def test_42_retry_count_accurately_reflected():
    """Test 42: retry_count is accurately reflected in AnswerResponse (0 or 1)."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.retry_count = 1
    state.claims = [
        Claim(text="Claim after retry.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Claim after retry.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    response = assemble_answer_response(state)
    assert response.retry_count == 1


def test_43_single_claim_single_citation_valid_response():
    """Test 43: Single claim with single citation produces valid AnswerResponse."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Single verified claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Single verified claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    response = assemble_answer_response(state)
    assert len(response.claims) == 1
    assert len(response.citations) == 1
    assert response.status == "answered"
    assert response.answer == "Single verified claim [1]."


def test_44_complex_answer_multiple_claims_and_chunks():
    """Test 44: Complex answer with 5+ claims across 3+ chunks produces correct citations and indices."""
    c1 = make_chunk(chunk_id="chk_1", text="Premises located in New Delhi.")
    c2 = make_chunk(chunk_id="chk_2", text="Term is 36 consecutive months.")
    c3 = make_chunk(chunk_id="chk_3", text="Deposit is three months rent.")
    c4 = make_chunk(chunk_id="chk_4", text="Subletting is strictly prohibited.")
    state = make_test_state(chunks=[c1, c2, c3, c4])

    state.claims = [
        Claim(text="Premises are in Delhi.", chunk_ids=["[C1]"], supporting_quotes=["Premises located in New Delhi."]),
        Claim(text="Term lasts 36 months.", chunk_ids=["[C2]"], supporting_quotes=["Term is 36 consecutive months."]),
        Claim(text="Security deposit is 3 months.", chunk_ids=["[C3]"], supporting_quotes=["Deposit is three months rent."]),
        Claim(text="No subletting allowed.", chunk_ids=["[C4]"], supporting_quotes=["Subletting is strictly prohibited."]),
        Claim(text="Delhi lease forbids subletting.", chunk_ids=["[C1]", "[C4]"], supporting_quotes=["Premises located in New Delhi.", "Subletting is strictly prohibited."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": state.claims[0].text, "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "chk_1", "source_quote": "Premises located in New Delhi."}]},
        {"is_valid": True, "claim_text": state.claims[1].text, "quote_results": [{"is_valid": True, "chunk_alias": "[C2]", "chunk_id": "chk_2", "source_quote": "Term is 36 consecutive months."}]},
        {"is_valid": True, "claim_text": state.claims[2].text, "quote_results": [{"is_valid": True, "chunk_alias": "[C3]", "chunk_id": "chk_3", "source_quote": "Deposit is three months rent."}]},
        {"is_valid": True, "claim_text": state.claims[3].text, "quote_results": [{"is_valid": True, "chunk_alias": "[C4]", "chunk_id": "chk_4", "source_quote": "Subletting is strictly prohibited."}]},
        {
            "is_valid": True,
            "claim_text": state.claims[4].text,
            "quote_results": [
                {"is_valid": True, "chunk_alias": "[C1]", "chunk_id": "chk_1", "source_quote": "Premises located in New Delhi."},
                {"is_valid": True, "chunk_alias": "[C4]", "chunk_id": "chk_4", "source_quote": "Subletting is strictly prohibited."},
            ],
        },
    ]

    response = assemble_answer_response(state)
    assert len(response.claims) == 5
    # Citations should be deduplicated: exactly 4 unique citations
    assert len(response.citations) == 4
    # Claim 5 shares citations 0 and 3
    assert response.claims[4].citation_indices == [0, 3]


def test_45_evidence_alias_resolution_failure_produces_warning_does_not_crash():
    """Test 45: Evidence alias resolution failure produces a warning, does not crash assembly."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    # LLM cited non-existent alias [C99]
    state.claims = [
        Claim(text="Ghost alias claim.", chunk_ids=["[C99]"], supporting_quotes=["Unknown text."]),
        Claim(text="Good claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Ghost alias claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C99]", "chunk_id": None, "source_quote": "Unknown text."}]},
        {"is_valid": True, "claim_text": "Good claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]},
    ]

    response = assemble_answer_response(state)
    assert response.status == "partially_answered"
    assert any("could not resolve" in w.lower() for w in response.warnings)
    assert len(response.claims) == 1
    assert response.claims[0].text == "Good claim."


def test_46_claim_with_empty_text_handled_gracefully():
    """Test 46: Claim with empty text is handled gracefully."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."]),
        Claim(text="Valid claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."]),
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]},
        {"is_valid": True, "claim_text": "Valid claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]},
    ]

    response = assemble_answer_response(state)
    assert isinstance(response, AnswerResponse)
    assert "Valid claim" in response.answer


def test_47_response_serialization_to_json_produces_valid_output():
    """Test 47: Response serialization to JSON produces valid output conforming to schema."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Valid claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Valid claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    response = assemble_answer_response(state)
    dumped_json = response.model_dump_json()
    parsed = json.loads(dumped_json)
    assert parsed["status"] == "answered"
    assert len(parsed["claims"]) == 1
    assert len(parsed["citations"]) == 1
    assert isinstance(parsed["latency_ms"], int)


# ===========================================================================
# Suite G: Shared Contract and Graph Integration (Tests 48-55)
# ===========================================================================

def test_48_assemble_answer_response_validates_against_pydantic_contract():
    """Test 48: Output of assemble_answer_response validates against AnswerResponse Pydantic model."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Validated against contract.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Validated against contract.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    response = assemble_answer_response(state)
    assert isinstance(response, AnswerResponse)
    # Check field types
    assert isinstance(response.status, str)
    assert isinstance(response.answer, str)
    assert isinstance(response.claims, list)
    assert isinstance(response.citations, list)
    assert isinstance(response.warnings, list)
    assert isinstance(response.retry_count, int)
    assert isinstance(response.latency_ms, int)


def test_49_finalize_handler_node_contains_valid_answer_response():
    """Test 49: Output of finalize_handler_node in graph contains valid AnswerResponse in final_response."""
    chunk = make_chunk()
    state = make_test_state(chunks=[chunk])
    state.claims = [
        Claim(text="Finalized claim.", chunk_ids=["[C1]"], supporting_quotes=["The lease shall commence on January 1, 2026."])
    ]
    state.verification_results = [
        {"is_valid": True, "claim_text": "Finalized claim.", "quote_results": [{"is_valid": True, "chunk_alias": "[C1]", "chunk_id": chunk.chunk_id, "source_quote": "The lease shall commence on January 1, 2026."}]}
    ]

    node_result = finalize_handler_node(state)
    assert "final_response" in node_result
    assert isinstance(node_result["final_response"], AnswerResponse)
    assert node_result["final_response"].status == "answered"


def test_50_graph_execution_sufficient_evidence_answered():
    """Test 50: Graph execution with sufficient evidence and valid claims produces status='answered'."""
    chunk = make_chunk()
    mock_gen_llm = MagicMock()
    mock_gen_llm.invoke.return_value = GeneratedAnswer(
        claims=[Claim(text="Rent is $1,200.", chunk_ids=["[C1]"], supporting_quotes=["The tenant pays $1,200 per month."])]
    )
    compiled = compile_answer_graph(
        generation_llm=mock_gen_llm,
        check_llm_sufficiency=False,
        check_support=False,
    )

    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
        initial_state = create_initial_state(
            question="What is the monthly rent?",
            chunks=[chunk],
        )
        final_state = compiled.invoke(initial_state)

        resp = final_state.get("final_response")
        assert resp is not None
        assert isinstance(resp, AnswerResponse)
        assert resp.status == "answered"
        assert len(resp.claims) == 1
        assert len(resp.citations) == 1


def test_51_graph_execution_insufficient_evidence_abstained():
    """Test 51: Graph execution with insufficient evidence produces status='abstained'."""
    chunk = make_chunk()
    compiled = compile_answer_graph(
        check_llm_sufficiency=False,
        check_support=False,
    )

    mock_insufficient = SufficiencyDecision(sufficient=False, ambiguous_question=False)

    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=mock_insufficient):
        initial_state = create_initial_state(
            question="What is the penalty for early termination?",
            chunks=[chunk],
        )
        final_state = compiled.invoke(initial_state)

        resp = final_state.get("final_response")
        assert resp is not None
        assert isinstance(resp, AnswerResponse)
        assert resp.status == "abstained"
        assert resp.answer == STANDARD_ABSTAIN_MSG
        assert resp.claims == []
        assert resp.citations == []


def test_52_graph_execution_ambiguous_question_needs_clarification():
    """Test 52: Graph execution with ambiguous question produces status='needs_clarification'."""
    chunk = make_chunk()
    compiled = compile_answer_graph(
        check_llm_sufficiency=False,
        check_support=False,
    )

    mock_ambiguous = SufficiencyDecision(sufficient=False, ambiguous_question=True, ambiguity_reason="Vague.")

    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=mock_ambiguous):
        initial_state = create_initial_state(
            question="Is it fine?",
            chunks=[chunk],
        )
        final_state = compiled.invoke(initial_state)

        resp = final_state.get("final_response")
        assert resp is not None
        assert isinstance(resp, AnswerResponse)
        assert resp.status == "needs_clarification"
        assert resp.answer == STANDARD_CLARIFY_MSG


def test_53_graph_execution_retry_success_retry_count_1():
    """Test 53: Graph execution with retry producing valid claims produces AnswerResponse with retry_count=1."""
    chunk = make_chunk()
    bad_gen = GeneratedAnswer(
        claims=[Claim(text="Bad claim.", chunk_ids=["[C1]"], supporting_quotes=["Completely nonexistent quote."])]
    )
    good_gen = GeneratedAnswer(
        claims=[Claim(text="Rent is $1,200.", chunk_ids=["[C1]"], supporting_quotes=["The tenant pays $1,200 per month."])]
    )
    mock_gen_llm = MagicMock()
    mock_gen_llm.invoke.side_effect = [bad_gen, good_gen]

    compiled = compile_answer_graph(
        generation_llm=mock_gen_llm,
        check_llm_sufficiency=False,
        check_support=False,
    )

    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
        initial_state = create_initial_state(
            question="What is the monthly rent?",
            chunks=[chunk],
        )
        final_state = compiled.invoke(initial_state)

        resp = final_state.get("final_response")
        assert resp is not None
        assert isinstance(resp, AnswerResponse)
        assert resp.retry_count == 1
        assert resp.status == "answered"  # All Gen 2 replacement claims verified
        assert len(resp.claims) == 1
        assert resp.claims[0].text == "Rent is $1,200."
        assert len(final_state.get("failed_claims", [])) == 1


def test_54_graph_execution_retry_failure_abstained():
    """Test 54: Graph execution with retry producing no valid claims produces status='abstained'."""
    chunk = make_chunk()
    bad_gen1 = GeneratedAnswer(
        claims=[Claim(text="Bad 1.", chunk_ids=["[C1]"], supporting_quotes=["Nonexistent 1."])]
    )
    bad_gen2 = GeneratedAnswer(
        claims=[Claim(text="Bad 2.", chunk_ids=["[C1]"], supporting_quotes=["Nonexistent 2."])]
    )
    mock_gen_llm = MagicMock()
    mock_gen_llm.invoke.side_effect = [bad_gen1, bad_gen2]

    compiled = compile_answer_graph(
        generation_llm=mock_gen_llm,
        check_llm_sufficiency=False,
        check_support=False,
    )

    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
        initial_state = create_initial_state(
            question="What is the penalty?",
            chunks=[chunk],
        )
        final_state = compiled.invoke(initial_state)

        resp = final_state.get("final_response")
        assert resp is not None
        assert isinstance(resp, AnswerResponse)
        assert resp.status == "abstained"
        assert resp.answer == STANDARD_ABSTAIN_MSG
        assert resp.retry_count == 1


def test_55_run_answer_graph_returns_valid_answer_response():
    """Test 55: run_answer_graph() returns AnswerResponse matching the frozen contract."""
    chunk = make_chunk()
    mock_gen_llm = MagicMock()
    mock_gen_llm.invoke.return_value = GeneratedAnswer(
        claims=[Claim(text="Rent is $1,200.", chunk_ids=["[C1]"], supporting_quotes=["The tenant pays $1,200 per month."])]
    )
    custom_graph = compile_answer_graph(
        generation_llm=mock_gen_llm,
        check_llm_sufficiency=False,
        check_support=False,
    )

    with patch("app.answer.graph_nodes.check_evidence_sufficiency", return_value=SufficiencyDecision(sufficient=True)):
        response = run_answer_graph(
            question="What is the monthly rent?",
            chunks=[chunk],
            graph=custom_graph,
        )

        assert isinstance(response, AnswerResponse)
        assert response.status == "answered"
        assert len(response.claims) == 1
        assert len(response.citations) == 1
        assert response.claims[0].citation_indices == [0]
        assert response.citations[0].chunk_id == chunk.chunk_id
        assert response.citations[0].source_name == chunk.source_name
        assert response.citations[0].page == chunk.page
