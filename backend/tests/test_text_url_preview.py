"""Focused tests for pasted-text QA, case-insensitive URL retrieval, and text preview."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document as LCDocument
import pytest
from sqlalchemy.orm import sessionmaker

from app.answer.assembly import assemble_answer_response
from app.answer.graph_state import create_initial_state
from app.answer.schemas import Claim, GeneratedAnswer, SufficiencyDecision
from app.answer.verifier import verify_claims
from app.config import settings
from app.errors import AppError
from app.main import app
from app.rag import (
    get_chunks_for_hash,
    ingest_source,
    reconstruct_content_from_chunks,
    retrieve_chunks,
)
from app.rag.retrieval import _apply_lexical_fallback, _extract_lexical_terms
from app.rag.url_loader import _extract_html_content
from app.rag.vectorstore import reset_vector_stores
from app.schemas.contracts import RetrievedChunk
from app.services.db import Document, create_db_engine, get_db, init_db
from app.services.document_service import get_document_content


@pytest.fixture
def isolated_db(tmp_path):
    db_file = tmp_path / "preview_test.db"
    engine = create_db_engine(str(db_file))
    init_db(engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def auth_client(isolated_db, monkeypatch):
    monkeypatch.setattr(settings, "ACCESS_TOKEN", "test-preview-token")

    def _override_get_db():
        yield isolated_db

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)


# ===========================================================================
# 1. Lexical Fallback & Case-Insensitive Retrieval (Unit)
# ===========================================================================

def test_extract_lexical_terms_preserves_numbers_percentages_acronyms():
    terms = _extract_lexical_terms("What is the SLA uptime guarantee for MLA-C02 at 99.5%?")
    assert "sla" in terms
    assert "uptime" in terms
    assert "guarantee" in terms
    assert "mla-c02" in terms
    assert "99.5%" in terms
    assert "what" not in terms
    assert "is" not in terms


def test_lexical_fallback_recovers_missed_case_insensitive_chunk():
    semantic_chunks = [
        RetrievedChunk(
            chunk_id="h_chunk_0000",
            document_id="",
            text="This overview introduces general software lifecycle practices and agile sprint ceremonies.",
            chunk_index=0,
            start_index=0,
            score=0.62,
        ),
        RetrievedChunk(
            chunk_id="h_chunk_0001",
            document_id="",
            text="Deployment pipelines rely on container registries and automated canary rollbacks.",
            chunk_index=1,
            start_index=100,
            score=0.58,
        ),
    ]

    mock_store = MagicMock()
    mock_store.get.return_value = {
        "ids": ["h_chunk_0000", "h_chunk_0001", "h_chunk_0002", "h_chunk_0003"],
        "documents": [
            semantic_chunks[0].text,
            semantic_chunks[1].text,
            "Supervised Learning is a type of machine learning in which models learn from labelled training data.",
            "Completely unrelated cooking recipe for tomato soup.",
        ],
        "metadatas": [
            {"chunk_id": "h_chunk_0000", "chunk_index": 0, "start_index": 0},
            {"chunk_id": "h_chunk_0001", "chunk_index": 1, "start_index": 100},
            {"chunk_id": "h_chunk_0002", "chunk_index": 2, "start_index": 200},
            {"chunk_id": "h_chunk_0003", "chunk_index": 3, "start_index": 300},
        ],
    }

    merged = _apply_lexical_fallback(
        mock_store,
        "hash_abc",
        "What is supervised learning?",
        semantic_chunks,
        top_k=2,
    )

    assert len(merged) == 2
    assert any(c.chunk_id == "h_chunk_0002" for c in merged)
    # Original capitalization is preserved verbatim
    target = next(c for c in merged if c.chunk_id == "h_chunk_0002")
    assert "Supervised Learning" in target.text
    # Irrelevant chunk must never be added
    assert all(c.chunk_id != "h_chunk_0003" for c in merged)


def test_lexical_fallback_does_not_add_irrelevant_chunks_when_absent():
    semantic_chunks = [
        RetrievedChunk(
            chunk_id="h_chunk_0000",
            document_id="",
            text="Supervised Learning learns from labelled training data.",
            chunk_index=0,
            start_index=0,
            score=0.41,
        )
    ]
    mock_store = MagicMock()
    mock_store.get.return_value = {
        "ids": ["h_chunk_0000", "h_chunk_0001"],
        "documents": [
            semantic_chunks[0].text,
            "Neural networks use backpropagation across dense layers.",
        ],
        "metadatas": [
            {"chunk_id": "h_chunk_0000", "chunk_index": 0, "start_index": 0},
            {"chunk_id": "h_chunk_0001", "chunk_index": 1, "start_index": 80},
        ],
    }

    merged = _apply_lexical_fallback(
        mock_store,
        "hash_abc",
        "What is quantum cryptography?",
        semantic_chunks,
        top_k=5,
    )
    assert [c.chunk_id for c in merged] == ["h_chunk_0000"]


def test_url_extraction_preserves_capitalization_and_citation_verification():
    html = (
        "<html><head><title>ML Fundamentals</title></head>"
        "<body><h1>Supervised Learning</h1>"
        "<p>Supervised Learning is a type of machine learning in which models learn from labelled training data.</p>"
        "</body></html>"
    )
    extracted, title = _extract_html_content(html)
    assert title == "ML Fundamentals"
    assert "Supervised Learning is a type of machine learning" in extracted

    chunk = RetrievedChunk(
        chunk_id="url_chunk_0000",
        document_id="doc_11111111111111111111111111111111",
        text=extracted,
        source_type="url",
        source_name="https://example.com/ml",
        url="https://example.com/ml",
        title=title,
        chunk_index=0,
        start_index=0,
        score=0.92,
    )
    claim = Claim(
        text="Supervised learning uses labelled training data.",
        chunk_ids=["[C1]"],
        supporting_quotes=[
            "supervised learning is a type of machine learning in which models learn from labelled training data."
        ],
    )
    v_results = verify_claims(
        claims=[claim],
        alias_map={"[C1]": chunk.chunk_id},
        chunk_map={"[C1]": chunk},
        check_support=False,
    )
    assert v_results[0].is_valid is True
    # Original source capitalization preserved in recovered quotation
    assert v_results[0].source_quotes[0].startswith("Supervised Learning")

    state = create_initial_state(question="What is supervised learning?", chunks=[chunk])
    state.alias_map = {"[C1]": chunk.chunk_id}
    state.chunk_map = {"[C1]": chunk}
    state.sufficiency = SufficiencyDecision(sufficient=True, ambiguous_question=False, reason="ok")
    state.generated_answer = GeneratedAnswer(claims=[claim], insufficient_evidence=False)
    state.claims = [claim]
    state.verification_results = [v_results[0].to_dict()]
    response = assemble_answer_response(state)
    assert response.status == "answered"
    assert len(response.citations) == 1
    assert response.citations[0].source_type == "url"
    assert response.citations[0].url == "https://example.com/ml"
    assert "Supervised Learning" in response.citations[0].quote


# ===========================================================================
# 2. Content Reconstruction & Preview API Tests
# ===========================================================================

def test_reconstruct_content_removes_start_index_overlap_and_preserves_paragraphs():
    original = (
        "Heading One\n\n"
        + ("Clause alpha details apply to every vendor agreement. " * 20).strip()
        + "\n\nHeading Two\n\n"
        + ("Clause beta covers SLA uptime at 99.5% monthly availability. " * 15).strip()
    )
    chunks = [
        {"chunk_index": 1, "start_index": 680, "text": original[680:1480]},
        {"chunk_index": 0, "start_index": 0, "text": original[0:800]},
        {"chunk_index": 2, "start_index": 1360, "text": original[1360:]},
    ]
    reconstructed = reconstruct_content_from_chunks(chunks)
    assert reconstructed == original
    assert "\n\nHeading Two\n\n" in reconstructed


def test_reconstruct_content_fallback_without_start_index():
    chunks = [
        {"chunk_index": 0, "start_index": None, "text": "Alpha beta gamma delta epsilon."},
        {"chunk_index": 1, "start_index": None, "text": "gamma delta epsilon. Zeta eta theta."},
    ]
    assert reconstruct_content_from_chunks(chunks) == "Alpha beta gamma delta epsilon. Zeta eta theta."


def test_document_content_endpoint_auth_and_error_handling(auth_client, isolated_db):
    doc_text = Document(
        document_id="doc_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        source_type="text",
        source_name="Vendor SLA",
        title="Vendor SLA",
        url=None,
        num_pages=1,
        num_chunks=2,
        status="ready",
        warnings=[],
        content_hash="hash_preview_text",
        stored_path=None,
        created_at=datetime.now(timezone.utc),
    )
    doc_pdf = Document(
        document_id="doc_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        source_type="pdf",
        source_name="sample.pdf",
        title="sample.pdf",
        url=None,
        num_pages=2,
        num_chunks=3,
        status="ready",
        warnings=[],
        content_hash="hash_preview_pdf",
        stored_path="B:\\internal\\secret.pdf",
        created_at=datetime.now(timezone.utc),
    )
    doc_deleting = Document(
        document_id="doc_cccccccccccccccccccccccccccccccc",
        source_type="text",
        source_name="Deleting Text",
        title="Deleting Text",
        url=None,
        num_pages=1,
        num_chunks=1,
        status="deleting",
        warnings=[],
        content_hash="hash_preview_del",
        stored_path=None,
        created_at=datetime.now(timezone.utc),
    )
    isolated_db.add_all([doc_text, doc_pdf, doc_deleting])
    isolated_db.commit()

    # Unauthorized request must fail
    unauth = auth_client.get(f"/documents/{doc_text.document_id}/content")
    assert unauth.status_code == 401

    hdr = {"X-Access-Token": "test-preview-token"}
    sample_chunks = [
        {"chunk_id": "h_chunk_0000", "chunk_index": 0, "start_index": 0, "section_heading": None, "text": "Paragraph 1.\n\nParagraph 2 overlap."},
        {"chunk_id": "h_chunk_0001", "chunk_index": 1, "start_index": 14, "section_heading": None, "text": "Paragraph 2 overlap.\n\nParagraph 3."},
    ]
    with patch("app.rag.get_chunks_for_hash", return_value=sample_chunks):
        res = auth_client.get(f"/documents/{doc_text.document_id}/content", headers=hdr)
    assert res.status_code == 200
    body = res.json()
    assert body["document_id"] == doc_text.document_id
    assert body["content"] == "Paragraph 1.\n\nParagraph 2 overlap.\n\nParagraph 3."
    assert body["num_chunks"] == 2
    assert "stored_path" not in body
    assert "content_hash" not in body

    # Non-text document returns 404 without leaking stored_path
    pdf_res = auth_client.get(f"/documents/{doc_pdf.document_id}/content", headers=hdr)
    assert pdf_res.status_code == 404
    assert "secret.pdf" not in pdf_res.text

    # Deleting document returns 404
    del_res = auth_client.get(f"/documents/{doc_deleting.document_id}/content", headers=hdr)
    assert del_res.status_code == 404

    # Missing document returns 404
    miss_res = auth_client.get("/documents/doc_00000000000000000000000000000000/content", headers=hdr)
    assert miss_res.status_code == 404


# ===========================================================================
# 3. Real BGE-small + Isolated ChromaDB Integration Test
# ===========================================================================

def test_closest_sentence_diagnostic_flags_single_word_mismatch():
    from app.answer.graph_nodes import construct_retry_feedback

    chunk = RetrievedChunk(
        chunk_id="url_chunk_0000",
        document_id="doc_11111111111111111111111111111111",
        text=(
            "Supervised learning is a type of machine learning where a model learns from labelled data, "
            "meaning each input has a correct output.\n"
            "Its main features are:\n"
            "- Each input has a known output"
        ),
        source_type="url",
        source_name="https://example.com/ml",
        url="https://example.com/ml",
        title="gfg",
        chunk_index=0,
        start_index=0,
        score=0.89,
    )
    failed = [
        {
            "claim_index": 1,
            "claim_text": "Supervised learning learns from labelled data.",
            "cited_aliases": ["[C1]"],
            "invalid_quotes": [
                "Supervised learning is a type of machine learning where a model learns from labelled data, meaning each input has a known output."
            ],
            "errors": ["Supporting quotation not found in the cited chunk."],
        }
    ]
    fb = construct_retry_feedback(failed, {"[C1]": chunk.chunk_id}, {"[C1]": chunk})
    assert "Word mismatch detected against [C1]" in fb
    assert "meaning each input has a correct output." in fb


def test_exact_hash_similarity_search_returns_deterministic_top_k():
    from app.rag.retrieval import _exact_hash_similarity_search

    mock_store = MagicMock()
    mock_store.get.return_value = {
        "ids": ["h_chunk_0000", "h_chunk_0001", "h_chunk_0002"],
        "documents": [
            "Supervised learning is a type of machine learning.",
            "Unrelated deployment text.",
            "Supervised learning models compare predictions.",
        ],
        "metadatas": [
            {"chunk_id": "h_chunk_0000", "chunk_index": 0, "start_index": 0},
            {"chunk_id": "h_chunk_0001", "chunk_index": 1, "start_index": 50},
            {"chunk_id": "h_chunk_0002", "chunk_index": 2, "start_index": 80},
        ],
        "embeddings": [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.6, 0.0],
        ],
    }
    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [1.0, 0.0, 0.0]

    with patch("app.rag.retrieval.get_embeddings", return_value=mock_embedder):
        res = _exact_hash_similarity_search(mock_store, "h", "What is supervised learning?", top_k=2)

    assert res is not None
    assert [c.chunk_id for c in res] == ["h_chunk_0000", "h_chunk_0002"]
    assert res[0].score == pytest.approx(1.0)
    assert res[1].score == pytest.approx(0.8)


def test_real_bge_chroma_pasted_text_url_case_and_preview(tmp_path, monkeypatch):
    chroma_dir = tmp_path / "chroma_real"
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    reset_vector_stores()

    paste = (
        "SERVICE AGREEMENT\n\n"
        "Vendor Name: Acme Legal Solutions Pvt. Ltd.\n"
        "Contract Value: INR 4,50,000 per annum.\n"
        "SLA Uptime Guarantee: 99.5% monthly availability.\n"
        "Notice Period: 30 days written notice prior to termination."
    )
    paste_res = ingest_source("text", paste, title="Acme SLA")
    assert paste_res.num_chunks == 1

    # Direct factual queries retrieve the pasted-text chunk
    for question, expected_term in [
        ("What is the vendor name?", "Acme Legal Solutions"),
        ("What is the SLA uptime guarantee percentage?", "99.5%"),
        ("How many days notice period is required?", "30 days"),
    ]:
        chunks = retrieve_chunks(paste_res.content_hash, question, top_k=3)
        assert chunks, f"Expected chunks for: {question}"
        assert expected_term in chunks[0].text

    # Preview reconstructs pasted content verbatim from canonical ChromaDB chunks
    stored_chunks = get_chunks_for_hash(paste_res.content_hash)
    assert reconstruct_content_from_chunks(stored_chunks) == paste

    # Webpage-style content with varying capitalization
    web_content = (
        "Supervised Learning is a type of machine learning in which models learn from labelled training data.\n\n"
        "Reinforcement Learning trains agents using rewards and penalties."
    )
    with patch(
        "app.rag.source_router.load_url",
        return_value=(
            [LCDocument(page_content=web_content, metadata={"source_type": "url", "url": "https://example.com/ml", "title": "ML Guide"})],
            [],
        ),
    ):
        url_res = ingest_source("url", "https://example.com/ml", source_name="ML Guide")

    for question in [
        "What is Supervised Learning?",
        "What is supervised learning?",
        "What is Machine Learning?",
        "What is machine learning?",
    ]:
        chunks = retrieve_chunks(url_res.content_hash, question, top_k=3)
        assert chunks
        assert "Supervised Learning" in chunks[0].text

    # Content-hash isolation: pasted-text hash cannot see webpage content
    paste_chunks = retrieve_chunks(paste_res.content_hash, "What is supervised learning?", top_k=3)
    assert all("Supervised Learning" not in c.text for c in paste_chunks)
