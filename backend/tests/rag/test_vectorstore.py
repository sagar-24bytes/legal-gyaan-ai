"""
Focused Tests for Embeddings and Canonical ChromaDB Vectorstore (Tasks S-05, S-17, S-19, S-20)

Verifies:
1. Embedding factory returns the same cached instance on CPU.
2. ChromaDB configuration (persistence directory, collection name, cosine distance).
3. Canonical chunk indexing with deterministic `{content_hash}_chunk_{index:04d}` IDs and scalar metadata conversion.
4. Re-opening persistent ChromaDB and data persistence across instances.
5. Automated rollback on failed canonical indexing (cleans partial records and re-raises).
6. Input validation and non-scalar metadata rejection.
7. Canonical metadata exclusion of `document_id`, `source_type`, and `source_name`.
8. `verify_hash_index()` complete-ID-set verification and `delete_hash_index()` scoped idempotent deletion.
"""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

# Ensure Hugging Face Hub uses local offline cache to prevent network delays in tests
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Add backend and backend/app/rag to sys.path
backend_dir = Path(__file__).resolve().parent.parent.parent
rag_dir = backend_dir / "app" / "rag"
if str(rag_dir) not in sys.path:
    sys.path.insert(0, str(rag_dir))
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
from langchain_core.documents import Document

from embeddings import get_embeddings
from vectorstore import (
    DEFAULT_COLLECTION_NAME,
    add_chunks_for_hash,
    delete_hash_index,
    get_hash_chunk_count,
    get_vector_store,
    hash_index_exists,
    reset_vector_stores,
    verify_hash_index,
)


@pytest.fixture(autouse=True)
def cleanup_vector_stores_fixture():
    """Ensures all Chroma client threads and file handles are released after each test."""
    yield
    reset_vector_stores()


def test_embedding_factory_caching_and_config():
    """Test 1: Embedding factory returns the same cached instance with expected configuration."""
    emb1 = get_embeddings()
    emb2 = get_embeddings()

    # Verify singleton/cached instance
    assert emb1 is emb2, "get_embeddings() should return the cached instance"
    assert emb1.model_name == "BAAI/bge-small-en-v1.5"
    assert emb1.model_kwargs == {"device": "cpu"}
    assert emb1.encode_kwargs == {"normalize_embeddings": True}


def test_chroma_collection_and_persistence_config():
    """Test 2: ChromaDB initializes with the required collection name and cosine space."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        store = get_vector_store(tmp_dir)

        assert store._collection.name == DEFAULT_COLLECTION_NAME
        # Verify cosine distance metric
        metadata = store._collection.metadata or {}
        assert metadata.get("hnsw:space") == "cosine"
        assert Path(tmp_dir).exists()


def test_add_chunks_preserves_stable_ids_and_converts_metadata():
    """Tests 3 & 4: Canonical chunks are indexed with deterministic IDs and nullable metadata is converted to scalars."""
    content_hash = "a" * 64

    chunk_0 = Document(
        page_content="Preliminary recital of the agreement.",
        metadata={
            "chunk_id": f"{content_hash}_chunk_0000",
            "chunk_index": 0,
            "start_index": 0,
            "page": None,
            "url": None,
            "title": "Contract Title",
            "section_heading": None,
        },
    )
    chunk_1 = Document(
        page_content="Section 1: The parties hereby agree to terms.",
        metadata={
            "chunk_id": f"{content_hash}_chunk_0001",
            "chunk_index": 1,
            "start_index": 45,
            "page": None,
            "url": None,
            "title": "Contract Title",
            "section_heading": "Section 1",
        },
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        count = add_chunks_for_hash(
            content_hash=content_hash,
            chunks=[chunk_0, chunk_1],
            persist_directory=tmp_dir,
        )
        assert count == 2

        # Verify the original chunk documents were not mutated
        assert chunk_0.metadata["page"] is None
        assert chunk_0.metadata.get("content_hash") is None

        # Verify records in ChromaDB
        store = get_vector_store(tmp_dir)
        res = store.get(ids=[f"{content_hash}_chunk_0000", f"{content_hash}_chunk_0001"])
        assert len(res["ids"]) == 2

        # Check metadata scalar conversions and exclusion of source-specific fields
        meta_0 = res["metadatas"][0] if res["ids"][0] == f"{content_hash}_chunk_0000" else res["metadatas"][1]
        assert meta_0["chunk_id"] == f"{content_hash}_chunk_0000"
        assert meta_0["section_heading"] == ""  # None converted to ""
        assert meta_0["content_hash"] == content_hash
        assert "page" not in meta_0
        assert "url" not in meta_0
        assert "title" not in meta_0


def test_persistence_across_reopening():
    """Test 4: Canonical records remain present and accessible after reopening from persistent directory."""
    content_hash = "b" * 64

    chunk = Document(
        page_content="Tenancy clause terms.",
        metadata={
            "chunk_id": f"{content_hash}_chunk_0000",
            "chunk_index": 0,
            "start_index": 0,
            "page": 1,
            "url": "",
            "title": "Lease",
            "section_heading": "",
        },
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        add_chunks_for_hash(content_hash, [chunk], persist_directory=tmp_dir)
        assert hash_index_exists(content_hash, persist_directory=tmp_dir) is True

        reopened_store = get_vector_store(tmp_dir, reset_cache=True)
        res = reopened_store.get(where={"content_hash": content_hash})

        assert len(res["ids"]) == 1
        assert res["ids"][0] == f"{content_hash}_chunk_0000"
        assert "page" not in res["metadatas"][0]
        assert res["metadatas"][0]["content_hash"] == content_hash


def test_failed_indexing_rollback():
    """Test 5: Automatic rollback cleans up all chunks for content_hash if canonical indexing fails."""
    hash_existing = "e" * 64
    hash_failing = "f" * 64

    chunk_existing = Document(
        page_content="Existing valid document.",
        metadata={"chunk_id": f"{hash_existing}_chunk_0000", "chunk_index": 0},
    )

    chunk_failing_1 = Document(
        page_content="Failing doc chunk 1.",
        metadata={"chunk_id": f"{hash_failing}_chunk_0000", "chunk_index": 0},
    )
    chunk_failing_2 = Document(
        page_content="Failing doc chunk 2.",
        metadata={"chunk_id": f"{hash_failing}_chunk_0001", "chunk_index": 1},
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        add_chunks_for_hash(hash_existing, [chunk_existing], persist_directory=tmp_dir)
        assert hash_index_exists(hash_existing, persist_directory=tmp_dir) is True

        store = get_vector_store(tmp_dir)
        embeddings = get_embeddings()

        def failing_add_documents(documents, ids=None, **kwargs):
            dummy_vec = embeddings.embed_query(documents[0].page_content)
            store._collection.add(
                ids=[ids[0]],
                documents=[documents[0].page_content],
                metadatas=[documents[0].metadata],
                embeddings=[dummy_vec],
            )
            raise RuntimeError("Simulated mid-indexing disk / GPU crash")

        with patch.object(store, "add_documents", side_effect=failing_add_documents):
            with pytest.raises(RuntimeError, match="Simulated mid-indexing"):
                add_chunks_for_hash(
                    content_hash=hash_failing,
                    chunks=[chunk_failing_1, chunk_failing_2],
                    persist_directory=tmp_dir,
                )

        assert hash_index_exists(hash_failing, persist_directory=tmp_dir) is False
        res_failing = store.get(where={"content_hash": hash_failing})
        assert len(res_failing["ids"]) == 0

        assert hash_index_exists(hash_existing, persist_directory=tmp_dir) is True
        res_existing = store.get(where={"content_hash": hash_existing})
        assert len(res_existing["ids"]) == 1


def test_input_validation_and_unsupported_metadata():
    """Test 6: Validates content hashes, chunk lists, canonical chunk IDs, and rejects non-scalar metadata."""
    content_hash = "1" * 64

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        # Empty chunk list
        with pytest.raises(ValueError, match="Cannot index empty chunk list"):
            add_chunks_for_hash(content_hash, [], persist_directory=tmp_dir)

        # Missing content_hash
        with pytest.raises(ValueError, match="valid non-empty content_hash"):
            add_chunks_for_hash("", [Document(page_content="test")], persist_directory=tmp_dir)

        # Missing or non-canonical chunk_id
        no_chunk_id = Document(
            page_content="Missing chunk id",
            metadata={"chunk_index": 0},
        )
        with pytest.raises(ValueError, match="invalid canonical chunk_id"):
            add_chunks_for_hash(content_hash, [no_chunk_id], persist_directory=tmp_dir)

        # Mismatched chunk_id vs chunk_index
        bad_index_chunk = Document(
            page_content="Mismatched index chunk",
            metadata={"chunk_id": f"{content_hash}_chunk_0005", "chunk_index": 0},
        )
        with pytest.raises(ValueError, match="expected"):
            add_chunks_for_hash(content_hash, [bad_index_chunk], persist_directory=tmp_dir)

        # Non-scalar metadata (e.g. list or nested dict) must be rejected
        nested_meta_chunk = Document(
            page_content="Nested metadata test",
            metadata={
                "chunk_id": f"{content_hash}_chunk_0000",
                "chunk_index": 0,
                "tags": ["legal", "contract"],
            },
        )
        with pytest.raises(ValueError, match="Unsupported non-scalar metadata value"):
            add_chunks_for_hash(content_hash, [nested_meta_chunk], persist_directory=tmp_dir)


# --- S-17: Canonical Content-Hash Vectorstore Tests ---


def test_canonical_hash_storage_metadata_and_no_document_id():
    """S-17: Canonical chunks store exact IDs and content_hash without document_id."""
    hash_1 = "a" * 64
    chunks = [
        Document(
            page_content="Article 1: Equality before the law.",
            metadata={
                "document_id": "doc_should_be_stripped_000000000001",
                "chunk_id": f"{hash_1}_chunk_0000",
                "chunk_index": 0,
                "start_index": 0,
                "page": 1,
                "section_heading": "Article 1",
                "source_type": "pdf",
                "source_name": "const.pdf",
            },
        ),
        Document(
            page_content="Article 2: Right to life and personal liberty.",
            metadata={
                "chunk_id": f"{hash_1}_chunk_0001",
                "chunk_index": 1,
                "start_index": 36,
                "page": None,
                "section_heading": None,
                "source_type": "pdf",
                "source_name": "const.pdf",
            },
        ),
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        count = add_chunks_for_hash(hash_1, chunks, persist_directory=tmp_dir)
        assert count == 2
        assert hash_index_exists(hash_1, persist_directory=tmp_dir) is True
        assert get_hash_chunk_count(hash_1, persist_directory=tmp_dir) == 2

        store = get_vector_store(tmp_dir)
        res = store.get(ids=[f"{hash_1}_chunk_0000", f"{hash_1}_chunk_0001"])
        assert len(res["ids"]) == 2
        for meta in res["metadatas"]:
            assert meta["content_hash"] == hash_1
            assert "document_id" not in meta
            assert "source_type" not in meta
            assert "source_name" not in meta

        assert res["metadatas"][0]["chunk_index"] == 0
        assert res["metadatas"][0]["start_index"] == 0
        assert "page" not in res["metadatas"][0]
        assert res["metadatas"][0]["section_heading"] == "Article 1"
        assert res["metadatas"][1]["chunk_index"] == 1
        assert res["metadatas"][1]["start_index"] == 36
        assert "page" not in res["metadatas"][1]
        assert res["metadatas"][1]["section_heading"] == ""


def test_verify_hash_index_checks_complete_id_set_not_just_count():
    """S-17: verify_hash_index passes for exact ID set and fails when IDs are missing or mismatched."""
    hash_1 = "b" * 64
    chunks = [
        Document(
            page_content="Chunk zero content.",
            metadata={"chunk_id": f"{hash_1}_chunk_0000", "chunk_index": 0, "source_type": "txt"},
        ),
        Document(
            page_content="Chunk one content.",
            metadata={"chunk_id": f"{hash_1}_chunk_0001", "chunk_index": 1, "source_type": "txt"},
        ),
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        add_chunks_for_hash(hash_1, chunks, persist_directory=tmp_dir)

        # Complete expected ID set passes
        assert verify_hash_index(hash_1, expected_chunk_count=2, persist_directory=tmp_dir) is True
        assert verify_hash_index(
            hash_1,
            expected_chunk_ids=[f"{hash_1}_chunk_0000", f"{hash_1}_chunk_0001"],
            persist_directory=tmp_dir,
        ) is True

        # Missing ID fails (e.g. expecting 3 chunks when 2 exist, or expecting chunk_0002)
        assert verify_hash_index(hash_1, expected_chunk_count=3, persist_directory=tmp_dir) is False
        assert verify_hash_index(
            hash_1,
            expected_chunk_ids=[f"{hash_1}_chunk_0000", f"{hash_1}_chunk_0002"],
            persist_directory=tmp_dir,
        ) is False

        # Matching count (2) but wrong IDs (gap: chunk_0000 and chunk_0002 instead of 0000 and 0001) fails!
        store = get_vector_store(tmp_dir)
        store.delete(ids=[f"{hash_1}_chunk_0001"])
        embeddings = get_embeddings()
        store._collection.add(
            ids=[f"{hash_1}_chunk_0002"],
            documents=["Gap chunk two."],
            metadatas=[{"content_hash": hash_1, "chunk_index": 2}],
            embeddings=[embeddings.embed_query("Gap chunk two.")],
        )
        assert get_hash_chunk_count(hash_1, persist_directory=tmp_dir) == 2
        assert verify_hash_index(hash_1, expected_chunk_count=2, persist_directory=tmp_dir) is False


def test_delete_hash_index_is_scoped_and_idempotent():
    """S-17: delete_hash_index removes only target hash vectors and is idempotent on absent hashes."""
    hash_a = "c" * 64
    hash_b = "d" * 64

    chunk_a = Document(
        page_content="Hash A content.",
        metadata={"chunk_id": f"{hash_a}_chunk_0000", "chunk_index": 0, "source_type": "txt"},
    )
    chunk_b = Document(
        page_content="Hash B content.",
        metadata={"chunk_id": f"{hash_b}_chunk_0000", "chunk_index": 0, "source_type": "txt"},
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        add_chunks_for_hash(hash_a, [chunk_a], persist_directory=tmp_dir)
        add_chunks_for_hash(hash_b, [chunk_b], persist_directory=tmp_dir)

        assert hash_index_exists(hash_a, persist_directory=tmp_dir) is True
        assert hash_index_exists(hash_b, persist_directory=tmp_dir) is True

        deleted = delete_hash_index(hash_a, persist_directory=tmp_dir)
        assert deleted == 1
        assert hash_index_exists(hash_a, persist_directory=tmp_dir) is False
        assert get_hash_chunk_count(hash_a, persist_directory=tmp_dir) == 0

        # Unrelated hash remains intact
        assert hash_index_exists(hash_b, persist_directory=tmp_dir) is True
        assert get_hash_chunk_count(hash_b, persist_directory=tmp_dir) == 1

        # Deleting an already-absent hash is idempotent and returns 0
        assert delete_hash_index(hash_a, persist_directory=tmp_dir) == 0
        assert delete_hash_index("e" * 64, persist_directory=tmp_dir) == 0


def test_canonical_metadata_excludes_source_fields_across_sources():
    """S-19: Different source_type/source_name values cannot leak into shared canonical vectors."""
    hash_1 = "e" * 64
    hash_2 = "f" * 64

    chunks_1 = [
        Document(
            page_content="Shared legal clause text.",
            metadata={
                "document_id": "doc_00000000000000000000000000000001",
                "chunk_id": f"{hash_1}_chunk_0000",
                "chunk_index": 0,
                "start_index": 12,
                "page": 3,
                "section_heading": "Clause 3",
                "source_type": "pdf",
                "source_name": "contract_upload.pdf",
            },
        )
    ]
    chunks_2 = [
        Document(
            page_content="Shared legal clause text.",
            metadata={
                "document_id": "doc_00000000000000000000000000000002",
                "chunk_id": f"{hash_2}_chunk_0000",
                "chunk_index": 0,
                "start_index": 12,
                "page": None,
                "section_heading": "Clause 3",
                "source_type": "text",
                "source_name": "pasted_notes.txt",
            },
        )
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        add_chunks_for_hash(hash_1, chunks_1, persist_directory=tmp_dir)
        add_chunks_for_hash(hash_2, chunks_2, persist_directory=tmp_dir)

        store = get_vector_store(tmp_dir)
        res = store.get(ids=[f"{hash_1}_chunk_0000", f"{hash_2}_chunk_0000"])
        assert len(res["metadatas"]) == 2
        for meta in res["metadatas"]:
            assert "document_id" not in meta
            assert "source_type" not in meta
            assert "source_name" not in meta
            assert "page" not in meta
            assert meta["chunk_index"] == 0
            assert meta["start_index"] == 12
            assert meta["section_heading"] == "Clause 3"


def test_canonical_metadata_excludes_all_source_specific_keys_and_preserves_intrinsic_fields():
    """S-20 audit: All source-specific keys (url, title, source, file_name, file_type, ocr_method, etc.) are excluded."""
    content_hash = "9" * 64
    chunk = Document(
        page_content="Section 4: Confidentiality obligations.",
        metadata={
            "document_id": "doc_00000000000000000000000000000099",
            "chunk_id": f"{content_hash}_chunk_0000",
            "chunk_index": 0,
            "start_index": 24,
            "page": 2,
            "section_heading": "Section 4",
            "source_type": "url",
            "source_name": "Confidentiality Policy",
            "source": "https://example.com/policy",
            "url": "https://example.com/policy",
            "title": "Confidentiality Policy",
            "file_name": "policy.html",
            "file_type": "html",
            "ocr_method": "native",
        },
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        add_chunks_for_hash(content_hash, [chunk], persist_directory=tmp_dir)
        store = get_vector_store(tmp_dir)
        res = store.get(ids=[f"{content_hash}_chunk_0000"])
        assert len(res["metadatas"]) == 1
        meta = res["metadatas"][0]

        for forbidden in (
            "document_id",
            "source_type",
            "source_name",
            "source",
            "url",
            "title",
            "file_name",
            "file_type",
            "ocr_method",
            "page",
        ):
            assert forbidden not in meta

        assert meta["content_hash"] == content_hash
        assert meta["chunk_id"] == f"{content_hash}_chunk_0000"
        assert meta["chunk_index"] == 0
        assert meta["start_index"] == 24
        assert meta["section_heading"] == "Section 4"
