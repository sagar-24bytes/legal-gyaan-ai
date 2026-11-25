"""
Focused Tests for Embeddings and ChromaDB Integration (Task S-05)

Verifies:
1. Embedding factory returns the same cached instance on CPU.
2. ChromaDB configuration (persistence directory, collection name, cosine distance).
3. Document chunk indexing with stable chunk IDs and scalar metadata conversion.
4. Re-opening persistent ChromaDB and data persistence across instances.
5. document_exists() for existing and non-existent documents.
6. delete_document_index() selective deletion (deletes target doc, preserves others).
7. Automated rollback on failed indexing (cleans partial records and re-raises).
8. Input validation and non-scalar metadata rejection.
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
    add_document_chunks,
    delete_document_index,
    document_exists,
    get_vector_store,
    reset_vector_stores,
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
    """Test 3 & 4: Chunks are indexed with stable IDs, metadata is converted to scalars, and content_hash attached."""
    doc_id = "doc_00000000000000000000000000000001"
    content_hash = "a" * 64

    chunk_0 = Document(
        page_content="Preliminary recital of the agreement.",
        metadata={
            "document_id": doc_id,
            "chunk_id": f"{doc_id}_chunk_0000",
            "chunk_index": 0,
            "start_index": 0,
            "source_type": "txt",
            "source_name": "contract.txt",
            "page": None,
            "url": None,
            "title": "Contract Title",
            "section_heading": None,
        },
    )
    chunk_1 = Document(
        page_content="Section 1: The parties hereby agree to terms.",
        metadata={
            "document_id": doc_id,
            "chunk_id": f"{doc_id}_chunk_0001",
            "chunk_index": 1,
            "start_index": 45,
            "source_type": "txt",
            "source_name": "contract.txt",
            "page": None,
            "url": None,
            "title": "Contract Title",
            "section_heading": "Section 1",
        },
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        count = add_document_chunks(
            document_id=doc_id,
            chunks=[chunk_0, chunk_1],
            content_hash=content_hash,
            persist_directory=tmp_dir,
        )
        assert count == 2

        # Verify the original chunk documents were not mutated
        assert chunk_0.metadata["page"] is None
        assert chunk_0.metadata.get("content_hash") is None

        # Verify records in ChromaDB
        store = get_vector_store(tmp_dir)
        res = store.get(ids=[f"{doc_id}_chunk_0000", f"{doc_id}_chunk_0001"])
        assert len(res["ids"]) == 2

        # Check metadata scalar conversions
        meta_0 = res["metadatas"][0] if res["ids"][0] == f"{doc_id}_chunk_0000" else res["metadatas"][1]
        assert meta_0["document_id"] == doc_id
        assert meta_0["chunk_id"] == f"{doc_id}_chunk_0000"
        assert meta_0["page"] == -1  # None converted to -1
        assert meta_0["url"] == ""   # None converted to ""
        assert meta_0["section_heading"] == ""  # None converted to ""
        assert meta_0["title"] == "Contract Title"
        assert meta_0["content_hash"] == content_hash
        assert meta_0["source_type"] == "txt"


def test_persistence_across_reopening():
    """Test 5: Records remain present and accessible after reopening from persistent directory."""
    doc_id = "doc_00000000000000000000000000000002"
    content_hash = "b" * 64

    chunk = Document(
        page_content="Tenancy clause terms.",
        metadata={
            "document_id": doc_id,
            "chunk_id": f"{doc_id}_chunk_0000",
            "chunk_index": 0,
            "start_index": 0,
            "source_type": "txt",
            "source_name": "lease.txt",
            "page": 1,
            "url": "",
            "title": "Lease",
            "section_heading": "",
        },
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        # Step 1: Write to ChromaDB
        add_document_chunks(doc_id, [chunk], content_hash, persist_directory=tmp_dir)
        assert document_exists(doc_id, persist_directory=tmp_dir) is True

        # Step 2: Force reopening by clearing internal store cache
        reopened_store = get_vector_store(tmp_dir, reset_cache=True)
        res = reopened_store.get(where={"document_id": doc_id})

        assert len(res["ids"]) == 1
        assert res["ids"][0] == f"{doc_id}_chunk_0000"
        assert res["metadatas"][0]["page"] == 1
        assert res["metadatas"][0]["content_hash"] == content_hash


def test_document_exists():
    """Test 6: document_exists correctly returns True for indexed docs and False for missing docs."""
    doc_id = "doc_00000000000000000000000000000003"
    content_hash = "c" * 64

    chunk = Document(
        page_content="Arbitration clause.",
        metadata={
            "document_id": doc_id,
            "chunk_id": f"{doc_id}_chunk_0000",
            "chunk_index": 0,
            "start_index": 0,
            "source_type": "txt",
            "source_name": "arbitration.txt",
        },
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        assert document_exists(doc_id, persist_directory=tmp_dir) is False
        assert document_exists("non_existent_doc", persist_directory=tmp_dir) is False
        assert document_exists("", persist_directory=tmp_dir) is False

        add_document_chunks(doc_id, [chunk], content_hash, persist_directory=tmp_dir)

        assert document_exists(doc_id, persist_directory=tmp_dir) is True
        assert document_exists("other_doc", persist_directory=tmp_dir) is False


def test_selective_document_deletion():
    """Test 7: delete_document_index removes only target document chunks and preserves others."""
    doc_A = "doc_0000000000000000000000000000000A"
    doc_B = "doc_0000000000000000000000000000000B"

    chunk_A1 = Document(
        page_content="Doc A chunk 1",
        metadata={"document_id": doc_A, "chunk_id": f"{doc_A}_chunk_0000", "source_type": "txt"},
    )
    chunk_A2 = Document(
        page_content="Doc A chunk 2",
        metadata={"document_id": doc_A, "chunk_id": f"{doc_A}_chunk_0001", "source_type": "txt"},
    )
    chunk_B1 = Document(
        page_content="Doc B chunk 1",
        metadata={"document_id": doc_B, "chunk_id": f"{doc_B}_chunk_0000", "source_type": "txt"},
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        add_document_chunks(doc_A, [chunk_A1, chunk_A2], "hash_A", persist_directory=tmp_dir)
        add_document_chunks(doc_B, [chunk_B1], "hash_B", persist_directory=tmp_dir)

        assert document_exists(doc_A, persist_directory=tmp_dir) is True
        assert document_exists(doc_B, persist_directory=tmp_dir) is True

        # Delete only Doc A
        deleted_count = delete_document_index(doc_A, persist_directory=tmp_dir)
        assert deleted_count == 2

        # Verify Doc A is completely gone
        assert document_exists(doc_A, persist_directory=tmp_dir) is False
        store = get_vector_store(tmp_dir)
        res_A = store.get(where={"document_id": doc_A})
        assert len(res_A["ids"]) == 0

        # Verify Doc B is intact
        assert document_exists(doc_B, persist_directory=tmp_dir) is True
        res_B = store.get(where={"document_id": doc_B})
        assert len(res_B["ids"]) == 1
        assert res_B["ids"][0] == f"{doc_B}_chunk_0000"

        # Deleting non-existent document returns 0
        assert delete_document_index("missing_doc", persist_directory=tmp_dir) == 0


def test_failed_indexing_rollback():
    """Test 8: Automatic rollback cleans up all chunks for document_id if indexing fails."""
    doc_existing = "doc_000000000000000000000000000000EE"
    doc_failing = "doc_000000000000000000000000000000FF"

    chunk_existing = Document(
        page_content="Existing valid document.",
        metadata={"document_id": doc_existing, "chunk_id": f"{doc_existing}_chunk_0000", "source_type": "txt"},
    )

    chunk_failing_1 = Document(
        page_content="Failing doc chunk 1.",
        metadata={"document_id": doc_failing, "chunk_id": f"{doc_failing}_chunk_0000", "source_type": "txt"},
    )
    chunk_failing_2 = Document(
        page_content="Failing doc chunk 2.",
        metadata={"document_id": doc_failing, "chunk_id": f"{doc_failing}_chunk_0001", "source_type": "txt"},
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        # Step 1: Index existing document successfully
        add_document_chunks(doc_existing, [chunk_existing], "hash_ee", persist_directory=tmp_dir)
        assert document_exists(doc_existing, persist_directory=tmp_dir) is True

        # Step 2: Simulate failure during add_documents where partial data was inserted
        store = get_vector_store(tmp_dir)
        embeddings = get_embeddings()

        def failing_add_documents(documents, ids=None, **kwargs):
            # Simulate a partial write before failure occurs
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
                add_document_chunks(
                    document_id=doc_failing,
                    chunks=[chunk_failing_1, chunk_failing_2],
                    content_hash="hash_ff",
                    persist_directory=tmp_dir,
                )

        # Step 3: Verify rollback succeeded - failing doc is NOT in ChromaDB
        assert document_exists(doc_failing, persist_directory=tmp_dir) is False
        res_failing = store.get(where={"document_id": doc_failing})
        assert len(res_failing["ids"]) == 0

        # Step 4: Verify existing document was completely unaffected
        assert document_exists(doc_existing, persist_directory=tmp_dir) is True
        res_existing = store.get(where={"document_id": doc_existing})
        assert len(res_existing["ids"]) == 1


def test_input_validation_and_unsupported_metadata():
    """Test 9: Validates document IDs, chunk lists, content hashes, and rejects nested/non-scalar metadata."""
    doc_id = "doc_00000000000000000000000000000004"

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        # Empty chunk list
        with pytest.raises(ValueError, match="Cannot index empty chunk list"):
            add_document_chunks(doc_id, [], "hash_123", persist_directory=tmp_dir)

        # Missing document_id
        with pytest.raises(ValueError, match="valid non-empty document_id"):
            add_document_chunks("", [Document(page_content="test")], "hash_123", persist_directory=tmp_dir)

        # Missing content_hash
        with pytest.raises(ValueError, match="valid non-empty content_hash"):
            add_document_chunks(doc_id, [Document(page_content="test")], "", persist_directory=tmp_dir)

        # Mismatched chunk document_id
        bad_doc_chunk = Document(
            page_content="Mismatched doc id chunk",
            metadata={"document_id": "different_doc", "chunk_id": "chunk_001"},
        )
        with pytest.raises(ValueError, match="Chunk at index 0 has document_id 'different_doc'"):
            add_document_chunks(doc_id, [bad_doc_chunk], "hash_123", persist_directory=tmp_dir)

        # Missing chunk_id
        no_chunk_id = Document(
            page_content="Missing chunk id",
            metadata={"document_id": doc_id},
        )
        with pytest.raises(ValueError, match="missing required 'chunk_id' metadata"):
            add_document_chunks(doc_id, [no_chunk_id], "hash_123", persist_directory=tmp_dir)

        # Non-scalar metadata (e.g. list or nested dict) must be rejected
        nested_meta_chunk = Document(
            page_content="Nested metadata test",
            metadata={
                "document_id": doc_id,
                "chunk_id": f"{doc_id}_chunk_0000",
                "tags": ["legal", "contract"],  # Lists are unsupported by Chroma
            },
        )
        with pytest.raises(ValueError, match="Unsupported non-scalar metadata value"):
            add_document_chunks(doc_id, [nested_meta_chunk], "hash_123", persist_directory=tmp_dir)
