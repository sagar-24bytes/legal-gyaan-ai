"""
ChromaDB Persistence Smoke Test (X-02)

Verifies that documents and their metadata can be stored in ChromaDB
and reliably retrieved after reopening the database in a completely separate Python process.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

COLLECTION_NAME = "legal_gyaan_smoke_test"
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def get_embedding_model():
    """Initializes the local BGE-small embedding model on CPU."""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def run_write_process(db_dir: str):
    """Process 1: Writes documents and metadata into ChromaDB."""
    print("=== Process 1 (Write): Storing documents in ChromaDB ===")
    print(f"Database directory: {db_dir}")
    print("Loading BGE-small embedding model...")
    embeddings = get_embedding_model()
    print("Model loaded successfully!")
    print()

    print("Creating sample legal documents...")
    documents = [
        Document(
            page_content="A tenant must provide 30 days' notice before terminating the rental agreement.",
            metadata={"source_name": "rental_agreement.pdf", "page": 1},
        ),
        Document(
            page_content="The landlord is responsible for maintaining the rented property and handling structural repairs.",
            metadata={"source_name": "rental_agreement.pdf", "page": 2},
        ),
        Document(
            page_content="The security deposit must be refunded to the tenant within 15 days after the agreement ends.",
            metadata={"source_name": "rental_agreement.pdf", "page": 3},
        ),
    ]
    print(f"Created {len(documents)} sample documents.")
    print()

    print(f"Storing documents in ChromaDB (collection: '{COLLECTION_NAME}')...")
    Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=db_dir,
    )
    print("Documents successfully stored in ChromaDB!")
    print("Process 1 (Write) completed successfully.")


def run_read_process(db_dir: str):
    """Process 2: Reopens ChromaDB in a separate process and performs similarity search."""
    print("=== Process 2 (Read): Reopening ChromaDB in a separate process ===")
    print(f"Database directory: {db_dir}")
    print("Loading BGE-small embedding model...")
    embeddings = get_embedding_model()
    print("Model loaded successfully!")
    print()

    print(f"Reopening ChromaDB from persistent directory (collection: '{COLLECTION_NAME}')...")
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=db_dir,
    )
    print("ChromaDB reopened successfully!")
    print()

    query = "What is the notice period for terminating a rental agreement?"
    print(f"Executing similarity search for query: '{query}'...")
    results = vector_store.similarity_search(query, k=1)

    print(f"Search completed! Retrieved {len(results)} document(s).")
    print()

    assert len(results) > 0, "No documents retrieved from ChromaDB!"
    top_doc = results[0]

    print("Top retrieved document:")
    print(f"  Content: {top_doc.page_content}")
    print(f"  Metadata: {top_doc.metadata}")
    print()

    print("Validating retrieved document content and metadata...")
    assert "30 days" in top_doc.page_content, (
        f"Expected tenant notice period document, but got: '{top_doc.page_content}'"
    )
    assert top_doc.metadata.get("source_name") == "rental_agreement.pdf", (
        f"Expected source_name 'rental_agreement.pdf', got: '{top_doc.metadata.get('source_name')}'"
    )
    assert top_doc.metadata.get("page") == 1, (
        f"Expected page 1, got: '{top_doc.metadata.get('page')}'"
    )

    print("Validation successful: Document content and metadata verified!")
    print("Process 2 (Read) completed successfully.")


def run_persistence_smoke_test():
    """Coordinates Process 1 and Process 2 to verify persistence across separate processes."""
    temp_dir = tempfile.mkdtemp(prefix="legal_gyaan_chroma_smoke_")
    try:
        script_path = os.path.abspath(__file__)
        print("Starting ChromaDB persistence smoke test across separate processes...", flush=True)
        print(f"Temporary database location: {temp_dir}", flush=True)
        print(flush=True)

        # Step 1: Run Process 1 (Write)
        cmd_write = [sys.executable, script_path, "--mode", "write", "--db-dir", temp_dir]
        result_write = subprocess.run(cmd_write, check=False)
        assert result_write.returncode == 0, (
            f"Process 1 (Write) failed with exit code {result_write.returncode}"
        )
        print(flush=True)

        # Step 2: Run Process 2 (Read)
        cmd_read = [sys.executable, script_path, "--mode", "read", "--db-dir", temp_dir]
        result_read = subprocess.run(cmd_read, check=False)
        assert result_read.returncode == 0, (
            f"Process 2 (Read) failed with exit code {result_read.returncode}"
        )
        print(flush=True)

        print("=== Final Verification Summary ===", flush=True)
        print("Process 1 (Write): PASSED", flush=True)
        print("Process 2 (Read): PASSED", flush=True)
        print("Persistence across separate processes: VERIFIED", flush=True)
        print("Document metadata: PRESERVED", flush=True)
        print("All ChromaDB persistence smoke tests passed!", flush=True)

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ChromaDB Persistence Smoke Test")
    parser.add_argument(
        "--mode",
        choices=["write", "read"],
        help="Subprocess mode: 'write' or 'read'. Omit to run full test.",
    )
    parser.add_argument(
        "--db-dir",
        help="Directory path for ChromaDB persistence.",
    )
    args = parser.parse_args()

    if args.mode == "write":
        if not args.db_dir:
            parser.error("--db-dir is required when --mode is specified.")
        run_write_process(args.db_dir)
    elif args.mode == "read":
        if not args.db_dir:
            parser.error("--db-dir is required when --mode is specified.")
        run_read_process(args.db_dir)
    else:
        run_persistence_smoke_test()
