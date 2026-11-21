"""
Smoke Test: BGE-small Embedding Generation
Verifies local embedding generation using LangChain HuggingFaceEmbeddings
with the BAAI/bge-small-en-v1.5 model on CPU.
"""

import math
from langchain_huggingface import HuggingFaceEmbeddings


def run_embedding_smoke_test():
    print("Loading BGE-small embedding model...")
    print()

    # Initialize the BGE-small embedding model via LangChain
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print("Model loaded successfully!")
    print()

    # Sample legal document passages for testing document embedding
    documents = [
        "A tenant must provide 30 days' notice before terminating the rental agreement.",
        "The landlord is responsible for maintaining the rented property.",
        "The security deposit must be refunded within 15 days after the agreement ends.",
    ]

    print("Generating document embeddings...")
    print()

    # Generate embeddings for multiple documents in a single batch
    doc_embeddings = embeddings.embed_documents(documents)

    print("Document embeddings generated!")
    print()
    print(f"Number of documents: {len(doc_embeddings)}")
    if doc_embeddings:
        print(f"Vector dimensions: {len(doc_embeddings[0])}")
    print()

    # Sample query for testing single query embedding
    query = "What is the notice period for terminating a rental agreement?"

    print("Generating query embedding...")
    print()

    # Generate embedding for a single user query
    query_embedding = embeddings.embed_query(query)

    print("Query embedding generated!")
    print(f"Query vector dimensions: {len(query_embedding)}")
    print()

    print("Validating embeddings...")
    print()

    # 1. Verify exactly three document embeddings were generated
    assert len(doc_embeddings) == 3, f"Expected 3 document embeddings, got {len(doc_embeddings)}"

    # 2. Verify document embedding dimensions (BGE-small produces 384-dimensional vectors)
    for idx, doc_emb in enumerate(doc_embeddings):
        assert len(doc_emb) > 0, f"Document embedding at index {idx} is empty"
        assert len(doc_emb) == 384, f"Expected 384 dimensions for doc {idx}, got {len(doc_emb)}"
        assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in doc_emb), (
            f"Doc embedding {idx} contains non-finite or invalid numbers"
        )

    # 3. Verify query embedding dimensions and numerical validity
    assert len(query_embedding) > 0, "Query embedding is empty"
    assert len(query_embedding) == 384, f"Expected 384 dimensions for query, got {len(query_embedding)}"
    assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in query_embedding), (
        "Query embedding contains non-finite or invalid numbers"
    )

    print("All embedding tests passed!")


if __name__ == "__main__":
    run_embedding_smoke_test()
