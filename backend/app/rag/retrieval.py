"""
Retrieval Module (Task S-01 Stub)

Retrieves relevant legal evidence chunks from ChromaDB for a given question and document.
Owned by: Sagar (Ingestion and Retrieval).
"""

from app.schemas.contracts import RetrievedChunk


def retrieve_chunks(
    document_id: str,
    question: str,
    top_k: int = 5
) -> list[RetrievedChunk]:
    """
    Retrieves the top_k most relevant chunks for a question from ChromaDB,
    strictly filtered by document_id.

    TODO (Task S-06):
    - Validate the question and confirm document_id exists.
    - Generate question embedding using BAAI/bge-small-en-v1.5.
    - Execute similarity search in ChromaDB filtered by {"document_id": document_id}.
    - Convert retrieved items and Chroma metadata into RetrievedChunk objects.
    - Return top_k relevant chunks sorted by cosine similarity score.
    """
    # Chunk ID format: {document_id}_chunk_{index:04d} (Master Plan Section 6.3)
    placeholder_chunk_id = f"{document_id}_chunk_0000"

    return [
        RetrievedChunk(
            chunk_id=placeholder_chunk_id,
            document_id=document_id,
            text="A tenant must provide 30 days' notice before terminating the rental agreement.",
            source_type="txt",
            source_name="rental_agreement.txt",
            page=1,
            url=None,
            title="Sample Rental Agreement",
            section_heading="Notice Period",
            chunk_index=0,
            score=0.95,
        )
    ]
