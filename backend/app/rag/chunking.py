"""
Document Chunking Module (Task S-04)

Converts LangChain Documents into structure-aware chunks using
RecursiveCharacterTextSplitter, preserving page boundaries, character offsets,
metadata, section headings, and stable chunk IDs.
Owned by: Sagar (Complete RAG Pipeline).
"""

import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
MIN_CHUNK_CHARS = 20  # Minimum non-whitespace characters required per chunk

# Regular expressions for identifying common standalone legal headings
HEADING_PATTERNS = [
    # Article pattern: Article IV, Article 1: Scope, ARTICLE 2 - TERM
    re.compile(r"^(?:ARTICLE|Article)\s+[0-9IVXLCDM]+(?:\s*[:-]\s*.*)?$", re.IGNORECASE),
    # Section pattern: Section 12, Section 3.1: Termination
    re.compile(r"^(?:SECTION|Section)\s+[0-9]+(?:\.[0-9]+)*(?:\s*[:-]\s*.*)?$", re.IGNORECASE),
    # Clause pattern: Clause 3.1, Clause 4 - Maintenance
    re.compile(r"^(?:CLAUSE|Clause)\s+[0-9]+(?:\.[0-9]+)*(?:\s*[:-]\s*.*)?$", re.IGNORECASE),
    # Numbered heading: e.g. 4. Termination, 1.2 Rent and Deposit
    re.compile(r"^[0-9]+(?:\.[0-9]+)*\.?\s+[A-Z][A-Za-z0-9\s,'\-\(\)]{2,60}$"),
    # Standalone ALL-CAPS heading: e.g. NON-DISCLOSURE AGREEMENT, GENERAL PROVISIONS
    re.compile(r"^[A-Z0-9\s,'\-\(\)]{4,60}$"),
]


def _is_heading(line: str) -> bool:
    """
    Conservative heuristic to determine whether a standalone line qualifies
    as a legal section heading.

    Heuristic Rules:
    - Line length must be between 3 and 80 characters.
    - Does not end like a regular multi-word prose sentence (e.g. terminating in a period).
    - Matches common legal heading patterns: Article, Section, Clause,
      Numbered heading (e.g. '4. Termination'), or short standalone ALL-CAPS title.
    - Standalone ALL-CAPS lines must contain at least 4 alphabetic characters.
    """
    clean_line = line.strip()
    if not (3 <= len(clean_line) <= 80):
        return False

    # Avoid regular prose sentences ending in periods, question marks, or exclamation points
    if clean_line.endswith((".", "?", "!")):
        # Only allow trailing punctuation if it's a short numbered label like '4.'
        if len(clean_line.split()) > 4 and clean_line.endswith("."):
            return False

    for pattern in HEADING_PATTERNS:
        if pattern.match(clean_line):
            # Special check for ALL-CAPS pattern: must contain meaningful uppercase letters
            if pattern == HEADING_PATTERNS[-1]:
                letters = [c for c in clean_line if c.isalpha()]
                if len(letters) >= 4 and clean_line.isupper():
                    return True
            else:
                return True

    return False


def _extract_headings_with_positions(text: str) -> list[tuple[int, str]]:
    """
    Scans document text line-by-line to locate standalone headings and their
    character start positions in the source text.
    Returns a list of (start_index, heading_text) sorted by start_index.
    """
    headings: list[tuple[int, str]] = []
    current_offset = 0

    for line in text.splitlines(keepends=True):
        stripped_line = line.strip()
        if _is_heading(stripped_line):
            line_start = current_offset + line.find(stripped_line)
            headings.append((line_start, stripped_line))
        current_offset += len(line)

    return headings


def _find_active_heading(
    headings: list[tuple[int, str]],
    chunk_start_index: int,
) -> str | None:
    """
    Returns the most recent recognized heading at or before the chunk's start_index
    within the source Document. If no heading exists at or before chunk_start_index,
    returns None.
    """
    active_heading: str | None = None
    for pos, heading in headings:
        if pos <= chunk_start_index:
            active_heading = heading
        else:
            break
    return active_heading


def normalize_canonical_text(text: str) -> str:
    """
    Normalizes text into the canonical form shared by hashing and chunking:
    - Converts CRLF (\r\n) and CR (\r) to LF (\n).
    - Collapses 3 or more consecutive newlines into 2 (\n\n).
    - Strips leading and trailing whitespace.
    """
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def canonicalize_documents(documents: list[Document]) -> tuple[str, list[dict[str, int]]]:
    """
    Flattens loader-produced Documents into one canonical normalized text string
    and builds per-document page-range offsets into that canonical text.

    Non-empty normalized fragments are joined with "\n\n" so word boundaries are
    preserved and multi-Document splits (e.g. PDF pages) produce the exact same
    canonical text as an equivalent single-Document source (e.g. TXT).
    """
    if not documents:
        raise ValueError("Cannot compute content hash for an empty document list.")

    parts: list[str] = []
    page_ranges: list[dict[str, int]] = []
    cursor = 0

    for doc in documents:
        if not isinstance(doc, Document):
            raise TypeError(f"Expected LangChain Document, got {type(doc).__name__}.")
        part = normalize_canonical_text(doc.page_content or "")
        if not part:
            continue
        if parts:
            cursor += 2  # len("\n\n") separator between document fragments
        start_char = cursor
        end_char = start_char + len(part)
        parts.append(part)
        cursor = end_char

        page_val = doc.metadata.get("page") if isinstance(doc.metadata, dict) else None
        if page_val is not None:
            page_ranges.append(
                {
                    "start_char": start_char,
                    "end_char": end_char,
                    "page": int(page_val),
                }
            )

    if not parts:
        return "", []

    return "\n\n".join(parts), page_ranges


def chunk_documents(
    documents: list[Document],
    content_hash: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """
    Chunks loader Documents deterministically using the flattened canonical text.

    Critical Guarantees (Option A):
    - Flattens all Documents via `canonicalize_documents()` so loader boundaries
      and PDF pagination do not alter canonical chunk boundaries or IDs.
    - `start_index` refers to character offsets in the canonical normalized text.
    - Discards short chunks with fewer than MIN_CHUNK_CHARS (20) non-whitespace characters.
    - Assigns deterministic, consecutive canonical chunk IDs
      ({content_hash}_chunk_{chunk_index:04d}) after filtering.
    """
    if not content_hash or not isinstance(content_hash, str):
        raise ValueError("A valid non-empty content_hash string is required.")

    if not documents:
        return []

    canonical_text, _ = canonicalize_documents(documents)
    if not canonical_text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=DEFAULT_SEPARATORS,
        add_start_index=True,
    )

    headings = _extract_headings_with_positions(canonical_text)
    raw_chunks = splitter.split_documents([Document(page_content=canonical_text, metadata={})])

    filtered_chunks: list[Document] = []
    for chunk in raw_chunks:
        non_ws_count = len(re.sub(r"\s+", "", chunk.page_content))
        if non_ws_count < MIN_CHUNK_CHARS:
            continue

        start_idx = chunk.metadata.get("start_index", 0)
        heading = _find_active_heading(headings, start_idx)
        chunk.metadata["section_heading"] = heading
        filtered_chunks.append(chunk)

    final_chunks: list[Document] = []
    for chunk_index, chunk in enumerate(filtered_chunks):
        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["chunk_id"] = f"{content_hash}_chunk_{chunk_index:04d}"
        final_chunks.append(chunk)

    return final_chunks
