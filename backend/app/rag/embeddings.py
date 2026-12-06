"""
Embedding Model Factory (Task S-05)

Provides a cached local embedding-model factory using LangChain's HuggingFaceEmbeddings
with BAAI/bge-small-en-v1.5 on CPU.
Owned by: Sagar (Complete RAG Pipeline).
"""

import functools
import os
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DEVICE = "cpu"

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def _get_config_value(key: str, default: str) -> str:
    """Reads configuration from shared app.config if available, else .env / os.environ."""
    try:
        from app import config as app_config

        settings = getattr(app_config, "settings", app_config)
        val = getattr(settings, key, None) or getattr(settings, key.lower(), None)
        if val:
            return str(val)
    except ImportError:
        pass

    try:
        from dotenv import load_dotenv

        load_dotenv(_REPO_ROOT / ".env")
    except ImportError:
        pass

    return os.environ.get(key) or default


@functools.lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Returns a cached instance of the HuggingFaceEmbeddings model.

    Why caching is needed:
    Initializing HuggingFaceEmbeddings loads the underlying neural network weights
    (~130 MB for BAAI/bge-small-en-v1.5) and creates PyTorch execution graphs in memory.
    This initialization takes noticeable time (~1-3 seconds) and consumes system memory.
    By applying @functools.lru_cache(maxsize=1), the model is instantiated lazily
    on the first call and kept in memory for the lifetime of the process. All subsequent
    calls to get_embeddings() immediately return the same instance, avoiding redundant
    memory allocations and heavy initialization overhead during document ingestion
    and similarity search.
    """
    model_name = _get_config_value("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    device = _get_config_value("EMBEDDING_DEVICE", DEFAULT_EMBEDDING_DEVICE)

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
