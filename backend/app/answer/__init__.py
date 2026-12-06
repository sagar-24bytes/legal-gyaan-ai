"""
Answer generation module for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 5.8, Section 7).

Owned by Ojasvi.
Exposes public interface functions:
- run_answer_graph
- check_llm_ready
- get_chat_model
- get_structured_llm
- invoke_llm
"""

import sys
from pathlib import Path

# Ensure 'backend' directory is in sys.path so 'from app...' works universally
_backend_dir = str(Path(__file__).resolve().parent.parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from app.answer.graph import run_answer_graph
from app.answer.model import check_llm_ready

__all__ = [
    "run_answer_graph",
    "check_llm_ready",
]
