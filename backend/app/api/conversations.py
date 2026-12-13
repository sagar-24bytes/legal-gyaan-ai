"""
Conversation History API Endpoints for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 8.2).

Owned by Ojasvi.

Endpoints:
- GET /conversations/{conversation_id}: Retrieve conversation history in chronological order.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.schemas.api import ConversationHistoryResponse
from app.services.chat_service import get_conversation_history
from app.services.db import get_db
from app.services.security import verify_access_token

router = APIRouter(
    prefix="/conversations",
    tags=["Conversations"],
    dependencies=[Depends(verify_access_token)],
)


@router.get(
    "/{conversation_id}",
    response_model=ConversationHistoryResponse,
    summary="Get Conversation History",
    description="Retrieve a stored conversation and its messages in chronological order.",
)
def get_conversation_endpoint(
    conversation_id: str,
    db: Session = Depends(get_db),
) -> dict:
    """Retrieve one conversation and its chronological message list."""
    return get_conversation_history(conversation_id=conversation_id, db=db)
