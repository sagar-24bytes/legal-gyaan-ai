"""Document-scoped chat endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.schemas.api import ChatRequest, ChatResponse
from app.services.chat_service import process_chat
from app.services.db import get_db
from app.services.security import verify_access_token

router = APIRouter(tags=["Chat"], dependencies=[Depends(verify_access_token)])


@router.post("/chat", response_model=ChatResponse, summary="Chat with Selected Document")
def chat_endpoint(request: ChatRequest, db: Session = Depends(get_db)) -> dict:
    """Process a document-scoped question via canonical retrieval and LangGraph answer generation."""
    return process_chat(request, db)
