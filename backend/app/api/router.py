"""
Central API Router for Legal Gyaan AI.
Authoritative source: docs/MASTER_PLAN.pdf (Section 8.1, Section 8.2).

Aggregates individual route modules into a single versioned API router.
Sub-routers will be mounted here as they are implemented:
- /health (F-04)
- /documents (F-05, F-06)
- /chat (F-07)
"""

from fastapi import APIRouter
from app.api.documents import router as documents_router
from app.api.health import router as health_router

api_router = APIRouter()

# F-04: Health Check Endpoint
api_router.include_router(health_router, tags=["Health"])

# F-05: Document Ingestion Endpoints (/documents/upload, /documents/text, /documents/url)
api_router.include_router(documents_router)

# Sub-routers for F-07 will be included here upon implementation.
# E.g.:
# api_router.include_router(chat_router, prefix="/chat", tags=["Chat"])
