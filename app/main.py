"""FastAPI application entry point."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.models.database import init_db
from app.routers import chat, documents
from app.services.vector_store import ensure_collection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Prepare both stores before the first request is served.

    Doing this at startup rather than inside the upload handler means a
    misconfigured Qdrant or database fails loudly on boot, not halfway
    through someone's first upload.
    """
    init_db()
    ensure_collection()
    yield


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description="Upload documents, search them by meaning, and chat over them.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/health", tags=["meta"])
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}
