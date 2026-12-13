from fastapi import FastAPI

from backend.app.api.documents import router as documents_router
from backend.app.api.embeddings import router as embeddings_router
from backend.app.api.retrieval import router as retrieval_router
from backend.app.api.vector_store import router as vector_store_router
from backend.app.api.chat import router as chat_router
from backend.app.config import settings


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Document ingestion and question answering system",
)

app.include_router(documents_router)
app.include_router(embeddings_router)
app.include_router(retrieval_router)
app.include_router(vector_store_router)
app.include_router(chat_router)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": settings.app_name,
        "status": "running",
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "application": settings.app_name,
        "version": settings.app_version,
        "status": "running",
    }
