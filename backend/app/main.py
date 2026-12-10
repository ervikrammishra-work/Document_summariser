from fastapi import FastAPI

from backend.app.api.documents import router as documents_router
from backend.app.config import settings


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Document ingestion and question answering system",
)

app.include_router(documents_router)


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
