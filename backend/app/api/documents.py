from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.config import settings
from backend.app.schemas.document import (
    DocumentChunk,
    DocumentSummary,
    DocumentUploadResponse,
)
from backend.app.services.ingestion.pipeline import (
    DuplicateDocumentError,
    IngestionPipeline,
)
from backend.app.services.ingestion.loader import DocumentLoadError


router = APIRouter(prefix="/api/documents", tags=["documents"])
pipeline = IngestionPipeline(settings.processed_dir)


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    chunking_strategy: str = "recursive",
) -> DocumentUploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A document file is required.")

    extension = Path(file.filename).suffix.lower()
    if extension not in {".pdf", ".docx", ".txt"}:
        raise HTTPException(status_code=415, detail="Unsupported file format.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Document is empty.")
    if len(content) > settings.max_file_size:
        raise HTTPException(status_code=413, detail="Document exceeds the 20 MB upload limit.")

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid4().hex}{extension}"
    upload_path = settings.upload_dir / safe_name
    upload_path.write_bytes(content)

    try:
        result = pipeline.ingest(
            upload_path,
            chunk_size,
            chunk_overlap,
            chunking_strategy,
        )
    except DuplicateDocumentError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DocumentLoadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return DocumentUploadResponse(
        document_id=str(result["document_id"]),
        document_name=Path(file.filename).name,
        file_type=str(result["file_type"]),
        file_size=len(content),
        page_count=result["page_count"] if isinstance(result["page_count"], int) else None,
        total_characters=int(result["total_characters"]),
        total_tokens=int(result["total_tokens"]),
        chunk_count=int(result["chunk_count"]),
        processing_time=float(result["processing_time"]),
        status=str(result["status"]),
    )


@router.get("", response_model=list[DocumentSummary])
def list_documents() -> list[DocumentSummary]:
    return [
        DocumentSummary(
            document_id=str(item["document_id"]),
            document_name=str(item["document_name"]),
            file_type=str(item["file_type"]),
            file_size=int(item["file_size"]),
            page_count=item["page_count"] if isinstance(item["page_count"], int) else None,
            chunk_count=int(item["chunk_count"]),
            status=str(item["status"]),
        )
        for item in pipeline.list_documents()
    ]


@router.get("/{document_id}")
def get_document(document_id: str) -> dict[str, object]:
    result = pipeline.get_document(document_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    result.pop("chunks", None)
    return result


@router.get("/{document_id}/chunks", response_model=list[DocumentChunk])
def get_document_chunks(document_id: str) -> list[DocumentChunk]:
    result = pipeline.get_document(document_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return [DocumentChunk.model_validate(chunk) for chunk in result["chunks"]]
