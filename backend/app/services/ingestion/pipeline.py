import json
import time
from pathlib import Path

from backend.app.services.ingestion.chunker import chunk_sections
from backend.app.services.ingestion.cleaner import clean_text
from backend.app.services.ingestion.loader import DocumentLoadError, load_document
from backend.app.utils.hashing import sha256_file


class DuplicateDocumentError(ValueError):
    """Raised when the SHA-256 hash is already stored."""


class IngestionPipeline:
    def __init__(self, processed_dir: str | Path) -> None:
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def ingest(
        self,
        file_path: str | Path,
        chunk_size: int,
        chunk_overlap: int,
        strategy: str,
    ) -> dict[str, object]:
        started = time.perf_counter()
        path = Path(file_path)
        file_hash = sha256_file(path)
        document_id = file_hash

        existing_path = self.processed_dir / f"{document_id}.json"
        if existing_path.is_file():
            raise DuplicateDocumentError(
                f"Duplicate document detected. Existing document ID: {document_id}"
            )

        extracted = load_document(path, document_id)
        for section in extracted.sections:
            section.extracted_text = clean_text(section.extracted_text)

        chunks = chunk_sections(
            extracted.sections,
            chunk_size,
            chunk_overlap,
            strategy,
        )
        total_characters = sum(len(section.extracted_text) for section in extracted.sections)
        total_tokens = sum(chunk.token_count for chunk in chunks)

        payload: dict[str, object] = {
            "document_id": document_id,
            "document_name": path.name,
            "file_type": extracted.file_type,
            "file_size": path.stat().st_size,
            "file_hash": file_hash,
            "page_count": extracted.page_count,
            "warning": extracted.warning,
            "total_characters": total_characters,
            "total_tokens": total_tokens,
            "chunk_count": len(chunks),
            "processing_time": time.perf_counter() - started,
            "status": "completed",
            "chunks": [chunk.model_dump() for chunk in chunks],
        }
        existing_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return payload

    def list_documents(self) -> list[dict[str, object]]:
        documents: list[dict[str, object]] = []
        for path in sorted(self.processed_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            payload.pop("chunks", None)
            documents.append(payload)
        return documents

    def get_document(self, document_id: str) -> dict[str, object] | None:
        path = self.processed_dir / f"{document_id}.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
