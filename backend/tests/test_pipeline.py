from pathlib import Path

import pytest

from backend.app.services.ingestion.pipeline import DuplicateDocumentError, IngestionPipeline


def test_pipeline_persists_chunks(tmp_path: Path) -> None:
    source = tmp_path / "sample.txt"
    source.write_text("A short paragraph.\n\nAnother paragraph.", encoding="utf-8")
    processed = tmp_path / "processed"

    pipeline = IngestionPipeline(processed)
    result = pipeline.ingest(
        source,
        chunk_size=20,
        chunk_overlap=2,
        strategy="recursive",
    )

    stored = processed / f"{result['document_id']}.json"
    assert stored.is_file()
    assert result["status"] == "completed"
    assert result["chunk_count"] == len(result["chunks"])
    assert pipeline.get_document(str(result["document_id"])) is not None
    assert len(pipeline.list_documents()) == 1


def test_duplicate_document_detection(tmp_path: Path) -> None:
    source = tmp_path / "duplicate.txt"
    source.write_text("Duplicate content.", encoding="utf-8")
    pipeline = IngestionPipeline(tmp_path / "processed")

    pipeline.ingest(source, 20, 2, "fixed_size")

    with pytest.raises(DuplicateDocumentError, match="Duplicate document"):
        pipeline.ingest(source, 20, 2, "recursive")
