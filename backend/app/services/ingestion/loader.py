from pathlib import Path
from zipfile import BadZipFile

import pymupdf
from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from backend.app.schemas.document import ExtractedSection, ExtractionResult


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class DocumentLoadError(ValueError):
    """Raised when a document cannot be validated or extracted."""


def load_document(file_path: str | Path, document_id: str) -> ExtractionResult:
    path = Path(file_path)
    if not path.is_file():
        raise DocumentLoadError("Document file does not exist.")

    if path.stat().st_size == 0:
        raise DocumentLoadError("Document is empty.")

    file_type = path.suffix.lower().lstrip(".")
    if f".{file_type}" not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported file format '.{file_type}'. Supported formats: PDF, DOCX, TXT."
        )

    if file_type == "pdf":
        return _load_pdf(path, document_id)
    if file_type == "docx":
        return _load_docx(path, document_id)
    return _load_txt(path, document_id)


def _load_pdf(path: Path, document_id: str) -> ExtractionResult:
    try:
        with pymupdf.open(path) as pdf:
            sections: list[ExtractedSection] = []
            for page_index, page in enumerate(pdf):
                text = page.get_text("text").strip()
                if text:
                    sections.append(
                        ExtractedSection(
                            document_id=document_id,
                            document_name=path.name,
                            file_type="pdf",
                            page_number=page_index + 1,
                            extracted_text=text,
                            section_index=len(sections),
                        )
                    )
            page_count = pdf.page_count
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, OSError) as exc:
        raise DocumentLoadError("Corrupted or unreadable PDF document.") from exc

    if not sections:
        return ExtractionResult(
            document_id=document_id,
            document_name=path.name,
            file_type="pdf",
            sections=[],
            page_count=page_count,
            warning="Scanned PDF detected: no extractable text. OCR is not enabled.",
        )

    return ExtractionResult(
        document_id=document_id,
        document_name=path.name,
        file_type="pdf",
        sections=sections,
        page_count=page_count,
    )


def _load_docx(path: Path, document_id: str) -> ExtractionResult:
    try:
        document = Document(path)
        sections: list[ExtractedSection] = []
        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if text:
                sections.append(
                    ExtractedSection(
                        document_id=document_id,
                        document_name=path.name,
                        file_type="docx",
                        extracted_text=text,
                        section_index=len(sections),
                    )
                )
    except (BadZipFile, PackageNotFoundError, ValueError, OSError, KeyError) as exc:
        raise DocumentLoadError("Corrupted or unreadable DOCX document.") from exc

    if not sections:
        raise DocumentLoadError("Document contains no extractable text.")

    return ExtractionResult(
        document_id=document_id,
        document_name=path.name,
        file_type="docx",
        sections=sections,
    )


def _load_txt(path: Path, document_id: str) -> ExtractionResult:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError as exc:
        raise DocumentLoadError("TXT document is not valid UTF-8 text.") from exc
    except OSError as exc:
        raise DocumentLoadError("Unable to read TXT document.") from exc

    if not text:
        raise DocumentLoadError("Document contains no extractable text.")

    section = ExtractedSection(
        document_id=document_id,
        document_name=path.name,
        file_type="txt",
        extracted_text=text,
        section_index=0,
    )
    return ExtractionResult(
        document_id=document_id,
        document_name=path.name,
        file_type="txt",
        sections=[section],
    )
