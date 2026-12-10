from pathlib import Path

import pymupdf
import pytest
from docx import Document

from backend.app.services.ingestion.loader import DocumentLoadError, load_document


def test_load_pdf(tmp_path: Path) -> None:
    path = tmp_path / "sample.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "First PDF line")
    page = pdf.new_page()
    page.insert_text((72, 72), "Second PDF line")
    pdf.save(path)
    pdf.close()

    result = load_document(path, "pdf-1")

    assert result.file_type == "pdf"
    assert result.page_count == 2
    assert [section.page_number for section in result.sections] == [1, 2]
    assert [section.extracted_text for section in result.sections] == [
        "First PDF line",
        "Second PDF line",
    ]


def test_load_docx(tmp_path: Path) -> None:
    path = tmp_path / "sample.docx"
    document = Document()
    document.add_paragraph("First DOCX paragraph.")
    document.add_paragraph("Second DOCX paragraph.")
    document.save(path)

    result = load_document(path, "docx-1")

    assert result.file_type == "docx"
    assert [section.extracted_text for section in result.sections] == [
        "First DOCX paragraph.",
        "Second DOCX paragraph.",
    ]
    assert all(section.page_number is None for section in result.sections)


def test_load_txt(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("First line.\nSecond line.\n", encoding="utf-8")

    result = load_document(path, "txt-1")

    assert result.file_type == "txt"
    assert result.sections[0].extracted_text == "First line.\nSecond line."
    assert result.sections[0].page_number is None


def test_scanned_pdf_returns_warning(tmp_path: Path) -> None:
    path = tmp_path / "scanned.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(path)
    pdf.close()

    result = load_document(path, "scanned-1")

    assert result.sections == []
    assert result.warning is not None
    assert "OCR" in result.warning


def test_empty_document(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.touch()

    with pytest.raises(DocumentLoadError, match="empty"):
        load_document(path, "empty-1")


def test_corrupted_document(tmp_path: Path) -> None:
    path = tmp_path / "corrupted.pdf"
    path.write_bytes(b"not a real PDF")

    with pytest.raises(DocumentLoadError, match="Corrupted"):
        load_document(path, "corrupt-1")


def test_unsupported_format(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.raises(DocumentLoadError, match="Unsupported"):
        load_document(path, "csv-1")


def test_corrupted_docx(tmp_path: Path) -> None:
    path = tmp_path / "corrupted.docx"
    path.write_bytes(b"not a valid DOCX package")

    with pytest.raises(DocumentLoadError, match="Corrupted"):
        load_document(path, "corrupt-docx-1")
