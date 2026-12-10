from backend.app.services.ingestion.cleaner import clean_text


def test_clean_text_normalizes_whitespace_without_removing_meaning() -> None:
    text = "  Chapter   One\n\n\n\nThe value is   42. Keep-this/term.\n\x00"

    cleaned = clean_text(text)

    assert cleaned == "Chapter One\n\nThe value is 42. Keep-this/term."


def test_clean_text_preserves_paragraph_boundaries() -> None:
    text = "Heading\n\nFirst paragraph.\n\nSecond paragraph.\n"

    assert clean_text(text) == "Heading\n\nFirst paragraph.\n\nSecond paragraph."


def test_clean_text_normalizes_line_breaks() -> None:
    assert clean_text("Line one\r\nLine two\rLine three") == "Line one\nLine two\nLine three"
