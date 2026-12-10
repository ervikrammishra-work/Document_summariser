import re
import unicodedata


INVALID_CONTROL_RE = re.compile(r"[^\S\r\n\t]+")
EXCESSIVE_BLANK_LINES_RE = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Text to clean must be a string.")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(
        char
        for char in text
        if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cf"}
    )

    lines = [INVALID_CONTROL_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = EXCESSIVE_BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()
