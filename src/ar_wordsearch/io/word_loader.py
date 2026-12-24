"""Load an English word bank, preserving order and repeated entries."""

from pathlib import Path


def load_words(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    words = [line.strip() for line in lines if line.strip()]
    if not 5 <= len(words) <= 10:
        raise ValueError("Expected 5 to 10 words")
    if any(not (word.isascii() and word.isalpha()) for word in words):
        raise ValueError("Expected one English word per line")
    return [word.upper() for word in words]
 