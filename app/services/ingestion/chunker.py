"""Recursive character splitter with overlap (paragraph > line > sentence > word)."""
import re

_SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    pieces: list[str] = []
    for part in text.split(sep):
        if not part:
            continue
        piece = part + (sep if sep.strip() else "")
        pieces.extend(_split(piece, size, rest) if len(piece) > size else [piece])
    return pieces


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    text = re.sub(r"[ \t]+", " ", text)
    chunks: list[str] = []
    current = ""
    for piece in _split(text, chunk_size, _SEPARATORS):
        if current and len(current) + len(piece) > chunk_size:
            chunks.append(current.strip())
            current = current[-overlap:] + piece if overlap else piece
        else:
            current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks
