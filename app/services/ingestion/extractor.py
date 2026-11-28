"""Turn uploaded bytes into plain text."""
import asyncio
import io
from pathlib import PurePath

from pypdf import PdfReader

from app.core.config import settings
from app.core.exceptions import EmptyDocumentError, FileTooLargeError, UnsupportedFileError


def validate_upload(filename: str, size: int) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise UnsupportedFileError(f"Unsupported file type '{ext}'. Allowed: {settings.allowed_extensions}")
    if size > settings.max_upload_bytes:
        raise FileTooLargeError(f"File exceeds {settings.max_upload_mb} MB limit")
    return ext


def _extract_sync(data: bytes, ext: str) -> str:
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    return data.decode("utf-8", errors="replace")


async def extract_text(data: bytes, ext: str) -> str:
    text = await asyncio.to_thread(_extract_sync, data, ext)
    text = text.replace("\x00", "").strip()  # Postgres rejects NUL bytes
    if not text:
        raise EmptyDocumentError("No extractable text found (scanned PDF? OCR is not supported)")
    return text
