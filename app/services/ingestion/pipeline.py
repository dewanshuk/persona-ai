"""Upload -> extract -> chunk -> embed -> store."""
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.exceptions import EmptyDocumentError
from app.models import Document
from app.repositories import document_repo
from app.services import embeddings
from app.services.ingestion.chunker import chunk_text
from app.services.ingestion.extractor import extract_text, validate_upload


async def ingest_file(
    session: AsyncSession, *, filename: str, content_type: str | None, data: bytes
) -> Document:
    ext = validate_upload(filename, len(data))
    text = await extract_text(data, ext)
    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise EmptyDocumentError("Document produced no chunks")
    vectors = await embeddings.embed_documents(chunks)
    return await document_repo.create_document(
        session,
        filename=filename,
        content_type=content_type,
        size_bytes=len(data),
        chunks=chunks,
        embeddings=vectors,
    )
