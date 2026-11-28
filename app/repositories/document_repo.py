"""All SQL lives here; services never build queries."""
import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Chunk, Document


async def create_document(
    session: AsyncSession,
    *,
    filename: str,
    content_type: str | None,
    size_bytes: int,
    chunks: list[str],
    embeddings: list[list[float]],
) -> Document:
    doc = Document(
        filename=filename, content_type=content_type, size_bytes=size_bytes, chunk_count=len(chunks)
    )
    doc.chunks = [
        Chunk(chunk_index=i, content=text, embedding=vec)
        for i, (text, vec) in enumerate(zip(chunks, embeddings, strict=True))
    ]
    session.add(doc)
    await session.flush()
    return doc


async def list_documents(session: AsyncSession) -> list[Document]:
    result = await session.execute(select(Document).order_by(Document.created_at.desc()))
    return list(result.scalars())


async def delete_document(session: AsyncSession, doc_id: uuid.UUID) -> bool:
    result = await session.execute(delete(Document).where(Document.id == doc_id))
    return result.rowcount > 0


async def search_chunks(
    session: AsyncSession, query_vec: list[float], top_k: int
) -> list[tuple[Chunk, str, float]]:
    """Return (chunk, filename, cosine_similarity) ordered best-first."""
    distance = Chunk.embedding.cosine_distance(query_vec)
    stmt = (
        select(Chunk, Document.filename, (1 - distance).label("score"))
        .join(Document, Document.id == Chunk.document_id)
        .order_by(distance)
        .limit(top_k)
    )
    result = await session.execute(stmt)
    return [(c, fn, float(score)) for c, fn, score in result.all()]
