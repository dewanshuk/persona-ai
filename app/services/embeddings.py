"""Local embeddings via sentence-transformers (free, no API). CPU work runs in a thread."""
import asyncio
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import settings


@lru_cache
def _model() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


def _encode(texts: list[str]) -> list[list[float]]:
    vectors = _model().encode(
        texts,
        batch_size=settings.embedding_batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


async def warmup() -> None:
    await asyncio.to_thread(_model)


async def embed_documents(texts: list[str]) -> list[list[float]]:
    return await asyncio.to_thread(_encode, texts)


async def embed_query(query: str) -> list[float]:
    vectors = await asyncio.to_thread(_encode, [settings.embedding_query_prefix + query])
    return vectors[0]
