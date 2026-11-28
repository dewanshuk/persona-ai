"""Local embeddings via fastembed (ONNX, no torch, low memory). CPU work runs in a thread."""
import asyncio
from functools import lru_cache

from fastembed import TextEmbedding

from app.core.config import settings


@lru_cache
def _model() -> TextEmbedding:
    return TextEmbedding(model_name=settings.embedding_model, threads=1)


def _encode(texts: list[str]) -> list[list[float]]:
    # bge models are already L2-normalized by fastembed.
    vectors = _model().embed(texts, batch_size=settings.embedding_batch_size)
    return [v.tolist() for v in vectors]


async def warmup() -> None:
    await asyncio.to_thread(_model)


async def embed_documents(texts: list[str]) -> list[list[float]]:
    return await asyncio.to_thread(_encode, texts)


async def embed_query(query: str) -> list[float]:
    vectors = await asyncio.to_thread(_encode, [settings.embedding_query_prefix + query])
    return vectors[0]
