"""Question -> embed -> retrieve -> prompt -> LLM."""
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.repositories import document_repo
from app.schemas.chat import ChatResponse, Source
from app.services import embeddings, llm

SYSTEM_PROMPT = (
    "You are a personal assistant. Answer ONLY using the provided context. "
    "If the context does not contain the answer, say you don't know. "
    "Be concise and cite sources as [n]."
)
NO_CONTEXT_ANSWER = "I couldn't find anything relevant in your documents."


def _build_context(sources: list[Source]) -> str:
    return "\n\n".join(f"[{i}] ({s.filename})\n{s.content}" for i, s in enumerate(sources, 1))


async def answer_question(session: AsyncSession, question: str, top_k: int | None) -> ChatResponse:
    query_vec = await embeddings.embed_query(question)
    rows = await document_repo.search_chunks(session, query_vec, top_k or settings.top_k)
    sources = [
        Source(
            document_id=c.document_id,
            filename=fn,
            chunk_index=c.chunk_index,
            score=round(score, 4),
            content=c.content,
        )
        for c, fn, score in rows
        if score >= settings.min_similarity
    ]
    if not sources:
        return ChatResponse(answer=NO_CONTEXT_ANSWER, sources=[])

    answer = await llm.chat_completion(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{_build_context(sources)}\n\nQuestion: {question}"},
        ]
    )
    return ChatResponse(answer=answer, sources=sources)
