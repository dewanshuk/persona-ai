"""Async client for any OpenAI-compatible chat endpoint (Groq, Gemini, Ollama...)."""
import httpx

from app.core.config import settings
from app.core.exceptions import LLMError


async def chat_completion(messages: list[dict[str, str]]) -> str:
    if not settings.llm_api_key and "localhost" not in settings.llm_base_url:
        raise LLMError("LLM_API_KEY is not set")
    try:
        async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
            resp = await client.post(
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                json={
                    "model": settings.llm_model,
                    "messages": messages,
                    "temperature": settings.llm_temperature,
                    "max_tokens": settings.llm_max_tokens,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
    except httpx.HTTPStatusError as e:
        raise LLMError(f"LLM returned {e.response.status_code}: {e.response.text[:200]}") from e
    except (httpx.HTTPError, KeyError, IndexError) as e:
        raise LLMError(f"LLM request failed: {e}") from e
