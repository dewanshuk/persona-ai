"""Single source of truth for every setting. Values come from env vars / .env."""
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    # --- App ---
    app_name: str = "Personal Assistant"
    environment: str = "development"  # development | production
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"
    owner_name: str = "Divyanshu"  # whom the assistant represents (used in the system prompt)

    # --- CORS --- explicit origins only; "*" is rejected in production (see main.py)
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]
    cors_allow_credentials: bool = False
    cors_allow_methods: list[str] = ["GET", "POST", "DELETE", "OPTIONS"]
    cors_allow_headers: list[str] = ["Content-Type", "Authorization", "Accept"]
    cors_max_age: int = 600

    # --- Database (Postgres + pgvector) ---
    # Local: postgresql+asyncpg://postgres:postgres@localhost:5432/assistant
    # Neon:  postgresql+asyncpg://user:pass@host/db?ssl=require
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/assistant"
    db_pool_size: int = 5
    db_max_overflow: int = 5
    db_echo: bool = False

    # --- Embeddings (local sentence-transformers) ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384  # must match the model above
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedding_batch_size: int = 32

    # --- Chunking ---
    chunk_size: int = 800  # characters
    chunk_overlap: int = 120

    # --- Upload ---
    max_upload_mb: int = 10
    allowed_extensions: list[str] = [".txt", ".md", ".pdf"]

    # --- Retrieval ---
    top_k: int = Field(default=5, ge=1, le=20)
    min_similarity: float = Field(default=0.2, ge=0.0, le=1.0)  # cosine similarity floor

    # --- LLM (any OpenAI-compatible endpoint; default Groq free tier) ---
    # Groq:   https://api.groq.com/openai/v1
    # Gemini: https://generativelanguage.googleapis.com/v1beta/openai
    # Ollama: http://localhost:11434/v1
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1024
    llm_timeout_seconds: float = 60.0

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
