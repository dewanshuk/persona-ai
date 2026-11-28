# Personal Assistant (RAG)

FastAPI + asyncio + Pydantic + SQLAlchemy (async) + Postgres/pgvector. Free stack: local sentence-transformers embeddings, Groq free LLM.

## Layout
```
app/
  main.py                  app + lifespan (init DB, warm model)
  core/                    config.py (Settings), logging, exceptions
  db/                      engine/session, Base
  models/                  Document, Chunk (vector column + HNSW index)
  schemas/                 Pydantic request/response models
  repositories/            all SQL (insert, list, delete, vector search)
  services/
    ingestion/             extractor (txt/md/pdf) -> chunker -> pipeline
    embeddings.py          local embeddings
    llm.py                 OpenAI-compatible chat client
    rag.py                 retrieve + prompt + answer
  api/v1/endpoints/        documents, chat, health
```
Flow: `POST /documents` -> extract -> chunk -> embed -> pgvector. `POST /chat` -> embed question -> top-k cosine search -> LLM answers with sources.

## Run locally
```
docker compose up -d                 # Postgres + pgvector
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
# put your Groq key in .env (LLM_API_KEY)
uvicorn app.main:app --reload        # docs: http://localhost:8000/docs
pytest
```

## Free deployment
- **DB:** Neon free tier (pgvector supported). Set `DATABASE_URL=postgresql+asyncpg://...?ssl=require`.
- **LLM:** Groq free key.
- **App:** Hugging Face Space (SDK: Docker, free 16 GB RAM, fits the embedding model). Push this repo, add `DATABASE_URL` and `LLM_API_KEY` as Space secrets. Free Spaces sleep when idle.
