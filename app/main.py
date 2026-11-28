import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.core.config import settings
from app.core.exceptions import AppError
from app.core.logging import setup_logging
from app.core.security import SecurityHeadersMiddleware
from app.db.session import init_db
from app.services import embeddings

setup_logging()
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_db()
    log.info("Loading embedding model %s", settings.embedding_model)
    await embeddings.warmup()
    yield


_is_prod = settings.environment == "production"
if _is_prod and "*" in settings.cors_origins:
    raise RuntimeError("CORS_ORIGINS must list explicit origins in production, not '*'.")
if "*" in settings.cors_origins and settings.cors_allow_credentials:
    raise RuntimeError("CORS cannot allow credentials together with a wildcard origin.")

app = FastAPI(
    title=settings.app_name,
    debug=settings.debug,
    lifespan=lifespan,
    # Don't expose interactive docs / schema in production.
    docs_url=None if _is_prod else "/docs",
    redoc_url=None if _is_prod else "/redoc",
    openapi_url=None if _is_prod else "/openapi.json",
)
# Added first = innermost; CORS (added last) is outermost so preflights and
# error responses still get CORS headers, and security headers cover everything.
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=settings.cors_allow_methods,
    allow_headers=settings.cors_allow_headers,
    max_age=settings.cors_max_age,
)
app.include_router(api_router, prefix=settings.api_v1_prefix)

@app.get("/")
def home():
    return {
        "message": "FastAPI backend deployed successfully!"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}


@app.exception_handler(AppError)
async def app_error_handler(_: Request, exc: AppError):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})
