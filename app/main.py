"""FastAPI application exposing text sentiment classification endpoints."""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.classifier import MODEL_NAME, classify, get_pipeline
from app.schemas import (
    AnalyzeRequest,
    BatchAnalyzeRequest,
    BatchSentimentResponse,
    HealthResponse,
    SentimentResult,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("sentiment.api")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm the model on startup so the first request isn't slow."""
    logger.info("Starting up: warming model...")
    try:
        get_pipeline()
    except Exception:  # pragma: no cover - startup diagnostics
        logger.exception("Failed to load model on startup.")
        raise
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Sentiment Classifier API",
    description=(
        "Text sentiment classification powered by a pretrained Hugging Face "
        "transformers pipeline."
    ),
    version=__version__,
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Attach a request id and log method, path, status, and duration."""
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    logger.info("[%s] --> %s %s", request_id, request.method, request.url.path)
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.exception(
            "[%s] <-- %s %s failed after %.1fms",
            request_id,
            request.method,
            request.url.path,
            elapsed_ms,
        )
        raise
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "[%s] <-- %s %s %d (%.1fms)",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return a clean 422 for validation failures (empty/invalid input)."""
    logger.warning("Validation error on %s: %s", request.url.path, exc.errors())
    # jsonable_encoder strips non-serializable bits (e.g. the original
    # ValueError kept in each error's `ctx` by Pydantic v2).
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder(
            {"detail": exc.errors(), "message": "Invalid request input."}
        ),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Catch-all so internal errors don't leak stack traces to clients."""
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"message": "Internal server error while processing the request."},
    )


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    """Liveness/readiness check reporting whether the model is loaded."""
    loaded = get_pipeline.cache_info().currsize > 0
    return HealthResponse(status="ok", model=MODEL_NAME, model_loaded=loaded)


@app.post("/analyze", response_model=SentimentResult, tags=["sentiment"])
async def analyze(payload: AnalyzeRequest) -> SentimentResult:
    """Classify the sentiment of a single text."""
    result = classify([payload.text])[0]
    return SentimentResult(text=payload.text, label=result["label"], score=result["score"])


@app.post("/analyze/batch", response_model=BatchSentimentResponse, tags=["sentiment"])
async def analyze_batch(payload: BatchAnalyzeRequest) -> BatchSentimentResponse:
    """Classify the sentiment of a list of texts."""
    predictions = classify(payload.texts)
    results = [
        SentimentResult(text=text, label=pred["label"], score=pred["score"])
        for text, pred in zip(payload.texts, predictions)
    ]
    return BatchSentimentResponse(results=results)


# Serve the single-page frontend at the root and static assets under /static.
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index():
    """Serve the single-page HTML frontend."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return JSONResponse({"message": "Sentiment Classifier API. See /docs."})
