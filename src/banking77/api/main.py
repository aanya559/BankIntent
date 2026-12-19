"""FastAPI production-style serving application for Banking77 intent classification."""

from __future__ import annotations

import os
import tempfile
import time
import urllib.request
import uuid
import zipfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from banking77.api.inference import IntentPredictor
from banking77.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ExplainResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from banking77.config import MODELS_DIR
from banking77.utils import get_logger

logger = get_logger(__name__)


def _resolve_model_dir() -> str:
    default_dir = str(MODELS_DIR / "onnx" / "fp32")
    return os.getenv("MODEL_DIR", default_dir)


def _has_onnx_file(model_dir: Path) -> bool:
    return any(
        (model_dir / rel).is_file()
        for rel in (
            "model.onnx",
            "model_quantized.onnx",
            "fp32/model.onnx",
            "int8/model_quantized.onnx",
        )
    )


def _ensure_model_present(model_dir: str, model_url: str | None = None) -> None:
    """Download and safely extract a zipped ONNX model bundle when MODEL_DIR is empty."""
    target = Path(model_dir)
    if _has_onnx_file(target):
        return

    url = (model_url if model_url is not None else os.getenv("MODEL_URL", "")).strip()
    if not url:
        return
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError(f"Unsupported MODEL_URL scheme: {url!r}")

    target.mkdir(parents=True, exist_ok=True)
    target_resolved = target.resolve()
    logger.info("No ONNX model found in %s; downloading from %s...", target, url)

    with tempfile.TemporaryDirectory() as tmpdir:
        archive_path = Path(tmpdir) / "model.zip"
        urllib.request.urlretrieve(url, archive_path)
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                dest = (target_resolved / member.filename).resolve()
                if dest != target_resolved and target_resolved not in dest.parents:
                    raise ValueError(f"Refusing unsafe path in MODEL_URL archive: {member.filename!r}")
            zf.extractall(target_resolved)

    logger.info("Extracted ONNX model bundle into %s", target)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load ONNX predictor once at startup, downloading from MODEL_URL if needed."""
    model_dir = _resolve_model_dir()
    app.state.model_dir = model_dir
    app.state.predictor = None
    try:
        _ensure_model_present(model_dir)
        app.state.predictor = IntentPredictor.from_model_dir(model_dir)
    except Exception as exc:
        logger.warning("Model not loaded at startup (%s): %s", model_dir, exc)
    yield
    app.state.predictor = None


def create_app(predictor: IntentPredictor | None = None) -> FastAPI:
    """Create FastAPI application instance (supports predictor injection for tests)."""
    application = FastAPI(
        title="Banking77 Intent Classification API",
        version="0.1.0",
        description="ONNX-accelerated customer-support intent classification service (77 classes).",
        lifespan=None if predictor is not None else lifespan,
    )
    allowed_origins = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "*").split(",")
        if origin.strip()
    ]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if predictor is not None:
        application.state.predictor = predictor
        application.state.model_dir = predictor.model_dir

    @application.middleware("http")
    async def request_logging_middleware(request: Request, call_next: object) -> JSONResponse:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
        t0 = time.perf_counter()
        response = await call_next(request)  # type: ignore[operator]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "req_id=%s method=%s path=%s status=%d latency_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    def _require_predictor() -> IntentPredictor:
        pred: IntentPredictor | None = getattr(application.state, "predictor", None)
        if pred is None:
            raise HTTPException(
                status_code=503,
                detail="Model is not loaded. Set MODEL_DIR to a valid ONNX model directory.",
            )
        return pred

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pred: IntentPredictor | None = getattr(application.state, "predictor", None)
        return HealthResponse(
            status="ok" if pred is not None else "degraded",
            model_loaded=pred is not None,
            model_dir=getattr(application.state, "model_dir", _resolve_model_dir()),
            num_labels=len(pred.id2label) if pred is not None else 0,
        )

    @application.get("/labels")
    def labels() -> dict[str, list[str]]:
        pred = _require_predictor()
        ordered = [pred.id2label[k] for k in sorted(pred.id2label.keys())]
        return {"labels": ordered}

    @application.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest) -> PredictResponse:
        pred = _require_predictor()
        result = pred.predict([payload.text])[0]
        return PredictResponse(**result)

    @application.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
        pred = _require_predictor()
        t0 = time.perf_counter()
        results = [PredictResponse(**item) for item in pred.predict(payload.texts)]
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return BatchPredictResponse(predictions=results, total_latency_ms=total_ms)

    @application.post("/explain", response_model=ExplainResponse)
    def explain(payload: PredictRequest) -> ExplainResponse:
        pred = _require_predictor()
        result = pred.explain(payload.text)
        return ExplainResponse(**result)

    return application


app = create_app()
