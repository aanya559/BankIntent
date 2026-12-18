"""FastAPI production-style serving application for Banking77 intent classification."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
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


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load ONNX predictor once at startup if MODEL_DIR exists."""
    model_dir = _resolve_model_dir()
    app.state.model_dir = model_dir
    app.state.predictor = None
    try:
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
