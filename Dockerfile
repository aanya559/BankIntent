# syntax=docker/dockerfile:1

# Stage 1: Build wheelhouse / install runtime inference dependencies
FROM python:3.11-slim AS builder

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --prefix=/install \
    fastapi==0.116.1 \
    uvicorn==0.35.0 \
    pydantic==2.11.7 \
    onnxruntime==1.20.1 \
    transformers==4.46.3 \
    tokenizers==0.20.3 \
    numpy==2.2.6 \
    pyyaml==6.0.3

# Stage 2: Minimal non-root runtime image
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MODEL_DIR=/models \
    ORT_THREADS=2

COPY --from=builder /install /usr/local
COPY src/banking77/__init__.py src/banking77/__init__.py
COPY src/banking77/config.py src/banking77/config.py
COPY src/banking77/utils.py src/banking77/utils.py
COPY src/banking77/api/ src/banking77/api/

# Non-root user for container hardening
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /models && \
    chown -R appuser:appuser /app /models

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "banking77.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
