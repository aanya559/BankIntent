# Banking77 Intent Classification: Architecture & Design Decisions

## 1. End-to-End Pipeline Flow

```mermaid
flowchart LR
    HF["PolyAI/banking77 (HF Hub)"] --> Data["src/banking77/data.py\n90/10 Stratified Split (seed=42)"]
    Data --> Train["Train (9,002)"]
    Data --> Val["Val (1,001)"]
    Data --> Test["Test (3,080 - Held Out)"]

    Train --> Base["src/banking77/baseline.py\nTF-IDF + LR / LinearSVC"]
    Val --> Base
    Base --> BaseOut["results/baseline_metrics.json\nmodels/baseline.joblib"]

    Train --> Trn["src/banking77/train_transformer.py\nDistilBERT / BERT + MLflow"]
    Val --> Trn
    Trn --> Sum["scripts/summarize_experiments.py\nSelect Best by Val Macro-F1"]
    Sum --> Best["models/best_transformer/"]

    Best --> Eval["evaluate.py / explain.py / robustness.py"]
    Test --> Eval
    Best --> ONNX["export_onnx.py\nOptimum FP32 + ORT INT8"]
    ONNX --> Bench["benchmark.py\nPyTorch vs FP32 vs INT8"]
    ONNX --> API["src/banking77/api/main.py\nFastAPI + ONNX Runtime"]
```

---

## 2. Serving Request Path

```mermaid
sequenceDiagram
    participant Client
    participant FastAPI as FastAPI (main.py)
    participant Validator as Pydantic v2 (schemas.py)
    participant Engine as IntentPredictor (inference.py)
    participant ORT as ONNX Runtime CPU

    Client->>FastAPI: POST /predict {"text": "..."}
    FastAPI->>Validator: Validate 1..500 chars
    Validator-->>FastAPI: 422 if invalid
    FastAPI->>Engine: predict([text])
    Engine->>Engine: AutoTokenizer(max_len=64)
    Engine->>ORT: session.run(input_ids, attention_mask)
    ORT-->>Engine: logits [1, 77]
    Engine->>Engine: softmax + top-3 + latency_ms
    Engine-->>FastAPI: PredictResponse + X-Request-ID
    FastAPI-->>Client: 200 OK JSON
```

---

## 3. Tool Choices & Alternatives Considered

| Component | Chosen Tool | Why Chosen | Alternative Considered & Trade-off |
|---|---|---|---|
| **Baseline** | `TfidfVectorizer` (1–2 grams) + `LogisticRegression` / `LinearSVC` | Fast (<7s), convex optimization, strong linear separability on short queries (`0.8903` macro-F1). | Naive Bayes (fast, slightly weaker with correlated n-grams) or FastText (extra binary dependency). |
| **Backbone** | `distilbert-base-uncased` | 66M params, ~40% smaller and ~2x faster than BERT-base while preserving ~97% of BERT's language understanding. | `bert-base-uncased` (included as 1 sweep comparison in `experiments.yaml`) or `deberta-v3-small` (slower ONNX ops). |
| **Experiment Tracking** | MLflow (local file store `mlruns/`) | Zero external server needed, tracks params, epoch curves, artifacts, and git commit hash cleanly. | Weights & Biases (great UI, requires cloud API key/account). |
| **Optimization** | Optimum + ONNX Runtime (FP32 + Dynamic INT8) | Removes PyTorch runtime overhead in Docker (~255 MB FP32 / ~64 MB INT8), fast CPU `CPUExecutionProvider` graph optimization. | TorchScript (still requires full PyTorch wheel in container) or vLLM (overkill for 64-token encoder). |
| **Explainability** | SHAP (GPU) / LIME fallback + Leave-one-word-out API occlusion | Model-agnostic token attribution offline; sub-second deterministic occlusion for `/explain` in production. | Integrated Gradients (requires PyTorch autograd, unavailable in pure ONNX serving). |
| **API & Packaging** | FastAPI + Pydantic v2 + Multi-stage `python:3.11-slim` Docker | Automatic OpenAPI docs, strict input validation (`1..500` chars, batch `<=32`), non-root slim image. | Flask + Marshmallow (more boilerplate, no native async/OpenAPI). |
