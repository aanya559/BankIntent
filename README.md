# Banking77 Intent Classification: From Baseline to Production Service

[![CI](https://github.com/arjunawasthi07/BankIntent/actions/workflows/ci.yml/badge.svg)](https://github.com/arjunawasthi07/BankIntent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.116-009688?logo=fastapi)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.20-lightgrey)
![MLflow](https://img.shields.io/badge/MLflow-2.18-0194E2)

An end-to-end, reproducible NLP intent classification system on **Banking77** (`PolyAI/banking77`, 77 customer-support intents) progressing from a tuned TF-IDF linear baseline to DistilBERT fine-tuning, MLflow tracking, robustness & calibration evaluation, ONNX/INT8 CPU optimization, containerized FastAPI serving, and GitHub Actions CI.

---

## Results Summary (Strictly From Logged Runs)

| Model / Variant | Test Accuracy | Test Macro-F1 | Train Time (s) | Batch-1 CPU Latency | Size (MB) | Source |
|---|---:|---:|---:|---:|---:|---|
| **TF-IDF (1–2g) + LogisticRegression (`C=10.0`)** | **0.8899** | **0.8903** | 14.41 | 0.0331 ms/sample | 6.00 | [`results/baseline_metrics.json`](results/baseline_metrics.json) |
| **DistilBERT (`distilbert_lr5e5_ep5_bs32`, PyTorch CPU)** | **0.9208** | **0.9208** | 132.54 (T4) | 25.17 ms (p50) | 256.56 | [`results/transformer_metrics.json`](results/transformer_metrics.json) / [`results/benchmark.json`](results/benchmark.json) |
| **ONNX FP32 (CPU, 4 threads)** | **0.9208** | **0.9208** | — | 11.41 ms (p50) | 255.76 | [`results/benchmark.json`](results/benchmark.json) |
| **ONNX INT8 Dynamic Quantized (CPU, 4 threads)** | **0.9201** | **0.9202** | — | **4.96 ms (p50)** | **64.32** | [`results/benchmark.json`](results/benchmark.json) |

> **Selection Discipline:** All 7 Transformer runs (`configs/experiments.yaml`) were executed on a Tesla T4 GPU via [`notebooks/train_on_kaggle.ipynb`](notebooks/train_on_kaggle.ipynb) and ranked strictly by validation macro-F1 ([`docs/experiments.md`](docs/experiments.md)). The test split (`3,080` examples) was held out until final evaluation.

---

## Architecture

```mermaid
flowchart LR
    HF["PolyAI/banking77"] --> Split["data.py\n90/10 Stratified Split (seed=42)"]
    Split --> Base["baseline.py\nTF-IDF + LR / LinearSVC"]
    Split --> Trn["train_transformer.py\nDistilBERT + MLflow"]
    Trn --> Sum["summarize_experiments.py\nSelect by Val Macro-F1"]
    Sum --> Eval["evaluate.py / explain.py / robustness.py"]
    Sum --> ONNX["export_onnx.py\nOptimum FP32 + INT8"]
    ONNX --> Bench["benchmark.py"]
    ONNX --> API["FastAPI Service\n/predict, /predict/batch, /explain, /health"]
```

---

## Key Findings (Backed by Logged Files)
1. **Leakage-Free Dataset & `max_len=64` Justification ([`results/data_summary.json`](results/data_summary.json)):** `PolyAI/banking77` splits cleanly into `9,002` train / `1,001` validation (stratified, `seed=42`) and `3,080` untouched test queries. On train, the 99th-percentile DistilBERT length is **`51` tokens** (median `13`, max `98`), justifying `max_len=64`.
2. **DistilBERT Beats Strong TF-IDF Baseline & BERT-base ([`docs/experiments.md`](docs/experiments.md), [`results/transformer_metrics.json`](results/transformer_metrics.json)):** `LogisticRegression(C=10.0)` sets a high bar (`0.8903` test macro-F1), while the winning 5-epoch `distilbert-base-uncased` run (`lr=5e-5`, `bs=32`) reaches **`0.9208` test accuracy / `0.9208` macro-F1** (`+3.05` pts over baseline, `val_macro_f1=0.9192` vs `bert_base_lr3e5_ep4_bs32` at `0.8833`).
3. **Well-Calibrated Predictions ([`results/calibration.json`](results/calibration.json), [`docs/error_analysis.md`](docs/error_analysis.md)):** DistilBERT achieves **ECE = `0.0173`** (`244` errors / `3,080`). Mean confidence is `0.9407` on correct predictions vs `0.6616` on wrong ones, and the `[0.9, 1.0]` bin covers `2,539` queries (`82.4%`) at `98.15%` accuracy.
4. **Character Typo Fragility ([`results/robustness.json`](results/robustness.json)):** Injecting 5% character-level typos drops TF-IDF macro-F1 by **`13.88` pts** (`0.8903 -> 0.7515`) and DistilBERT by **`17.67` pts** (`0.9208 -> 0.7441`) as WordPiece fragments misspelled keywords—while DistilBERT beats TF-IDF under word shuffling (`0.8789` vs `0.8507`).
5. **ONNX INT8 Deployment Win ([`results/benchmark.json`](results/benchmark.json)):** Dynamic INT8 quantization shrinks the model from `255.76 MB` to **`64.32 MB` (`74.9%` smaller)**, cuts batch-1 CPU p50 latency from `25.17 ms` (PyTorch) / `11.41 ms` (ONNX FP32) to **`4.96 ms` (`5.08×` faster vs PyTorch)**, and boosts batch-32 throughput to **`182.2 samples/s` (`2.81×`)** with only a **`0.060`-pt** macro-F1 drop (`0.9208 -> 0.9202`).

---

## Quickstart

### 1. Install (Python 3.11+ / Windows PowerShell or Linux/macOS)
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e . --no-deps
```

### 2. Data Prep & Baseline
```bash
python -m banking77.data
python -m banking77.baseline --config configs/baseline.yaml
```

### 3. Transformer Training (Smoke Test Locally, Full Sweep on GPU)
```bash
# Quick CPU smoke test (200 samples, 1 epoch)
python -m banking77.train_transformer --config configs/transformer.yaml --run-name smoke_distilbert --max-samples 200 --epochs 1

# Full 7-run sweep (recommended on Kaggle/Colab GPU via notebooks/train_on_kaggle.ipynb)
python scripts/run_experiments.py --experiments configs/experiments.yaml
```

### 4. Summarize, Evaluate, Export & Benchmark (After GPU Run)
```bash
python scripts/summarize_experiments.py
python -m banking77.evaluate
python -m banking77.explain
python -m banking77.robustness
python -m banking77.export_onnx
python -m banking77.benchmark
```

### 5. Serve FastAPI & Run Demo Requests
```bash
# Point MODEL_DIR to models/onnx/fp32 (or int8)
uvicorn banking77.api.main:app --host 0.0.0.0 --port 8000

# In another terminal:
python scripts/demo_requests.py
```

### 6. Docker
```bash
docker build -t banking77-api:latest .
docker run --rm -p 8000:8000 -v "${PWD}/models/onnx/fp32:/models" -e MODEL_DIR=/models banking77-api:latest
```

### 7. Curl Examples
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"text":"My new card has not arrived yet"}'
curl -X POST http://localhost:8000/explain -H "Content-Type: application/json" -d '{"text":"I was charged twice for my card payment"}'
```

### 8. Lint & Tests
```bash
ruff check src tests scripts
pytest
```

---

## Documentation
* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Pipeline diagram, serving sequence, tool trade-offs
* [`docs/RESULTS.md`](docs/RESULTS.md) — Full metrics tables traced to `results/` files
* [`docs/experiments.md`](docs/experiments.md) — 7-run MLflow sweep table ranked by validation macro-F1
* [`docs/error_analysis.md`](docs/error_analysis.md) — Confusion pairs, calibration, worst classes & SHAP evidence
* [`docs/EXPLAINED.md`](docs/EXPLAINED.md) — File-by-file walkthrough + 40 interview Q&As grounded in this codebase
* [`docs/RESUME_BULLETS.md`](docs/RESUME_BULLETS.md) — Resume bullets sourced from real logged outputs

---

## Honest Limitations & Next Steps
- **English & Closed-Set Only:** Trained exclusively on English `PolyAI/banking77`; queries outside the 77 banking intents will still map to one of the 77 classes unless an out-of-scope confidence threshold is enforced.
- **Local MLflow Store:** Uses file-based `mlruns/` for simplicity; production teams should point `MLFLOW_TRACKING_URI` to a managed tracking server + S3/GCS artifact store.
- **Monitoring:** Adding KS-test / PSI drift checks on incoming text length and predicted-class distributions is the natural next step for production observability.
