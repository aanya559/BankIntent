# Codebase Walkthrough & Interview Guide (`EXPLAINED.md`)

Use this guide to understand every file in `banking77-intent-mlops` and prepare concise, accurate answers for ML / MLOps / SDET interviews.

---

## Part 1 — File-by-File Code Walkthrough

### Configuration & Shared Utilities
* **`src/banking77/config.py`**
  * **What it does:** Defines `PROJECT_ROOT`, `DATA_DIR`, `MODELS_DIR`, `RESULTS_DIR`, `DEFAULT_SEED=42`, `DATASET_ID="PolyAI/banking77"`, `NUM_LABELS=77`, and `load_yaml()`.
  * **Why:** Eliminates brittle relative paths and centralizes YAML loading so scripts run cleanly from any directory.
* **`src/banking77/utils.py`**
  * **What it does:** Provides structured logging (`get_logger`), deterministic seeding across Python/NumPy/PyTorch (`set_seed`), automatic CPU/CUDA detection (`resolve_device`), git commit hashing (`get_git_commit_hash`), and UTF-8 JSON helpers (`save_json`, `load_json`).
  * **MLOps Concept:** Reproducibility & traceability—every MLflow run records both the fixed seed and exact git SHA.

### Data Layer
* **`src/banking77/data.py`**
  * **Key functions:** `load_banking77()`, `make_splits()`, `compute_data_summary()`, `save_splits()`, `load_saved_splits()`.
  * **ML Concept:** **Stratified train/val splitting without test leakage.** Only the original `train` split (10,003 rows) is divided 90/10 (`9,002` train / `1,001` val) using `stratify=label` and `seed=42`. The `test` split (`3,080` rows) is saved separately and untouched until final evaluation.
* **`notebooks/01_eda.ipynb`**
  * **What it does:** Plots class balance, checks duplicates/empties, inspects 5 random classes, and computes DistilBERT token-length percentiles (`median=13`, `p99=51`, `max=98`) to justify `max_len=64`.

### Classical Baseline
* **`src/banking77/baseline.py` + `configs/baseline.yaml`**
  * **Key functions:** `build_tfidf_pipeline()`, `compute_classification_metrics()`, `run_baseline()`.
  * **ML Concept:** **TF-IDF + Linear Classification.** `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=2)` maps text into sparse 9,584-dim n-gram features (`1 + log(tf)` dampens repeated words). Both `LogisticRegression` and `LinearSVC` sweep `C` values strictly on validation macro-F1, then retrain the winner (`LogisticRegression`, `C=10.0`) on `train` and evaluate once on `test` (`0.8899` accuracy, `0.8903` macro-F1).

### Transformer Training & Sweep
* **`src/banking77/train_transformer.py` + `configs/transformer.yaml` + `configs/experiments.yaml`**
  * **Key components:** Hugging Face `Trainer`, `DataCollatorWithPadding` (dynamic batch padding), `MlflowEpochLoggerCallback`, `EarlyStoppingCallback(patience=2)`.
  * **ML Concepts:**
    * **Fine-tuning:** Adapts pretrained `distilbert-base-uncased` (66M params) with a randomly initialized 77-class linear head using AdamW (`weight_decay=0.01`) and linear warmup (`10%`).
    * **Dynamic Padding:** Pads each mini-batch to the longest sequence in *that batch* (up to `max_len=64`), cutting wasted padding compute.
    * **Early Stopping:** Monitors `eval_macro_f1` each epoch and stops if validation macro-F1 fails to improve for 2 consecutive epochs, restoring the best checkpoint.
* **`scripts/run_experiments.py` & `notebooks/train_on_kaggle.ipynb`**
  * Runs the 7-run hyperparameter/architecture sweep in `configs/experiments.yaml`, skipping runs already marked `FINISHED` in MLflow, and packages `mlruns/` + checkpoints from GPU.
* **`scripts/summarize_experiments.py`**
  * Reads MLflow tracking data, ranks runs strictly by `best_val_macro_f1` (zero test leakage), plots `results/learning_curves.png`, copies the winning checkpoint to `models/best_transformer/`, and evaluates it **once** on the held-out test set.

### Evaluation, Explainability & Robustness
* **`src/banking77/evaluate.py`**
  * **Key functions:** `compute_ece()`, `predict_probs_transformer()`, `run_evaluation()`.
  * **ML Concepts:**
    * **Top-K Confusion Analysis:** A 77×77 matrix has 5,929 cells and is unreadable; instead we export top-20 off-diagonal error pairs (`top_confusions.csv`) and plot a 15×15 heatmap of the hardest intents.
    * **Calibration & ECE:** Expected Calibration Error measures whether predicted confidence matches empirical accuracy across 10 probability bins (`reliability diagram`).
* **`src/banking77/explain.py`**
  * Extracts top positive TF-IDF n-gram coefficients per class from `baseline.joblib` and explains 8 test predictions (4 correct, 4 wrong) via SHAP (on GPU) or LIME fallback (on CPU).
* **`src/banking77/robustness.py`**
  * Applies deterministic (`seed=42`) perturbations (`lowercase`, `no_punctuation`, `char_typos_5pct`, `word_dropout_10pct`, `word_shuffle`) to compare classical word-level models vs subword Transformers.

### Optimization & Benchmarking
* **`src/banking77/export_onnx.py`**
  * Exports `models/best_transformer` to ONNX FP32 via Hugging Face `optimum` (`ORTModelForSequenceClassification`), then applies `onnxruntime.quantization.quantize_dynamic(..., QuantType.QInt8)`.
* **`src/banking77/benchmark.py`**
  * Compares PyTorch FP32 vs ONNX FP32 vs ONNX INT8 under fixed CPU threads (`4`), 50 warmups, 300 batch-1 runs (`p50`, `p95`, `mean`), batch-32 throughput, and full test macro-F1—recommending FP32 ONNX if INT8 drops >1.0 macro-F1 point.

### Production Serving, Docker & CI
* **`src/banking77/api/schemas.py`**: Pydantic v2 contracts enforcing `1..500` char text length and `<=32` batch size (`422` on violation).
* **`src/banking77/api/inference.py`**: `IntentPredictor` loads the ONNX session, tokenizer, and `id2label` once at startup; computes softmax top-3 predictions and leave-one-word-out occlusion explanations (`/explain`).
* **`src/banking77/api/main.py`**: FastAPI app with lifespan model loading, `503` guard if model missing, `X-Request-ID` + latency logging middleware, and `/health`, `/labels`, `/predict`, `/predict/batch`, `/explain`.
* **`Dockerfile` & `.github/workflows/ci.yml`**: Multi-stage `python:3.11-slim` non-root container with `HEALTHCHECK`; GitHub Actions runs `ruff`, `pytest` (using a lightweight mock ONNX session in `tests/test_api.py`), and `docker build`.

---

## Part 2 — 40 Likely Interview Questions & Model Answers

1. **Why did you choose macro-F1 as your primary metric instead of just accuracy?**
   In `data_summary.json`, Banking77 training classes range from 32 to 168 samples. Accuracy weights large classes more heavily, whereas **macro-F1** averages F1 equally across all 77 intents—critical when rare support intents (like `compromised_card`) matter just as much as frequent ones.
2. **How did you prevent data leakage in this project?**
   `make_splits()` in `data.py` splits only the HF `train` split 90/10 (`seed=42`) into `train` and `val`. All hyperparameter tuning (`baseline.py`, `experiments.yaml`) and early stopping use `val` only; `test` is evaluated once after selecting the winning model.
3. **Why was `TfidfVectorizer` + `LogisticRegression` such a strong baseline (`0.8903` macro-F1)?**
   Banking77 queries are short (median 10 words) and intent-specific keywords/bigrams (e.g., `"activate"`, `"pin"`, `"exchange rate"`) are linearly separable in high-dimensional sparse space (`vocab_size=9,584`).
4. **Why did you include `sublinear_tf=True` and `ngram_range=(1, 2)` in TF-IDF?**
   `sublinear_tf` replaces raw count `tf` with `1 + log(tf)` so repeated words don't dominate, while bigrams capture two-word phrases like `"activate my"` or `"card declined"` that unigrams miss.
5. **Why did LinearSVC train faster (`0.84s`) than LogisticRegression (`6.25s`) during tuning?**
   `LinearSVC` solves a dual/primal hinge-loss problem with liblinear coordinate descent, whereas multiclass `LogisticRegression` (L-BFGS across 77 classes) optimizes 77 coupled softmax log-likelihood objectives.
6. **How did you justify `max_len=64` for DistilBERT instead of 128 or 512?**
   From EDA (`01_eda.ipynb`), the 99th percentile DistilBERT token length on train is **51 tokens** (median 13, max 98). Setting `max_len=64` covers >99% of inputs without truncation while keeping self-attention ($O(n^2)$) ~4x cheaper than 128.
7. **Why use `DataCollatorWithPadding` instead of padding everything to `max_len=64` upfront?**
   Dynamic padding pads each batch only to the longest sequence in *that specific batch*, reducing wasted attention computation on padding tokens during training.
8. **What does `early_stopping_patience=2` do in `train_transformer.py`?**
   After each epoch, `Trainer` checks `eval_macro_f1`. If it fails to improve for 2 consecutive epochs, training halts early and `load_best_model_at_end=True` restores the highest-macro-F1 checkpoint, preventing overfitting.
9. **Why use `weight_decay=0.01` and `warmup_ratio=0.1`?**
   Linear warmup ramps the learning rate from 0 to `lr` over the first 10% of steps so randomly initialized 77-class head gradients don't destabilize pretrained DistilBERT layers early; `weight_decay` regularizes weights against memorizing phrasing.
10. **Why DistilBERT instead of BERT-base?**
    DistilBERT distills BERT-base down to 6 layers (~66M params vs ~110M), cutting memory footprint and CPU latency roughly in half while retaining most accuracy—ideal for CPU serving. We still included 1 `bert-base-uncased` run in `experiments.yaml` to test the trade-off empirically.
11. **What happens in `robustness.py` when you inject 5% character typos into TF-IDF?**
    TF-IDF macro-F1 dropped **13.88 points** (`0.8903 -> 0.7515`) because word-level tokenizers map misspelled words to unknown tokens and drop them completely, whereas WordPiece subword tokenizers in Transformers still retain partial subword stems.
12. **Why did `word_shuffle` only drop TF-IDF macro-F1 by ~4 points (`0.8903 -> 0.8507`)?**
    Unigrams are completely order-invariant; only bigrams break when words are shuffled, proving linear bag-of-words relies on keyword presence rather than syntax.
13. **Why not plot a 77×77 confusion matrix heatmap?**
    A 77×77 grid has 5,929 cells and is illegible. Exporting `top_confusions.csv` (top 20 pairs) plus a 15×15 heatmap of the highest-error classes surfaces actionable label overlap (e.g., `card_arrival` vs `card_delivery_estimate`).
14. **What is Expected Calibration Error (ECE) and why does it matter in banking?**
    ECE measures the weighted gap between predicted confidence and true accuracy across probability bins. If a support bot routes confidence >= 0.85 automatically and escalates < 0.85 to humans, an overconfident miscalibrated model routes errors silently.
15. **How would you fix an overconfident Transformer without retraining?**
    Apply **Temperature Scaling** (fit a single scalar $T > 1$ on validation logits to minimize negative log-likelihood before softmax) to calibrate probabilities without changing argmax accuracy.
16. **How does `explain.py` work offline vs `/explain` in the API?**
    Offline `explain.py` uses SHAP (or LIME fallback on CPU) for deep attribution plots and extracts linear coefficients from TF-IDF. Online `/explain` in `inference.py` uses batched leave-one-word-out occlusion on ONNX Runtime so no SHAP/PyTorch dependency is needed in Docker.
17. **What are the limitations of leave-one-word-out occlusion in `/explain`?**
    It assumes word independence (missing multi-word interactions) and costs $N$ forward passes for an $N$-word sentence, though batching all occluded variants into a single `session.run()` call keeps it fast for short banking queries.
18. **Why export the model to ONNX instead of serving PyTorch directly in FastAPI?**
    ONNX Runtime removes the multi-hundred-MB PyTorch dependency from the runtime Docker image, enables graph fusion (`ORT_ENABLE_ALL`), and cuts cold-start and CPU inference latency.
19. **How does dynamic INT8 quantization work in `export_onnx.py`?**
    `quantize_dynamic(..., QuantType.QInt8)` converts 32-bit float linear/matmul weights offline to 8-bit integers and dynamically quantizes activations at runtime—shrinking `.onnx` size by ~75% (`255.76 MB -> 64.32 MB` on our smoke export).
20. **What guardrail did you put around INT8 quantization accuracy?**
    In `benchmark.py`, if INT8 macro-F1 drops by more than `1.0` point compared to ONNX FP32 on the test set, `recommended_default_variant` automatically falls back to `onnx_fp32`.
21. **Why run 50 warmup runs before timing 300 iterations in `benchmark.py`?**
    First inferences allocate memory arenas, populate CPU caches, and trigger ONNX graph optimizations. Warmup prevents cold-start outliers from skewing `p50`/`p95` steady-state latency.
22. **Why report `p95` latency alongside `p50` / `mean`?**
    Tail latency (`p95`) exposes GC pauses, thread contention, or long-token spikes that averages hide—crucial for SLA guarantees in live customer chat routing.
23. **Why did you set `intra_op_num_threads` and `inter_op_num_threads=1` in ONNX Runtime?**
    Unbounded thread pools cause oversubscription and variance across benchmarks and containers. Pinning `inter_op=1` and controlled `intra_op` threads makes CPU latency predictable.
24. **How does `IntentPredictor` prevent per-request overhead in FastAPI?**
    It loads the `InferenceSession`, `AutoTokenizer`, and `id2label` once during FastAPI `lifespan` startup and stores the instance on `app.state.predictor`.
25. **Why return HTTP 503 instead of crashing when `MODEL_DIR` is missing?**
    Returning `503 Service Unavailable` on `/predict` while reporting `status="degraded", model_loaded=false` on `/health` allows container orchestrators (Kubernetes/ECS) to fail readiness probes gracefully without crash-looping immediately.
26. **How did you enforce input validation in the API?**
    Pydantic v2 `PredictRequest` enforces `min_length=1, max_length=500`, and `BatchPredictRequest` caps `texts` at `max_length=32` items, returning structured `422 Unprocessable Entity` errors automatically.
27. **How does your Docker image stay small and secure?**
    A two-stage build copies only runtime inference packages (no `torch`, `mlflow`, `shap`, `jupyter`) into `python:3.11-slim`, excludes `data/`, `mlruns/`, and `notebooks/` via `.dockerignore`, runs as non-root `appuser`, and defines a `HEALTHCHECK`.
28. **How do your CI tests (`tests/test_api.py`) run without downloading a 250 MB model?**
    `create_app(predictor=...)` supports dependency injection; `test_api.py` passes lightweight `_DummySession` and `_DummyTokenizer` mocks to `TestClient`, keeping GitHub Actions fast and deterministic.
29. **How is experiment tracking structured in MLflow?**
    All runs log to `banking77` experiment with params (`lr`, `batch_size`, `max_len`, `gpu_name`, `param_count`, `git_commit`), epoch-level metrics (`loss`, `eval_macro_f1`), and final artifacts; `run_experiments.py` skips already-finished run names for safe resume.
30. **Why keep `results/*.json` in Git while gitignoring `models/` and `mlruns/`?**
    `results/` files are tiny, diffable JSON/CSV/PNG records proving verified metrics, whereas binary weights (`*.onnx`, `*.joblib`) and `mlruns/` bloat Git history and belong in artifact storage or HF Hub.
31. **What happens if a user sends a non-English query or out-of-scope question (e.g., "What's the weather?")?**
    Closed-set 77-way softmax forces probabilities to sum to 1 across the 77 banking classes. In production, we should add a confidence threshold + an "out-of-scope / fallback to human" route, or train with OOS examples.
32. **How would you detect data drift or concept drift in production?**
    Log anonymized request metadata (character/token length distributions, OOV/unknown-token rate, top-1 confidence distribution, and predicted-intent proportions). Compare live sliding windows against training baselines (`data_summary.json`) using Kolmogorov-Smirnov (KS) tests for continuous lengths/confidences and Population Stability Index (PSI) for predicted class distributions.
33. **When would you trigger retraining?**
    When PSI > 0.2 on predicted intent distributions, mean confidence drops significantly, or human-agent escalation/correction logs reveal rising label drift or newly launched banking products (concept drift).
34. **Why separate `requirements.txt` and `requirements-dev.txt` (and slim runtime deps in `Dockerfile`)?**
    Keeping linters/test runners (`ruff`, `pytest`, `ipykernel`) out of production runtime reduces attack surface and build times, while the Dockerfile strips training-only heavyweights like PyTorch.
35. **How does `X-Request-ID` logging help in production debugging?**
    Middleware attaches a unique ID and latency (`latency_ms`) to every response header and server log line, letting engineers correlate client bug reports directly to backend traces.
36. **What if `make` isn't installed on Windows?**
    Every `Makefile` target delegates directly to portable Python entrypoints (`python -m banking77...`, `python scripts/...`), so all workflows run natively in PowerShell, Linux, and macOS.
37. **Why did `test_data.py` use a synthetic `DatasetDict` instead of downloading Hugging Face in CI?**
    Offline synthetic fixtures guarantee `pytest` passes in isolated CI runners without rate limits or network flakiness while still exercising `make_splits()` stratification and disjointness logic.
38. **How would you scale this service for higher QPS?**
    Increase `--workers` or container replicas behind a load balancer, batch incoming concurrent requests dynamically, or deploy ONNX Runtime / Triton Inference Server on GPU/AVX-512 instances.
39. **Why is `seed=42` alone not always enough for bitwise identical GPU training?**
    CUDA cuDNN reductions can be non-deterministic unless `torch.use_deterministic_algorithms(True)` is forced (at some speed cost), though fixing Python/NumPy/PyTorch/data seeds guarantees identical splits, batch ordering, and reproducible comparisons.
40. **What are the honest limitations of this portfolio project today?**
    Single-turn English-only dataset (`PolyAI/banking77`), closed-world 77 classes (no out-of-scope class), ephemeral local JSON/MLflow storage rather than a remote Postgres MLflow server + object store, and no live production telemetry pipeline wired yet.
