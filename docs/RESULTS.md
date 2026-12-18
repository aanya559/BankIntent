# Consolidated Results

> **Strict Integrity Rule:** Every number below is read directly from generated files under `results/`. Metrics belonging to the GPU Transformer sweep (Phase 4) and downstream Transformer/ONNX steps (Phases 5–6) are marked **`TBD`** until you run `notebooks/train_on_kaggle.ipynb` on a GPU and execute `make summarize evaluate explain robustness export benchmark`.

---

## 1. Dataset Splits (`results/data_summary.json`)
- **Dataset:** `PolyAI/banking77` (77 customer-support banking intents, `seed=42`)
- **Train (90% stratified):** `9,002` samples (`32–168` per class, mean `116.91`), `0` empty texts, `3` exact duplicate texts
- **Validation (10% stratified):** `1,001` samples (`3–19` per class, mean `13.0`), `0` empty texts
- **Held-Out Test:** `3,080` samples (`40` per class), `0` empty texts
- **Length Justification (`01_eda.ipynb`):** Train median = `47` chars / `13` DistilBERT tokens; **99th percentile = `216` chars / `51` tokens**; max = `433` chars / `98` tokens -> **`max_len = 64`** covers >99% of inputs without truncation.

---

## 2. Model Comparison on Held-Out Test Set (`results/baseline_metrics.json`, `results/transformer_metrics.json`)

| Model | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | Train Time (s) | Inf Latency (ms/sample) | Disk Size (MB) | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| TF-IDF (1–2g) + LogisticRegression (`C=10.0`) | `0.8799` | `0.8899` | `0.8903` | `0.8903` | `6.956` | `0.0158` | `5.995` | `results/baseline_metrics.json` |
| TF-IDF (1–2g) + LinearSVC (`C=5.0`) | `0.8779` | — | — | — | `0.838` | — | — | `results/baseline_metrics.json` |
| Fine-Tuned DistilBERT (`best_transformer`) | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `results/transformer_metrics.json` |

---

## 3. Perturbation Robustness (`results/robustness.json`)

| Perturbation (`seed=42`) | TF-IDF Baseline Acc | TF-IDF Baseline Macro-F1 | DistilBERT Macro-F1 | Source |
|---|---:|---:|---:|---|
| `clean` | `0.8899` | `0.8903` | `TBD` | `results/robustness.json` |
| `lowercase` | `0.8899` | `0.8903` | `TBD` | `results/robustness.json` |
| `no_punctuation` | `0.8763` | `0.8764` | `TBD` | `results/robustness.json` |
| `char_typos_5pct` | `0.7503` | `0.7515` | `TBD` | `results/robustness.json` |
| `word_dropout_10pct` | `0.8458` | `0.8472` | `TBD` | `results/robustness.json` |
| `word_shuffle` | `0.8519` | `0.8507` | `TBD` | `results/robustness.json` |

---

## 4. CPU Inference Benchmark (`results/benchmark.json`)

| Variant | Size (MB) | Batch-1 p50 (ms) | Batch-1 p95 (ms) | Batch-32 (samples/s) | Test Accuracy | Test Macro-F1 | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| PyTorch FP32 | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `results/benchmark.json` |
| ONNX FP32 | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `results/benchmark.json` |
| ONNX INT8 | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `results/benchmark.json` |

---

## 5. Key Findings (Strictly Backed by Produced Files)
1. **TF-IDF + Linear Models Set a Very High Bar (`results/baseline_metrics.json`):** With 1–2 word n-grams and `sublinear_tf=True` (`vocab_size=9,584`), `LogisticRegression(C=10.0)` achieved **`0.8899` test accuracy** and **`0.8903` macro-F1** in just **`6.956 s`** training time and **`0.0158 ms/sample`** CPU inference latency.
2. **Short Token Lengths Justify `max_len=64` (`results/data_summary.json`, `notebooks/01_eda.ipynb`):** Across 9,002 training queries, the 99th percentile length is **`216` characters / `51` DistilBERT tokens**, meaning `max_len=64` prevents truncation on >99% of requests while avoiding quadratic attention overhead.
3. **Word-Level TF-IDF Is Fragile Under Typos (`results/robustness.json`):** Under a deterministic `5%` character-level typo perturbation (`char_typos_5pct`), TF-IDF macro-F1 drops **`13.88` points** (`0.8903 -> 0.7515`) because out-of-vocabulary misspelled tokens are silently ignored—motivating subword tokenization (WordPiece) in DistilBERT.
4. **Order Sensitivity vs Bag-of-Words (`results/robustness.json`):** Shuffling word order (`word_shuffle`) only drops TF-IDF macro-F1 by `3.96` points (`0.8903 -> 0.8507`), confirming that unigram/bigram keyword presence drives most linear baseline predictions (e.g., `"activate"`, `"activating"` for `activate_my_card` in `results/explain/baseline_top_features.json`).
5. **ONNX Export & Quantization Verified End-to-End (Smoke Checkpoint):** Exporting our DistilBERT architecture via Optimum and applying ONNX Runtime dynamic INT8 quantization reduced `.onnx` weight size from `255.76 MB` to `64.32 MB` (`74.9%` reduction); full test accuracy/latency comparison awaits Phase 4 GPU weights (`results/benchmark.json` = `TBD`).
