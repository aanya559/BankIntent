# Consolidated Results

> **Strict Integrity Rule:** Every number below is read directly from generated files under `results/` and `docs/experiments.md`. No values are estimated or fabricated.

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
| TF-IDF (1–2g) + LogisticRegression (`C=10.0`) | `0.8799` | `0.8899` | `0.8903` | `0.8903` | `14.409` | `0.0331` (CPU) | `5.995` | `results/baseline_metrics.json` |
| TF-IDF (1–2g) + LinearSVC (`C=5.0`) | `0.8779` | — | — | — | `1.545` | — | — | `results/baseline_metrics.json` |
| Fine-Tuned DistilBERT (`distilbert_lr5e5_ep5_bs32`) | **`0.9192`** | **`0.9208`** | **`0.9208`** | **`0.9208`** | `132.54` (T4) | `1.3362` (T4) | `256.557` | `results/transformer_metrics.json` |

---

## 3. Transformer Hyperparameter Sweep — Ranked by Val Macro-F1 (`docs/experiments.md`)

| Rank | Run Name | Model | LR | Epochs | Batch Size | Best Val Macro-F1 | Best Val Acc | Train Time (s) | Hardware |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `distilbert_lr5e5_ep5_bs32` | `distilbert-base-uncased` | `5e-05` | 5 | 32 | **`0.9192`** | `0.9211` | `132.54` | Tesla T4 |
| 2 | `distilbert_lr5e5_ep4_bs16` | `distilbert-base-uncased` | `5e-05` | 4 | 16 | `0.9159` | `0.9191` | `146.00` | Tesla T4 |
| 3 | `distilbert_lr3e5_ep5_bs16` | `distilbert-base-uncased` | `3e-05` | 5 | 16 | `0.9079` | `0.9101` | `265.51` | Tesla T4 |
| 4 | `distilbert_lr5e5_ep3_bs32` | `distilbert-base-uncased` | `5e-05` | 3 | 32 | `0.8922` | `0.9031` | `71.29` | Tesla T4 |
| 5 | `bert_base_lr3e5_ep4_bs32` | `bert-base-uncased` | `3e-05` | 4 | 32 | `0.8833` | `0.8941` | `177.44` | Tesla T4 |
| 6 | `distilbert_lr2e5_ep5_bs32` | `distilbert-base-uncased` | `2e-05` | 5 | 32 | `0.8523` | `0.8741` | `112.00` | Tesla T4 |
| 7 | `distilbert_lr2e5_ep3_bs32` | `distilbert-base-uncased` | `2e-05` | 3 | 32 | `0.7129` | `0.7682` | `78.17` | Tesla T4 |

---

## 4. Perturbation Robustness (`results/robustness.json`)

| Perturbation (`seed=42`) | TF-IDF Baseline Acc | TF-IDF Baseline Macro-F1 | DistilBERT Acc | DistilBERT Macro-F1 | Source |
|---|---:|---:|---:|---:|---|
| `clean` | `0.8899` | `0.8903` | `0.9208` | `0.9208` | `results/robustness.json` |
| `lowercase` | `0.8899` | `0.8903` | `0.9208` | `0.9208` | `results/robustness.json` |
| `no_punctuation` | `0.8763` | `0.8764` | `0.9166` | `0.9168` | `results/robustness.json` |
| `char_typos_5pct` | `0.7503` | `0.7515` | `0.7386` | `0.7441` | `results/robustness.json` |
| `word_dropout_10pct` | `0.8458` | `0.8472` | `0.8494` | `0.8509` | `results/robustness.json` |
| `word_shuffle` | `0.8519` | `0.8507` | `0.8786` | `0.8789` | `results/robustness.json` |

---

## 5. CPU Inference Benchmark (`results/benchmark.json`)
- **Environment:** `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel` | `Windows-11-10.0.26300-SP0` | `threads=4` | `warmup=50` | `timed=300` | `max_len=64`

| Variant | Size (MB) | Batch-1 p50 (ms) | Batch-1 p95 (ms) | Batch-1 Mean (ms) | Batch-32 (samples/s) | Test Accuracy | Test Macro-F1 | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `pytorch_fp32` | `256.56` | `25.17` | `31.18` | `26.08` | `64.9` | `0.9208` | `0.9208` | `results/benchmark.json` |
| `onnx_fp32` | `255.76` | `11.41` | `12.81` | `11.52` | `67.2` | `0.9208` | `0.9208` | `results/benchmark.json` |
| `onnx_int8` | **`64.32`** | **`4.96`** | **`6.00`** | **`5.01`** | **`182.2`** | `0.9201` | `0.9202` | `results/benchmark.json` |

- **INT8 Macro-F1 Drop vs ONNX FP32:** **`0.060` percentage points**
- **Recommended Serving Default:** **`onnx_int8`** (`74.9%` smaller, `5.08×` lower batch-1 p50 vs PyTorch FP32, `2.81×` higher batch-32 throughput)

---

## 6. Calibration & Key Findings
1. **Fine-Tuned DistilBERT Improves Macro-F1 by `+3.05` Points:** `distilbert_lr5e5_ep5_bs32` improves held-out test macro-F1 from `0.8903` (TF-IDF + LR) to **`0.9208`** (`results/transformer_metrics.json`), and beats `bert-base-uncased` (`val_macro_f1=0.8833`) by `+3.59` validation points under the 4-epoch budget.
2. **Low Calibration Error (`ECE = 0.0173`, `results/calibration.json`):** Mean confidence is `0.9407` on correct predictions vs `0.6616` on the `244` errors, with `2,539` predictions (`82.4%`) in the `[0.9, 1.0]` bin achieving `98.15%` accuracy.
3. **Both Word-Level and Subword Models Degrade on Character Typos (`results/robustness.json`):** Under `char_typos_5pct`, TF-IDF drops `13.88` pts (`0.8903 -> 0.7515`) and DistilBERT drops `17.67` pts (`0.9208 -> 0.7441`), showing WordPiece fragmentation hurts under spelling noise—motivating typo-augmented fine-tuning.
4. **DistilBERT Retains Better Robustness on Structural Perturbations:** DistilBERT leads TF-IDF by `+4.04` pts under `no_punctuation` (`0.9168` vs `0.8764`) and `+2.82` pts under `word_shuffle` (`0.8789` vs `0.8507`).
5. **ONNX INT8 Is Production-Ready on CPU (`results/benchmark.json`):** Dynamic INT8 quantization shrinks the model by **`74.9%`** (`255.76 MB -> 64.32 MB`) and achieves **`4.96 ms` p50 CPU latency** (`182.2 samples/s` batched) with only **`0.060` pts** macro-F1 loss (`0.9208 -> 0.9202`).
