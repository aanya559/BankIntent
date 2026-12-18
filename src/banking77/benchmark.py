"""CPU latency, throughput, size, and accuracy benchmark: PyTorch FP32 vs ONNX FP32 vs ONNX INT8."""

from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from banking77.baseline import compute_classification_metrics
from banking77.config import MODELS_DIR, RESULTS_DIR
from banking77.data import load_saved_splits
from banking77.utils import get_logger, save_json

logger = get_logger(__name__)


def _dir_size_mb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024), 3)


def _create_ort_session(onnx_file: Path, num_threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])


def _benchmark_latency_and_throughput(
    infer_batch_fn: Any,
    sample_texts: list[str],
    tokenizer: AutoTokenizer,
    max_len: int,
    warmup_runs: int = 50,
    timed_runs: int = 300,
) -> dict[str, float]:
    """Measure batch-1 p50/p95/mean latency and batch-32 throughput cleanly."""
    enc_b1 = tokenizer([sample_texts[0]], padding=True, truncation=True, max_length=max_len, return_tensors="np")
    enc_b32 = tokenizer(sample_texts[:32], padding=True, truncation=True, max_length=max_len, return_tensors="np")

    for _ in range(warmup_runs):
        infer_batch_fn(enc_b1)

    latencies_ms: list[float] = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        infer_batch_fn(enc_b1)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Batch-32 throughput (30 iterations after 5 warmups)
    for _ in range(5):
        infer_batch_fn(enc_b32)
    t_b32_start = time.perf_counter()
    iters = 30
    for _ in range(iters):
        infer_batch_fn(enc_b32)
    elapsed_b32 = time.perf_counter() - t_b32_start
    throughput_samples_sec = round((32 * iters) / elapsed_b32, 2)

    arr = np.array(latencies_ms)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "batch32_throughput_sps": throughput_samples_sec,
    }


def run_benchmark(
    pytorch_dir: Path = MODELS_DIR / "best_transformer",
    onnx_dir: Path = MODELS_DIR / "onnx",
    num_threads: int = 4,
    max_len: int = 64,
    warmup_runs: int = 50,
    timed_runs: int = 300,
) -> dict[str, Any]:
    """Run controlled CPU benchmark across PyTorch FP32, ONNX FP32, and ONNX INT8."""
    if not pytorch_dir.exists():
        raise FileNotFoundError(f"PyTorch model dir missing: {pytorch_dir}")
    fp32_onnx = onnx_dir / "fp32" / "model.onnx"
    int8_onnx = onnx_dir / "int8" / "model_quantized.onnx"
    if not fp32_onnx.exists() or not int8_onnx.exists():
        raise FileNotFoundError(f"ONNX models missing under {onnx_dir}. Run `make export` first.")

    torch.set_num_threads(num_threads)
    splits = load_saved_splits()
    texts = splits.test["text"].tolist()
    y_true = splits.test["label"].to_numpy()
    tokenizer = AutoTokenizer.from_pretrained(pytorch_dir)

    # 1. PyTorch FP32 (CPU)
    pt_model = AutoModelForSequenceClassification.from_pretrained(pytorch_dir).to("cpu")
    pt_model.eval()

    def pt_infer(enc_np: dict[str, np.ndarray]) -> np.ndarray:
        with torch.no_grad():
            inputs = {k: torch.from_numpy(v) for k, v in enc_np.items()}
            return pt_model(**inputs).logits.numpy()

    pt_bench = _benchmark_latency_and_throughput(pt_infer, texts, tokenizer, max_len, warmup_runs, timed_runs)
    pt_preds = []
    for i in range(0, len(texts), 64):
        enc = tokenizer(texts[i : i + 64], padding=True, truncation=True, max_length=max_len, return_tensors="np")
        pt_preds.extend(np.argmax(pt_infer(enc), axis=-1).tolist())
    pt_metrics, _ = compute_classification_metrics(y_true, pt_preds, splits.label_names)

    # 2. ONNX FP32 (CPU)
    fp32_sess = _create_ort_session(fp32_onnx, num_threads)
    fp32_inputs = {inp.name for inp in fp32_sess.get_inputs()}

    def ort_fp32_infer(enc_np: dict[str, np.ndarray]) -> np.ndarray:
        feed = {k: v.astype(np.int64) for k, v in enc_np.items() if k in fp32_inputs}
        return fp32_sess.run(None, feed)[0]

    fp32_bench = _benchmark_latency_and_throughput(ort_fp32_infer, texts, tokenizer, max_len, warmup_runs, timed_runs)
    fp32_preds = []
    for i in range(0, len(texts), 64):
        enc = tokenizer(texts[i : i + 64], padding=True, truncation=True, max_length=max_len, return_tensors="np")
        fp32_preds.extend(np.argmax(ort_fp32_infer(enc), axis=-1).tolist())
    fp32_metrics, _ = compute_classification_metrics(y_true, fp32_preds, splits.label_names)

    # 3. ONNX INT8 (CPU)
    int8_sess = _create_ort_session(int8_onnx, num_threads)
    int8_inputs = {inp.name for inp in int8_sess.get_inputs()}

    def ort_int8_infer(enc_np: dict[str, np.ndarray]) -> np.ndarray:
        feed = {k: v.astype(np.int64) for k, v in enc_np.items() if k in int8_inputs}
        return int8_sess.run(None, feed)[0]

    int8_bench = _benchmark_latency_and_throughput(ort_int8_infer, texts, tokenizer, max_len, warmup_runs, timed_runs)
    int8_preds = []
    for i in range(0, len(texts), 64):
        enc = tokenizer(texts[i : i + 64], padding=True, truncation=True, max_length=max_len, return_tensors="np")
        int8_preds.extend(np.argmax(ort_int8_infer(enc), axis=-1).tolist())
    int8_metrics, _ = compute_classification_metrics(y_true, int8_preds, splits.label_names)

    macro_f1_drop_pts = round((fp32_metrics["macro_f1"] - int8_metrics["macro_f1"]) * 100.0, 3)
    recommended_api_variant = "onnx_fp32" if macro_f1_drop_pts > 1.0 else "onnx_int8"

    payload = {
        "environment": {
            "cpu_model": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
            "os": platform.platform(),
            "python": platform.python_version(),
            "threads": num_threads,
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "max_len": max_len,
        },
        "variants": {
            "pytorch_fp32": {
                "size_mb": _dir_size_mb(pytorch_dir),
                **pt_bench,
                **pt_metrics,
            },
            "onnx_fp32": {
                "size_mb": round(fp32_onnx.stat().st_size / (1024 * 1024), 3),
                **fp32_bench,
                **fp32_metrics,
            },
            "onnx_int8": {
                "size_mb": round(int8_onnx.stat().st_size / (1024 * 1024), 3),
                **int8_bench,
                **int8_metrics,
            },
        },
        "quantization_macro_f1_drop_pts": macro_f1_drop_pts,
        "recommended_default_variant": recommended_api_variant,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(payload, RESULTS_DIR / "benchmark.json")

    lines = [
        "# CPU Inference Benchmark (PyTorch FP32 vs ONNX FP32 vs ONNX INT8)",
        "",
        f"- **CPU:** `{payload['environment']['cpu_model']}`",
        f"- **Threads:** `{num_threads}` | **Warmup:** `{warmup_runs}` | **Timed Batch-1 Runs:** `{timed_runs}`",
        "",
        "| Variant | Size (MB) | Batch-1 p50 (ms) | Batch-1 p95 (ms) | Batch-1 Mean (ms) | Batch-32 (samples/s) | Test Accuracy | Test Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("pytorch_fp32", "onnx_fp32", "onnx_int8"):
        v = payload["variants"][name]
        lines.append(
            f"| `{name}` | {v['size_mb']:.2f} | {v['p50_ms']:.2f} | {v['p95_ms']:.2f} | "
            f"{v['mean_ms']:.2f} | {v['batch32_throughput_sps']:.1f} | {v['accuracy']:.4f} | {v['macro_f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"- **INT8 Macro-F1 Drop vs ONNX FP32:** `{macro_f1_drop_pts:.3f}` percentage points",
            f"- **Recommended Serving Default:** `{recommended_api_variant}`",
        ]
    )
    (RESULTS_DIR / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Benchmark complete. Saved results/benchmark.json & results/benchmark.md")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX FP32 vs ONNX INT8 on CPU.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=64)
    args = parser.parse_args()
    run_benchmark(num_threads=args.threads, max_len=args.max_len)


if __name__ == "__main__":
    main()
