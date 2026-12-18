"""Summarize MLflow Transformer runs, select best by val macro-F1, and evaluate ONCE on test."""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib
import mlflow
import pandas as pd
import torch
from mlflow.tracking import MlflowClient
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from banking77.baseline import compute_classification_metrics
from banking77.config import DOCS_DIR, MODELS_DIR, PROJECT_ROOT, RESULTS_DIR
from banking77.data import load_saved_splits
from banking77.utils import get_logger, load_json, resolve_device, save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 3)


def summarize_and_select(
    experiment_name: str = "banking77",
    include_smoke: bool = False,
    evaluate_test: bool = True,
) -> dict[str, Any]:
    """Read MLflow experiment runs, select best checkpoint by val macro-F1, and evaluate on test."""
    tracking_uri = (PROJECT_ROOT / "mlruns").as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise RuntimeError(
            f"MLflow experiment '{experiment_name}' not found under {PROJECT_ROOT / 'mlruns'}. "
            "Run Phase 4 on Kaggle/Colab (`make train-all`) and copy mlruns/ here first."
        )

    runs_df = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
    )
    if runs_df.empty:
        raise RuntimeError("No finished runs found in MLflow.")

    # Filter out classical baseline and optionally smoke runs from Transformer leaderboard
    rows: list[dict[str, Any]] = []
    for _, r in runs_df.iterrows():
        run_name = str(r.get("tags.mlflow.runName", r["run_id"]))
        if run_name.startswith("baseline_"):
            continue
        if not include_smoke and run_name.startswith("smoke_"):
            continue
        if "metrics.best_val_macro_f1" not in r or pd.isna(r["metrics.best_val_macro_f1"]):
            continue
        rows.append(
            {
                "run_id": r["run_id"],
                "run_name": run_name,
                "model_name": r.get("params.model_name", "unknown"),
                "lr": r.get("params.lr", ""),
                "epochs": r.get("params.epochs", ""),
                "batch_size": r.get("params.batch_size", ""),
                "max_len": r.get("params.max_len", ""),
                "best_val_macro_f1": round(float(r["metrics.best_val_macro_f1"]), 4),
                "best_val_accuracy": round(float(r.get("metrics.best_val_accuracy", 0.0)), 4),
                "training_time_sec": round(float(r.get("metrics.training_time_sec", 0.0)), 2),
                "gpu_name": r.get("params.gpu_name", "unknown"),
                "param_count": int(float(r.get("params.param_count", 0) or 0)),
                "checkpoint_dir": r.get("params.checkpoint_dir", ""),
            }
        )

    if not rows:
        raise RuntimeError(
            "No full Transformer runs found in MLflow (only smoke/baseline runs present). "
            "Run `notebooks/train_on_kaggle.ipynb` on a GPU, download mlruns/ & models/checkpoints/, "
            "then re-run `python scripts/summarize_experiments.py`."
        )

    table_df = pd.DataFrame(rows).sort_values("best_val_macro_f1", ascending=False).reset_index(drop=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_DIR / "experiments_table.csv"
    table_df.to_csv(csv_path, index=False)
    logger.info("Saved %s (%d runs)", csv_path, len(table_df))

    # Plot validation macro-F1 learning curves across all Transformer runs
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in rows:
        history = client.get_metric_history(row["run_id"], "eval_macro_f1")
        if history:
            epochs = list(range(1, len(history) + 1))
            vals = [m.value for m in history]
            ax.plot(epochs, vals, marker="o", label=f"{row['run_name']} ({row['best_val_macro_f1']:.4f})")
    ax.set_title("Validation Macro-F1 Across Epochs (All Runs)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Macro-F1")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    curves_path = RESULTS_DIR / "learning_curves.png"
    plt.savefig(curves_path, dpi=150)
    plt.close()

    # Select winner strictly by validation macro-F1 (never test!)
    best_row = table_df.iloc[0].to_dict()
    best_ckpt_rel = str(best_row["checkpoint_dir"])
    src_ckpt = PROJECT_ROOT / best_ckpt_rel / "best"
    if not src_ckpt.exists():
        raise FileNotFoundError(
            f"Best checkpoint directory missing at {src_ckpt}. "
            "Ensure you copied `models/checkpoints/` from your GPU run."
        )

    best_model_dir = MODELS_DIR / "best_transformer"
    if best_model_dir.exists():
        shutil.rmtree(best_model_dir)
    shutil.copytree(src_ckpt, best_model_dir)

    best_run_info = {k: v for k, v in best_row.items() if k != "checkpoint_dir"}
    best_run_info["best_model_dir"] = "models/best_transformer"
    best_run_info["selection_criterion"] = "best_val_macro_f1"
    save_json(best_run_info, RESULTS_DIR / "best_run.json")

    # Write docs/experiments.md (validation metrics only — no test leakage)
    md_lines = [
        "# Transformer Experiment Summary",
        "",
        "All runs were compared strictly using **validation macro-F1** (`eval_macro_f1`). "
        "Test metrics are intentionally excluded from model selection.",
        "",
        "| Rank | Run Name | Model | LR | Epochs | Batch Size | Best Val Macro-F1 | Best Val Acc | Train Time (s) | Hardware |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, (_, r) in enumerate(table_df.iterrows(), 1):
        md_lines.append(
            f"| {rank} | `{r['run_name']}` | `{r['model_name']}` | {r['lr']} | {r['epochs']} | "
            f"{r['batch_size']} | **{r['best_val_macro_f1']:.4f}** | {r['best_val_accuracy']:.4f} | "
            f"{r['training_time_sec']:.2f} | {r['gpu_name']} |"
        )
    md_lines.extend(
        [
            "",
            "## Selected Best Model",
            f"- **Winner:** `{best_row['run_name']}` (`{best_row['model_name']}`)",
            f"- **Selection Criterion:** Highest validation macro-F1 = **{best_row['best_val_macro_f1']:.4f}**",
            "- **Artifact Copied To:** `models/best_transformer/`",
        ]
    )
    (DOCS_DIR / "experiments.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {"best_run": best_run_info}

    if evaluate_test:
        test_payload = evaluate_best_on_test(best_model_dir, best_run_info)
        summary["test_metrics"] = test_payload
        _write_comparison_md(test_payload)

    return summary


def evaluate_best_on_test(model_dir: Path, best_run_info: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the selected best Transformer checkpoint ONCE on the held-out test set."""
    splits = load_saved_splits()
    device = resolve_device("auto")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    texts = splits.test["text"].tolist()
    y_true = splits.test["label"].to_numpy()
    max_len = int(best_run_info.get("max_len", 64) or 64)

    preds: list[int] = []
    batch_size = 64
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
    total_inf_sec = time.perf_counter() - t0
    inf_ms_per_sample = round((total_inf_sec / len(texts)) * 1000.0, 4)

    metrics, per_class_df = compute_classification_metrics(y_true, preds, splits.label_names)
    per_class_df.to_csv(RESULTS_DIR / "transformer_per_class.csv", index=False)

    model_size_mb = _dir_size_mb(model_dir)
    payload = {
        "run_name": best_run_info["run_name"],
        "model_name": best_run_info["model_name"],
        "device": device.type,
        "test_metrics": metrics,
        "training_time_sec": best_run_info["training_time_sec"],
        "inference_ms_per_sample": inf_ms_per_sample,
        "model_size_mb": model_size_mb,
    }
    save_json(payload, RESULTS_DIR / "transformer_metrics.json")

    # Log test metrics back into the winning MLflow run
    tracking_uri = (PROJECT_ROOT / "mlruns").as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    with mlflow.start_run(run_id=best_run_info["run_id"]):
        mlflow.log_metrics(
            {
                "test_accuracy": metrics["accuracy"],
                "test_macro_f1": metrics["macro_f1"],
                "test_weighted_f1": metrics["weighted_f1"],
                "test_inference_ms_per_sample": inf_ms_per_sample,
            }
        )

    logger.info(
        "Test Evaluation (%s) | Acc=%.4f | Macro-F1=%.4f | Weighted-F1=%.4f | Inf=%.4f ms/sample",
        best_run_info["run_name"],
        metrics["accuracy"],
        metrics["macro_f1"],
        metrics["weighted_f1"],
        inf_ms_per_sample,
    )
    return payload


def _write_comparison_md(transformer_payload: dict[str, Any]) -> None:
    """Write results/comparison.md comparing TF-IDF baseline vs best Transformer on test."""
    baseline_path = RESULTS_DIR / "baseline_metrics.json"
    if not baseline_path.exists():
        logger.warning("baseline_metrics.json missing; skipping comparison.md")
        return
    base = load_json(baseline_path)
    bm = base["test_metrics"]
    tm = transformer_payload["test_metrics"]

    lines = [
        "# Baseline vs Fine-Tuned Transformer (Held-Out Test Set)",
        "",
        "| Model | Accuracy | Macro-F1 | Weighted-F1 | Train Time (s) | Latency (ms/sample) | Disk Size (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| TF-IDF + {base['best_model']['model_type']} (`C={base['best_model']['C']}`) "
            f"| {bm['accuracy']:.4f} | {bm['macro_f1']:.4f} | {bm['weighted_f1']:.4f} "
            f"| {base['training_time_sec']:.2f} | {base['inference_ms_per_sample']:.4f} | {base['model_size_mb']:.2f} |"
        ),
        (
            f"| {transformer_payload['model_name']} (`{transformer_payload['run_name']}`) "
            f"| {tm['accuracy']:.4f} | {tm['macro_f1']:.4f} | {tm['weighted_f1']:.4f} "
            f"| {transformer_payload['training_time_sec']:.2f} | {transformer_payload['inference_ms_per_sample']:.4f} "
            f"| {transformer_payload['model_size_mb']:.2f} |"
        ),
    ]
    (RESULTS_DIR / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize MLflow runs and evaluate best model on test.")
    parser.add_argument("--experiment", default="banking77", help="MLflow experiment name.")
    parser.add_argument("--include-smoke", action="store_true", help="Include smoke_* runs (dev verification only).")
    args = parser.parse_args()
    summarize_and_select(experiment_name=args.experiment, include_smoke=args.include_smoke)


if __name__ == "__main__":
    main()
