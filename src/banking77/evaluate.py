"""Post-training evaluation: top-20 confusions, top-15 heatmap, error dump, and calibration (ECE)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from banking77.config import MODELS_DIR, RESULTS_DIR
from banking77.data import load_saved_splits
from banking77.utils import get_logger, resolve_device, save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)


def compute_ece(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability statistics."""
    accuracies = (y_true == y_pred).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, float]] = []
    n_total = len(y_true)

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(mask.sum())
        if count > 0:
            bin_acc = float(accuracies[mask].mean())
            bin_conf = float(confidences[mask].mean())
            ece += (count / n_total) * abs(bin_acc - bin_conf)
        else:
            bin_acc = 0.0
            bin_conf = float((low + high) / 2.0)

        bins_info.append(
            {
                "bin_low": round(float(low), 2),
                "bin_high": round(float(high), 2),
                "count": count,
                "accuracy": round(bin_acc, 4),
                "avg_confidence": round(bin_conf, 4),
            }
        )

    return round(float(ece), 4), bins_info


def predict_probs_transformer(
    model_dir: Path,
    texts: list[str],
    max_len: int = 64,
    batch_size: int = 64,
) -> np.ndarray:
    """Run batched softmax probability inference using a saved HF Transformer checkpoint."""
    device = resolve_device("auto")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_list.append(probs)
    return np.vstack(probs_list)


def run_evaluation(model_dir: Path = MODELS_DIR / "best_transformer", max_len: int = 64) -> dict[str, Any]:
    """Generate confusion analysis, error dump, and calibration outputs from test predictions."""
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Model directory not found: {model_dir}. Run Phase 4 (`make summarize`) first."
        )

    splits = load_saved_splits()
    texts = splits.test["text"].tolist()
    y_true = splits.test["label"].to_numpy()
    label_names = splits.label_names

    probs = predict_probs_transformer(model_dir, texts, max_len=max_len)
    y_pred = np.argmax(probs, axis=-1)
    confidences = probs[np.arange(len(y_pred)), y_pred]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Confusion analysis (Top 20 confused pairs + Top 15 confused classes heatmap)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names))))
    confused_pairs: list[dict[str, Any]] = []
    for i in range(len(label_names)):
        for j in range(len(label_names)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_label": label_names[i],
                        "predicted_label": label_names[j],
                        "count": int(cm[i, j]),
                    }
                )
    confused_df = (
        pd.DataFrame(confused_pairs)
        .sort_values("count", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    confused_df.to_csv(RESULTS_DIR / "top_confusions.csv", index=False)

    # Identify 15 classes with highest off-diagonal errors
    off_diag_errors = cm.sum(axis=1) - np.diag(cm)
    top15_idx = np.argsort(off_diag_errors)[::-1][:15]
    sub_cm = cm[np.ix_(top15_idx, top15_idx)]
    sub_names = [label_names[idx] for idx in top15_idx]

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(sub_cm, annot=True, fmt="d", cmap="Blues", xticklabels=sub_names, yticklabels=sub_names, ax=ax)
    ax.set_title("Confusion Matrix — Top 15 Most-Confused Banking77 Classes")
    ax.set_xlabel("Predicted Intent")
    ax.set_ylabel("True Intent")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "top15_confusion_matrix.png", dpi=150)
    plt.close()

    # 2. Misclassified test examples dump
    err_mask = y_true != y_pred
    errors_df = pd.DataFrame(
        {
            "text": np.array(texts)[err_mask],
            "true": [label_names[i] for i in y_true[err_mask]],
            "predicted": [label_names[i] for i in y_pred[err_mask]],
            "confidence": np.round(confidences[err_mask], 4),
        }
    ).sort_values("confidence", ascending=False).reset_index(drop=True)
    errors_df.to_csv(RESULTS_DIR / "errors.csv", index=False)

    # 3. Confidence calibration (ECE + reliability diagram)
    ece, bins_info = compute_ece(y_true, y_pred, confidences, n_bins=10)
    cal_metrics = {
        "ece": ece,
        "test_accuracy": round(float((y_true == y_pred).mean()), 4),
        "total_test_samples": int(len(y_true)),
        "total_errors": int(err_mask.sum()),
        "mean_confidence_correct": round(float(confidences[~err_mask].mean()) if (~err_mask).any() else 0.0, 4),
        "mean_confidence_wrong": round(float(confidences[err_mask].mean()) if err_mask.any() else 0.0, 4),
        "bins": bins_info,
    }
    save_json(cal_metrics, RESULTS_DIR / "calibration.json")

    bin_centers = [0.5 * (b["bin_low"] + b["bin_high"]) for b in bins_info]
    bin_accs = [b["accuracy"] for b in bins_info]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.bar(bin_centers, bin_accs, width=0.09, alpha=0.75, edgecolor="black", label=f"Model (ECE={ece:.4f})")
    ax.set_title("Reliability Diagram (Test Set)")
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "calibration.png", dpi=150)
    plt.close()

    logger.info("Evaluation complete: %d errors out of %d, ECE=%.4f", int(err_mask.sum()), len(y_true), ece)
    return cal_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run detailed Banking77 evaluation & error analysis.")
    parser.add_argument("--model-dir", default=str(MODELS_DIR / "best_transformer"))
    parser.add_argument("--max-len", type=int, default=64)
    args = parser.parse_args()
    run_evaluation(Path(args.model_dir), max_len=args.max_len)


if __name__ == "__main__":
    main()
