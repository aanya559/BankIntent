"""Deterministic text perturbation suite and robustness comparison (baseline vs transformer)."""

from __future__ import annotations

import argparse
import random
import string
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np

from banking77.baseline import compute_classification_metrics
from banking77.config import DEFAULT_SEED, MODELS_DIR, RESULTS_DIR
from banking77.data import load_saved_splits
from banking77.evaluate import predict_probs_transformer
from banking77.utils import get_logger, save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)


def perturb_lowercase(text: str) -> str:
    """Lowercase text cleanly."""
    res = text.lower().strip()
    return res if res else text


def perturb_remove_punctuation(text: str) -> str:
    """Strip ASCII punctuation characters while guaranteeing a non-empty fallback."""
    table = str.maketrans("", "", string.punctuation)
    res = " ".join(text.translate(table).split())
    return res if res else text


def perturb_char_typos(text: str, rate: float = 0.05, rng: random.Random | None = None) -> str:
    """Inject deterministic character-level swap/delete/insert typos at `rate`."""
    r = rng or random.Random(DEFAULT_SEED)
    chars = list(text)
    if len(chars) < 3:
        return text

    out: list[str] = []
    i = 0
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    while i < len(chars):
        if chars[i].isalpha() and r.random() < rate:
            op = r.choice(["swap", "delete", "insert"])
            if op == "swap" and i + 1 < len(chars):
                out.append(chars[i + 1])
                out.append(chars[i])
                i += 2
                continue
            if op == "delete" and len(out) + (len(chars) - i - 1) >= 2:
                i += 1
                continue
            if op == "insert":
                out.append(chars[i])
                out.append(r.choice(alphabet))
                i += 1
                continue
        out.append(chars[i])
        i += 1

    res = "".join(out).strip()
    return res if res else text


def perturb_word_dropout(text: str, rate: float = 0.10, rng: random.Random | None = None) -> str:
    """Drop words randomly at `rate`, preserving at least one token."""
    r = rng or random.Random(DEFAULT_SEED)
    words = text.split()
    if len(words) <= 1:
        return text
    kept = [w for w in words if r.random() >= rate]
    if not kept:
        kept = [words[0]]
    return " ".join(kept)


def perturb_word_shuffle(text: str, rng: random.Random | None = None) -> str:
    """Shuffle all word tokens (sanity stress test for bag-of-words vs order-aware models)."""
    r = rng or random.Random(DEFAULT_SEED)
    words = text.split()
    if len(words) <= 1:
        return text
    shuffled = words[:]
    r.shuffle(shuffled)
    return " ".join(shuffled)


def apply_perturbation(texts: list[str], mode: str, seed: int = DEFAULT_SEED) -> list[str]:
    """Apply a named deterministic perturbation across a corpus of texts."""
    rng = random.Random(seed)
    if mode == "clean":
        return list(texts)
    if mode == "lowercase":
        return [perturb_lowercase(t) for t in texts]
    if mode == "no_punctuation":
        return [perturb_remove_punctuation(t) for t in texts]
    if mode == "char_typos_5pct":
        return [perturb_char_typos(t, rate=0.05, rng=rng) for t in texts]
    if mode == "word_dropout_10pct":
        return [perturb_word_dropout(t, rate=0.10, rng=rng) for t in texts]
    if mode == "word_shuffle":
        return [perturb_word_shuffle(t, rng=rng) for t in texts]
    raise ValueError(f"Unknown perturbation mode: {mode}")


def run_robustness_suite(
    baseline_path: Path = MODELS_DIR / "baseline.joblib",
    transformer_dir: Path = MODELS_DIR / "best_transformer",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate baseline and (if present) Transformer across perturbations on test set."""
    splits = load_saved_splits()
    clean_texts = splits.test["text"].tolist()
    y_true = splits.test["label"].to_numpy()
    modes = [
        "clean",
        "lowercase",
        "no_punctuation",
        "char_typos_5pct",
        "word_dropout_10pct",
        "word_shuffle",
    ]

    has_baseline = baseline_path.exists()
    has_transformer = transformer_dir.exists()
    if not has_baseline and not has_transformer:
        raise FileNotFoundError("Neither baseline.joblib nor models/best_transformer exists.")

    baseline_pipe = joblib.load(baseline_path) if has_baseline else None
    results: dict[str, dict[str, Any]] = {}

    for mode in modes:
        perturbed = apply_perturbation(clean_texts, mode, seed=seed)
        entry: dict[str, Any] = {}

        if baseline_pipe is not None:
            b_preds = baseline_pipe.predict(perturbed)
            b_metrics, _ = compute_classification_metrics(y_true, b_preds, splits.label_names)
            entry["baseline"] = b_metrics

        if has_transformer:
            t_probs = predict_probs_transformer(transformer_dir, perturbed)
            t_preds = np.argmax(t_probs, axis=-1)
            t_metrics, _ = compute_classification_metrics(y_true, t_preds, splits.label_names)
            entry["transformer"] = t_metrics

        results[mode] = entry
        logger.info("Robustness [%s]: %s", mode, entry)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json({"seed": seed, "perturbations": results}, RESULTS_DIR / "robustness.json")

    # Plot macro-F1 degradation chart
    x = np.arange(len(modes))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))

    if has_baseline:
        b_f1 = [results[m]["baseline"]["macro_f1"] for m in modes]
        offset = -width / 2 if has_transformer else 0.0
        ax.bar(x + offset, b_f1, width=width, label="TF-IDF Baseline", color="#64748b")
    if has_transformer:
        t_f1 = [results[m]["transformer"]["macro_f1"] for m in modes]
        offset = width / 2 if has_baseline else 0.0
        ax.bar(x + offset, t_f1, width=width, label="DistilBERT", color="#2563eb")

    ax.set_xticks(x)
    ax.set_xticklabels(modes, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test Macro-F1")
    ax.set_title("Model Robustness Under Text Perturbations")
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "robustness.png", dpi=150)
    plt.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run text perturbation robustness evaluation.")
    parser.add_argument("--baseline-path", default=str(MODELS_DIR / "baseline.joblib"))
    parser.add_argument("--transformer-dir", default=str(MODELS_DIR / "best_transformer"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    run_robustness_suite(Path(args.baseline_path), Path(args.transformer_dir), seed=args.seed)


if __name__ == "__main__":
    main()
