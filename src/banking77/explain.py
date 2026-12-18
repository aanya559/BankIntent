"""Model explainability: Transformer SHAP/LIME explanations + TF-IDF top feature coefficients."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from lime.lime_text import LimeTextExplainer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from banking77.config import MODELS_DIR, RESULTS_DIR
from banking77.data import load_saved_splits
from banking77.evaluate import predict_probs_transformer
from banking77.utils import get_logger, resolve_device, save_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)


def extract_baseline_top_features(
    baseline_path: Path = MODELS_DIR / "baseline.joblib",
    top_k: int = 8,
) -> dict[str, list[dict[str, float]]]:
    """Extract highest-weight TF-IDF n-grams per intent class from the linear baseline."""
    if not baseline_path.exists():
        logger.warning("Baseline model not found at %s; skipping TF-IDF feature export.", baseline_path)
        return {}

    pipe = joblib.load(baseline_path)
    vectorizer = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    feature_names = np.array(vectorizer.get_feature_names_out())
    splits = load_saved_splits()

    top_features: dict[str, list[dict[str, float]]] = {}
    coefs = clf.coef_
    for class_idx, label_name in enumerate(splits.label_names):
        top_idx = np.argsort(coefs[class_idx])[::-1][:top_k]
        top_features[label_name] = [
            {"term": str(feature_names[j]), "weight": round(float(coefs[class_idx][j]), 4)}
            for j in top_idx
        ]

    out_dir = RESULTS_DIR / "explain"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(top_features, out_dir / "baseline_top_features.json")
    logger.info("Saved baseline top TF-IDF features to %s", out_dir / "baseline_top_features.json")
    return top_features


def explain_transformer_examples(
    model_dir: Path = MODELS_DIR / "best_transformer",
    num_correct: int = 4,
    num_wrong: int = 4,
    max_len: int = 64,
) -> list[dict[str, Any]]:
    """Generate SHAP (with LIME fallback) explanations for 4 correct and 4 wrong predictions."""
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

    correct_indices = np.where(y_true == y_pred)[0][:num_correct].tolist()
    wrong_indices = np.where(y_true != y_pred)[0][:num_wrong].tolist()
    selected = [(idx, True) for idx in correct_indices] + [(idx, False) for idx in wrong_indices]

    device = resolve_device("auto")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    def predict_proba_fn(input_texts: list[str] | np.ndarray) -> np.ndarray:
        batch_texts = [str(t) for t in input_texts]
        batches: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(batch_texts), 32):
                enc = tokenizer(
                    batch_texts[i : i + 32],
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                ).to(device)
                logits = model(**enc).logits
                batches.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(batches)

    out_dir = RESULTS_DIR / "explain"
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    use_shap = device.type == "cuda"
    shap_explainer = None
    if use_shap:
        try:
            import shap

            masker = shap.maskers.Text(tokenizer)
            shap_explainer = shap.Explainer(predict_proba_fn, masker, output_names=label_names)
        except Exception as exc:
            logger.warning("SHAP initialization failed (%s); falling back to LIME.", exc)
            use_shap = False

    lime_explainer = LimeTextExplainer(class_names=label_names, random_state=42)

    for idx, is_correct in selected:
        text = texts[idx]
        true_lbl = label_names[int(y_true[idx])]
        pred_lbl = label_names[int(y_pred[idx])]
        pred_idx = int(y_pred[idx])
        conf = float(probs[idx, pred_idx])
        tag = "correct" if is_correct else "wrong"
        prefix = f"example_{idx}_{tag}"

        token_weights: list[tuple[str, float]] = []
        method_used = "shap" if use_shap and shap_explainer is not None else "lime"

        if method_used == "shap" and shap_explainer is not None:
            sv = shap_explainer([text], max_evals=120)
            vals = sv.values[0][:, pred_idx]
            toks = sv.data[0]
            token_weights = [(str(t), float(w)) for t, w in zip(toks, vals, strict=False) if str(t).strip()]
            html_str = shap.plots.text(sv[0, :, pred_idx], display=False)
            (out_dir / f"{prefix}.html").write_text(html_str, encoding="utf-8")
        else:
            exp = lime_explainer.explain_instance(
                text,
                predict_proba_fn,
                labels=[pred_idx],
                num_features=8,
                num_samples=150,
            )
            token_weights = [(str(w), float(s)) for w, s in exp.as_list(label=pred_idx)]
            exp.save_to_file(str(out_dir / f"{prefix}.html"))

        # Save bar plot PNG for easy viewing in GitHub / reports
        top_pairs = sorted(token_weights, key=lambda x: abs(x[1]), reverse=True)[:8]
        if top_pairs:
            words = [p[0] for p in top_pairs][::-1]
            weights = [p[1] for p in top_pairs][::-1]
            colors = ["#059669" if w >= 0 else "#dc2626" for w in weights]
            fig, ax = plt.subplots(figsize=(7, 3.8))
            ax.barh(words, weights, color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title(
                f"[{tag.upper()} | {method_used.upper()}] True: {true_lbl}\nPred: {pred_lbl} ({conf:.2f})",
                fontsize=9,
            )
            ax.set_xlabel("Attribution Score")
            plt.tight_layout()
            plt.savefig(out_dir / f"{prefix}.png", dpi=140)
            plt.close()

        summaries.append(
            {
                "test_index": int(idx),
                "text": text,
                "correct": is_correct,
                "true_label": true_lbl,
                "predicted_label": pred_lbl,
                "confidence": round(conf, 4),
                "method": method_used,
                "top_tokens": [{"token": t, "weight": round(w, 4)} for t, w in top_pairs],
            }
        )

    pd.DataFrame(summaries).to_json(out_dir / "explanations_summary.json", orient="records", indent=2)
    logger.info("Saved %d explanations to %s", len(summaries), out_dir)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate baseline + transformer explanations.")
    parser.add_argument("--model-dir", default=str(MODELS_DIR / "best_transformer"))
    parser.add_argument("--baseline-path", default=str(MODELS_DIR / "baseline.joblib"))
    args = parser.parse_args()

    extract_baseline_top_features(Path(args.baseline_path))
    if Path(args.model_dir).exists():
        explain_transformer_examples(Path(args.model_dir))
    else:
        logger.warning("Skipping transformer explanations because %s does not exist yet.", args.model_dir)


if __name__ == "__main__":
    main()
