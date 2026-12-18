"""Classical TF-IDF + linear model baselines with validation-based tuning and MLflow tracking."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from banking77.config import DEFAULT_SEED, MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, load_yaml
from banking77.data import load_saved_splits
from banking77.utils import get_logger, save_json, set_seed

logger = get_logger(__name__)


def build_tfidf_pipeline(
    model_type: str,
    c_value: float = 1.0,
    ngram_range: tuple[int, int] = (1, 2),
    sublinear_tf: bool = True,
    min_df: int = 2,
    max_features: int | None = 50000,
    max_iter: int = 1000,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """Build a scikit-learn TF-IDF + linear classifier Pipeline."""
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
        min_df=min_df,
        max_features=max_features,
    )
    if model_type == "logistic_regression":
        clf = LogisticRegression(
            C=c_value,
            max_iter=max_iter,
            random_state=seed,
        )
    elif model_type == "linear_svc":
        clf = LinearSVC(
            C=c_value,
            max_iter=max_iter,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    label_names: list[str] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Compute overall metrics and per-class precision/recall/F1."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))

    labels = list(range(len(label_names))) if label_names else sorted(set(y_true_arr) | set(y_pred_arr))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        zero_division=0,
    )

    per_class_df = pd.DataFrame(
        {
            "label_id": labels,
            "label_name": [label_names[i] if label_names else str(i) for i in labels],
            "precision": np.round(precision, 4),
            "recall": np.round(recall, 4),
            "f1": np.round(f1, 4),
            "support": support.astype(int),
        }
    )

    summary = {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
    }
    return summary, per_class_df


def run_baseline(config_path: str | Path = "configs/baseline.yaml") -> dict[str, Any]:
    """Tune TF-IDF + LogisticRegression and LinearSVC on validation, then evaluate best on test."""
    cfg = load_yaml(config_path)
    seed = int(cfg.get("seed", DEFAULT_SEED))
    set_seed(seed)

    splits = load_saved_splits()
    tfidf_cfg = cfg["tfidf"]
    tuning_cfg = cfg["tuning"]
    mlflow_cfg = cfg["mlflow"]

    ngram_range = tuple(tfidf_cfg.get("ngram_range", [1, 2]))
    sublinear_tf = bool(tfidf_cfg.get("sublinear_tf", True))
    min_df = int(tfidf_cfg.get("min_df", 2))
    max_features = tfidf_cfg.get("max_features", 50000)
    c_values: list[float] = [float(c) for c in tuning_cfg.get("c_values", [1.0, 5.0])]
    max_iter = int(tuning_cfg.get("max_iter", 1000))

    x_train, y_train = splits.train["text"].tolist(), splits.train["label"].to_numpy()
    x_val, y_val = splits.val["text"].tolist(), splits.val["label"].to_numpy()
    x_test, y_test = splits.test["text"].tolist(), splits.test["label"].to_numpy()

    search_results: list[dict[str, Any]] = []
    best_model_type = ""
    best_c = 1.0
    best_val_f1 = -1.0

    # Tune strictly on validation split (never touch test during model selection)
    for model_type in ("logistic_regression", "linear_svc"):
        for c_val in c_values:
            pipe = build_tfidf_pipeline(
                model_type=model_type,
                c_value=c_val,
                ngram_range=ngram_range,
                sublinear_tf=sublinear_tf,
                min_df=min_df,
                max_features=max_features,
                max_iter=max_iter,
                seed=seed,
            )
            t0 = time.perf_counter()
            pipe.fit(x_train, y_train)
            fit_sec = time.perf_counter() - t0

            val_preds = pipe.predict(x_val)
            val_metrics, _ = compute_classification_metrics(y_val, val_preds, splits.label_names)
            record = {
                "model_type": model_type,
                "C": c_val,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_weighted_f1": val_metrics["weighted_f1"],
                "fit_time_sec": round(fit_sec, 3),
            }
            search_results.append(record)
            logger.info(
                "Tuning | %-19s C=%-4s | val_acc=%.4f | val_macro_f1=%.4f (%.2fs)",
                model_type,
                c_val,
                val_metrics["accuracy"],
                val_metrics["macro_f1"],
                fit_sec,
            )

            if val_metrics["macro_f1"] > best_val_f1:
                best_val_f1 = val_metrics["macro_f1"]
                best_model_type = model_type
                best_c = c_val

    # Retrain best configuration on train split only and evaluate ONCE on test
    best_pipe = build_tfidf_pipeline(
        model_type=best_model_type,
        c_value=best_c,
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
        min_df=min_df,
        max_features=max_features,
        max_iter=max_iter,
        seed=seed,
    )
    t_train_start = time.perf_counter()
    best_pipe.fit(x_train, y_train)
    train_time_sec = round(time.perf_counter() - t_train_start, 3)

    # Measure test inference latency
    t_inf_start = time.perf_counter()
    test_preds = best_pipe.predict(x_test)
    total_inf_sec = time.perf_counter() - t_inf_start
    inf_ms_per_sample = round((total_inf_sec / len(x_test)) * 1000.0, 4)

    test_metrics, per_class_df = compute_classification_metrics(
        y_test, test_preds, splits.label_names
    )

    # Save fitted pipeline & metrics artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "baseline.joblib"
    joblib.dump(best_pipe, model_path)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per_class_path = RESULTS_DIR / "baseline_per_class.csv"
    per_class_df.to_csv(per_class_path, index=False)

    # Also evaluate LogisticRegression specifically if LinearSVC won so both baselines are recorded
    lr_best = max(
        [r for r in search_results if r["model_type"] == "logistic_regression"],
        key=lambda r: r["val_macro_f1"],
    )
    svc_best = max(
        [r for r in search_results if r["model_type"] == "linear_svc"],
        key=lambda r: r["val_macro_f1"],
    )

    results_payload = {
        "best_model": {
            "model_type": best_model_type,
            "C": best_c,
            "val_macro_f1": best_val_f1,
        },
        "best_by_family_val": {
            "logistic_regression": lr_best,
            "linear_svc": svc_best,
        },
        "test_metrics": test_metrics,
        "training_time_sec": train_time_sec,
        "inference_ms_per_sample": inf_ms_per_sample,
        "model_size_mb": model_size_mb,
        "vocab_size": int(len(best_pipe.named_steps["tfidf"].vocabulary_)),
        "tuning_trials": search_results,
    }
    metrics_path = RESULTS_DIR / "baseline_metrics.json"
    save_json(results_payload, metrics_path)

    # Log to MLflow
    tracking_uri = (PROJECT_ROOT / "mlruns").as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "banking77"))
    run_name = mlflow_cfg.get("run_name", "baseline_tfidf_lr")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "best_model_type": best_model_type,
                "best_C": best_c,
                "ngram_range": str(ngram_range),
                "sublinear_tf": sublinear_tf,
                "min_df": min_df,
                "max_features": max_features,
                "seed": seed,
            }
        )
        mlflow.log_metrics(
            {
                "val_macro_f1": best_val_f1,
                "test_accuracy": test_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
                "test_weighted_f1": test_metrics["weighted_f1"],
                "training_time_sec": train_time_sec,
                "inference_ms_per_sample": inf_ms_per_sample,
                "model_size_mb": model_size_mb,
            }
        )
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(per_class_path))

    logger.info(
        "Best baseline: %s (C=%s) | Test Acc=%.4f | Test Macro-F1=%.4f | Inf=%.4f ms/sample",
        best_model_type,
        best_c,
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
        inf_ms_per_sample,
    )
    return results_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Banking77 TF-IDF baselines.")
    parser.add_argument("--config", default="configs/baseline.yaml", help="Path to YAML config.")
    args = parser.parse_args()
    payload = run_baseline(args.config)

    print("\n=== Baseline Results Summary ===")
    print(f"Best Model       : {payload['best_model']['model_type']} (C={payload['best_model']['C']})")
    print(f"Val Macro-F1     : {payload['best_model']['val_macro_f1']:.4f}")
    print(f"Test Accuracy    : {payload['test_metrics']['accuracy']:.4f}")
    print(f"Test Macro-F1    : {payload['test_metrics']['macro_f1']:.4f}")
    print(f"Test Weighted-F1 : {payload['test_metrics']['weighted_f1']:.4f}")
    print(f"Train Time (s)   : {payload['training_time_sec']:.3f}")
    print(f"Inf Latency (ms) : {payload['inference_ms_per_sample']:.4f} ms/sample")
    print(f"Model Size (MB)  : {payload['model_size_mb']:.3f} MB")


if __name__ == "__main__":
    main()
