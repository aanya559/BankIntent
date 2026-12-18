"""Unit tests for the TF-IDF baseline pipeline and metric calculations."""

from __future__ import annotations

import numpy as np

from banking77.baseline import build_tfidf_pipeline, compute_classification_metrics


def test_tfidf_pipeline_fit_and_predict() -> None:
    texts = [
        "activate my new card please",
        "how do i activate my debit card",
        "lost my card on the bus",
        "someone stole my credit card",
        "why was i charged a fee",
        "extra charge on card payment",
    ]
    labels = [0, 0, 1, 1, 2, 2]

    pipe = build_tfidf_pipeline(model_type="logistic_regression", c_value=1.0, min_df=1)
    pipe.fit(texts, labels)
    preds = pipe.predict(["activate my card", "extra fee on my card"])

    assert preds.shape == (2,)
    assert preds[0] == 0
    assert preds[1] == 2


def test_compute_classification_metrics_known_example() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    summary, per_class_df = compute_classification_metrics(
        y_true, y_pred, label_names=["intent_a", "intent_b"]
    )

    assert summary["accuracy"] == 0.75
    # Class 0: P=1.0, R=0.5 -> F1=2/3; Class 1: P=2/3, R=1.0 -> F1=0.8; macro-F1 = 0.7333
    assert abs(summary["macro_f1"] - 0.7333) < 1e-3
    assert len(per_class_df) == 2
    assert list(per_class_df.columns) == [
        "label_id",
        "label_name",
        "precision",
        "recall",
        "f1",
        "support",
    ]
