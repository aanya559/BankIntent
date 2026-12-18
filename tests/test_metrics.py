"""Unit tests for calibration metrics (ECE) and confusion analysis helpers."""

from __future__ import annotations

import numpy as np

from banking77.evaluate import compute_ece


def test_compute_ece_perfect_calibration() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1])
    confs = np.array([1.0, 1.0, 1.0, 1.0])

    ece, bins = compute_ece(y_true, y_pred, confs, n_bins=10)
    assert ece == 0.0
    assert len(bins) == 10
    assert bins[-1]["count"] == 4


def test_compute_ece_overconfident_wrong_predictions() -> None:
    y_true = np.array([0, 1])
    y_pred = np.array([1, 0])
    confs = np.array([0.95, 0.95])

    ece, _ = compute_ece(y_true, y_pred, confs, n_bins=10)
    assert abs(ece - 0.95) < 1e-4
