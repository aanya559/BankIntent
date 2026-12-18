"""Tests for deterministic perturbations and non-empty invariants."""

from __future__ import annotations

from banking77.robustness import apply_perturbation


def test_perturbations_are_deterministic_and_non_empty() -> None:
    samples = [
        "Why hasn't my replacement card arrived yet?",
        "I noticed an unknown charge on my debit statement!",
        "hi",
    ]
    modes = [
        "clean",
        "lowercase",
        "no_punctuation",
        "char_typos_5pct",
        "word_dropout_10pct",
        "word_shuffle",
    ]

    for mode in modes:
        out_a = apply_perturbation(samples, mode, seed=42)
        out_b = apply_perturbation(samples, mode, seed=42)

        assert out_a == out_b, f"Perturbation '{mode}' must be deterministic under seed=42"
        assert len(out_a) == len(samples)
        assert all(isinstance(t, str) and len(t.strip()) > 0 for t in out_a)
