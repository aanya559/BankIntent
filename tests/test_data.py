"""Unit and invariant tests for Banking77 dataset loading and splitting."""

from __future__ import annotations

import pandas as pd
from datasets import ClassLabel, Dataset, DatasetDict, Features, Value

from banking77.config import NUM_LABELS
from banking77.data import get_label_names, make_splits


def _build_synthetic_dataset(samples_per_class: int = 10) -> DatasetDict:
    """Create a deterministic synthetic 77-class DatasetDict for offline CI tests."""
    label_names = [f"intent_{i:02d}" for i in range(NUM_LABELS)]
    features = Features(
        {
            "text": Value("string"),
            "label": ClassLabel(num_classes=NUM_LABELS, names=label_names),
        }
    )

    train_texts, train_labels = [], []
    test_texts, test_labels = [], []
    for label_id in range(NUM_LABELS):
        for j in range(samples_per_class):
            train_texts.append(f"sample banking query class {label_id} item {j}")
            train_labels.append(label_id)
        for j in range(2):
            test_texts.append(f"test banking query class {label_id} item {j}")
            test_labels.append(label_id)

    train_ds = Dataset.from_dict({"text": train_texts, "label": train_labels}, features=features)
    test_ds = Dataset.from_dict({"text": test_texts, "label": test_labels}, features=features)
    return DatasetDict({"train": train_ds, "test": test_ds})


def test_make_splits_disjoint_and_stratified() -> None:
    ds = _build_synthetic_dataset(samples_per_class=10)
    splits = make_splits(ds, val_ratio=0.1, seed=42)

    assert len(splits.label_names) == NUM_LABELS
    assert len(get_label_names(ds)) == NUM_LABELS

    # Disjointness check via original index
    train_ids = set(splits.train["orig_idx"].tolist())
    val_ids = set(splits.val["orig_idx"].tolist())
    assert train_ids.isdisjoint(val_ids), "Train and validation splits must be disjoint!"
    assert len(train_ids) + len(val_ids) == len(ds["train"])

    # Every one of the 77 labels must exist in train, val, and test
    assert splits.train["label"].nunique() == NUM_LABELS
    assert splits.val["label"].nunique() == NUM_LABELS
    assert splits.test["label"].nunique() == NUM_LABELS

    # Stratification check: each class in 10% val of 10/class -> 1 sample/class
    val_counts = splits.val["label"].value_counts()
    assert (val_counts == 1).all()


def test_make_splits_no_empty_texts() -> None:
    ds = _build_synthetic_dataset(samples_per_class=10)
    splits = make_splits(ds, val_ratio=0.1, seed=42)

    for df in (splits.train, splits.val, splits.test):
        assert isinstance(df, pd.DataFrame)
        assert (df["text"].str.strip().str.len() > 0).all()
