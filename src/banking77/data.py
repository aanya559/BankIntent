"""Dataset loading, stratified splitting, and label mapping for Banking77."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split

from banking77.config import DATA_DIR, DATASET_ID, DEFAULT_SEED, NUM_LABELS, RESULTS_DIR
from banking77.utils import get_logger, load_json, save_json

logger = get_logger(__name__)


@dataclass(frozen=True)
class Banking77Splits:
    """Container for disjoint train, validation, and untouched test splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    label_names: list[str]
    id2label: dict[int, str]
    label2id: dict[str, int]


def load_banking77(dataset_id: str = DATASET_ID) -> DatasetDict:
    """Load the Banking77 dataset from Hugging Face Hub.

    Uses `trust_remote_code=True` when required by legacy HF dataset scripts,
    falling back to standard parquet loading if supported.
    """
    logger.info("Loading dataset '%s' from Hugging Face Hub...", dataset_id)
    try:
        ds = load_dataset(dataset_id)
    except Exception:
        try:
            # Older/script-based datasets in datasets==3.x require explicit trust_remote_code
            ds = load_dataset(dataset_id, trust_remote_code=True)
        except Exception:
            # datasets>=4.x dropped Python dataset scripts; load HF auto-converted parquet branch
            ds = load_dataset(dataset_id, revision="refs/convert/parquet")
    if not isinstance(ds, DatasetDict):
        raise TypeError(f"Expected DatasetDict, got {type(ds).__name__}")
    return ds


def get_label_names(dataset: DatasetDict) -> list[str]:
    """Extract the ordered list of 77 intent label names from dataset features."""
    train_split: Dataset = dataset["train"]
    label_feature = train_split.features["label"]
    if hasattr(label_feature, "names") and label_feature.names:
        return list(label_feature.names)
    raise ValueError("Dataset 'label' feature does not expose ClassLabel names.")


def build_label_mappings(
    label_names: list[str],
) -> tuple[dict[int, str], dict[str, int]]:
    """Build deterministic id2label and label2id dictionaries."""
    id2label = {idx: name for idx, name in enumerate(label_names)}
    label2id = {name: idx for idx, name in enumerate(label_names)}
    return id2label, label2id


def make_splits(
    dataset: DatasetDict,
    val_ratio: float = 0.1,
    seed: int = DEFAULT_SEED,
) -> Banking77Splits:
    """Create a stratified 90/10 train/validation split without touching test.

    Why: Tuning hyperparameters on the test set leaks evaluation information and
    produces optimistic metrics. Only `train` is split; `test` remains untouched
    until final model reporting.
    """
    if not 0.0 < val_ratio < 0.5:
        raise ValueError(f"val_ratio must be in (0, 0.5), got {val_ratio}")

    label_names = get_label_names(dataset)
    if len(label_names) != NUM_LABELS:
        raise ValueError(f"Expected {NUM_LABELS} labels, got {len(label_names)}")

    id2label, label2id = build_label_mappings(label_names)

    full_train_df = dataset["train"].to_pandas()[["text", "label"]].copy()
    test_df = dataset["test"].to_pandas()[["text", "label"]].copy()

    # Clean leading/trailing whitespace while preserving exact raw utterances
    full_train_df["text"] = full_train_df["text"].astype(str).str.strip()
    test_df["text"] = test_df["text"].astype(str).str.strip()

    # Keep original index so splits remain traceable and provably disjoint
    full_train_df["orig_idx"] = full_train_df.index

    train_df, val_df = train_test_split(
        full_train_df,
        test_size=val_ratio,
        random_state=seed,
        stratify=full_train_df["label"],
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    return Banking77Splits(
        train=train_df,
        val=val_df,
        test=test_df,
        label_names=label_names,
        id2label=id2label,
        label2id=label2id,
    )


def compute_data_summary(splits: Banking77Splits, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Compute real dataset statistics and class counts for reporting."""

    def _split_stats(df: pd.DataFrame) -> dict[str, Any]:
        counts = df["label"].value_counts().sort_index()
        char_lens = df["text"].str.len()
        word_lens = df["text"].str.split().str.len()
        return {
            "num_samples": int(len(df)),
            "num_classes": int(df["label"].nunique()),
            "min_class_count": int(counts.min()),
            "max_class_count": int(counts.max()),
            "mean_class_count": round(float(counts.mean()), 2),
            "empty_texts": int((df["text"].str.len() == 0).sum()),
            "duplicate_texts": int(df["text"].duplicated().sum()),
            "char_length": {
                "min": int(char_lens.min()),
                "median": float(char_lens.median()),
                "p95": float(char_lens.quantile(0.95)),
                "p99": float(char_lens.quantile(0.99)),
                "max": int(char_lens.max()),
            },
            "word_length": {
                "min": int(word_lens.min()),
                "median": float(word_lens.median()),
                "p95": float(word_lens.quantile(0.95)),
                "p99": float(word_lens.quantile(0.99)),
                "max": int(word_lens.max()),
            },
        }

    return {
        "dataset_id": DATASET_ID,
        "seed": seed,
        "num_labels": len(splits.label_names),
        "splits": {
            "train": _split_stats(splits.train),
            "val": _split_stats(splits.val),
            "test": _split_stats(splits.test),
        },
        "label_names": splits.label_names,
    }


def save_splits(
    splits: Banking77Splits,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Persist local splits (gitignored) and commit-ready summary JSON."""
    splits_dir = data_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    splits.train.to_parquet(splits_dir / "train.parquet", index=False)
    splits.val.to_parquet(splits_dir / "val.parquet", index=False)
    splits.test.to_parquet(splits_dir / "test.parquet", index=False)
    save_json(
        {
            "label_names": splits.label_names,
            "id2label": {str(k): v for k, v in splits.id2label.items()},
            "label2id": splits.label2id,
        },
        splits_dir / "labels.json",
    )

    summary = compute_data_summary(splits, seed=seed)
    save_json(summary, results_dir / "data_summary.json")
    logger.info(
        "Saved splits to %s (train=%d, val=%d, test=%d) and summary to %s",
        splits_dir,
        len(splits.train),
        len(splits.val),
        len(splits.test),
        results_dir / "data_summary.json",
    )
    return summary


def load_saved_splits(data_dir: Path = DATA_DIR) -> Banking77Splits:
    """Load persisted train/val/test splits from disk (creating them if missing)."""
    splits_dir = data_dir / "splits"
    required = [
        splits_dir / "train.parquet",
        splits_dir / "val.parquet",
        splits_dir / "test.parquet",
        splits_dir / "labels.json",
    ]
    if not all(p.exists() for p in required):
        ds = load_banking77()
        splits = make_splits(ds)
        save_splits(splits, data_dir=data_dir)
        return splits

    train_df = pd.read_parquet(splits_dir / "train.parquet")
    val_df = pd.read_parquet(splits_dir / "val.parquet")
    test_df = pd.read_parquet(splits_dir / "test.parquet")
    labels_meta = load_json(splits_dir / "labels.json")
    label_names: list[str] = labels_meta["label_names"]
    id2label, label2id = build_label_mappings(label_names)

    return Banking77Splits(
        train=train_df,
        val=val_df,
        test=test_df,
        label_names=label_names,
        id2label=id2label,
        label2id=label2id,
    )


def main() -> None:
    """CLI entrypoint: download Banking77, create stratified splits, write summary."""
    ds = load_banking77()
    splits = make_splits(ds, val_ratio=0.1, seed=DEFAULT_SEED)
    save_splits(splits)


if __name__ == "__main__":
    main()
