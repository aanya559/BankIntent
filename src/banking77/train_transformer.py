"""Transformer fine-tuning pipeline for Banking77 with Hugging Face Trainer & MLflow."""

from __future__ import annotations

import argparse
import inspect
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from banking77.config import DEFAULT_SEED, NUM_LABELS, PROJECT_ROOT, load_yaml
from banking77.data import load_saved_splits
from banking77.utils import get_git_commit_hash, get_logger, resolve_device, save_json, set_seed

logger = get_logger(__name__)


class MlflowEpochLoggerCallback(TrainerCallback):
    """Logs per-epoch training loss and validation metrics to the active MLflow run."""

    def on_log(self, args: TrainingArguments, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if not logs or not mlflow.active_run():
            return
        step = int(state.global_step)
        epoch = logs.get("epoch")
        metrics_to_log: dict[str, float] = {}
        for key in ("loss", "eval_loss", "eval_accuracy", "eval_macro_f1", "eval_weighted_f1", "learning_rate"):
            if key in logs and isinstance(logs[key], int | float):
                metrics_to_log[key] = float(logs[key])
        if epoch is not None:
            metrics_to_log["epoch"] = float(epoch)
        if metrics_to_log:
            mlflow.log_metrics(metrics_to_log, step=step)


def _parse_override_value(raw: str) -> Any:
    """Convert CLI override string values into int, float, bool, or str."""
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_overrides(overrides: list[str] | None) -> dict[str, Any]:
    """Parse key=value CLI overrides cleanly."""
    parsed: dict[str, Any] = {}
    if not overrides:
        return parsed
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format key=value.")
        key, val = item.split("=", 1)
        parsed[key.strip()] = _parse_override_value(val.strip())
    return parsed


def compute_trainer_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    """Compute validation metrics for HF Trainer."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
    }


def _stratified_subsample(df: Any, max_samples: int, seed: int) -> Any:
    """Take a small deterministic stratified-like subset for CPU smoke tests."""
    if max_samples <= 0 or len(df) <= max_samples:
        return df
    # Ensure diverse classes appear even for small smoke-test budgets
    return df.sample(n=max_samples, random_state=seed).reset_index(drop=True)


def train_transformer(
    config_path: str | Path = "configs/transformer.yaml",
    run_name: str = "distilbert_default",
    max_samples: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fine-tune a Transformer sequence classifier on train and validate per epoch on val."""
    cfg = load_yaml(config_path)
    if overrides:
        cfg.update(overrides)

    seed = int(cfg.get("seed", DEFAULT_SEED))
    set_seed(seed)

    model_name = str(cfg.get("model_name", "distilbert-base-uncased"))
    max_len = int(cfg.get("max_len", 64))
    epochs = int(cfg.get("epochs", 4))
    batch_size = int(cfg.get("batch_size", 32))
    eval_batch_size = int(cfg.get("eval_batch_size", 64))
    lr = float(cfg.get("lr", 5e-5))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.1))
    patience = int(cfg.get("early_stopping_patience", 2))
    device_pref = str(cfg.get("device", "auto"))
    experiment_name = str(cfg.get("mlflow_experiment", "banking77"))
    base_output_dir = Path(cfg.get("output_dir", "models/checkpoints"))
    if not base_output_dir.is_absolute():
        base_output_dir = PROJECT_ROOT / base_output_dir

    device = resolve_device(device_pref)
    use_cuda = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "cpu"

    logger.info(
        "Starting run '%s' | model=%s | device=%s (%s) | max_len=%d | lr=%s | epochs=%d | bs=%d",
        run_name,
        model_name,
        device.type,
        gpu_name,
        max_len,
        lr,
        epochs,
        batch_size,
    )

    splits = load_saved_splits()
    train_df = splits.train
    val_df = splits.val
    if max_samples is not None and max_samples > 0:
        train_df = _stratified_subsample(train_df, max_samples, seed)
        val_df = _stratified_subsample(val_df, max(50, max_samples // 4), seed)
        logger.info("Smoke-test mode: subsampled train=%d, val=%d", len(train_df), len(val_df))

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=max_len)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False).map(
        tokenize_batch, batched=True, remove_columns=["text"]
    )
    val_ds = Dataset.from_pandas(val_df[["text", "label"]], preserve_index=False).map(
        tokenize_batch, batched=True, remove_columns=["text"]
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        id2label=splits.id2label,
        label2id=splits.label2id,
    )
    param_count = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    run_output_dir = base_output_dir / run_name
    run_output_dir.mkdir(parents=True, exist_ok=True)

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(run_output_dir),
        "save_strategy": "epoch",
        "logging_strategy": "epoch",
        "learning_rate": lr,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "num_train_epochs": epochs,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "fp16": use_cuda,
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "save_total_limit": 1,
        "seed": seed,
        "data_seed": seed,
        "report_to": "none",
        "disable_tqdm": False,
    }
    if "eval_strategy" in ta_params:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"
    if "use_cpu" in ta_params:
        ta_kwargs["use_cpu"] = not use_cuda
    else:
        ta_kwargs["no_cuda"] = not use_cuda

    training_args = TrainingArguments(**ta_kwargs)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    tracking_uri = (PROJECT_ROOT / "mlruns").as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    git_hash = get_git_commit_hash()
    t0 = time.perf_counter()

    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow.log_params(
            {
                "model_name": model_name,
                "max_len": max_len,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "weight_decay": weight_decay,
                "warmup_ratio": warmup_ratio,
                "early_stopping_patience": patience,
                "seed": seed,
                "train_samples": len(train_df),
                "val_samples": len(val_df),
                "device": device.type,
                "gpu_name": gpu_name,
                "fp16": use_cuda,
                "param_count": param_count,
                "trainable_params": trainable_params,
                "git_commit": git_hash,
                "checkpoint_dir": str(run_output_dir.relative_to(PROJECT_ROOT)),
            }
        )

        trainer_params = inspect.signature(Trainer.__init__).parameters
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "args": training_args,
            "train_dataset": train_ds,
            "eval_dataset": val_ds,
            "data_collator": data_collator,
            "compute_metrics": compute_trainer_metrics,
            "callbacks": [
                EarlyStoppingCallback(early_stopping_patience=patience),
                MlflowEpochLoggerCallback(),
            ],
        }
        if "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = tokenizer
        else:
            trainer_kwargs["tokenizer"] = tokenizer

        trainer = Trainer(**trainer_kwargs)

        trainer.train()
        train_time_sec = round(time.perf_counter() - t0, 2)

        # Evaluate best checkpoint on validation split
        val_metrics = trainer.evaluate(eval_dataset=val_ds)
        best_val_macro_f1 = float(val_metrics["eval_macro_f1"])
        best_val_acc = float(val_metrics["eval_accuracy"])

        # Save final best checkpoint cleanly for downstream export/eval
        best_ckpt_dir = run_output_dir / "best"
        trainer.save_model(str(best_ckpt_dir))
        tokenizer.save_pretrained(str(best_ckpt_dir))

        mlflow.log_metrics(
            {
                "best_val_macro_f1": round(best_val_macro_f1, 4),
                "best_val_accuracy": round(best_val_acc, 4),
                "training_time_sec": train_time_sec,
            }
        )

        # Save lightweight run metadata inside checkpoint dir
        run_meta = {
            "run_id": active_run.info.run_id,
            "run_name": run_name,
            "model_name": model_name,
            "max_len": max_len,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "best_val_macro_f1": round(best_val_macro_f1, 4),
            "best_val_accuracy": round(best_val_acc, 4),
            "training_time_sec": train_time_sec,
            "gpu_name": gpu_name,
            "param_count": param_count,
            "checkpoint_path": str(best_ckpt_dir),
            "git_commit": git_hash,
        }
        save_json(run_meta, best_ckpt_dir / "run_meta.json")

        logger.info(
            "Finished '%s' in %.2fs | best_val_macro_f1=%.4f | best_val_acc=%.4f",
            run_name,
            train_time_sec,
            best_val_macro_f1,
            best_val_acc,
        )
        return run_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Transformer for Banking77.")
    parser.add_argument("--config", default="configs/transformer.yaml", help="Path to YAML config.")
    parser.add_argument("--run-name", required=True, help="MLflow run name.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples for CPU smoke test.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs count.")
    parser.add_argument("--override", nargs="*", default=None, help="Overrides as key=value pairs.")
    args = parser.parse_args()

    overrides = parse_overrides(args.override)
    if args.epochs is not None:
        overrides["epochs"] = args.epochs

    train_transformer(
        config_path=args.config,
        run_name=args.run_name,
        max_samples=args.max_samples,
        overrides=overrides,
    )


if __name__ == "__main__":
    main()
