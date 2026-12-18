"""Run all Transformer experiment sweeps defined in configs/experiments.yaml sequentially."""

from __future__ import annotations

import argparse

import mlflow

from banking77.config import PROJECT_ROOT, load_yaml
from banking77.train_transformer import train_transformer
from banking77.utils import get_logger

logger = get_logger(__name__)


def run_all_experiments(
    experiments_path: str = "configs/experiments.yaml",
    max_samples: int | None = None,
) -> None:
    """Execute each experiment run sequentially, skipping runs already finished in MLflow."""
    cfg = load_yaml(experiments_path)
    experiment_name = str(cfg.get("experiment_name", "banking77"))
    base_config = str(cfg.get("base_config", "configs/transformer.yaml"))
    runs: list[dict] = cfg.get("runs", [])

    tracking_uri = (PROJECT_ROOT / "mlruns").as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    existing_runs: set[str] = set()
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is not None:
        df = mlflow.search_runs(experiment_ids=[exp.experiment_id], filter_string="attributes.status = 'FINISHED'")
        if not df.empty and "tags.mlflow.runName" in df.columns:
            existing_runs = set(df["tags.mlflow.runName"].dropna().tolist())

    for idx, run_cfg in enumerate(runs, 1):
        run_name = run_cfg["run_name"]
        if run_name in existing_runs:
            logger.info("[%d/%d] Skipping '%s' (already logged in MLflow).", idx, len(runs), run_name)
            continue

        overrides = {k: v for k, v in run_cfg.items() if k != "run_name"}
        overrides["mlflow_experiment"] = experiment_name
        logger.info("[%d/%d] Running experiment '%s'...", idx, len(runs), run_name)
        train_transformer(
            config_path=base_config,
            run_name=run_name,
            max_samples=max_samples,
            overrides=overrides,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential MLflow experiment sweep runner.")
    parser.add_argument("--experiments", default="configs/experiments.yaml", help="Experiments YAML path.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample limit for smoke runs.")
    args = parser.parse_args()
    run_all_experiments(args.experiments, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
