"""Read MLflow runs back as the search loop's memory."""

from __future__ import annotations

import math

import mlflow

from experiment_tracking import configure_mlflow
from search_policy import best_finished, config_key


def load_run_memory(experiment_name: str = "mlops_pipeline") -> list[dict]:
    configure_mlflow(experiment_name=experiment_name, quiet=True)
    frame = mlflow.search_runs(
        experiment_names=[experiment_name],
        max_results=500,
        order_by=["start_time DESC"],
    )
    if frame is None or getattr(frame, "empty", True):
        return []

    runs = []
    for row in frame.to_dict(orient="records"):
        params = {}
        metrics = {}
        for key, value in row.items():
            if not isinstance(key, str) or _missing(value):
                continue
            if key.startswith("params."):
                params[key[len("params."):]] = value
            elif key.startswith("metrics.") and isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[key[len("metrics."):]] = float(value)
        model_name = params.get("model_name")
        hyperparameters = {
            name[3:]: value
            for name, value in params.items()
            if name.startswith("hp.")
        }
        runs.append(
            {
                "run_id": row.get("run_id"),
                "status": row.get("status"),
                "model_name": model_name,
                "task_type": params.get("task_type"),
                "config_key": params.get("config_key")
                or (config_key(model_name, hyperparameters) if model_name else None),
                "hyperparameters": hyperparameters,
                "metrics": metrics,
            }
        )
    return runs


def best_from_memory(runs: list[dict], task_type: str):
    matching = [run for run in runs if not task_type or run.get("task_type") in (None, "", task_type)]
    return best_finished(matching, task_type or _infer_task(matching))


def _infer_task(runs: list[dict]) -> str:
    for run in runs:
        if run.get("task_type"):
            return str(run["task_type"])
    return "regression"


def _missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False
