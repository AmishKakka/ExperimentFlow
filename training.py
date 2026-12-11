"""Fit the models named by a plan and log each one to MLflow."""

from __future__ import annotations

import io
from typing import Optional

import joblib
import numpy as np
import polars as pl
from sklearn.model_selection import train_test_split

from experiment_tracking import execute_model
from search_policy import config_key

MODEL_MAPS = {
    "regression": (
        "LinearRegression",
        "Ridge",
        "Lasso",
        "RandomForestRegressor",
        "GradientBoostingRegressor",
        "SVR",
    ),
    "classification": (
        "LogisticRegression",
        "RandomForestClassifier",
        "GradientBoostingClassifier",
        "SVC",
        "KNeighborsClassifier",
    ),
    "clustering": (
        "KMeans",
        "DBSCAN",
        "AgglomerativeClustering",
    ),
}


def resolve_target(plan, schema: dict):
    target_col = plan.target_column
    if not target_col and schema.get("target_column") and plan.task_type != "clustering":
        target_cfg = schema.get("target_column")
        target_col = target_cfg[0] if isinstance(target_cfg, list) else target_cfg
    return target_col


def trials_from_plan(plan) -> list[dict]:
    task_type = plan.task_type
    if task_type == "regression":
        suggested = list(plan.suggested_regression_models or [])
        if not suggested:
            print("No regression models specified in plan. Falling back to LinearRegression and RandomForestRegressor.")
            suggested = [
                {"model_name": "LinearRegression", "hyperparameters": {}},
                {"model_name": "RandomForestRegressor", "hyperparameters": {"n_estimators": 50, "max_depth": 10}},
            ]
    elif task_type == "classification":
        suggested = list(plan.suggested_classification_models or [])
        if not suggested:
            print("No classification models specified in plan. Falling back to LogisticRegression and RandomForestClassifier.")
            suggested = [
                {"model_name": "LogisticRegression", "hyperparameters": {}},
                {"model_name": "RandomForestClassifier", "hyperparameters": {"n_estimators": 50}},
            ]
    else:
        suggested = list(plan.suggested_clustering_models or [])
        if not suggested:
            print("No clustering models specified in plan. Falling back to KMeans.")
            suggested = [
                {"model_name": "KMeans", "hyperparameters": {"n_clusters": 3, "random_state": 42}},
            ]
    return [_trial_record(model) for model in suggested]


def _trial_record(model) -> dict:
    if isinstance(model, dict):
        name = model["model_name"]
        params = dict(model.get("hyperparameters") or {})
    else:
        name = model.model_name
        params = dict(model.hyperparameters or {})
    return {
        "model_name": name,
        "hyperparameters": params,
        "config_key": config_key(name, params),
    }


def train_candidates(
    *,
    df_transformed: pl.DataFrame,
    plan,
    target_col,
    test_size: float,
    shared_config: dict,
    only_trials: Optional[list[dict]] = None,
    skip_keys: Optional[set[str]] = None,
    max_new: Optional[int] = None,
    silhouette_sample: int = 10000,
    extra_tags: Optional[dict] = None,
    parallel_workers: int = 1,
) -> dict:
    """Train one wave of models on Modal. Returns how many were launched and their metrics."""
    task_type = plan.task_type
    suggested = trials_from_plan(plan) if only_trials is None else only_trials

    allowed_models = set(MODEL_MAPS.get(task_type, ()))
    skip_keys = skip_keys or set()
    trained = 0

    if task_type in {"regression", "classification"}:
        label = "Regression" if task_type == "regression" else "Classification"
        print(f"\nTraining Suggested {label} Models on Modal...")
        x_train, x_test, y_train, y_test = _supervised_split(df_transformed, target_col, test_size)
        input_frame = x_train
        arrays = {
            "x_train": _as_array(x_train),
            "x_test": _as_array(x_test),
            "y_train": _as_array(y_train),
            "y_test": _as_array(y_test),
        }
    elif task_type == "clustering":
        print("\nTraining Suggested Clustering Models on Modal...")
        features = df_transformed
        if target_col and target_col in features.columns:
            features = features.drop(target_col)
        matrix = features.to_numpy()
        input_frame = matrix
        arrays = {"x_train": matrix, "x_test": None, "y_train": None, "y_test": None}
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    jobs = []
    selected = []
    for trial in suggested:
        if max_new is not None and len(selected) >= max_new:
            break
        model_name = trial["model_name"]
        hyperparameters = dict(trial.get("hyperparameters") or {})
        key = trial.get("config_key") or config_key(model_name, hyperparameters)
        if model_name not in allowed_models:
            print(f"Model '{model_name}' is not in the {task_type} catalog. Skipping.")
            continue
        if key in skip_keys:
            print(f"  ↪ {model_name} already has an MLflow run ({key}). Skipping.")
            continue
        selected.append((model_name, hyperparameters, key))
        jobs.append(
            {
                "task_type": task_type,
                "model_name": model_name,
                "hyperparameters": hyperparameters,
                "silhouette_sample": silhouette_sample,
                **arrays,
            }
        )

    if not jobs:
        return {"trained": 0, "results": []}

    from modal_training import resource_for, run_trials

    total_jobs = len(jobs)
    effective_workers = max(1, min(int(parallel_workers), total_jobs))
    print(f"Submitting {total_jobs} model(s) to Modal ({effective_workers} in parallel)...", flush=True)

    ordered_results: list[Optional[dict]] = [None] * total_jobs
    completed = 0

    def handle_result(index: int, remote: dict) -> None:
        nonlocal trained, completed
        model_name, hyperparameters, key = selected[index]
        completed += 1
        print(
            f"\n[{completed}/{total_jobs}] Received result from Modal: {model_name}",
            flush=True,
        )
        tags = dict(extra_tags or {})
        tags["compute"] = f"modal-{remote.get('resource') or resource_for(model_name)}"
        if not remote.get("ok"):
            print(f"  ❌ Error training {model_name} on Modal: {remote.get('error')}", flush=True)
            outcome = None
        else:
            fitted = joblib.load(io.BytesIO(remote["model_bytes"]))
            outcome = execute_model(
                model_name=model_name,
                hyperparameters=hyperparameters,
                shared_config=shared_config,
                format_success=_success_line(task_type, model_name),
                input_frame=input_frame,
                extra_tags=tags,
                extra_params={"config_key": key, "modal_resource": remote.get("resource")},
                prepared_fit={
                    "model": fitted,
                    "metrics": remote.get("metrics") or {},
                    "elapsed": remote.get("elapsed") or 0,
                    "resource": remote.get("resource"),
                },
            )
        trained += 1
        skip_keys.add(key)
        if outcome is None:
            ordered_results[index] = {
                "model_name": model_name,
                "hyperparameters": hyperparameters,
                "config_key": key,
                "status": "FAILED",
                "metrics": {},
            }
        else:
            ordered_results[index] = {
                "model_name": model_name,
                "hyperparameters": hyperparameters,
                "config_key": key,
                "status": "FINISHED",
                "metrics": outcome["metrics"],
                "run_id": outcome["run_id"],
            }

    run_trials(jobs, parallel_workers=effective_workers, on_result=handle_result)
    results = [item for item in ordered_results if item is not None]
    return {"trained": trained, "results": results}


def _supervised_split(df_transformed, target_col, test_size):
    if not target_col or target_col not in df_transformed.columns:
        raise ValueError(f"Target column '{target_col}' not found in transformed data.")
    features = df_transformed.drop(target_col)
    target = df_transformed[target_col]
    return train_test_split(features, target, test_size=test_size, random_state=42)


def _as_array(frame):
    if hasattr(frame, "to_numpy"):
        return frame.to_numpy()
    return np.asarray(frame)


def _success_line(task_type: str, model_name: str):
    def format_success(metrics):
        if task_type == "regression":
            return f"  ✅ {model_name} | R² Score: {metrics['r2']:7.4f} | MAE: {metrics['mae']:7.4f}"
        if task_type == "classification":
            return (
                f"  ✅ {model_name} | Accuracy: {metrics['accuracy']:7.4f} | "
                f"F1 (weighted): {metrics['f1_weighted']:7.4f}"
            )
        if "silhouette" in metrics:
            return (
                f"  ✅ {model_name} | Silhouette Score: {metrics['silhouette']:7.4f} | "
                f"Clusters: {int(metrics['n_clusters'])} | "
                f"scored rows: {int(metrics.get('silhouette_rows', 0))}"
            )
        return f"  ✅ {model_name} | Fit completed (Clusters formed: {int(metrics['n_clusters'])})"

    return format_success
