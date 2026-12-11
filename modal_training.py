"""Fit ExperimentFlow candidates on Modal.

Two functions, no web endpoints. Linear models and the smaller clusterers use
CPU. Forests, boosting, SVM, and agglomerative clustering use one T4.
scikit-learn itself computes on CPU; the T4 container is the larger machine
for the slow fits. Containers scale to zero when the call finishes.
"""

from __future__ import annotations

import io
import time

import modal

app = modal.App("experimentflow")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy==2.5.5",
        "scikit-learn==1.9.1",
        "joblib==1.6.0",
    )
)

# Keep the spend bounded: at most two CPU containers and one T4, and shut them
# down shortly after the batch. A fit that runs past the timeout is killed.
_CPU = dict(
    image=image,
    cpu=2.0,
    memory=4096,
    timeout=900,
    max_containers=2,
    scaledown_window=15,
)
_GPU = dict(
    image=image,
    gpu="T4",
    cpu=2.0,
    memory=8192,
    timeout=900,
    max_containers=1,
    scaledown_window=10,
)

GPU_MODELS = {
    "RandomForestRegressor",
    "RandomForestClassifier",
    "GradientBoostingRegressor",
    "GradientBoostingClassifier",
    "SVC",
    "SVR",
    "AgglomerativeClustering",
}


def resource_for(model_name: str) -> str:
    return "gpu" if model_name in GPU_MODELS else "cpu"


def _fit(payload: dict, resource: str) -> dict:
    import inspect

    import joblib
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        mean_absolute_error,
        r2_score,
        silhouette_score,
    )
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC, SVR

    models = {
        "LinearRegression": LinearRegression,
        "Ridge": Ridge,
        "Lasso": Lasso,
        "RandomForestRegressor": RandomForestRegressor,
        "GradientBoostingRegressor": GradientBoostingRegressor,
        "SVR": SVR,
        "LogisticRegression": LogisticRegression,
        "RandomForestClassifier": RandomForestClassifier,
        "GradientBoostingClassifier": GradientBoostingClassifier,
        "SVC": SVC,
        "KNeighborsClassifier": KNeighborsClassifier,
        "KMeans": KMeans,
        "DBSCAN": DBSCAN,
        "AgglomerativeClustering": AgglomerativeClustering,
    }
    model_name = payload["model_name"]
    model_cls = models.get(model_name)
    if model_cls is None:
        return {"ok": False, "error": f"Unknown model {model_name}", "resource": resource}

    params = dict(payload.get("hyperparameters") or {})
    if "verbose" not in params and model_name in {
        "RandomForestRegressor",
        "RandomForestClassifier",
        "GradientBoostingRegressor",
        "GradientBoostingClassifier",
        "SVC",
        "SVR",
        "KMeans",
    }:
        try:
            verbose_param = inspect.signature(model_cls.__init__).parameters.get("verbose")
        except (TypeError, ValueError):
            verbose_param = None
        if verbose_param is not None:
            params["verbose"] = True if isinstance(verbose_param.default, bool) else 1

    label = f"{model_name} [{resource}]"
    print(f"\n  ▶ Training {label} on Modal", flush=True)
    started = time.perf_counter()
    try:
        model = model_cls(**params)
        task_type = payload["task_type"]
        x_train = payload["x_train"]
        if task_type == "regression":
            model.fit(x_train, payload["y_train"])
            predictions = model.predict(payload["x_test"])
            metrics = {
                "r2": float(r2_score(payload["y_test"], predictions)),
                "mae": float(mean_absolute_error(payload["y_test"], predictions)),
            }
        elif task_type == "classification":
            model.fit(x_train, payload["y_train"])
            predictions = model.predict(payload["x_test"])
            metrics = {
                "accuracy": float(accuracy_score(payload["y_test"], predictions)),
                "f1_weighted": float(f1_score(payload["y_test"], predictions, average="weighted")),
            }
        elif task_type == "clustering":
            labels = model.fit_predict(x_train)
            found = set(labels) - {-1}
            metrics = {"n_clusters": int(len(found))}
            if len(found) > 1:
                score, used = _silhouette(np, silhouette_score, x_train, labels, int(payload["silhouette_sample"]))
                if score is not None:
                    metrics["silhouette"] = score
                    metrics["silhouette_rows"] = used
        else:
            return {"ok": False, "error": f"Unsupported task {task_type}", "resource": resource}

        if "verbose" not in (payload.get("hyperparameters") or {}):
            current = getattr(model, "verbose", None)
            if current not in (None, 0, False):
                restored = False if isinstance(current, bool) else 0
                try:
                    model.set_params(verbose=restored)
                except Exception:
                    try:
                        model.verbose = restored
                    except Exception:
                        pass
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        elapsed = time.perf_counter() - started
        print(f"    [progress] {label} | elapsed {elapsed:6.1f}s | status=complete", flush=True)
        return {
            "ok": True,
            "metrics": metrics,
            "elapsed": round(elapsed, 4),
            "model_bytes": buffer.getvalue(),
            "resource": resource,
        }
    except Exception as exc:
        elapsed = time.perf_counter() - started
        print(f"    [progress] {label} | elapsed {elapsed:6.1f}s | status=failed", flush=True)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "resource": resource}


def _silhouette(np, silhouette_score, matrix, labels, sample_size: int):
    count = len(labels)
    if count > sample_size:
        rng = np.random.default_rng(42)
        index = rng.choice(count, size=sample_size, replace=False)
        sample_labels = labels[index]
        if len(set(sample_labels) - {-1}) < 2:
            return None, sample_size
        return float(silhouette_score(matrix[index], sample_labels)), sample_size
    return float(silhouette_score(matrix, labels)), count


@app.function(**_CPU)
def fit_trial_cpu(payload: dict) -> dict:
    return _fit(payload, "cpu")


@app.function(**_GPU)
def fit_trial_gpu(payload: dict) -> dict:
    return _fit(payload, "gpu")


def run_trials(jobs: list[dict], parallel_workers: int = 1, on_result=None) -> list[dict]:
    """Fit every job on Modal. At most `parallel_workers` calls are in flight.

    When `on_result` is provided, it is called as `on_result(index, result)` on
    the main thread as soon as each remote job finishes.
    """
    with modal.enable_output():
        with app.run():
            if parallel_workers <= 1 or len(jobs) <= 1:
                results = []
                for index, job in enumerate(jobs):
                    result = _invoke(job)
                    results.append(result)
                    if on_result is not None:
                        on_result(index, result)
                return results

            results: list[dict | None] = [None] * len(jobs)
            pending: list[tuple[int, object]] = []
            cursor = 0

            def launch() -> None:
                nonlocal cursor
                while cursor < len(jobs) and len(pending) < parallel_workers:
                    pending.append((cursor, _invoke(jobs[cursor], spawn=True)))
                    cursor += 1

            launch()
            while pending:
                completed_any = False
                remaining = []
                for index, handle in pending:
                    try:
                        result = handle.get(timeout=0.2)
                    except TimeoutError:
                        remaining.append((index, handle))
                        continue
                    results[index] = result
                    completed_any = True
                    if on_result is not None:
                        on_result(index, result)
                pending = remaining
                if completed_any:
                    launch()
            return results


def _invoke(job: dict, spawn: bool = False):
    function = fit_trial_gpu if resource_for(job["model_name"]) == "gpu" else fit_trial_cpu
    if spawn:
        return function.spawn(job)
    return function.remote(job)
