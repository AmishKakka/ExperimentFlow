"""Stopping rules and trial identity for the search loop.

These functions do not train models and do not call an LLM.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

from pydantic import BaseModel, Field


PRIMARY_METRIC = {
    "regression": "r2",
    "classification": "f1_weighted",
    "clustering": "silhouette",
}


class TrialSpec(BaseModel):
    model_name: str
    hyperparameters: dict[str, Any] = Field(default_factory=dict)


class SearchDecision(BaseModel):
    """Structured decision returned by the search agent."""

    stop: bool = False
    stop_reason: str = ""
    rationale: str = ""
    trials: list[TrialSpec] = Field(default_factory=list)


def normalize_hyperparameters(hyperparameters: Optional[dict]) -> dict:
    normalized = {}
    for key, value in sorted((hyperparameters or {}).items(), key=lambda item: str(item[0])):
        normalized[str(key)] = _normalize_value(value)
    return normalized


def _normalize_value(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
            return int(text)
        try:
            number = float(text)
        except ValueError:
            return text
        if "." in text or "e" in text.lower():
            return number
        return text
    if isinstance(value, dict):
        return normalize_hyperparameters(value)
    return str(value)


def config_key(model_name: str, hyperparameters: Optional[dict]) -> str:
    payload = {
        "model_name": model_name,
        "hyperparameters": normalize_hyperparameters(hyperparameters),
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    if len(text) <= 480:
        return text
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    return f"{model_name}:{digest}"


def seen_config_keys(runs: list[dict]) -> set[str]:
    """Configs that should not be launched again."""
    keys = set()
    for run in runs or []:
        status = str(run.get("status") or "")
        if status not in {"FINISHED", "FAILED", "RUNNING"}:
            continue
        if run.get("config_key"):
            keys.add(str(run["config_key"]))
            continue
        model_name = run.get("model_name")
        if not model_name:
            continue
        keys.add(config_key(model_name, run.get("hyperparameters") or {}))
    return keys


def filter_new_trials(trials: list[dict], runs: list[dict]) -> list[dict]:
    seen = seen_config_keys(runs)
    fresh = []
    for trial in trials or []:
        name = trial.get("model_name")
        if not name:
            continue
        key = config_key(name, trial.get("hyperparameters") or {})
        if key in seen:
            continue
        seen.add(key)
        fresh.append(
            {
                "model_name": name,
                "hyperparameters": normalize_hyperparameters(trial.get("hyperparameters") or {}),
                "config_key": key,
            }
        )
    return fresh


def metric_value(record: Optional[dict], task_type: str) -> Optional[float]:
    if not record:
        return None
    name = PRIMARY_METRIC.get(task_type, "r2")
    metrics = record.get("metrics") or {}
    value = metrics.get(name)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def best_finished(runs: list[dict], task_type: str) -> Optional[dict]:
    finished = [
        run for run in runs or []
        if run.get("status") in (None, "FINISHED") and metric_value(run, task_type) is not None
    ]
    return choose_best(None, finished, task_type)


def choose_best(current: Optional[dict], results: list[dict], task_type: str) -> Optional[dict]:
    pool = []
    if current and metric_value(current, task_type) is not None:
        pool.append(current)
    for result in results or []:
        if metric_value(result, task_type) is not None:
            pool.append(result)
    if not pool:
        return current

    def score(item: dict) -> float:
        value = metric_value(item, task_type)
        return value if value is not None else float("-inf")

    return max(pool, key=score)


def top_performers(results: list[dict], task_type: str, k: int = 2) -> list[dict]:
    """Return the top ``k`` distinct model families ranked by primary metric."""
    best_by_model: dict[str, dict] = {}
    for result in results or []:
        if result.get("status") not in (None, "FINISHED"):
            continue
        score = metric_value(result, task_type)
        model_name = result.get("model_name")
        if score is None or not model_name:
            continue
        existing = best_by_model.get(model_name)
        if existing is None or score > (metric_value(existing, task_type) or float("-inf")):
            best_by_model[model_name] = result
    ranked = sorted(
        best_by_model.values(),
        key=lambda item: metric_value(item, task_type) or float("-inf"),
        reverse=True,
    )
    return ranked[:k]


def batch_improved(previous_best: Optional[dict], last_results: list[dict], task_type: str, min_delta: float) -> bool:
    """True when this batch beat the previous best by at least ``min_delta``."""
    previous = metric_value(previous_best, task_type)
    if previous is None:
        return True
    scores = [metric_value(result, task_type) for result in last_results or []]
    scores = [score for score in scores if score is not None]
    if not scores:
        return False
    return (max(scores) - previous) >= min_delta


def decide_next(
    *,
    iteration: int,
    models_trained: int,
    max_iterations: int,
    max_models: int,
    min_delta: float,
    task_type: str,
    previous_best: Optional[dict],
    last_results: list[dict],
    stop_requested: bool,
    agent_stop_reason: str,
    target_metric: Optional[float] = None,
    baseline_best: Optional[dict] = None,
) -> dict:
    """Hard stop conditions. The agent cannot override the budget.

    When ``baseline_best`` is set (hyperparameter tuning mode), the loop keeps
    trying new configurations until a batch beats ``baseline_best`` by at least
    ``min_delta`` or a hard budget/stop condition is reached.
    """
    best_now = choose_best(choose_best(baseline_best, [previous_best] if previous_best else [], task_type), last_results, task_type)
    score = metric_value(best_now, task_type)
    metric_name = PRIMARY_METRIC.get(task_type, "r2")

    if baseline_best is not None and metric_value(baseline_best, task_type) is not None:
        baseline_score = metric_value(baseline_best, task_type)
        if batch_improved(baseline_best, last_results, task_type, min_delta):
            new_score = score if score is not None else baseline_score
            reason = (
                f"Tuning improved over baseline {metric_name} "
                f"({baseline_score:.4f} -> {new_score:.4f}, delta >= {min_delta})."
            )
            return {"decision": "stop", "stop_reason": reason, "best": best_now}

    if models_trained >= max_models:
        reason = f"Trained {models_trained} models, which meets the max_models budget."
        decision = "stop"
    elif iteration >= max_iterations:
        reason = f"Completed {iteration} batches, which meets the max_iterations budget."
        decision = "stop"
    elif target_metric is not None and score is not None and score >= target_metric:
        reason = f"Best {metric_name} reached {score:.4f}."
        decision = "stop"
    elif stop_requested:
        reason = agent_stop_reason or "The search agent requested a stop."
        decision = "stop"
    elif baseline_best is not None:
        reason = "No improvement over baseline yet; budget remains to continue tuning."
        decision = "continue"
    elif iteration > 0 and not batch_improved(previous_best, last_results, task_type, min_delta):
        reason = "The latest batch did not improve the best score by the minimum delta."
        decision = "stop"
    else:
        reason = "Budget remains and the latest batch is still worth continuing."
        decision = "continue"
    return {"decision": decision, "stop_reason": reason, "best": best_now}
