"""LangGraph control loop around the existing planner, validator, and executor.

The graph does not fit models itself. ``plan_fn`` proposes a batch, ``execute_fn``
trains it, and ``recall_fn`` reloads MLflow. Hard budgets live in ``decide_next``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from search_policy import decide_next


class SearchState(TypedDict, total=False):
    task_type: str
    iteration: int
    max_iterations: int
    max_models: int
    batch_size: int
    min_delta: float
    target_metric: Optional[float]
    models_trained: int
    require_approval: bool
    memory: list
    baseline_best: Optional[dict]
    top_models: list
    best: Optional[dict]
    previous_best: Optional[dict]
    pending_trials: list
    rationale: str
    stop_requested: bool
    agent_stop_reason: str
    approved: bool
    last_results: list
    thread_results: list
    token_usage: dict
    decision: str
    stop_reason: str
    validated_plan: Optional[dict]


def build_search_graph(
    *,
    recall_fn: Callable,
    plan_fn: Callable,
    execute_fn: Callable,
    checkpointer=None,
    summary_path: Optional[str] = None,
):
    def recall_node(state: SearchState) -> dict:
        update = recall_fn(state)
        print(
            f"\n[search] memory: {len(update.get('memory') or state.get('memory') or [])} "
            f"MLflow runs"
        )
        return update

    def plan_node(state: SearchState) -> dict:
        update = dict(plan_fn(state) or {})
        trials = update.get("pending_trials") or []
        print(f"[search] batch {state.get('iteration', 0) + 1}: {len(trials)} trial(s)")
        if update.get("rationale"):
            print(f"[search] {update['rationale']}")
        if update.get("stop_requested") or not trials:
            reason = (
                update.get("agent_stop_reason")
                or update.get("rationale")
                or "No new trials to run."
            )
            update["decision"] = "stop"
            update["stop_reason"] = reason
            update["stop_requested"] = True
            update["pending_trials"] = []
            _record_stop(summary_path, state, update, reason)
        return update

    def gate_node(state: SearchState) -> dict:
        if not state.get("require_approval"):
            return {"approved": True}
        if state.get("iteration", 0) == 0 and not state.get("baseline_best"):
            return {"approved": True}
        answer = interrupt(
            {
                "question": "Approve the next hyperparameter tuning batch?",
                "rationale": state.get("rationale"),
                "top_models": state.get("top_models") or [],
                "trials": state.get("pending_trials") or [],
                "baseline_best": state.get("baseline_best"),
                "best": state.get("best"),
                "models_trained": state.get("models_trained", 0),
            }
        )
        approved = str(answer).strip().lower() in {"y", "yes", "approve"}
        if approved:
            return {"approved": True}
        print("[search] batch rejected.")
        reason = "The next batch was rejected."
        update = {"approved": False, "decision": "stop", "stop_reason": reason}
        _record_stop(summary_path, state, update, reason)
        return update

    def execute_node(state: SearchState) -> dict:
        outcome = execute_fn(state)
        trained = int(outcome.get("trained") or 0)
        batch_results = outcome.get("results") or []
        tagged_results = [{**item, "phase": item.get("phase") or "tuned"} for item in batch_results]
        print(f"[search] finished {trained} model(s) in this batch")
        return {
            "previous_best": state.get("best"),
            "last_results": batch_results,
            "thread_results": list(state.get("thread_results") or []) + tagged_results,
            "models_trained": int(state.get("models_trained") or 0) + trained,
            "iteration": int(state.get("iteration") or 0) + 1,
        }

    def decide_node(state: SearchState) -> dict:
        outcome = decide_next(
            iteration=int(state.get("iteration") or 0),
            models_trained=int(state.get("models_trained") or 0),
            max_iterations=int(state.get("max_iterations") or 1),
            max_models=int(state.get("max_models") or 1),
            min_delta=float(state.get("min_delta") or 0.0),
            task_type=state.get("task_type") or "regression",
            previous_best=state.get("previous_best"),
            last_results=state.get("last_results") or [],
            stop_requested=bool(state.get("stop_requested")),
            agent_stop_reason=state.get("agent_stop_reason") or "",
            target_metric=state.get("target_metric"),
            baseline_best=state.get("baseline_best"),
        )
        print(f"[search] {outcome['decision']}: {outcome['stop_reason']}")
        if summary_path:
            _write_summary(summary_path, state, outcome)
        return {
            "decision": outcome["decision"],
            "stop_reason": outcome["stop_reason"],
            "best": outcome.get("best") or state.get("best"),
            "stop_requested": False,
        }

    graph = StateGraph(SearchState)
    graph.add_node("recall", recall_node)
    graph.add_node("plan", plan_node)
    graph.add_node("gate", gate_node)
    graph.add_node("execute", execute_node)
    graph.add_node("decide", decide_node)
    graph.add_edge(START, "recall")
    graph.add_edge("recall", "plan")
    graph.add_conditional_edges("plan", _after_plan, {"gate": "gate", "end": END})
    graph.add_conditional_edges("gate", _after_gate, {"execute": "execute", "end": END})
    graph.add_edge("execute", "decide")
    graph.add_conditional_edges("decide", _after_decide, {"recall": "recall", "end": END})
    return graph.compile(checkpointer=checkpointer)


def _after_plan(state: SearchState) -> str:
    if state.get("stop_requested") or not state.get("pending_trials"):
        return "end"
    return "gate"


def _after_gate(state: SearchState) -> str:
    if state.get("approved"):
        return "execute"
    return "end"


def _after_decide(state: SearchState) -> str:
    if state.get("decision") == "continue":
        return "recall"
    return "end"


def _record_stop(summary_path: Optional[str], state: SearchState, update: dict, reason: str) -> None:
    if not summary_path:
        return
    merged = {**state, **update}
    _write_summary(
        summary_path,
        merged,
        {"decision": "stop", "stop_reason": reason, "best": merged.get("best")},
    )


def _write_summary(path: str, state: SearchState, outcome: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "decision": outcome["decision"],
        "stop_reason": outcome["stop_reason"],
        "iteration": state.get("iteration"),
        "models_trained": state.get("models_trained"),
        "task_type": state.get("task_type"),
        "top_models": state.get("top_models") or [],
        "baseline_best": state.get("baseline_best"),
        "best": outcome.get("best") or state.get("best"),
        "last_results": state.get("last_results") or [],
        "token_usage": state.get("token_usage") or {},
        "rationale": state.get("rationale"),
    }
    destination.write_text(json.dumps(payload, indent=2, default=str))
