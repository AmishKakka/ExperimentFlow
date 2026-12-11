"""Unified entrypoint for ExperimentFlow.

Runs the full Planner -> Validator -> Executor baseline on Modal with live CLI
updates, selects the top 2 baseline performers, and tunes their hyperparameters
in a checkpointed LangGraph loop until they improve over the baseline or hit
configured budgets.

    python main.py
    python main.py --approve
    python main.py --reject
    python main.py --status
    python main.py --fresh
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent_memory import best_from_memory, load_run_memory
from agent_workflow import build_search_graph
from data_analysis import (
    Analysis,
    InitialAnalysis,
    _get_genai_client,
    _strip_code_fences,
    get_analysis,
    get_api_key,
    get_concrete_plan,
)
from data_ingestion import get_data_info, load_yaml_file, resolve_user_initial_query
from data_pipeline import transformation_pipeline
from dataset_profile import dataframe_profile
from experiment_tracking import configure_mlflow
from search_policy import (
    PRIMARY_METRIC,
    SearchDecision,
    choose_best,
    filter_new_trials,
    metric_value,
    seen_config_keys,
    top_performers,
)
from token_usage import (
    DEFAULT_MODEL,
    empty_usage,
    extract_genai_usage,
    extract_langchain_usage,
    format_usage_lines,
    merge_usage,
)
from training import MODEL_MAPS, resolve_target, train_candidates, trials_from_plan

STATE_DIR = Path("agent_state")
SUMMARY_PATH = STATE_DIR / "summary.json"
THREAD_PATH = STATE_DIR / "thread_id"
CHECKPOINT_PATH = STATE_DIR / "checkpoints.sqlite"
THREAD_NAME = "experimentflow"


def main():
    parser = argparse.ArgumentParser(description="ExperimentFlow: baseline + LangGraph hyperparameter tuning.")
    parser.add_argument("--approve", action="store_true", help="Approve the paused tuning batch and continue.")
    parser.add_argument("--reject", action="store_true", help="Reject the paused tuning batch and stop.")
    parser.add_argument("--status", action="store_true", help="Show the saved tuning state and return.")
    parser.add_argument("--fresh", action="store_true", help="Start a fresh pipeline run.")
    args = parser.parse_args()
    if args.approve and args.reject:
        raise SystemExit("Pass only one of --approve or --reject.")

    STATE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Data ingestion and configuration
    df, schema, data_config = load_yaml_file(filepath="data.yaml")
    settings = _agent_settings(data_config)
    goal = resolve_user_initial_query(data_config)
    fit_df, fit_note = _fit_frame(df, settings["max_fit_rows"])

    # 2. Full-frame column statistics
    profile = dataframe_profile(df)
    cache: dict = {}

    def recall(state):
        runs = load_run_memory()
        task_type = state.get("task_type") or ""
        mem_best = best_from_memory(runs, task_type)
        current = state.get("best") or state.get("baseline_best")
        best = choose_best(current, [mem_best] if mem_best else [], task_type) if task_type else current
        return {"memory": runs, "best": best}

    def plan(state):
        return _plan_tuning_batch(
            state,
            profile_text=profile["prompt_text"],
            goal=goal,
            batch_size=settings["batch_size"],
        )

    def execute(state):
        return _execute_tuning_batch(
            state,
            cache=cache,
            fit_df=fit_df,
            schema=schema,
            goal=goal,
            settings=settings,
            fit_note=fit_note,
        )

    with SqliteSaver.from_conn_string(str(CHECKPOINT_PATH)) as saver:
        graph = build_search_graph(
            recall_fn=recall,
            plan_fn=plan,
            execute_fn=execute,
            checkpointer=saver,
            summary_path=str(SUMMARY_PATH),
        )

        # Handle status or resuming a paused checkpoint without re-running steps 1-11
        if not args.fresh and THREAD_PATH.exists():
            existing_thread = THREAD_PATH.read_text().strip() or THREAD_NAME
            existing_cfg = {"configurable": {"thread_id": existing_thread}, "recursion_limit": 80}
            snapshot = graph.get_state(existing_cfg)
            if args.status:
                _print_status(snapshot)
                return
            if args.approve or args.reject:
                if not snapshot.next:
                    print("No tuning batch is waiting for approval.")
                    return
                resume = "yes" if args.approve else "no"
                _drive_graph(graph, existing_cfg, Command(resume=resume))
                return
            if snapshot.next:
                print(f"Found paused tuning checkpoint (thread: {existing_thread}).")
                _drive_graph(graph, existing_cfg, None)
                return
        elif args.status:
            print("No search has been started.")
            return
        elif args.approve or args.reject:
            print("No tuning batch is waiting for approval.")
            return

        # Fresh full pipeline execution (Steps 1-14)
        thread_id = _new_thread_id()
        thread_usage = empty_usage()
        df_schema = get_data_info(df)

        print("\n" + "=" * 65)
        print("LLM-POWERED MLOPS PIPELINE (ExperimentFlow)")
        print("=" * 65)
        raw_query = data_config.get("user_initial_query") if isinstance(data_config, dict) else None
        if not isinstance(raw_query, str) or not raw_query.strip():
            print("\n[Step 1] 'user_initial_query' is missing or empty in data.yaml. Using the default query.")
        else:
            print("\n[Step 1] Using user_initial_query from data.yaml.")
        print(goal)

        print("\n[Step 2] Column statistics (polars describe):")
        print(profile["prompt_text"])
        if fit_note:
            print(fit_note)

        # 3. Initial Gemini assessment
        initial_analysis: InitialAnalysis = get_analysis(
            df_head=df.head(5),
            schema=df_schema,
            user_query=goal,
            column_profile=profile["prompt_text"],
            usage_out=thread_usage,
        )

        print("\n" + "-" * 65)
        print("Gemini's Dataset Understanding:")
        print("-" * 65)
        print(f"Overview:\n{initial_analysis.overview}\n")
        print(f"Recommended Task Type : {initial_analysis.task_type.upper()}")
        if initial_analysis.target_column:
            print(f"Recommended Target    : {initial_analysis.target_column}")
        if initial_analysis.candidate_target_columns:
            print(f"Candidate Targets     : {', '.join(initial_analysis.candidate_target_columns)}")
        print(f"\nReasoning & Opportunities:\n{initial_analysis.reasoning}\n")
        if initial_analysis.suggested_models:
            print(f"Candidate Models      : {', '.join(initial_analysis.suggested_models)}")
        print("-" * 65)

        # 4. Interactive CLI input for final concrete plan
        user_final_query = input(
            "\n[Step 4] Enter your final concrete plan / preferences\n"
            "(e.g., confirm or change target, task type, or specific transformers/models;\n"
            " press Enter to proceed with the recommendation): "
        ).strip()

        if not user_final_query:
            user_final_query = (
                f"Proceed with recommended {initial_analysis.task_type} "
                f"targeting {initial_analysis.target_column or 'unsupervised features'}."
            )

        # 5. Concrete execution plan
        print("\n[Step 5] Generating concrete execution plan...")
        concrete_plan: Analysis = get_concrete_plan(
            df_head=df.head(5),
            schema=df_schema,
            initial_query=goal,
            final_query=user_final_query,
            initial_analysis=initial_analysis,
            column_profile=profile["prompt_text"],
            usage_out=thread_usage,
        )

        print("\n" + "-" * 65)
        print(f"Concrete Plan Generated: Task={concrete_plan.task_type.upper()}, Target={concrete_plan.target_column}")
        print(f"Transformations Proposed: {len(concrete_plan.transformations)}")
        for step in concrete_plan.transformations:
            print(f"  • {step.transformer} on {step.columns} (params: {step.parameters})")
        print("-" * 65)

        # 6. Validation & transformation pipeline (cached for tuning iterations)
        target_col = resolve_target(concrete_plan, schema)
        drop_cols = schema.get("drop_columns", [])
        df_transformed, _, validation_report = transformation_pipeline(
            analysis=concrete_plan,
            df=fit_df,
            target_column=target_col,
            drop_columns=drop_cols,
        )
        cache["frame"] = df_transformed
        cache["report"] = validation_report
        cache["target_col"] = target_col
        cache["plan"] = concrete_plan

        # 7. Configure local SQLite MLflow store
        configure_mlflow()

        # 8. Get candidate models from the concrete plan
        task_type = concrete_plan.task_type
        test_size = schema.get("test_split", 0.2)
        baseline_trials = trials_from_plan(concrete_plan)
        shared_config = _shared_config(
            goal=goal,
            final_query=user_final_query,
            plan=concrete_plan,
            target_col=target_col,
            test_size=test_size,
            fit_rows=fit_df.height,
            fit_note=fit_note,
            report=validation_report,
        )

        # 9-11. Run all baseline candidates in parallel on Modal, live-update CLI, evaluate on test set
        print("\n" + "=" * 65)
        print(f"BASELINE TRAINING ({len(baseline_trials)} candidates in parallel on Modal)")
        print("=" * 65)
        baseline_outcome = train_candidates(
            df_transformed=df_transformed,
            plan=concrete_plan,
            target_col=target_col,
            test_size=test_size,
            shared_config=shared_config,
            only_trials=baseline_trials,
            silhouette_sample=settings["silhouette_sample"],
            extra_tags={"phase": "baseline"},
            parallel_workers=max(settings["parallel_workers"], len(baseline_trials)),
        )
        baseline_results = [{**item, "phase": "baseline"} for item in baseline_outcome["results"]]
        baseline_best = choose_best(None, baseline_results, task_type)
        top2 = top_performers(baseline_results, task_type, k=2)

        _print_baseline_summary(baseline_results, top2, task_type)

        if not top2 or baseline_best is None:
            print("\nNo scored baseline models completed; skipping hyperparameter tuning.")
            _print_token_usage_block(thread_usage, thread_id=thread_id)
            return

        # 12-14. LangGraph hyperparameter tuning loop for top 2 performers
        print("\n" + "=" * 65)
        print(
            "HYPERPARAMETER TUNING LOOP (LangGraph) — Top Performers: "
            + ", ".join(item["model_name"] for item in top2)
        )
        print("=" * 65)

        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}
        initial_state = _initial_state(
            settings=settings,
            plan=concrete_plan,
            baseline_best=baseline_best,
            top_models=[item["model_name"] for item in top2],
            rationale=user_final_query,
            thread_results=baseline_results,
            token_usage=thread_usage,
        )
        _drive_graph(graph, config, initial_state)
        print("\nEach model run, its configuration, and the fitted model is in ./mlruns (mlflow.db and artifacts/).")


def _drive_graph(graph, config: dict, payload) -> None:
    """Invoke or resume the LangGraph tuning loop, handling interactive approval."""
    if payload is not None:
        graph.invoke(payload, config)

    while True:
        snapshot = graph.get_state(config)
        if not snapshot.next:
            thread_id = (config.get("configurable") or {}).get("thread_id")
            _print_final_summary(snapshot.values or {}, thread_id=thread_id)
            return

        interactive = sys.stdin.isatty()
        _print_pause(snapshot, show_cli_hint=not interactive)
        if not interactive:
            return

        answer = input("\nApprove this tuning batch? [y/n/q (q=pause & exit)]: ").strip().lower()
        if answer in {"y", "yes", "approve"}:
            graph.invoke(Command(resume="yes"), config)
        elif answer in {"n", "no", "reject"}:
            graph.invoke(Command(resume="no"), config)
        else:
            print("Paused. Resume later with: python main.py --approve (or --reject)")
            return


def _plan_tuning_batch(state, *, profile_text: str, goal: str, batch_size: int) -> dict:
    memory = state.get("memory") or []
    task_type = state.get("task_type") or "regression"
    top_models = list(state.get("top_models") or [])
    allowed_catalog = set(MODEL_MAPS.get(task_type, {}))
    allowed = [name for name in top_models if name in allowed_catalog] or list(allowed_catalog)

    decision, call_usage = _propose_next(state, profile_text, goal, allowed)
    updated_usage = merge_usage(state.get("token_usage"), call_usage)
    proposed = [
        trial.model_dump()
        for trial in decision.trials
        if trial.model_name in allowed
    ]
    fresh = filter_new_trials(proposed, memory)[:batch_size]
    if decision.stop or not fresh:
        return {
            "pending_trials": [],
            "stop_requested": True,
            "agent_stop_reason": decision.stop_reason or decision.rationale or "No new hyperparameter configurations to try.",
            "rationale": decision.rationale,
            "token_usage": updated_usage,
        }
    return {
        "pending_trials": fresh,
        "stop_requested": False,
        "agent_stop_reason": "",
        "rationale": decision.rationale,
        "token_usage": updated_usage,
    }


def _propose_next(state, profile_text: str, goal: str, allowed_models: list[str]) -> tuple[SearchDecision, dict]:
    """Ask the LangChain agent for the next hyperparameter batch. Fall back to structured Gemini output."""
    task_type = state.get("task_type") or "regression"
    allowed_str = ", ".join(allowed_models)
    message = (
        f"Goal: {goal}\n"
        f"Task: {task_type}\n"
        f"Top baseline performers to tune (ONLY use these models): {allowed_str}\n"
        f"Baseline best: {json.dumps(state.get('baseline_best'), default=str)}\n"
        f"Best so far: {json.dumps(state.get('best'), default=str)}\n"
        f"Tuning models already trained: {state.get('models_trained', 0)}\n"
        f"Propose at most {state.get('batch_size', 2)} new hyperparameter trials across the top models ({allowed_str}). "
        "Do not repeat any configuration already in memory. "
        "Tune hyperparameters meaningfully to beat the baseline score. "
        "Set stop=true only when further trials are unlikely to improve over the baseline."
    )
    try:
        return _propose_with_langchain(profile_text, state.get("memory") or [], message, task_type, allowed_models)
    except Exception as exc:
        print(f"[search] LangChain agent failed ({exc}). Using structured Gemini output.")
        return _propose_with_genai(profile_text, state.get("memory") or [], message)


def _propose_with_langchain(profile_text, memory, message, task_type, allowed_models: list[str]) -> tuple[SearchDecision, dict]:
    from langchain.agents import create_agent
    from langchain_core.tools import tool
    from langchain_google_genai import ChatGoogleGenerativeAI

    @tool
    def column_profile() -> str:
        """Return polars describe() statistics and n_unique for every column."""
        return profile_text

    @tool
    def past_runs() -> str:
        """Return MLflow runs already tried, including status, hyperparameters, and metrics."""
        return json.dumps(memory, default=str)

    chat = ChatGoogleGenerativeAI(
        model=DEFAULT_MODEL,
        api_key=get_api_key(),
    )
    agent = create_agent(
        model=chat,
        tools=[column_profile, past_runs],
        system_prompt=(
            "You tune hyperparameters for the top baseline performers in an ExperimentFlow run. "
            "Call column_profile and past_runs before you answer. "
            f"Only use these {task_type} model names: {', '.join(allowed_models)}. "
            "The validator and the executor are not yours to rewrite. "
            "Preprocessing stays fixed. You only choose the next hyperparameter configurations."
        ),
        response_format=SearchDecision,
    )
    result = agent.invoke({"messages": [("user", message)]})
    usage = extract_langchain_usage(result, model=DEFAULT_MODEL)
    decision = result.get("structured_response")
    if isinstance(decision, SearchDecision):
        return decision, usage
    return SearchDecision.model_validate(decision), usage


def _propose_with_genai(profile_text, memory, message) -> tuple[SearchDecision, dict]:
    client = _get_genai_client()
    prompt = (
        f"{message}\n\nCOLUMN STATISTICS:\n{profile_text}\n\n"
        f"MLFLOW MEMORY:\n{json.dumps(memory, default=str)[:8000]}"
    )
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_json_schema": SearchDecision.model_json_schema(),
        },
    )
    if not response.text:
        raise ValueError("Gemini returned an empty search decision.")
    usage = extract_genai_usage(response, model=DEFAULT_MODEL)
    return SearchDecision.model_validate_json(_strip_code_fences(response.text)), usage


def _execute_tuning_batch(state, *, cache, fit_df, schema, goal, settings, fit_note):
    plan = Analysis.model_validate(state["validated_plan"])
    if "frame" not in cache:
        target_col = resolve_target(plan, schema)
        transformed, _preprocessor, report = transformation_pipeline(
            analysis=plan,
            df=fit_df,
            target_column=target_col,
            drop_columns=schema.get("drop_columns", []),
        )
        cache["frame"] = transformed
        cache["report"] = report
        cache["target_col"] = target_col
        cache["plan"] = plan
    plan = cache["plan"]
    report = cache["report"]
    pending_trials = state.get("pending_trials") or []
    test_size = schema.get("test_split", 0.2)
    shared_config = _shared_config(
        goal=goal,
        final_query=state.get("rationale") or goal,
        plan=plan,
        target_col=cache["target_col"],
        test_size=test_size,
        fit_rows=fit_df.height,
        fit_note=fit_note,
        report=report,
    )
    return train_candidates(
        df_transformed=cache["frame"],
        plan=plan,
        target_col=cache["target_col"],
        test_size=test_size,
        shared_config=shared_config,
        only_trials=pending_trials,
        skip_keys=seen_config_keys(state.get("memory") or []),
        max_new=settings["batch_size"],
        silhouette_sample=settings["silhouette_sample"],
        extra_tags={
            "phase": "tuning",
            "search": "langgraph-tuning",
            "search_iteration": str(state.get("iteration", 0)),
        },
        parallel_workers=max(settings["parallel_workers"], len(pending_trials)),
    )


def _shared_config(
    *,
    goal: str,
    final_query: str,
    plan: Analysis,
    target_col,
    test_size: float,
    fit_rows: int,
    fit_note: str,
    report,
) -> dict:
    return {
        "user_initial_query": goal,
        "user_final_query": final_query,
        "task_type": plan.task_type,
        "target_column": target_col,
        "test_size": test_size,
        "random_state": 42,
        "fit_rows": fit_rows,
        "fit_note": fit_note,
        "transformations": [step.model_dump() for step in (plan.transformations or [])],
        "validator_corrections": list(report.corrections),
        "validator_warnings": list(report.warnings),
    }


def _initial_state(
    *,
    settings: dict,
    plan: Analysis,
    baseline_best: dict,
    top_models: list[str],
    rationale: str,
    thread_results: list[dict],
    token_usage: dict,
) -> dict:
    return {
        "task_type": plan.task_type,
        "iteration": 0,
        "max_iterations": settings["max_iterations"],
        "max_models": settings["max_models"],
        "batch_size": settings["batch_size"],
        "min_delta": settings["min_delta"],
        "target_metric": settings["target_metric"],
        "models_trained": 0,
        "require_approval": settings["require_approval"],
        "memory": [],
        "baseline_best": baseline_best,
        "top_models": top_models,
        "best": baseline_best,
        "previous_best": baseline_best,
        "pending_trials": [],
        "rationale": rationale,
        "stop_requested": False,
        "agent_stop_reason": "",
        "approved": False,
        "last_results": [],
        "thread_results": list(thread_results),
        "token_usage": dict(token_usage),
        "decision": "",
        "stop_reason": "",
        "validated_plan": plan.model_dump(),
    }


def _agent_settings(data_config: dict) -> dict:
    raw = data_config.get("agent") or {}
    target = raw.get("target_metric")
    return {
        "max_iterations": int(raw.get("max_iterations", 3)),
        "max_models": int(raw.get("max_models", 6)),
        "batch_size": int(raw.get("batch_size", 2)),
        "min_delta": float(raw.get("min_delta", 0.005)),
        "require_approval": bool(raw.get("require_approval", True)),
        "parallel_workers": int(raw.get("parallel_workers", 2)),
        "max_fit_rows": int(raw.get("max_fit_rows", 100000)),
        "silhouette_sample": int(raw.get("silhouette_sample", 10000)),
        "target_metric": None if target in (None, "") else float(target),
    }


def _fit_frame(df, max_fit_rows: int):
    if max_fit_rows and df.height > max_fit_rows:
        note = (
            f"Column statistics use all {df.height} rows. "
            f"Model training fits a sample of {max_fit_rows} rows."
        )
        return df.sample(n=max_fit_rows, seed=42), note
    return df, ""


def _new_thread_id() -> str:
    thread_id = f"{THREAD_NAME}-{int(time.time())}"
    THREAD_PATH.write_text(thread_id)
    return thread_id


def _print_baseline_summary(results: list[dict], top2: list[dict], task_type: str) -> None:
    metric_name = PRIMARY_METRIC.get(task_type, "r2")
    print("\n" + "-" * 65)
    print(f"BASELINE RESULTS (primary metric: {metric_name})")
    print("-" * 65)
    for item in results:
        score = metric_value(item, task_type)
        score_str = f"{score:.4f}" if score is not None else "n/a"
        print(
            f"  • {item['model_name']:<26} | status={item['status']:<8} | "
            f"{metric_name}={score_str}"
        )
    if top2:
        print("\nTop performers selected for hyperparameter tuning:")
        for rank, item in enumerate(top2, start=1):
            score = metric_value(item, task_type)
            print(f"  {rank}. {item['model_name']} ({metric_name}={score:.4f})")
    print("-" * 65)


def _print_final_summary(values: dict, thread_id: str | None = None) -> None:
    task_type = values.get("task_type") or "regression"
    metric_name = PRIMARY_METRIC.get(task_type, "r2")
    baseline_best = values.get("baseline_best")
    thread_results = values.get("thread_results") or []
    ranked = sorted(
        [
            item for item in thread_results
            if item.get("status") in (None, "FINISHED") and metric_value(item, task_type) is not None
        ],
        key=lambda item: metric_value(item, task_type) or float("-inf"),
        reverse=True,
    )

    print("\n" + "=" * 65)
    print("FINAL EXPERIMENT SUMMARY")
    print("=" * 65)
    print(f"Outcome       : {values.get('stop_reason') or values.get('decision')}")
    if baseline_best and metric_value(baseline_best, task_type) is not None:
        base_score = metric_value(baseline_best, task_type)
        print(f"Baseline Best : {baseline_best.get('model_name')} ({metric_name}={base_score:.4f})")

    if ranked:
        print(f"\nTop Performers After Hyperparameter Tuning (metric: {metric_name}):")
        for rank, item in enumerate(ranked[:5], start=1):
            score = metric_value(item, task_type)
            phase = item.get("phase") or "run"
            run_id = item.get("run_id") or "-"
            hp = item.get("hyperparameters") or {}
            print(
                f"  {rank}. {item['model_name']:<26} | {metric_name}={score:.4f} | "
                f"phase={phase:<8} | run={run_id[:8]} | hp={hp}"
            )

    _print_token_usage_block(values.get("token_usage"), thread_id=thread_id)
    print("=" * 65)


def _print_token_usage_block(usage: dict | None, thread_id: str | None = None) -> None:
    print("\nToken Usage & Cost (this experiment thread):")
    for line in format_usage_lines(usage, thread_id=thread_id):
        print(line)


def _print_pause(snapshot, *, show_cli_hint: bool = True) -> None:
    print("\nTuning is paused for approval.")
    interrupts = getattr(snapshot, "interrupts", ()) or ()
    for item in interrupts:
        value = getattr(item, "value", item)
        print(json.dumps(value, indent=2, default=str))
    if show_cli_hint:
        print("Continue with: python main.py --approve")
        print("Stop with:     python main.py --reject")


def _print_status(snapshot) -> None:
    if SUMMARY_PATH.exists():
        print(SUMMARY_PATH.read_text())
    if snapshot.next:
        print(f"Waiting at: {snapshot.next}")
        _print_pause(snapshot)
    elif snapshot.values:
        print(snapshot.values.get("decision"), snapshot.values.get("stop_reason"))
    else:
        print("No search has been started.")


if __name__ == "__main__":
    main()