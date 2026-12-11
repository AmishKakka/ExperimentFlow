import json
import tempfile
import unittest
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent_workflow import build_search_graph
from modal_training import _silhouette
from sklearn.metrics import silhouette_score
import numpy as np


def _state(**overrides):
    state = {
        "task_type": "regression",
        "iteration": 0,
        "max_iterations": 4,
        "max_models": 6,
        "batch_size": 1,
        "min_delta": 0.005,
        "models_trained": 0,
        "require_approval": True,
        "memory": [],
        "best": None,
        "stop_requested": False,
    }
    state.update(overrides)
    return state


class GraphTests(unittest.TestCase):
    def _graph(self, plan, execute, summary):
        return build_search_graph(
            recall_fn=lambda state: {"memory": state.get("memory") or []},
            plan_fn=plan,
            execute_fn=execute,
            checkpointer=InMemorySaver(),
            summary_path=str(summary),
        )

    def test_second_batch_waits_and_reject_stops(self):
        trained = []

        def plan(state):
            wave = int(state.get("iteration") or 0) + 1
            return {
                "pending_trials": [{"model_name": "Ridge", "hyperparameters": {"alpha": wave}}],
                "stop_requested": False,
                "rationale": f"wave {wave}",
            }

        def execute(state):
            trained.append(state["pending_trials"])
            score = 0.2 + 0.2 * len(trained)
            return {"trained": 1, "results": [{"status": "FINISHED", "metrics": {"r2": score}}]}

        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "summary.json"
            graph = self._graph(plan, execute, summary)
            config = {"configurable": {"thread_id": "reject"}}
            graph.invoke(_state(), config)
            paused = graph.get_state(config)
            self.assertTrue(paused.next)
            self.assertEqual(len(trained), 1)
            self.assertEqual(paused.values["iteration"], 1)

            graph.invoke(Command(resume="no"), config)
            finished = graph.get_state(config)
            self.assertFalse(finished.next)
            self.assertEqual(len(trained), 1)
            self.assertEqual(finished.values["decision"], "stop")
            self.assertIn("rejected", finished.values["stop_reason"])
            saved = json.loads(summary.read_text())
            self.assertEqual(saved["decision"], "stop")

    def test_approved_second_batch_trains(self):
        trained = []

        def plan(state):
            wave = int(state.get("iteration") or 0) + 1
            return {
                "pending_trials": [{"model_name": "Ridge", "hyperparameters": {"alpha": wave}}],
                "stop_requested": False,
                "rationale": f"wave {wave}",
            }

        def execute(state):
            trained.append(state["pending_trials"][0]["hyperparameters"]["alpha"])
            return {
                "trained": 1,
                "results": [{"status": "FINISHED", "metrics": {"r2": 0.2 * len(trained)}}],
            }

        graph = self._graph(plan, execute, Path(tempfile.mkdtemp()) / "summary.json")
        config = {"configurable": {"thread_id": "approve"}}
        graph.invoke(_state(), config)
        self.assertEqual(trained, [1])
        self.assertTrue(graph.get_state(config).next)
        graph.invoke(Command(resume="yes"), config)
        self.assertEqual(trained, [1, 2])

    def test_model_budget_stops_even_when_the_plan_wants_more(self):
        trained = []

        def plan(_state):
            return {
                "pending_trials": [{"model_name": "Ridge", "hyperparameters": {"alpha": len(trained) + 1}}],
                "stop_requested": False,
                "rationale": "another trial",
            }

        def execute(state):
            trained.append(state["pending_trials"])
            return {"trained": 1, "results": [{"status": "FINISHED", "metrics": {"r2": 0.9}}]}

        graph = self._graph(plan, execute, Path(tempfile.mkdtemp()) / "summary.json")
        config = {"configurable": {"thread_id": "budget"}}
        graph.invoke(_state(require_approval=False, max_models=1, max_iterations=5), config)
        self.assertEqual(len(trained), 1)
        self.assertEqual(graph.get_state(config).values["decision"], "stop")
        self.assertIn("max_models", graph.get_state(config).values["stop_reason"])

    def test_agent_stop_before_training_writes_the_reason(self):
        def plan(_state):
            return {
                "pending_trials": [],
                "stop_requested": True,
                "agent_stop_reason": "Every suggested model already has an MLflow run.",
            }

        def execute(_state):
            raise AssertionError("execute should not run")

        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "summary.json"
            graph = self._graph(plan, execute, summary)
            config = {"configurable": {"thread_id": "empty"}}
            graph.invoke(_state(), config)
            values = graph.get_state(config).values
            self.assertEqual(values["decision"], "stop")
            self.assertIn("already has an MLflow run", values["stop_reason"])
            self.assertIn("already has an MLflow run", summary.read_text())

    def test_baseline_tuning_loops_until_beating_baseline(self):
        scores = [0.48, 0.55]
        trained = []

        def plan(state):
            wave = int(state.get("iteration") or 0) + 1
            return {
                "pending_trials": [{"model_name": "Ridge", "hyperparameters": {"alpha": wave}}],
                "stop_requested": False,
                "rationale": f"tuning wave {wave}",
            }

        def execute(state):
            idx = len(trained)
            trained.append(state["pending_trials"])
            return {"trained": 1, "results": [{"model_name": "Ridge", "status": "FINISHED", "metrics": {"r2": scores[idx]}}]}

        baseline = {"model_name": "Ridge", "status": "FINISHED", "metrics": {"r2": 0.50}}
        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "summary.json"
            graph = self._graph(plan, execute, summary)
            config = {"configurable": {"thread_id": "baseline-loop"}}
            graph.invoke(
                _state(
                    require_approval=False,
                    baseline_best=baseline,
                    best=baseline,
                    top_models=["Ridge", "Lasso"],
                ),
                config,
            )
            values = graph.get_state(config).values
            self.assertEqual(len(trained), 2)
            self.assertEqual(values["decision"], "stop")
            self.assertIn("improved over baseline", values["stop_reason"])
            saved = json.loads(summary.read_text())
            self.assertEqual(saved["top_models"], ["Ridge", "Lasso"])


class SilhouetteSampleTests(unittest.TestCase):
    def test_large_matrix_uses_the_sample(self):
        matrix = np.random.default_rng(0).normal(size=(40, 2))
        labels = np.array([0] * 20 + [1] * 20)
        score, used = _silhouette(np, silhouette_score, matrix, labels, sample_size=10)
        self.assertEqual(used, 10)
        self.assertIsInstance(score, float)


if __name__ == "__main__":
    unittest.main()
