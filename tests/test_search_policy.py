import unittest

from search_policy import (
    config_key,
    decide_next,
    filter_new_trials,
    normalize_hyperparameters,
    seen_config_keys,
    top_performers,
)


def _run(status, model_name, hyperparameters, metrics=None, key=None):
    record = {
        "status": status,
        "model_name": model_name,
        "hyperparameters": hyperparameters,
        "metrics": metrics or {},
    }
    if key is not None:
        record["config_key"] = key
    return record


class ConfigIdentityTests(unittest.TestCase):
    def test_string_and_int_hyperparameters_match(self):
        self.assertEqual(
            config_key("KMeans", {"n_clusters": "5", "n_init": 10}),
            config_key("KMeans", {"n_init": "10", "n_clusters": 5}),
        )

    def test_float_text_normalizes(self):
        self.assertEqual(normalize_hyperparameters({"C": "1.5"})["C"], 1.5)
        self.assertIs(normalize_hyperparameters({"fit_intercept": True})["fit_intercept"], True)
        self.assertEqual(normalize_hyperparameters({"penalty": "l2"})["penalty"], "l2")

    def test_long_key_is_a_hash(self):
        key = config_key("Ridge", {"note": "x" * 500})
        self.assertTrue(key.startswith("Ridge:"))
        self.assertLessEqual(len(key), 32)


class DuplicateTests(unittest.TestCase):
    def test_running_finished_and_failed_are_seen(self):
        running_key = config_key("KMeans", {"n_clusters": 5})
        runs = [
            _run("RUNNING", "KMeans", {"n_clusters": "5"}, key=running_key),
            _run("FAILED", "DBSCAN", {"eps": "0.5"}),
            _run("FINISHED", "Ridge", {"alpha": 1.0}, {"r2": 0.4}),
            _run("KILLED", "Lasso", {"alpha": 1}),
        ]
        seen = seen_config_keys(runs)
        self.assertIn(running_key, seen)
        self.assertIn(config_key("DBSCAN", {"eps": 0.5}), seen)
        self.assertIn(config_key("Ridge", {"alpha": 1.0}), seen)
        self.assertNotIn(config_key("Lasso", {"alpha": 1}), seen)

    def test_filter_drops_duplicates_inside_one_proposal(self):
        runs = [_run("RUNNING", "Ridge", {"alpha": "1"})]
        fresh = filter_new_trials(
            [
                {"model_name": "", "hyperparameters": {}},
                {"model_name": "Ridge", "hyperparameters": {"alpha": 1}},
                {"model_name": "Ridge", "hyperparameters": {"alpha": "1"}},
                {"model_name": "Lasso", "hyperparameters": {"alpha": "0.1"}},
            ],
            runs,
        )
        self.assertEqual([trial["model_name"] for trial in fresh], ["Lasso"])
        self.assertEqual(fresh[0]["hyperparameters"]["alpha"], 0.1)


class StopPolicyTests(unittest.TestCase):
    def _decide(self, **overrides):
        payload = {
            "iteration": 1,
            "models_trained": 1,
            "max_iterations": 3,
            "max_models": 6,
            "min_delta": 0.005,
            "task_type": "regression",
            "previous_best": {"status": "FINISHED", "metrics": {"r2": 0.40}},
            "last_results": [{"status": "FINISHED", "metrics": {"r2": 0.50}}],
            "stop_requested": False,
            "agent_stop_reason": "keep going",
            "target_metric": None,
        }
        payload.update(overrides)
        return decide_next(**payload)

    def test_first_scored_batch_continues(self):
        outcome = self._decide(previous_best=None, last_results=[{"metrics": {"r2": 0.1}}])
        self.assertEqual(outcome["decision"], "continue")

    def test_flat_batch_stops(self):
        outcome = self._decide(last_results=[{"metrics": {"r2": 0.401}}])
        self.assertEqual(outcome["decision"], "stop")
        self.assertIn("minimum delta", outcome["stop_reason"])

    def test_empty_scores_stop_once_a_best_exists(self):
        outcome = self._decide(last_results=[])
        self.assertEqual(outcome["decision"], "stop")

    def test_budget_overrides_a_request_to_continue(self):
        outcome = self._decide(models_trained=6, stop_requested=False)
        self.assertEqual(outcome["decision"], "stop")
        self.assertIn("max_models", outcome["stop_reason"])

    def test_iteration_budget(self):
        outcome = self._decide(iteration=3)
        self.assertEqual(outcome["decision"], "stop")
        self.assertIn("max_iterations", outcome["stop_reason"])

    def test_target_metric(self):
        hit = self._decide(target_metric=0.45)
        self.assertEqual(hit["decision"], "stop")
        miss = self._decide(target_metric=0.9, previous_best=None)
        self.assertEqual(miss["decision"], "continue")

    def test_agent_stop_is_used_only_after_the_budgets(self):
        outcome = self._decide(stop_requested=True, agent_stop_reason="search space is flat")
        self.assertEqual(outcome["stop_reason"], "search space is flat")

    def test_baseline_tuning_continues_until_improved_then_stops(self):
        baseline = {"model_name": "Ridge", "status": "FINISHED", "metrics": {"r2": 0.50}}
        no_gain = self._decide(
            baseline_best=baseline,
            previous_best=baseline,
            last_results=[{"model_name": "Ridge", "status": "FINISHED", "metrics": {"r2": 0.502}}],
        )
        self.assertEqual(no_gain["decision"], "continue")

        improved = self._decide(
            baseline_best=baseline,
            previous_best=baseline,
            last_results=[{"model_name": "Ridge", "status": "FINISHED", "metrics": {"r2": 0.52}}],
        )
        self.assertEqual(improved["decision"], "stop")
        self.assertIn("improved over baseline", improved["stop_reason"])

    def test_top_performers_returns_top_two_distinct_models(self):
        results = [
            {"model_name": "LinearRegression", "status": "FINISHED", "metrics": {"r2": 0.40}},
            {"model_name": "Ridge", "status": "FINISHED", "metrics": {"r2": 0.72}},
            {"model_name": "Ridge", "status": "FINISHED", "metrics": {"r2": 0.65}},
            {"model_name": "RandomForestRegressor", "status": "FINISHED", "metrics": {"r2": 0.81}},
            {"model_name": "SVR", "status": "FAILED", "metrics": {}},
        ]
        top2 = top_performers(results, "regression", k=2)
        self.assertEqual([item["model_name"] for item in top2], ["RandomForestRegressor", "Ridge"])
        self.assertEqual(top2[1]["metrics"]["r2"], 0.72)


if __name__ == "__main__":
    unittest.main()
