import unittest

from modal_training import GPU_MODELS, resource_for


class ModalRoutingTests(unittest.TestCase):
    def test_heavy_models_use_the_gpu_function(self):
        for name in (
            "RandomForestRegressor",
            "GradientBoostingClassifier",
            "SVC",
            "SVR",
            "AgglomerativeClustering",
        ):
            self.assertEqual(resource_for(name), "gpu")
            self.assertIn(name, GPU_MODELS)

    def test_small_models_use_cpu(self):
        for name in ("Ridge", "Lasso", "LogisticRegression", "KMeans", "DBSCAN", "KNeighborsClassifier"):
            self.assertEqual(resource_for(name), "cpu")


if __name__ == "__main__":
    unittest.main()
