import unittest

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from data_analysis import Analysis, Transformation
from data_pipeline import transformation_pipeline
from validator import validate_and_fix_plan


class ValidatorNumericStringTests(unittest.TestCase):
    def test_coerces_dirty_numeric_string_column_and_keeps_mean_imputer_and_scaler(self):
        df = pl.DataFrame(
            {
                "customerID": ["id-1", "id-2", "id-3", "id-4", "id-5", "id-6"],
                "tenure": [1, 34, 0, 45, 2, 10],
                "MonthlyCharges": [29.85, 56.95, 53.85, 42.30, 70.70, 99.65],
                "TotalCharges": ["29.85", "1889.5", " ", "1840.75", "151.65", "996.5"],
                "Contract": ["Month-to-month", "One year", "Month-to-month", "One year", "Month-to-month", "Two year"],
                "Churn": ["No", "No", "Yes", "No", "Yes", "No"],
            }
        )
        plan = Analysis(
            overview="Telco churn",
            task_type="classification",
            target_column="Churn",
            transformations=[
                Transformation(
                    columns=["tenure", "MonthlyCharges", "TotalCharges"],
                    transformer="SimpleImputer",
                    parameters={"strategy": "mean"},
                ),
                Transformation(
                    columns=["tenure", "MonthlyCharges", "TotalCharges"],
                    transformer="StandardScaler",
                    parameters={},
                ),
                Transformation(
                    columns=["Contract"],
                    transformer="OneHotEncoder",
                    parameters={"sparse_output": False, "handle_unknown": "ignore"},
                ),
            ],
        )

        transformed, _preprocessor, report = transformation_pipeline(
            analysis=plan,
            df=df,
            target_column="Churn",
            drop_columns=["customerID"],
        )

        self.assertIn("TotalCharges", report.coerced_numeric_columns)
        self.assertEqual(plan.transformations[0].parameters["strategy"], "mean")
        self.assertIn("TotalCharges", plan.transformations[1].columns)

        features = transformed.drop("Churn").to_numpy()
        self.assertEqual(features.dtype.kind, "f")
        self.assertFalse(np.isnan(features).any())

        # Confirm an sklearn estimator fits cleanly without string-to-float errors
        clf = LogisticRegression()
        clf.fit(features, transformed["Churn"].to_numpy())

    def test_auto_imputes_newly_exposed_nulls_when_plan_has_no_imputer(self):
        df = pl.DataFrame(
            {
                "TotalCharges": ["10.0", "20.0", " ", "40.0", "50.0", "60.0"],
                "Churn": ["No", "Yes", "No", "Yes", "No", "Yes"],
            }
        )
        plan = Analysis(
            overview="Missing imputer",
            task_type="classification",
            target_column="Churn",
            transformations=[
                Transformation(
                    columns=["TotalCharges"],
                    transformer="StandardScaler",
                    parameters={},
                ),
            ],
        )

        validated, report = validate_and_fix_plan(plan, df, target_column="Churn")
        self.assertIn("TotalCharges", report.coerced_numeric_columns)
        self.assertEqual(validated.transformations[0].transformer, "SimpleImputer")
        self.assertIn("TotalCharges", validated.transformations[0].columns)

    def test_auto_encodes_unencoded_categorical_string_column(self):
        df = pl.DataFrame(
            {
                "tenure": [1, 2, 3, 4],
                "PaymentMethod": ["Card", "Cash", "Card", "Bank"],
                "Churn": ["No", "Yes", "No", "Yes"],
            }
        )
        plan = Analysis(
            overview="Forgot encoder",
            task_type="classification",
            target_column="Churn",
            transformations=[
                Transformation(
                    columns=["tenure"],
                    transformer="StandardScaler",
                    parameters={},
                ),
            ],
        )

        transformed, _preprocessor, report = transformation_pipeline(
            analysis=plan,
            df=df,
            target_column="Churn",
        )
        self.assertEqual(report.coerced_numeric_columns, [])
        features = transformed.drop("Churn").to_numpy()
        self.assertEqual(features.dtype.kind, "f")


if __name__ == "__main__":
    unittest.main()
