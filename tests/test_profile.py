import unittest

import polars as pl

from dataset_profile import dataframe_profile


class ProfileTests(unittest.TestCase):
    def test_describe_stats_and_hints(self):
        amounts = [float(i) for i in range(20)]
        amounts[0] = 0.0
        amounts[1] = 0.0
        frame = pl.DataFrame(
            {
                "trip_id": list(range(20)),
                "flag": ["yes", "no"] * 10,
                "amount": amounts,
                "notes": [None] * 12 + ["kept"] * 8,
            }
        )

        profile = dataframe_profile(frame)
        by_name = {column["name"]: column for column in profile["columns"]}

        self.assertEqual(profile["n_rows"], 20)
        self.assertEqual(profile["n_columns"], 4)
        self.assertEqual(by_name["trip_id"]["hint"], "identifier")
        self.assertEqual(by_name["trip_id"]["n_unique"], 20)
        self.assertEqual(by_name["trip_id"]["null_count"], 0)
        self.assertEqual(by_name["trip_id"]["min"], 0.0)
        self.assertEqual(by_name["trip_id"]["max"], 19.0)
        self.assertGreater(by_name["trip_id"]["median"], 0.0)
        self.assertEqual(by_name["flag"]["hint"], "low_cardinality")
        self.assertEqual(by_name["flag"]["n_unique"], 2)
        self.assertEqual(by_name["amount"]["hint"], "feature")
        self.assertGreater(by_name["amount"]["n_unique"], 12)
        self.assertLess(by_name["amount"]["n_unique"], 20)
        self.assertEqual(by_name["notes"]["hint"], "mostly_missing")
        self.assertGreaterEqual(by_name["notes"]["null_count"], 12)
        self.assertIn("hint=identifier", profile["prompt_text"])
        self.assertIn("rows=20 columns=4", profile["prompt_text"])
        self.assertIsNone(by_name["flag"]["mean"])


if __name__ == "__main__":
    unittest.main()
