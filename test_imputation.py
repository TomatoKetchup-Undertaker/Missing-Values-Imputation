import unittest

import pandas as pd

from imputation import impute_missing_values, summarize_dataset


class ImputationTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"value": [1.0, None, 3.0], "group": ["a", None, "b"]})

    def test_summary_reports_missing_values_and_standard_deviation(self):
        summary = summarize_dataset(self.frame)
        self.assertEqual(summary["missing_values"], {"value": 1, "group": 1})
        self.assertAlmostEqual(summary["standard_deviation"]["value"], 2**0.5)

    def test_mean_imputation_handles_numeric_and_categorical_values(self):
        result = impute_missing_values(self.frame, "mean")
        self.assertAlmostEqual(result.loc[1, "value"], 2.0)
        self.assertEqual(result.loc[1, "group"], "a")
        self.assertFalse(result.isna().any().any())

    def test_forward_and_backward_fill_cover_edge_gaps(self):
        frame = pd.DataFrame({"value": [None, 2.0, None, 4.0, None]})
        self.assertEqual(impute_missing_values(frame, "ffill")["value"].tolist(), [2, 2, 2, 4, 4])
        self.assertEqual(impute_missing_values(frame, "bfill")["value"].tolist(), [2, 2, 4, 4, 4])

    def test_invalid_input_and_strategy_have_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "DataFrame"):
            summarize_dataset([1, 2])
        with self.assertRaisesRegex(ValueError, "Strategy must be one of"):
            impute_missing_values(self.frame, "unknown")

    def test_all_missing_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "contains no non-missing values"):
            impute_missing_values(pd.DataFrame({"value": [None, None]}), "median")


if __name__ == "__main__":
    unittest.main()
