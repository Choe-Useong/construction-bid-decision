from __future__ import annotations

import unittest

import numpy as np

from construction_bid.evaluation.diagnose_linear_c_oracles import (
    append_numeric_features,
    distribution_metrics,
)


class DiagnoseLinearCOraclesTests(unittest.TestCase):
    def test_append_numeric_features_preserves_categorical_indices(self) -> None:
        features = np.asarray([[1.0, "a"], [2.0, "b"]], dtype=object)
        matrix, names, numeric, categorical = append_numeric_features(
            features,
            ("number", "category"),
            (0,),
            (1,),
            {"oracle": np.asarray([10.0, 20.0])},
        )
        self.assertEqual(matrix.shape, (2, 3))
        self.assertEqual(names, ("number", "category", "oracle"))
        self.assertEqual(numeric, (0, 2))
        self.assertEqual(categorical, (1,))
        np.testing.assert_array_equal(matrix[:, 2].astype(float), [10.0, 20.0])

    def test_distribution_metrics_reports_exact_median(self) -> None:
        actual = np.asarray([0.2, 0.8])
        predicted = np.asarray([[0.1, 0.2, 0.5], [0.4, 0.8, 0.9]])
        result = distribution_metrics(actual, predicted, (0.1, 0.5, 0.9))
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["median_mae"], 0.0)
        self.assertAlmostEqual(result["median_actual_correlation"], 1.0)
        self.assertEqual(result["coverage"]["q50"], 1.0)

    def test_append_numeric_features_rejects_wrong_length(self) -> None:
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            append_numeric_features(
                np.asarray([[1.0], [2.0]], dtype=object),
                ("number",),
                (0,),
                (),
                {"oracle": np.asarray([10.0])},
            )


if __name__ == "__main__":
    unittest.main()
