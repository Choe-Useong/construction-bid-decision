from __future__ import annotations

import unittest

import numpy as np

from construction_bid.evaluation.validate_conditional_h_independence import (
    conditional_count_moments,
    minimum_c_pit,
    strict_company_history_features,
    threshold_examples,
    zero_truncated_poisson_binomial_logpmf,
)


class ConditionalHIndependenceTests(unittest.TestCase):
    def test_company_history_excludes_same_timestamp(self) -> None:
        dates = np.asarray(
            ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-03"],
            dtype="datetime64[us]",
        )
        companies = np.asarray(["a", "a", "a", "b"], dtype=object)
        exact = np.asarray([0.2, np.nan, 0.4, 0.8])
        features = strict_company_history_features(dates, companies, exact)
        self.assertEqual(features[0, 0], 0.0)
        self.assertEqual(features[1, 0], 0.0)
        self.assertAlmostEqual(features[2, 0], np.log1p(2))
        self.assertAlmostEqual(features[2, 1], 0.5)
        self.assertTrue(np.isnan(features[3, 1]))

    def test_threshold_examples_preserve_left_censored_rows(self) -> None:
        base = np.asarray([[1.0], [2.0]], dtype=object)
        floors = np.asarray([0.4, 0.5])
        exact = np.asarray([np.nan, 0.8])
        matrix, labels = threshold_examples(
            base,
            floors,
            exact,
            np.asarray([0, 1]),
            samples=4,
            random_state=3,
        )
        self.assertEqual(matrix.shape, (8, 2))
        np.testing.assert_array_equal(labels[:4], np.ones(4, dtype=np.int8))
        self.assertTrue(np.all(np.asarray(matrix[:, 0], dtype=float) >= 0.4))

    def test_conditional_count_moments_match_truncated_binomial(self) -> None:
        mean, variance, completion = conditional_count_moments(
            np.asarray([0.5, 0.5])
        )
        self.assertAlmostEqual(completion, 0.75)
        self.assertAlmostEqual(mean, 4.0 / 3.0)
        self.assertAlmostEqual(variance, 2.0 / 9.0)

    def test_zero_truncated_poisson_binomial_probability(self) -> None:
        value = zero_truncated_poisson_binomial_logpmf(
            np.asarray([0.5, 0.5]), 1
        )
        self.assertAlmostEqual(np.exp(value), 2.0 / 3.0)

    def test_minimum_c_pit_matches_homogeneous_formula(self) -> None:
        result = minimum_c_pit(
            np.asarray([0.4, 0.4]),
            np.asarray([0.6, 0.6]),
        )
        expected_survival = ((0.8**2) - (0.4**2)) / (1.0 - 0.4**2)
        self.assertAlmostEqual(result, 1.0 - expected_survival)


if __name__ == "__main__":
    unittest.main()
