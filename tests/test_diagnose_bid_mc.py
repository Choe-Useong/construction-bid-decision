from __future__ import annotations

import unittest

import numpy as np

from construction_bid.evaluation.diagnose_bid_mc import (
    evaluate_position_curve,
    outcomes_for_amounts,
    paired_hit_bootstrap,
    position_bid_amounts,
    strategy_metrics,
)


class DiagnoseBidMCTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = {
            "basis_amount": np.asarray([1000, 1000, 1000], dtype=np.int64),
            "possible_floor_min_ratio": np.asarray([0.8, 0.8, 0.8]),
            "possible_floor_max_ratio": np.asarray([1.0, 1.0, 1.0]),
            "actual_floor_ratio": np.asarray([0.9, 0.85, 0.95]),
            "actual_floor_position": np.asarray([0.5, 0.25, 0.75]),
            "actual_competitor_ratio": np.asarray([0.91, 0.86, 0.97]),
        }

    def test_position_strategy_uses_exact_floor_and_competitor_boundaries(self) -> None:
        amounts = position_bid_amounts(self.rows, 0.5)
        np.testing.assert_array_equal(amounts, [900, 900, 900])
        outcomes = outcomes_for_amounts(self.rows, amounts)
        np.testing.assert_array_equal(
            outcomes,
            ["interval_hit", "above_competitor", "below_floor"],
        )
        self.assertEqual(
            strategy_metrics(outcomes),
            {
                "rows": 3,
                "interval_hits": 1,
                "interval_hit_rate": 1 / 3,
                "below_floor": 1,
                "below_floor_rate": 1 / 3,
                "above_competitor": 1,
                "above_competitor_rate": 1 / 3,
            },
        )

    def test_position_curve_reports_floor_and_competitor_cdfs(self) -> None:
        curve = evaluate_position_curve(self.rows, [0.25, 0.5, 0.75])
        self.assertEqual([row["interval_hits"] for row in curve], [1, 1, 1])
        self.assertAlmostEqual(curve[0]["actual_floor_cdf"], 1 / 3)
        self.assertAlmostEqual(curve[1]["actual_floor_cdf"], 2 / 3)
        self.assertAlmostEqual(curve[2]["actual_floor_cdf"], 1.0)
        self.assertAlmostEqual(curve[1]["actual_competitor_cdf"], 1 / 3)

    def test_paired_bootstrap_keeps_discordant_counts_and_is_reproducible(self) -> None:
        first = ["interval_hit", "below_floor", "interval_hit"]
        second = ["below_floor", "interval_hit", "interval_hit"]
        clusters = ["A", "B", "C"]
        one = paired_hit_bootstrap(
            first,
            second,
            clusters,
            resamples=1000,
            random_state=19,
        )
        two = paired_hit_bootstrap(
            first,
            second,
            clusters,
            resamples=1000,
            random_state=19,
        )
        self.assertEqual(one, two)
        self.assertEqual(one["first_only_hits"], 1)
        self.assertEqual(one["second_only_hits"], 1)
        self.assertEqual(one["both_hit"], 1)
        self.assertEqual(one["neither_hit"], 0)
        self.assertEqual(one["point_difference"], 0.0)
        self.assertEqual(one["exact_discordant_binomial_pvalue"], 1.0)


if __name__ == "__main__":
    unittest.main()
