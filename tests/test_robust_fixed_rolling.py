from __future__ import annotations

import unittest

import numpy as np

from construction_bid.evaluation.backtest_robust_fixed_rolling import (
    _success_interval_indices,
    _weighted_hit_curve,
    bootstrap_median_position,
    exponential_time_weights,
    lower_confidence_position,
    wide_peak_position,
)


class RobustFixedRollingTests(unittest.TestCase):
    def test_exponential_time_weights_halves_after_one_year(self) -> None:
        weights = exponential_time_weights(
            np.asarray(["2024-01-01", "2023-01-01"], dtype="datetime64[D]"),
            np.datetime64("2024-01-01"),
            half_life_months=12.0,
        )
        self.assertEqual(weights[0], 1.0)
        self.assertAlmostEqual(weights[1], 0.5, places=3)

    def test_hit_curve_respects_inclusive_floor_exclusive_competitor(self) -> None:
        grid = np.asarray([0.0, 0.1, 0.2, 0.3, 0.4])
        lower, upper = _success_interval_indices(
            np.asarray([0.1, 0.2]), np.asarray([0.3, 0.4]), grid
        )
        curve, _ = _weighted_hit_curve(lower, upper, len(grid))
        np.testing.assert_allclose(curve, [0.0, 0.5, 1.0, 0.5, 0.0])

    def test_bootstrap_median_uses_distribution_of_optima(self) -> None:
        grid = np.asarray([0.0, 0.1, 0.2, 0.3])
        curves = np.asarray(
            [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        )
        position, diagnostics = bootstrap_median_position(curves, grid)
        self.assertEqual(position, 0.2)
        self.assertEqual(diagnostics["bootstrap_optimum_median"], 0.2)

    def test_wide_peak_prefers_broad_plateau(self) -> None:
        grid = np.arange(9, dtype=float) * 0.01
        curve = np.asarray([0.0, 0.0, 0.6, 0.0, 0.0, 0.45, 0.45, 0.45, 0.0])
        position, _ = wide_peak_position(curve, grid, radius=0.01)
        self.assertEqual(position, 0.06)

    def test_lower_bound_uses_bootstrap_tail_then_mean(self) -> None:
        grid = np.asarray([0.0, 0.1, 0.2])
        curves = np.asarray(
            [[0.0, 0.4, 0.3], [0.0, 0.0, 0.3], [0.0, 0.4, 0.3], [0.0, 0.0, 0.3]]
        )
        position, diagnostics = lower_confidence_position(
            curves, grid, quantile=0.25
        )
        self.assertEqual(position, 0.2)
        self.assertAlmostEqual(diagnostics["lower_training_hit_rate"], 0.3)


if __name__ == "__main__":
    unittest.main()
