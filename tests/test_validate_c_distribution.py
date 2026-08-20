from __future__ import annotations

import unittest

import numpy as np

from construction_bid.evaluation.validate_c_distribution import (
    expanding_time_folds,
    monotone_quantiles,
    multi_quantile_pinball_loss,
    optimize_positions,
    paired_hit_bootstrap,
    strict_rolling_market_features,
)


class CDistributionValidationTests(unittest.TestCase):
    def test_market_history_excludes_current_and_same_time_rows(self) -> None:
        dates = np.asarray(
            [
                "2026-01-01T10:00",
                "2026-01-02T10:00",
                "2026-01-02T10:00",
                "2026-01-03T10:00",
            ],
            dtype="datetime64[m]",
        )
        history = strict_rolling_market_features(
            dates,
            np.asarray([0.15, 0.25, 0.95, 0.45]),
            np.asarray([0.1, 0.2, 0.9, 0.4]),
            np.asarray([1.0, 2.0, 9.0, 4.0]),
            np.asarray([10.0, 20.0, 90.0, 40.0]),
            history_days=365,
            min_count=1,
            quantile_levels=np.asarray([0.1, 0.5, 0.9]),
        ).values
        self.assertAlmostEqual(history[1, 3], 0.1)
        self.assertAlmostEqual(history[2, 3], 0.1)
        self.assertAlmostEqual(history[3, 3], 0.2)
        self.assertAlmostEqual(history[3, 7], 2.0)

    def test_market_history_rejects_nonchronological_rows(self) -> None:
        with self.assertRaisesRegex(ValueError, "chronological"):
            strict_rolling_market_features(
                np.asarray(["2026-01-02", "2026-01-01"], dtype="datetime64[D]"),
                np.asarray([0.1, 0.2]),
                np.asarray([0.1, 0.2]),
                np.asarray([1.0, 2.0]),
                np.asarray([10.0, 20.0]),
                history_days=365,
                min_count=1,
                quantile_levels=np.asarray([0.1, 0.5, 0.9]),
            )

    def test_crossing_quantile_predictions_are_made_monotone(self) -> None:
        actual = monotone_quantiles(np.asarray([[0.4, 0.2, 0.5]]))
        np.testing.assert_allclose(actual, [[0.4, 0.4, 0.5]])

    def test_optimizer_maximizes_floor_cdf_minus_competitor_cdf(self) -> None:
        levels = np.asarray([0.1, 0.5, 0.9])
        floors = np.asarray([[0.2, 0.3, 0.4]])
        competitors = np.asarray([[0.6, 0.7, 0.8]])
        positions, probabilities = optimize_positions(
            floors,
            competitors,
            levels,
            grid_step=0.01,
        )
        self.assertGreaterEqual(positions[0], 0.4)
        self.assertLessEqual(positions[0], 0.6)
        self.assertAlmostEqual(probabilities[0], 0.8)

    def test_paired_bootstrap_reports_point_hit_difference(self) -> None:
        report = paired_hit_bootstrap(
            ["interval_hit", "below_floor", "interval_hit"],
            ["below_floor", "below_floor", "above_competitor"],
            ["a", "b", "c"],
            resamples=100,
            random_state=42,
        )
        self.assertAlmostEqual(report["point_difference"], 2 / 3)

    def test_expanding_folds_keep_validation_strictly_after_training(self) -> None:
        dates = np.asarray(
            [f"2026-01-{day:02d}" for day in range(1, 13)],
            dtype="datetime64[D]",
        )
        folds = expanding_time_folds(
            dates, np.arange(len(dates)), folds=3
        )
        self.assertEqual(len(folds), 3)
        for train, validation in folds:
            self.assertLess(dates[train].max(), dates[validation].min())

    def test_multi_quantile_pinball_is_zero_for_exact_predictions(self) -> None:
        actual = np.asarray([0.2, 0.8])
        predicted = np.asarray([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]])
        loss = multi_quantile_pinball_loss(
            actual, predicted, np.asarray([0.1, 0.5, 0.9])
        )
        self.assertEqual(loss, 0.0)


if __name__ == "__main__":
    unittest.main()
