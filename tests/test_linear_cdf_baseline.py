from __future__ import annotations

import unittest
from decimal import Decimal

import numpy as np

from construction_bid.experiments.run_linear_cdf_baseline import (
    fit_linear_quantile_models,
    multi_quantile_pinball_loss,
    optimize_cdf_difference,
    predict_quantiles,
    strict_rolling_market_features,
    theoretical_floor_distribution,
    time_partitions,
)
from construction_bid.bid_mc.reserve_floor import (
    ReserveFloorSpec,
    simulate_reserve_floors,
)


class LinearCdfBaselineTests(unittest.TestCase):
    def test_theoretical_floor_distribution_is_deterministic_and_bounded(self) -> None:
        rows = {
            "basis_amount": np.asarray([100_000_000, 230_000_000]),
            "a_value_total": np.asarray([0, 15_000_000]),
            "lower_rate": np.asarray([87.745, 89.745]),
            "floor_range_min": np.asarray([0.850, 0.855]),
            "floor_range_max": np.asarray([0.905, 0.910]),
        }
        levels = (0.05, 0.50, 0.95)
        first = theoretical_floor_distribution(
            rows, levels, samples=512, seed=42
        )
        second = theoretical_floor_distribution(
            rows, levels, samples=512, seed=42
        )
        np.testing.assert_allclose(first.position_quantiles, second.position_quantiles)
        self.assertEqual(first.position_quantiles.shape, (2, 3))
        self.assertTrue(np.isfinite(first.position_quantiles).all())
        self.assertTrue(np.all(np.diff(first.position_quantiles, axis=1) >= 0.0))

    def test_vectorized_theory_matches_official_simulator(self) -> None:
        basis = 100_000_000
        a_value = 5_000_000
        lower_rate = Decimal("87.745")
        floor_min = (
            Decimal(a_value)
            + (Decimal("0.97") * basis - a_value) * lower_rate / 100
        ) / basis
        floor_max = (
            Decimal(a_value)
            + (Decimal("1.03") * basis - a_value) * lower_rate / 100
        ) / basis
        rows = {
            "basis_amount": np.asarray([basis]),
            "a_value_total": np.asarray([a_value]),
            "lower_rate": np.asarray([float(lower_rate)]),
            "floor_range_min": np.asarray([float(floor_min)]),
            "floor_range_max": np.asarray([float(floor_max)]),
        }
        levels = (0.1, 0.5, 0.9)
        actual = theoretical_floor_distribution(
            rows, levels, samples=256, seed=17
        ).position_quantiles[0]
        exact_draws = simulate_reserve_floors(
            ReserveFloorSpec(basis, a_value, lower_rate),
            samples=256,
            seed=17,
        )
        exact_positions = np.asarray(
            [
                (float(draw.floor_ratio) - float(floor_min))
                / (float(floor_max) - float(floor_min))
                for draw in exact_draws
            ]
        )
        np.testing.assert_allclose(actual, np.quantile(exact_positions, levels))

    def test_optimizer_uses_maximum_cdf_difference(self) -> None:
        levels = (0.1, 0.5, 0.9)
        floors = np.asarray([[0.2, 0.3, 0.4]])
        competitors = np.asarray([[0.6, 0.7, 0.8]])
        result = optimize_cdf_difference(
            floors, competitors, levels, grid_step=0.01
        )
        self.assertGreaterEqual(result.positions[0], 0.4)
        self.assertLessEqual(result.positions[0], 0.6)
        self.assertAlmostEqual(result.probabilities[0], 1.0)
        self.assertEqual(result.order_violation_rates[0], 0.0)

    def test_optimizer_reports_incoherent_marginal_order(self) -> None:
        levels = (0.1, 0.5, 0.9)
        result = optimize_cdf_difference(
            np.asarray([[0.5, 0.6, 0.7]]),
            np.asarray([[0.2, 0.3, 0.4]]),
            levels,
            grid_step=0.01,
        )
        self.assertGreater(result.order_violation_rates[0], 0.0)
        self.assertEqual(result.probabilities[0], 0.0)

    def test_rolling_features_exclude_same_timestamp(self) -> None:
        dates = np.asarray(
            [
                "2026-01-01T10:00",
                "2026-01-02T10:00",
                "2026-01-02T10:00",
                "2026-01-03T10:00",
            ],
            dtype="datetime64[m]",
        )
        features = strict_rolling_market_features(
            dates,
            np.asarray([0.1, 0.2, 0.9, 0.4]),
            np.asarray([10.0, 20.0, 90.0, 40.0]),
            history_days=365,
            min_count=1,
        )
        self.assertAlmostEqual(features[1, 2], 0.1)
        self.assertAlmostEqual(features[2, 2], 0.1)
        self.assertAlmostEqual(features[3, 2], 0.2)
        self.assertAlmostEqual(features[3, 4], 20.0)

    def test_wide_training_pool_keeps_target_region_evaluation(self) -> None:
        dates = np.asarray(
            [
                "2025-12-01",
                "2025-12-02",
                "2026-02-01",
                "2026-02-02",
                "2026-05-01",
                "2026-05-02",
            ],
            dtype="datetime64[D]",
        )
        regions = np.asarray(
            ["강원", "경기", "강원", "경기", "강원", "경기"], dtype=object
        )
        train, validation, final_train, test = time_partitions(
            dates,
            regions,
            train_end_exclusive="2026-01-01",
            validation_end_exclusive="2026-04-01",
            evaluation_region_prefix="강원",
        )
        np.testing.assert_array_equal(train, [0, 1])
        np.testing.assert_array_equal(validation, [2])
        np.testing.assert_array_equal(final_train, [0, 1, 2, 3])
        np.testing.assert_array_equal(test, [4])

    def test_linear_quantile_bundle_predicts_monotone_distribution(self) -> None:
        x = np.asarray(
            [[float(index), "a" if index % 2 else "b"] for index in range(30)],
            dtype=object,
        )
        y = np.linspace(0.2, 0.8, len(x))
        bundle = fit_linear_quantile_models(
            x,
            y,
            feature_names=("numeric", "category"),
            numeric_indices=(0,),
            categorical_indices=(1,),
            quantiles=(0.1, 0.5, 0.9),
            alpha=0.001,
            category_min_frequency=2,
        )
        predictions = predict_quantiles(bundle, x[:4])
        self.assertEqual(predictions.shape, (4, 3))
        self.assertTrue(np.all(np.diff(predictions, axis=1) >= 0.0))

    def test_pinball_loss_is_zero_for_exact_quantiles(self) -> None:
        actual = np.asarray([0.2, 0.8])
        predicted = np.asarray([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]])
        self.assertEqual(
            multi_quantile_pinball_loss(
                actual, predicted, quantile_levels=(0.1, 0.5, 0.9)
            ),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
