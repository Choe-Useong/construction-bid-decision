from __future__ import annotations

import unittest

import numpy as np

from construction_bid.experiments.run_conditional_gap_cdf import (
    build_conditional_features,
    build_numeric_base_features,
    floor_transform_features,
    recommend_partition,
    theoretical_floor_scenarios,
)
from construction_bid.experiments.run_linear_cdf_baseline import (
    TheoreticalFloorDistribution,
    fit_linear_quantile_models,
)


class ConditionalGapCdfTests(unittest.TestCase):
    def test_conditional_features_append_floor_without_categories(self) -> None:
        base = np.asarray([[1.0, 2.0], [3.0, 4.0]])
        features = build_conditional_features(base, np.asarray([0.2, 0.8]))
        self.assertEqual(features.shape, (2, 3))
        np.testing.assert_allclose(features.astype(float)[:, -1], [0.2, 0.8])

    def test_floor_spline_adds_piecewise_linear_hinges(self) -> None:
        basis, names = floor_transform_features(
            np.asarray([0.1, 0.3, 0.7]),
            transform="spline",
            spline_knots=(0.2, 0.6),
        )
        self.assertEqual(
            names,
            (
                "scenario_floor_position",
                "scenario_floor_hinge_0.2",
                "scenario_floor_hinge_0.6",
            ),
        )
        np.testing.assert_allclose(
            basis,
            [
                [0.1, 0.0, 0.0],
                [0.3, 0.1, 0.0],
                [0.7, 0.5, 0.1],
            ],
        )

    def test_conditional_features_support_spline_transform(self) -> None:
        features = build_conditional_features(
            np.asarray([[1.0], [2.0]]),
            np.asarray([0.3, 0.7]),
            floor_transform="spline",
            spline_knots=(0.5,),
        )
        self.assertEqual(features.shape, (2, 3))
        np.testing.assert_allclose(
            features.astype(float),
            [[1.0, 0.3, 0.0], [2.0, 0.7, 0.2]],
        )

    def test_numeric_base_features_exclude_categories(self) -> None:
        rows = {
            "basis_amount": np.asarray([100_000_000]),
            "estimated_price": np.asarray([90_000_000.0]),
            "lower_rate": np.asarray([87.745]),
            "a_value_ratio": np.asarray([0.05]),
            "floor_range_min": np.asarray([0.85]),
            "floor_range_max": np.asarray([0.91]),
            "license_limit_count": np.asarray([1.0]),
            "site_region": np.asarray(["강원"]),
            "notice_institution": np.asarray(["x"]),
            "demand_institution": np.asarray(["x"]),
            "bid_method": np.asarray(["전자입찰"]),
            "contract_method": np.asarray(["제한경쟁"]),
            "award_method_code": np.asarray(["1"]),
            "planned_price_method": np.asarray(["복수예가"]),
            "main_construction_type": np.asarray(["철콘"]),
            "industry_limit": np.asarray(["Y"]),
            "renotice": np.asarray(["N"]),
            "regional_joint_contract": np.asarray(["N"]),
            "joint_contract_method": np.asarray([None], dtype=object),
        }
        theory = TheoreticalFloorDistribution(
            position_quantiles=np.asarray([[0.2, 0.5, 0.8]]),
            ratio_summary=np.asarray([[0.87, 0.88, 0.89, 0.01]]),
            summary_feature_names=("q10", "q50", "q90", "std"),
        )
        features, names = build_numeric_base_features(rows, theory)
        self.assertEqual(features.shape, (1, len(names)))
        self.assertNotIn("site_region", names)
        self.assertTrue(np.isfinite(features).all())

    def test_theoretical_scenarios_are_deterministic(self) -> None:
        rows = {
            "basis_amount": np.asarray([100_000_000]),
            "a_value_total": np.asarray([5_000_000]),
            "lower_rate": np.asarray([87.745]),
            "floor_range_min": np.asarray([0.85]),
            "floor_range_max": np.asarray([0.91]),
        }
        first = theoretical_floor_scenarios(
            rows, np.asarray([0]), samples=128, seed=17
        )
        second = theoretical_floor_scenarios(
            rows, np.asarray([0]), samples=128, seed=17
        )
        np.testing.assert_allclose(first.positions, second.positions)
        np.testing.assert_allclose(first.raw_amounts, second.raw_amounts)
        np.testing.assert_array_equal(first.planned_amounts, second.planned_amounts)
        self.assertEqual(first.positions.shape, (1, 128))

    def test_recommendation_uses_nonnegative_conditional_gaps(self) -> None:
        train_features = np.asarray(
            [[0.0, 0.2], [0.0, 0.4], [0.0, 0.6], [0.0, 0.8]],
            dtype=object,
        )
        bundle = fit_linear_quantile_models(
            train_features,
            np.asarray([0.1, 0.1, 0.1, 0.1]),
            feature_names=("base", "scenario_floor_position"),
            numeric_indices=(0, 1),
            categorical_indices=(),
            quantiles=(0.1, 0.5, 0.9),
            alpha=0.001,
            category_min_frequency=2,
        )
        rows = {
            "floor_range_min": np.asarray([0.8]),
            "floor_range_max": np.asarray([1.0]),
            "basis_amount": np.asarray([1_000]),
        }
        scenarios = type("Scenarios", (), {
            "positions": np.asarray([[0.2, 0.4, 0.6, 0.8]]),
            "raw_amounts": np.asarray([[840.0, 880.0, 920.0, 960.0]]),
            "planned_amounts": np.asarray([[1_000, 1_000, 1_000, 1_000]]),
        })()
        bids, probabilities, positions = recommend_partition(
            bundle,
            np.asarray([[0.0]]),
            rows,
            np.asarray([0]),
            scenarios,
            chunk_notices=1,
            random_state=42,
        )
        self.assertEqual(bids.shape, (1,))
        self.assertGreater(probabilities[0], 0.0)
        self.assertTrue(np.isfinite(positions[0]))


if __name__ == "__main__":
    unittest.main()
