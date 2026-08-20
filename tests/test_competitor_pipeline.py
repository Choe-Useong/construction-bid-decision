from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from construction_bid.competitor.config import load_competitor_config
from construction_bid.competitor.pipeline import (
    CompetitorModel,
    backtest_competitor_model,
    build_competitor_model,
)
from construction_bid.competitor.pipeline import (
    CatBoostNativePreprocessor,
    load_competitor_preprocessor,
    preprocessor_metadata,
)
from construction_bid.competitor.tune import candidate_sort_key
from construction_bid.drf.pipeline import rows_from_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FixedEstimator:
    n_features_in_ = 1

    def __init__(self, predictions: list[float]) -> None:
        self.predictions = np.asarray(predictions, dtype=np.float64)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.predictions[: len(features)]


class QuantileEstimator(FixedEstimator):
    def __init__(self, predictions: list[float]) -> None:
        super().__init__(predictions)
        self.predict_options: dict[str, object] | None = None

    def predict(self, features: np.ndarray, **options: object) -> np.ndarray:
        self.predict_options = options
        return super().predict(features)


class CompetitorPipelineTests(unittest.TestCase):
    def test_catboost_native_preserves_categories_and_multihot_licenses(self) -> None:
        def row(contract: str, licenses: str | None) -> dict[str, object]:
            return {
                "bssamt": 100_000,
                "sucsfbidLwltRate": 87.745,
                "possible_floor_min_ratio": 0.87,
                "possible_floor_max_ratio": 0.93,
                "license_limit_count": 0 if licenses is None else 2,
                "cntrctCnclsMthdNm": contract,
                "sucsfbidMthdCd": "method-a",
                "cnstrtsiteRgnNm": "서울특별시",
                "license_list": licenses,
                "reNtceYn": "N",
                "rgnDutyJntcontrctYn": "N",
                "cmmnSpldmdMethdNm": "none",
            }

        rows = rows_from_records(
            [row("limited", "license-a | license-b"), row("general", "license-a")]
        )
        preprocessor = CatBoostNativePreprocessor(license_min_count=2)
        matrix = preprocessor.fit_transform(rows)
        contract_index = preprocessor.feature_names.index(
            "category__cntrctCnclsMthdNm"
        )
        common_license_index = preprocessor.feature_names.index(
            "license__license-a"
        )
        rare_index = preprocessor.feature_names.index("license__RARE")

        self.assertEqual(matrix[0, contract_index], "limited")
        self.assertIn(contract_index, preprocessor.categorical_feature_indices)
        self.assertEqual(matrix[0, common_license_index], 1.0)
        self.assertEqual(matrix[0, rare_index], 1.0)
        self.assertEqual(matrix[1, rare_index], 0)

        restored = load_competitor_preprocessor(
            preprocessor_metadata(preprocessor)
        )
        np.testing.assert_array_equal(matrix, restored.transform(rows))

    def test_all_example_configs_are_valid(self) -> None:
        expected = {
            "random_forest",
            "catboost_quantile",
            "lightgbm_quantile",
        }
        actual = {
            load_competitor_config(path)["model"]["type"]
            for path in (PROJECT_ROOT / "configs" / "experiments").glob(
                "*competitor*.json"
            )
        }
        self.assertEqual(actual, expected)

    def test_qrf_config_tunes_tree_count_instead_of_fixing_final_count(self) -> None:
        config = load_competitor_config(
            PROJECT_ROOT
            / "configs"
            / "experiments"
            / "ironcon_under400m_competitor_rf.json"
        )
        self.assertNotIn("final_estimators", config["model"])
        self.assertNotIn("search_estimators", config["tuning"])
        self.assertNotIn("confirm_estimators", config["tuning"])
        self.assertEqual(
            config["tuning"]["search_space"]["n_estimators"]["choices"],
            [200, 400, 600],
        )
        self.assertEqual(
            config["tuning"]["search_space"]["max_samples_leaf"]["choices"],
            [32, 64, 128],
        )

    def test_qrf_zero_margin_experiment_fixes_margin(self) -> None:
        config = load_competitor_config(
            PROJECT_ROOT
            / "configs"
            / "experiments"
            / "ironcon_under400m_competitor_rf_margin0.json"
        )
        self.assertEqual(
            config["tuning"]["search_space"]["safety_margin_bps"],
            {"type": "categorical", "choices": [0.0]},
        )

    def test_qrf_uses_configured_leaf_sample_cap(self) -> None:
        model = build_competitor_model(
            "random_forest",
            {
                "quantile": 0.5,
                "n_estimators": 200,
                "min_samples_leaf": 10,
                "max_samples_leaf": 64,
                "max_depth": 12,
                "max_features": 0.7,
                "max_samples": 0.8,
            },
            n_estimators=200,
            random_state=42,
        )
        self.assertEqual(model.estimator.max_samples_leaf, 64)

    def test_backtest_uses_predictions_to_produce_all_three_outcomes(self) -> None:
        model = CompetitorModel(
            "catboost_quantile", FixedEstimator([0.905, 0.895, 0.915]), 0.5
        )
        metrics, predictions = backtest_competitor_model(
            model,
            np.zeros((3, 1)),
            np.asarray([0.9, 0.9, 0.9]),
            np.asarray([0.91, 0.91, 0.91]),
            np.asarray([1000, 1000, 1000]),
            safety_margin_bps=0.0,
            include_predictions=True,
        )
        self.assertEqual(
            predictions["outcome"],
            ["interval_hit", "below_floor", "above_competitor"],
        )
        self.assertEqual(metrics["interval_hits"], 1)
        self.assertEqual(metrics["below_floor"], 1)
        self.assertEqual(metrics["above_competitor"], 1)
        self.assertAlmostEqual(metrics["interval_hit_rate"], 1 / 3)
        self.assertAlmostEqual(metrics["quantile_coverage"], 1 / 3)

    def test_safety_margin_is_subtracted_before_integer_bid(self) -> None:
        model = CompetitorModel(
            "lightgbm_quantile", FixedEstimator([0.91]), 0.5
        )
        _, predictions = backtest_competitor_model(
            model,
            np.zeros((1, 1)),
            np.asarray([0.9]),
            np.asarray([0.92]),
            np.asarray([100_000]),
            safety_margin_bps=10.0,
            include_predictions=True,
        )
        self.assertEqual(predictions["recommended_bid_amount"], [90_899])

    def test_integer_bid_is_one_won_below_exact_predicted_boundary(self) -> None:
        model = CompetitorModel(
            "lightgbm_quantile", FixedEstimator([0.91, 0.910007]), 0.5
        )
        _, predictions = backtest_competitor_model(
            model,
            np.zeros((2, 1)),
            np.asarray([0.8, 0.8]),
            np.asarray([0.95, 0.95]),
            np.asarray([100_000, 100_000]),
            safety_margin_bps=0.0,
            include_predictions=True,
        )
        self.assertEqual(
            predictions["recommended_bid_amount"],
            [90_999, 91_000],
        )

    def test_saved_feature_count_takes_precedence_over_estimator_metadata(self) -> None:
        estimator = FixedEstimator([0.91])
        estimator.n_features_in_ = 0
        model = CompetitorModel(
            "catboost_quantile", estimator, 0.5, feature_count=37
        )
        self.assertEqual(model.n_features_in_, 37)

    def test_random_forest_requests_weighted_leaf_sample_quantile(self) -> None:
        estimator = QuantileEstimator([0.91, 0.92])
        model = CompetitorModel("random_forest", estimator, 0.2)
        actual = model.predict(np.zeros((2, 1)), batch_size=2)
        np.testing.assert_allclose(actual, [0.91, 0.92])
        self.assertEqual(
            estimator.predict_options,
            {
                "quantiles": 0.2,
                "weighted_quantile": True,
                "weighted_leaves": True,
                "aggregate_leaves_first": True,
            },
        )

    def test_candidate_order_uses_pinball_then_coverage_after_hits(self) -> None:
        same_hits_better_pinball = candidate_sort_key(0.02, 3.0, 0.8, 0.2)
        same_hits_worse_pinball = candidate_sort_key(0.02, 4.0, 0.2, 0.2)
        self.assertGreater(same_hits_better_pinball, same_hits_worse_pinball)

        calibrated = candidate_sort_key(0.02, 3.0, 0.21, 0.2)
        uncalibrated = candidate_sort_key(0.02, 3.0, 0.5, 0.2)
        self.assertGreater(calibrated, uncalibrated)

        more_hits = candidate_sort_key(0.03, 100.0, 1.0, 0.2)
        fewer_hits = candidate_sort_key(0.02, 1.0, 0.2, 0.2)
        self.assertGreater(more_hits, fewer_hits)


if __name__ == "__main__":
    unittest.main()
