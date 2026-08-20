from __future__ import annotations

import unittest

import numpy as np

from construction_bid.drf.criterion import StrictUpperBoundCriterion
from construction_bid.drf.training import fit_drf
from construction_bid.drf.tune import (
    _aggregate_fold_metrics,
    _honest_folds_are_feasible,
    _kfold_indices,
    _model_params,
)


class DRFTrainingTest(unittest.TestCase):
    def test_kfold_indices_are_reproducible_and_score_every_row_once(self) -> None:
        first = _kfold_indices(23, folds=5, shuffle=True, random_state=42)
        second = _kfold_indices(23, folds=5, shuffle=True, random_state=42)

        self.assertEqual(len(first), 5)
        np.testing.assert_array_equal(
            np.sort(np.concatenate([validation for _, validation in first])),
            np.arange(23),
        )
        for (train_a, validation_a), (train_b, validation_b) in zip(
            first, second, strict=True
        ):
            np.testing.assert_array_equal(train_a, train_b)
            np.testing.assert_array_equal(validation_a, validation_b)
            self.assertFalse(set(train_a) & set(validation_a))

    def test_fold_metrics_are_combined_by_validation_row_count(self) -> None:
        common = {
            "mean_predicted_score": 0.02,
            "mean_recommended_ratio": 0.90,
            "mean_floor_margin_bps": -1.0,
            "mean_competitor_margin_bps": 2.0,
        }
        combined = _aggregate_fold_metrics(
            [
                {
                    **common,
                    "rows": 3,
                    "interval_hits": 1,
                    "below_floor": 1,
                    "above_competitor": 1,
                    "interval_hit_rate": 1 / 3,
                    "below_floor_rate": 1 / 3,
                    "above_competitor_rate": 1 / 3,
                    "brier_score": 0.10,
                },
                {
                    **common,
                    "rows": 2,
                    "interval_hits": 1,
                    "below_floor": 1,
                    "above_competitor": 0,
                    "interval_hit_rate": 0.5,
                    "below_floor_rate": 0.5,
                    "above_competitor_rate": 0.0,
                    "brier_score": 0.20,
                },
            ]
        )
        self.assertEqual(combined["rows"], 5)
        self.assertEqual(combined["interval_hits"], 2)
        self.assertAlmostEqual(combined["interval_hit_rate"], 0.4)
        self.assertAlmostEqual(combined["brier_score"], 0.14)

    def test_honest_fold_feasibility_checks_both_folds(self) -> None:
        self.assertTrue(
            _honest_folds_are_feasible(
                1_000,
                subsample=0.5,
                honesty_fraction=0.5,
                min_samples_leaf=100,
            )
        )
        self.assertFalse(
            _honest_folds_are_feasible(
                1_000,
                subsample=0.4,
                honesty_fraction=0.65,
                min_samples_leaf=150,
            )
        )

    def test_model_params_separate_search_resources_from_trial_values(self) -> None:
        values = {
            "subsample": 0.7,
            "min_samples_leaf": 40,
            "alpha": 0.03,
            "honesty_fraction": 0.45,
            "colsample": 0.8,
            "max_cutpoints": 128,
        }
        params = _model_params(values, n_estimators=25, random_state=7)
        self.assertEqual(params["n_estimators"], 25)
        self.assertEqual(params["random_state"], 7)
        self.assertFalse(params["bootstrap"])
        self.assertEqual(params["min_samples_leaf"], 40)

    def test_shared_fit_uses_safe_mmd_configuration(self) -> None:
        rng = np.random.default_rng(42)
        features = rng.normal(size=(80, 4))
        floor = 0.87 + 0.001 * features[:, 0]
        competitor = floor + 0.003 + np.abs(rng.normal(scale=0.001, size=80))
        targets = np.column_stack([floor, competitor])
        params = {
            "n_estimators": 1,
            "subsample": 0.8,
            "bootstrap": False,
            "min_samples_leaf": 5,
            "alpha": 0.05,
            "honesty_fraction": 0.5,
            "colsample": 0.7,
            "max_cutpoints": 16,
            "random_state": 42,
        }
        model, _ = fit_drf(
            params,
            features,
            targets,
            sigma=0.01,
            n_random_features=64,
        )
        self.assertIsInstance(model.criterion_, StrictUpperBoundCriterion)
        self.assertEqual(model.criterion_.criterion.n_features, 64)


if __name__ == "__main__":
    unittest.main()
