from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from construction_bid.experiments.run_catboost_gap_cdf import (
    build_conditional_features,
    fit_gap_model,
    predict_gap_quantiles,
    validate_config,
)


class CatBoostGapCdfTests(unittest.TestCase):
    def test_conditional_features_append_scenario_floor(self) -> None:
        base = np.asarray([[1.0, "a"], [2.0, "b"]], dtype=object)
        actual = build_conditional_features(base, np.asarray([0.2, 0.8]))
        self.assertEqual(actual.shape, (2, 3))
        self.assertEqual(actual[:, 1].tolist(), ["a", "b"])
        np.testing.assert_allclose(actual[:, 2].astype(float), [0.2, 0.8])

    def test_fit_predicts_monotone_nonnegative_quantiles(self) -> None:
        floors = np.linspace(0.1, 0.9, 24)
        base = np.column_stack(
            [
                np.linspace(1.0, 2.0, 24),
                np.asarray(["a", "b"] * 12, dtype=object),
            ]
        ).astype(object)
        targets = np.abs(floors - 0.5) * 0.1 + 0.005
        params = {
            "iterations": 8,
            "depth": 3,
            "learning_rate": 0.1,
            "l2_leaf_reg": 3.0,
            "random_strength": 0.1,
            "bagging_temperature": 1.0,
            "border_count": 32,
            "rsm": 1.0,
        }
        bundle = fit_gap_model(
            base,
            floors,
            targets,
            feature_names=("numeric", "category"),
            categorical_indices=(1,),
            quantiles=(0.1, 0.5, 0.9),
            params=params,
            random_state=7,
        )
        predictions = predict_gap_quantiles(bundle, base[:4], floors[:4])
        self.assertEqual(predictions.shape, (4, 3))
        self.assertTrue(np.all(predictions >= 0.0))
        self.assertTrue(np.all(np.diff(predictions, axis=1) >= 0.0))

    def test_config_rejects_unsorted_quantiles(self) -> None:
        source = Path(
            "configs/experiments/ironcon_under400m_catboost_gap.json"
        )
        values = json.loads(source.read_text(encoding="utf-8"))
        values["model"]["quantiles"] = [0.1, 0.9, 0.5]
        with self.assertRaisesRegex(Exception, "strictly increasing"):
            validate_config(values)


if __name__ == "__main__":
    unittest.main()
