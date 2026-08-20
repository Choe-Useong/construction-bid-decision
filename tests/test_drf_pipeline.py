from __future__ import annotations

import pickle
import unittest

import numpy as np
from drforest import DistributionalRandomForest
from scipy import sparse

from construction_bid.drf.pipeline import (
    FLOOR_RANGE_POSITION,
    OTHER_CATEGORY,
    DRFPreprocessor,
    rows_from_records,
    split_model_rows,
)
from construction_bid.evaluation.optimize_bid import (
    assess_bid,
    backtest_model,
    exclusive_upper_amount,
    optimize_bid,
)


def record(
    date: str,
    *,
    contract: str = "contract-a",
    method: str = "method-a",
    region: str = "서울특별시",
    licenses: str | None = "license-a",
    floor: float = 0.88,
    competitor: float = 0.90,
) -> dict[str, object]:
    return {
        "bidNtceNo": f"N-{date}-{contract}-{licenses}",
        "bidNtceOrd": "000",
        "rlOpengDt": date,
        "bssamt": 1000,
        "sucsfbidLwltRate": 87.745,
        "possible_floor_min_ratio": 0.86,
        "possible_floor_max_ratio": 0.90,
        "license_limit_count": 0 if licenses is None else 1,
        "cntrctCnclsMthdNm": contract,
        "sucsfbidMthdCd": method,
        "cnstrtsiteRgnNm": region,
        "license_list": licenses,
        "reNtceYn": "N",
        "rgnDutyJntcontrctYn": "N",
        "cmmnSpldmdMethdNm": "joint-none",
        "target_actual_floor_ratio": floor,
        "target_valid_bid_ratio": competitor,
    }


class DRFPipelineTest(unittest.TestCase):
    def test_exclusive_upper_amount_handles_exact_and_fractional_won(self) -> None:
        self.assertEqual(exclusive_upper_amount(0.91, 100_000), 91_000)
        self.assertEqual(exclusive_upper_amount(0.910007, 100_000), 91_001)

    def test_floor_range_targets_are_normalized_per_notice(self) -> None:
        rows = rows_from_records(
            [
                record("2026-01-01", floor=0.87, competitor=0.88),
                record("2026-01-02", floor=0.89, competitor=0.91),
            ]
        )
        targets = rows.targets(FLOOR_RANGE_POSITION)
        np.testing.assert_allclose(
            targets,
            np.asarray([[0.25, 0.5], [0.75, 1.25]]),
        )

    def test_date_split_boundaries_do_not_overlap(self) -> None:
        rows = rows_from_records(
            [
                record("2026-03-31T23:59:59"),
                record("2026-04-01T00:00:00"),
                record("2026-05-31T23:59:59"),
                record("2026-06-01T00:00:00"),
            ]
        )
        splits = split_model_rows(rows)
        self.assertEqual(len(splits.train), 1)
        self.assertEqual(len(splits.validation), 2)
        self.assertEqual(len(splits.test), 1)

    def test_preprocessor_learns_categories_and_licenses_from_train_only(self) -> None:
        train = rows_from_records(
            [
                record("2026-01-01", licenses="license-a"),
                record("2026-01-02", licenses="license-a | license-b"),
                record("2026-01-03", contract="contract-b", licenses=None),
            ]
        )
        unseen = rows_from_records(
            [
                record(
                    "2026-04-01",
                    contract="validation-only",
                    region="해외",
                    licenses="license-c",
                ),
                record("2026-04-02", licenses=None),
            ]
        )
        preprocessor = DRFPreprocessor(license_min_count=2)
        train_matrix = preprocessor.fit_transform(train)
        unseen_matrix = preprocessor.transform(unseen)

        self.assertEqual(preprocessor.common_licenses, ("license-a",))
        self.assertNotIn("license-c", preprocessor.common_licenses)
        self.assertEqual(train_matrix.shape[1], unseen_matrix.shape[1])
        self.assertTrue(np.isfinite(train_matrix).all())

        contract_other = preprocessor.feature_names.index(
            f"category__cntrctCnclsMthdNm={OTHER_CATEGORY}"
        )
        region_other = preprocessor.feature_names.index(
            f"category__site_sido={OTHER_CATEGORY}"
        )
        rare = preprocessor.feature_names.index("license__RARE")
        missing = preprocessor.feature_names.index("license__MISSING")
        self.assertEqual(unseen_matrix[0, contract_other], 1.0)
        self.assertEqual(unseen_matrix[0, region_other], 1.0)
        self.assertEqual(unseen_matrix[0, rare], 1.0)
        self.assertEqual(unseen_matrix[1, missing], 1.0)

        restored = DRFPreprocessor.from_dict(preprocessor.to_dict())
        np.testing.assert_array_equal(
            unseen_matrix,
            restored.transform(unseen),
        )

    def test_integer_bid_optimizer_finds_highest_maximum_score_amount(self) -> None:
        targets = np.asarray(
            [
                [0.87, 0.90],
                [0.88, 0.91],
                [0.86, 0.875],
            ]
        )
        weights = np.asarray([0.5, 0.3, 0.2])
        recommendation = optimize_bid(weights, targets, basis_amount=1000)
        self.assertEqual(recommendation.bid_amount, 899)
        self.assertAlmostEqual(recommendation.bid_ratio, 0.899)
        self.assertAlmostEqual(recommendation.score, 0.8)
        self.assertEqual(recommendation.supporting_observations, 2)

        self.assertEqual(assess_bid(899, 0.88, 0.90, 1000), "interval_hit")
        self.assertEqual(assess_bid(879, 0.88, 0.90, 1000), "below_floor")
        self.assertEqual(
            assess_bid(900, 0.88, 0.90, 1000), "above_competitor"
        )

    def test_normalized_optimizer_maps_positions_to_current_floor_range(self) -> None:
        targets = np.asarray([[0.25, 1.0], [0.5, 1.25]])
        recommendation = optimize_bid(
            np.asarray([0.6, 0.4]),
            targets,
            basis_amount=1000,
            target_coordinate=FLOOR_RANGE_POSITION,
            possible_floor_min_ratio=0.86,
            possible_floor_max_ratio=0.90,
        )
        self.assertEqual(recommendation.bid_amount, 899)
        self.assertAlmostEqual(recommendation.bid_ratio, 0.899)
        self.assertAlmostEqual(recommendation.score, 1.0)

    def test_drforest_accepts_two_targets_and_returns_normalized_weights(self) -> None:
        rng = np.random.default_rng(42)
        features = rng.normal(size=(40, 4))
        floor = 0.87 + 0.002 * features[:, 0]
        competitor = floor + 0.003 + np.abs(rng.normal(scale=0.001, size=40))
        targets = np.column_stack([floor, competitor])
        model = DistributionalRandomForest(
            n_estimators=3,
            min_samples_leaf=2,
            max_cutpoints=8,
            random_state=42,
        ).fit(features, targets)
        weights = model.predict_weights(features[:2])
        np.testing.assert_allclose(np.asarray(weights.sum(axis=1)).reshape(-1), 1.0)

        restored = pickle.loads(pickle.dumps(model))
        self.assertEqual(restored.n_outputs_, 2)
        self.assertEqual(restored.predict_weights(features[:2]).shape, (2, 40))

    def test_backtest_does_not_use_actual_targets_to_choose_bid(self) -> None:
        class FixedWeightModel:
            y_train_ = np.asarray([[0.87, 0.90], [0.88, 0.91]])

            def predict_weights(self, features: np.ndarray) -> sparse.csr_matrix:
                return sparse.csr_matrix(
                    np.tile(np.asarray([0.6, 0.4]), (len(features), 1))
                )

        metrics = backtest_model(
            FixedWeightModel(),
            np.zeros((2, 1)),
            np.asarray([[0.88, 0.90], [0.91, 0.93]]),
            np.asarray([1000, 1000]),
            batch_size=1,
        )
        self.assertEqual(metrics["rows"], 2)
        self.assertEqual(metrics["interval_hits"], 1)
        self.assertEqual(metrics["below_floor"], 1)
        self.assertAlmostEqual(metrics["interval_hit_rate"], 0.5)

    def test_normalized_backtest_uses_query_floor_range_without_target_leakage(self) -> None:
        class FixedWeightModel:
            y_train_ = np.asarray([[0.25, 1.0], [0.5, 1.25]])

            def predict_weights(self, features: np.ndarray) -> sparse.csr_matrix:
                return sparse.csr_matrix(
                    np.tile(np.asarray([0.6, 0.4]), (len(features), 1))
                )

        metrics = backtest_model(
            FixedWeightModel(),
            np.zeros((2, 1)),
            np.asarray([[0.88, 0.90], [0.91, 0.93]]),
            np.asarray([1000, 1000]),
            batch_size=1,
            target_coordinate=FLOOR_RANGE_POSITION,
            possible_floor_min_ratios=np.asarray([0.86, 0.86]),
            possible_floor_max_ratios=np.asarray([0.90, 0.90]),
        )
        self.assertEqual(metrics["interval_hits"], 1)
        self.assertEqual(metrics["below_floor"], 1)


if __name__ == "__main__":
    unittest.main()
