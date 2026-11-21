from __future__ import annotations

import unittest

import numpy as np

from construction_bid.evaluation.backtest_notice_survival_group_kfold import (
    WeightedCdf,
    _basis_band,
    _exact_positions_by_notice,
    _shrunk_cdf,
    grouped_fold_indices,
)
from construction_bid.experiments.run_pooled_bid_cdf_baseline import SmoothCdf


class NoticeSurvivalGroupKFoldTests(unittest.TestCase):
    @staticmethod
    def _cdf(values: list[float]) -> SmoothCdf:
        return SmoothCdf(
            grid=np.asarray([0.0, 1.0]),
            values=np.asarray(values, dtype=np.float64),
            bandwidth=0.01,
            method="test",
            exact_rows=10,
            censored_rows=0,
            unresolved_left_mass=0.0,
        )

    def test_groups_never_cross_fold_and_all_rows_are_tested_once(self) -> None:
        groups = np.asarray(["a", "a", "b", "c", "c", "d", "e"])
        splits = grouped_fold_indices(groups, folds=3, random_state=42)
        tested: list[int] = []
        for train, test in splits:
            self.assertFalse(
                set(groups[train].tolist()) & set(groups[test].tolist())
            )
            tested.extend(test.tolist())
        self.assertEqual(sorted(tested), list(range(len(groups))))

    def test_split_is_deterministic(self) -> None:
        groups = np.asarray([str(index // 2) for index in range(20)])
        left = grouped_fold_indices(groups, folds=5, random_state=7)
        right = grouped_fold_indices(groups, folds=5, random_state=7)
        for (_, left_test), (_, right_test) in zip(left, right, strict=True):
            np.testing.assert_array_equal(left_test, right_test)

    def test_basis_bands_use_fixed_boundaries(self) -> None:
        np.testing.assert_array_equal(
            _basis_band(
                np.asarray(
                    [49_999_999, 50_000_000, 99_999_999, 100_000_000,
                     199_999_999, 200_000_000]
                )
            ),
            [0, 1, 1, 2, 2, 3],
        )

    def test_local_cdf_is_shrunk_toward_global(self) -> None:
        global_cdf = self._cdf([0.0, 1.0])
        local_cdf = self._cdf([0.0, 0.0])
        mixture = _shrunk_cdf(
            global_cdf,
            [(local_cdf, 200)],
            shrinkage_notices=200.0,
        )
        self.assertIsInstance(mixture, WeightedCdf)
        # Reliability is 0.5; averaging the shrunk local estimate with the
        # global estimate leaves 75% global and 25% local weight.
        self.assertAlmostEqual(float(mixture.evaluate(1.0)), 0.75)

    def test_exact_positions_use_full_notice_key(self) -> None:
        common = {
            "notice_no": np.asarray(["n", "n", "n"]),
            "notice_order": np.asarray(["0", "0", "0"]),
            "classification_no": np.asarray(["0", "0", "0"]),
            "rebid_no": np.asarray(["0", "0", "1"]),
        }
        events = {
            **common,
            "exact_position": np.asarray([0.4, 0.2, 0.8]),
        }
        notices = {
            key: np.asarray([values[0], values[2]])
            for key, values in common.items()
        }
        grouped = _exact_positions_by_notice(events, notices)
        np.testing.assert_allclose(grouped[0], [0.2, 0.4])
        np.testing.assert_allclose(grouped[1], [0.8])


if __name__ == "__main__":
    unittest.main()
