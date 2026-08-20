from __future__ import annotations

import unittest

import numpy as np

from drforest.criteria import Criterion, Split

from construction_bid.drf.criterion import (
    StrictUpperBoundCriterion,
    estimate_median_bandwidth,
)


class FixedSplitCriterion(Criterion):
    def __init__(self, split: Split) -> None:
        self.split = split

    def best_split(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        features: list[int],
        rng: np.random.Generator,
        min_leaf: int,
        threshold_bounds: np.ndarray | None,
        max_cutpoints: int | None = None,
    ) -> Split:
        return self.split


class DRFCriterionTest(unittest.TestCase):
    def test_sampled_bandwidth_is_reproducible(self) -> None:
        rng = np.random.default_rng(7)
        targets = rng.normal(size=(2_000, 2))
        first = estimate_median_bandwidth(
            targets,
            max_pairs=10_000,
            random_state=42,
        )
        second = estimate_median_bandwidth(
            targets,
            max_pairs=10_000,
            random_state=42,
        )
        self.assertTrue(first.sampled)
        self.assertEqual(first.evaluated_pairs, 10_000)
        self.assertEqual(first.sigma, second.sigma)

    def test_exact_bandwidth_retains_zero_distances_between_rows(self) -> None:
        targets = np.asarray([[0.0], [0.0], [2.0]])
        estimate = estimate_median_bandwidth(targets, max_pairs=10)
        self.assertFalse(estimate.sampled)
        self.assertEqual(estimate.sigma, 2.0)

    def test_strict_upper_bound_is_repaired_by_one_float_step(self) -> None:
        upper = 0.9
        criterion = StrictUpperBoundCriterion(
            FixedSplitCriterion(Split(feature=2, threshold=upper, score=1.0))
        )
        X = np.zeros((4, 3))
        X[:, 2] = [0.7, 0.8, 0.85, 1.0]
        split = criterion.best_split(
            X,
            np.zeros((4, 2)),
            [0, 2],
            np.random.default_rng(42),
            1,
            np.asarray([[-np.inf, np.inf], [0.8, upper]]),
        )
        assert split is not None
        self.assertEqual(split.threshold, np.nextafter(upper, -np.inf))
        self.assertEqual(criterion.repair_count, 1)

    def test_valid_threshold_is_not_changed(self) -> None:
        criterion = StrictUpperBoundCriterion(
            FixedSplitCriterion(Split(feature=0, threshold=0.85, score=1.0))
        )
        split = criterion.best_split(
            np.asarray([[0.7], [0.8], [0.9], [1.0]]),
            np.zeros((4, 2)),
            [0],
            np.random.default_rng(42),
            1,
            np.asarray([[0.8, 0.9]]),
        )
        assert split is not None
        self.assertEqual(split.threshold, 0.85)
        self.assertEqual(criterion.repair_count, 0)

    def test_split_sample_strict_upper_bound_is_repaired(self) -> None:
        boundary = 0.859901
        feature_values = np.concatenate(
            (
                np.full(153, 0.85),
                np.full(4, boundary),
                np.full(20, 0.87),
            )
        )
        criterion = StrictUpperBoundCriterion(
            FixedSplitCriterion(
                Split(feature=0, threshold=boundary, score=1.0)
            )
        )

        split = criterion.best_split(
            feature_values[:, None],
            np.zeros((feature_values.shape[0], 2)),
            [0],
            np.random.default_rng(42),
            24,
            np.asarray([[0.84, np.nextafter(boundary, np.inf)]]),
        )

        assert split is not None
        self.assertEqual(split.threshold, np.nextafter(boundary, -np.inf))
        left_count = int((feature_values <= split.threshold).sum())
        self.assertEqual((left_count, feature_values.shape[0] - left_count), (153, 24))
        self.assertEqual(criterion.repair_count, 1)


if __name__ == "__main__":
    unittest.main()
