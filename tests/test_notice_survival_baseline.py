from __future__ import annotations

import unittest

import numpy as np

from construction_bid.experiments.run_notice_survival_baseline import (
    NoticeSurvivalCurve,
    _historical_fixed_choice,
    estimate_notice_survival,
    maximize_notice_survival_from_floor_cdf,
    maximize_notice_survival_score,
)


class NoticeSurvivalBaselineTests(unittest.TestCase):
    def test_curve_counts_each_notice_once(self) -> None:
        curve = estimate_notice_survival(
            np.asarray([0.2, 0.4, 0.6]),
            np.asarray([0.5, 0.8, 0.7]),
            np.asarray([0.3, 0.5, 0.7]),
            prior_weight=0.0,
        )
        np.testing.assert_array_equal(curve.floor_pass_counts, [1, 2, 3])
        np.testing.assert_array_equal(curve.success_counts, [1, 1, 1])
        np.testing.assert_allclose(curve.conditional_survival, [1.0, 0.5, 1 / 3])

    def test_strict_competitor_boundary_is_a_failure(self) -> None:
        curve = estimate_notice_survival(
            np.asarray([0.1]),
            np.asarray([0.4]),
            np.asarray([0.4]),
            prior_weight=0.0,
        )
        self.assertEqual(curve.success_counts[0], 0)

    def test_score_multiplies_floor_pass_and_conditional_survival(self) -> None:
        curve = NoticeSurvivalCurve(
            positions=np.asarray([0.2, 0.4]),
            floor_pass_counts=np.asarray([10, 10]),
            success_counts=np.asarray([8, 4]),
            conditional_survival=np.asarray([0.8, 0.4]),
        )
        choice = maximize_notice_survival_score(
            np.asarray([0.1, 0.3, 0.5, 0.7]),
            curve,
            minimum_floor_passes=1,
        )
        np.testing.assert_allclose(choice.theoretical_floor_pass, [0.25, 0.5])
        np.testing.assert_allclose(choice.scores, [0.2, 0.2])
        self.assertEqual(choice.best_position, 0.4)

    def test_minimum_floor_passes_excludes_sparse_tail(self) -> None:
        curve = NoticeSurvivalCurve(
            positions=np.asarray([0.1, 0.2]),
            floor_pass_counts=np.asarray([1, 20]),
            success_counts=np.asarray([1, 10]),
            conditional_survival=np.asarray([1.0, 0.5]),
        )
        choice = maximize_notice_survival_score(
            np.asarray([0.0, 0.15, 0.25]),
            curve,
            minimum_floor_passes=10,
        )
        self.assertEqual(choice.best_position, 0.2)

    def test_precomputed_floor_cdf_uses_same_score_definition(self) -> None:
        curve = NoticeSurvivalCurve(
            positions=np.asarray([0.2, 0.4]),
            floor_pass_counts=np.asarray([10, 20]),
            success_counts=np.asarray([8, 8]),
            conditional_survival=np.asarray([0.8, 0.4]),
        )
        choice = maximize_notice_survival_from_floor_cdf(
            np.asarray([0.25, 0.75]),
            curve,
            minimum_floor_passes=1,
        )
        np.testing.assert_allclose(choice.scores, [0.2, 0.3])
        self.assertEqual(choice.best_position, 0.4)

    def test_historical_fixed_maximizes_notice_hits(self) -> None:
        curve = NoticeSurvivalCurve(
            positions=np.asarray([0.2, 0.3, 0.4]),
            floor_pass_counts=np.asarray([10, 20, 30]),
            success_counts=np.asarray([5, 8, 8]),
            conditional_survival=np.asarray([0.5, 0.4, 8 / 30]),
        )
        position, rate = _historical_fixed_choice(curve, 40)
        self.assertEqual(position, 0.4)
        self.assertEqual(rate, 0.2)


if __name__ == "__main__":
    unittest.main()
