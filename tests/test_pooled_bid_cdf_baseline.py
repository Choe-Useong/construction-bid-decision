from __future__ import annotations

import unittest

import numpy as np

from construction_bid.experiments.run_pooled_bid_cdf_baseline import (
    _probability_generating_lookup,
    fit_smooth_cdf,
    maximize_competition_score,
    maximize_pairwise_score,
    recommend_actual_n_oracle,
    reverse_km_masses,
)


class PooledBidCdfBaselineTests(unittest.TestCase):
    def test_reverse_km_matches_empirical_masses_without_censoring(self) -> None:
        estimate = reverse_km_masses(
            np.asarray([0.2, 0.4, 0.6, 0.8]),
            np.empty(0),
        )
        np.testing.assert_allclose(estimate.positions, [0.2, 0.4, 0.6, 0.8])
        np.testing.assert_allclose(estimate.masses, np.full(4, 0.25))
        self.assertAlmostEqual(estimate.unresolved_left_mass, 0.0)

    def test_left_censoring_preserves_hidden_lower_tail_mass(self) -> None:
        estimate = reverse_km_masses(
            np.asarray([0.6, 0.8]),
            np.asarray([0.4, 0.5]),
        )
        np.testing.assert_allclose(estimate.positions, [0.6, 0.8])
        np.testing.assert_allclose(estimate.masses, [0.25, 0.25])
        self.assertAlmostEqual(estimate.unresolved_left_mass, 0.5)

    def test_smoothed_cdf_is_bounded_monotone_and_censor_aware(self) -> None:
        exact = np.asarray([0.6, 0.8])
        visible = fit_smooth_cdf(exact, bandwidth=0.005)
        censored = fit_smooth_cdf(
            exact,
            np.asarray([0.4, 0.5]),
            bandwidth=0.005,
        )
        grid = np.linspace(0.0, 1.0, 1001)
        values = censored.evaluate(grid)
        self.assertTrue(np.all(np.diff(values) >= -1e-12))
        self.assertGreaterEqual(float(np.min(values)), 0.0)
        self.assertLessEqual(float(np.max(values)), 1.0)
        self.assertGreater(float(censored.evaluate(0.5)), float(visible.evaluate(0.5)))

    def test_pairwise_score_matches_direct_definition(self) -> None:
        cdf = fit_smooth_cdf(
            np.linspace(0.0, 1.0, 2001),
            bandwidth=0.002,
            decision_min=0.0,
            decision_max=1.0,
        )
        floors = np.asarray([0.2, 0.4, 0.6])
        candidates = np.asarray([0.3, 0.5, 0.7])
        result = maximize_pairwise_score(floors, cdf, candidates)
        expected = []
        for candidate in candidates:
            values = [
                0.0
                if floor > candidate
                else 1.0
                - float(cdf.evaluate(candidate))
                + float(cdf.evaluate(floor))
                for floor in floors
            ]
            expected.append(np.mean(values))
        np.testing.assert_allclose(result.scores, expected)
        self.assertIn(result.best_position, candidates)

    def test_optimizer_breaks_equal_score_ties_upward(self) -> None:
        cdf = fit_smooth_cdf(
            np.asarray([2.0, 2.1, 2.2]),
            bandwidth=0.002,
            decision_min=0.0,
            decision_max=1.0,
        )
        result = maximize_pairwise_score(
            np.asarray([0.0]),
            cdf,
            np.asarray([0.1, 0.2, 0.3]),
        )
        self.assertEqual(result.best_position, 0.3)
        self.assertAlmostEqual(result.best_score, 1.0)

    def test_fixed_one_competitor_matches_pairwise_optimizer(self) -> None:
        cdf = fit_smooth_cdf(
            np.linspace(0.0, 1.0, 2001),
            bandwidth=0.002,
            decision_min=0.0,
            decision_max=1.0,
        )
        floors = np.linspace(0.2, 0.7, 5001)
        candidates = np.linspace(0.0, 1.0, 1001)
        pairwise = maximize_pairwise_score(floors, cdf, candidates)
        competition = maximize_competition_score(
            floors,
            cdf,
            candidates,
            np.asarray([1]),
        )
        self.assertAlmostEqual(competition.best_position, pairwise.best_position, 3)
        self.assertAlmostEqual(competition.best_score, pairwise.best_score, 3)

    def test_more_competitors_move_optimum_downward(self) -> None:
        cdf = fit_smooth_cdf(
            np.linspace(0.0, 1.0, 2001),
            bandwidth=0.002,
            decision_min=0.0,
            decision_max=1.0,
        )
        floors = np.clip(
            np.random.default_rng(7).normal(0.45, 0.12, 20_000),
            0.0,
            1.0,
        )
        candidates = np.linspace(0.0, 1.0, 1001)
        one = maximize_competition_score(
            floors, cdf, candidates, np.asarray([1])
        )
        fifty = maximize_competition_score(
            floors, cdf, candidates, np.asarray([50])
        )
        self.assertLess(fifty.best_position, one.best_position)

    def test_precomputed_pgf_matches_internal_lookup(self) -> None:
        cdf = fit_smooth_cdf(
            np.linspace(0.0, 1.0, 2001),
            bandwidth=0.002,
            decision_min=0.0,
            decision_max=1.0,
        )
        floors = np.linspace(0.1, 0.8, 4096)
        candidates = np.linspace(0.0, 1.0, 1001)
        counts = np.asarray([5, 10, 20, 50])
        expected = maximize_competition_score(
            floors, cdf, candidates, counts, pgf_grid_size=2001
        )
        lookup = _probability_generating_lookup(counts, size=2001)
        actual = maximize_competition_score(
            floors,
            cdf,
            candidates,
            counts,
            pgf_grid_size=2001,
            pgf_lookup=lookup,
        )
        self.assertEqual(actual.best_position, expected.best_position)
        np.testing.assert_allclose(actual.scores, expected.scores)

    def test_actual_n_oracle_uses_each_notice_competitor_count(self) -> None:
        cdf = fit_smooth_cdf(
            np.linspace(0.0, 1.0, 2001),
            bandwidth=0.002,
            decision_min=0.0,
            decision_max=1.0,
        )
        floors = np.tile(
            np.clip(
                np.random.default_rng(11).normal(0.45, 0.12, 4096),
                0.0,
                1.0,
            ),
            (2, 1),
        )
        result = recommend_actual_n_oracle(
            floors,
            cdf,
            np.linspace(0.0, 1.0, 1001),
            np.asarray([5, 100]),
        )
        np.testing.assert_array_equal(result.competitor_counts, [5, 100])
        self.assertEqual(result.positions.shape, (2,))
        self.assertLess(result.positions[1], result.positions[0])


if __name__ == "__main__":
    unittest.main()
