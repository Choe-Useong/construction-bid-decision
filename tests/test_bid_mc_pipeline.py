from __future__ import annotations

import unittest

import numpy as np

from construction_bid.bid_mc.pipeline import (
    build_bidder_training_masks,
    integer_success_intervals,
    inverse_cdf_from_quantiles,
    maximize_interval_coverage,
    recover_unconditional_clear_probability,
    sample_minimum_valid_gap,
    sample_minimum_valid_gap_given_clear,
    select_max_coverage_bid,
)


class BidMonteCarloPipelineTests(unittest.TestCase):
    def test_inverse_cdf_monotonizes_crossing_predictions(self) -> None:
        predictions = np.asarray(
            [
                [1.0, 3.0, 2.0],
                [10.0, 20.0, 30.0],
            ]
        )
        actual = inverse_cdf_from_quantiles(
            [0.0, 0.5, 1.0],
            predictions,
            np.asarray([[0.25, 0.75], [0.25, 0.75]]),
        )
        np.testing.assert_allclose(actual[0], [2.0, 3.0])
        np.testing.assert_allclose(actual[1], [15.0, 25.0])

    def test_inverse_cdf_interpolates_left_tail_from_zero_and_caps_right(self) -> None:
        actual = inverse_cdf_from_quantiles(
            [0.2, 0.8],
            [4.0, 10.0],
            [0.1, 0.2, 0.9],
        )
        np.testing.assert_allclose(actual, [2.0, 4.0, 10.0])

    def test_minimum_gap_sampling_is_seed_reproducible(self) -> None:
        options = {
            "clear_probabilities": [0.35, 0.8],
            "participant_counts": [8, 3],
            "gap_quantile_levels": [0.0, 0.5, 1.0],
            "conditional_gap_quantiles": [[1.0, 3.0, 8.0], [2.0, 4.0, 6.0]],
            "sample_count": 500,
            "random_state": 917,
        }
        first = sample_minimum_valid_gap(**options)
        second = sample_minimum_valid_gap(**options)
        np.testing.assert_array_equal(first.clear_counts, second.clear_counts)
        np.testing.assert_array_equal(first.no_clear, second.no_clear)
        np.testing.assert_array_equal(first.gaps, second.gaps)

    def test_minimum_gap_preserves_no_clear_mass(self) -> None:
        sampled = sample_minimum_valid_gap(
            clear_probabilities=[0.0, 1.0, 0.5],
            participant_counts=[12, 4, 0],
            gap_quantile_levels=[0.0, 1.0],
            conditional_gap_quantiles=[1.0, 2.0],
            sample_count=200,
            random_state=42,
        )
        self.assertTrue(sampled.no_clear[0].all())
        self.assertTrue(np.isposinf(sampled.gaps[0]).all())
        self.assertFalse(sampled.no_clear[1].any())
        self.assertTrue(np.isfinite(sampled.gaps[1]).all())
        self.assertTrue(sampled.no_clear[2].all())
        np.testing.assert_allclose(sampled.no_clear_probability, [1.0, 0.0, 1.0])

    def test_no_clear_probability_matches_binomial_mass(self) -> None:
        sampled = sample_minimum_valid_gap(
            clear_probabilities=0.25,
            participant_counts=4,
            gap_quantile_levels=[0.0, 1.0],
            conditional_gap_quantiles=[0.1, 0.2],
            sample_count=10,
            random_state=3,
        )
        self.assertAlmostEqual(sampled.no_clear_probability[0], 0.75**4)

    def test_conditional_minimum_gap_removes_no_clear_and_returns_weight(self) -> None:
        first = sample_minimum_valid_gap_given_clear(
            clear_probabilities=[0.25, 0.8],
            participant_counts=[4, 2],
            gap_quantile_levels=[0.0, 0.5, 1.0],
            conditional_gap_quantiles=[[1.0, 3.0, 8.0], [2.0, 4.0, 6.0]],
            sample_count=500,
            random_state=73,
        )
        second = sample_minimum_valid_gap_given_clear(
            clear_probabilities=[0.25, 0.8],
            participant_counts=[4, 2],
            gap_quantile_levels=[0.0, 0.5, 1.0],
            conditional_gap_quantiles=[[1.0, 3.0, 8.0], [2.0, 4.0, 6.0]],
            sample_count=500,
            random_state=73,
        )
        np.testing.assert_array_equal(first.gaps, second.gaps)
        self.assertTrue(np.isfinite(first.gaps).all())
        np.testing.assert_allclose(
            first.completion_probability,
            [1.0 - 0.75**4, 1.0 - 0.2**2],
        )

    def test_recovers_unconditional_probability_from_completed_rows(self) -> None:
        unconditional = np.asarray([0.05, 0.25, 0.8])
        counts = np.asarray([2, 4, 20])
        conditional = unconditional / (1.0 - (1.0 - unconditional) ** counts)

        recovered = recover_unconditional_clear_probability(conditional, counts)

        np.testing.assert_allclose(recovered, unconditional, atol=1e-12)

    def test_integer_interval_respects_one_won_boundaries_and_cap(self) -> None:
        intervals = integer_success_intervals(
            floor_amounts=[100.0, 100.01, 100.0, 100.0],
            competitor_amounts=[101.0, 101.01, 100.0, np.inf],
            price_cap_amounts=[999.0, 999.0, 999.0, 103.9],
        )
        np.testing.assert_array_equal(intervals.lower, [100, 101, 100, 100])
        np.testing.assert_array_equal(intervals.upper, [100, 101, 99, 103])
        np.testing.assert_array_equal(intervals.valid, [True, True, False, True])

    def test_integer_interval_snaps_float_noise_near_exact_won(self) -> None:
        intervals = integer_success_intervals(
            floor_amounts=[100.00000000000003],
            competitor_amounts=[101.00000000000003],
            price_cap_amounts=[200.00000000000003],
        )
        self.assertEqual(intervals.lower[0], 100)
        self.assertEqual(intervals.upper[0], 100)

    def test_sweep_line_prefers_highest_amount_when_coverage_ties(self) -> None:
        result = select_max_coverage_bid(
            floor_amounts=[100.0, 101.0, 105.0],
            competitor_amounts=[103.0, 104.0, 107.0],
            price_cap_amounts=[200.0, 200.0, 200.0],
        )
        # [100,102] and [101,103] overlap at 101..102. Choose 102.
        self.assertEqual(result.bid_amount, 102)
        self.assertEqual(result.covered_scenarios, 2)
        self.assertAlmostEqual(result.coverage_probability, 2 / 3)

    def test_invalid_intervals_stay_in_coverage_denominator(self) -> None:
        intervals = integer_success_intervals(
            floor_amounts=[100.0, 100.0],
            competitor_amounts=[100.0, 102.0],
            price_cap_amounts=[200.0, 200.0],
        )
        result = maximize_interval_coverage(intervals)
        self.assertEqual(result.bid_amount, 101)
        self.assertEqual(result.covered_scenarios, 1)
        self.assertAlmostEqual(result.coverage_probability, 0.5)

    def test_floor_miss_is_classifier_negative_but_not_gap_target(self) -> None:
        masks = build_bidder_training_masks(
            is_valid=[True, False, False, False],
            invalid_reason=[None, " 낙찰하한선 미달 ", "서류미비", None],
        )
        np.testing.assert_array_equal(
            masks.classifier_mask, [True, True, False, False]
        )
        np.testing.assert_array_equal(masks.classifier_target, [1, 0, 0, 0])
        np.testing.assert_array_equal(masks.gap_mask, [True, False, False, False])
        np.testing.assert_array_equal(
            masks.floor_miss_mask, [False, True, False, False]
        )

    def test_other_invalid_rows_can_be_validity_negatives(self) -> None:
        masks = build_bidder_training_masks(
            is_valid=[True, False, False],
            invalid_reason=[None, "낙찰하한선 미달", "예가초과"],
            include_other_invalid_as_negative=True,
        )
        np.testing.assert_array_equal(masks.classifier_mask, [True, True, True])
        np.testing.assert_array_equal(masks.classifier_target, [1, 0, 0])
        np.testing.assert_array_equal(masks.gap_mask, [True, False, False])


if __name__ == "__main__":
    unittest.main()
