from __future__ import annotations

import unittest

import numpy as np

from construction_bid.evaluation.validate_strategy_uncertainty import (
    bootstrap_selector_indices,
    circular_moving_block_indices,
    white_reality_check,
)


class StrategyUncertaintyTests(unittest.TestCase):
    def test_circular_blocks_preserve_local_adjacency(self) -> None:
        sampled = circular_moving_block_indices(
            7, 3, np.random.default_rng(7)
        )
        self.assertEqual(len(sampled), 7)
        for start in (0, 3):
            block = sampled[start : start + 3]
            np.testing.assert_array_equal(
                block[1:], (block[:-1] + 1) % 7
            )

    def test_selector_uses_highest_tied_position(self) -> None:
        hits = np.asarray(
            [
                [0.0, 2.0, 2.0],
                [0.0, 3.0, 3.0],
                [0.0, 1.0, 1.0],
            ]
        )
        selected = bootstrap_selector_indices(
            hits,
            np.asarray([4.0, 5.0, 3.0]),
            resamples=20,
            block_months=2,
            random_state=11,
        )
        np.testing.assert_array_equal(selected, np.full(20, 2))

    def test_wide_selector_prefers_broad_bootstrap_peak(self) -> None:
        hits = np.asarray(
            [
                [0.0, 5.0, 0.0, 4.0, 4.0, 4.0, 0.0],
                [0.0, 5.0, 0.0, 4.0, 4.0, 4.0, 0.0],
                [0.0, 5.0, 0.0, 4.0, 4.0, 4.0, 0.0],
            ]
        )
        grid = np.arange(7, dtype=float) * 0.01
        selected = bootstrap_selector_indices(
            hits,
            np.full(3, 10.0),
            resamples=10,
            block_months=2,
            random_state=17,
            wide_radius=0.01,
            candidates=grid,
        )
        np.testing.assert_array_equal(selected, np.full(10, 4))

    def test_reality_check_detects_uniformly_better_strategy(self) -> None:
        rows = np.full(12, 100.0)
        benchmark = np.full(12, 2.0)
        strategies = np.asarray(
            [np.full(12, 5.0), np.full(12, 1.0)]
        )
        result = white_reality_check(
            strategies,
            benchmark,
            rows,
            ("better", "worse"),
            block_months=3,
            resamples=999,
            random_state=13,
        )
        self.assertEqual(result["observed_best_strategy"], "better")
        self.assertEqual(result["familywise_p_value"], 0.001)


if __name__ == "__main__":
    unittest.main()
