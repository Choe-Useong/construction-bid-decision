from __future__ import annotations

import unittest

import numpy as np

from construction_bid.evaluation.backtest_floor_baseline import (
    BaselineRows,
    evaluate_delta,
    evaluate_range_position,
    tune_delta,
    tune_range_position,
)


class FloorBaselineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = BaselineRows(
            bid_notice_no=np.asarray(["A", "B", "C"], dtype=object),
            bid_notice_order=np.asarray(["000", "000", "000"], dtype=object),
            opening_date=np.asarray(
                ["2026-01-01", "2026-01-02", "2026-01-03"],
                dtype="datetime64[D]",
            ),
            basis_amount=np.asarray([1_000, 1_000, 1_000]),
            a_value_total=np.zeros(3),
            lower_rate=np.full(3, 90.0),
            actual_floor_ratio=np.asarray([0.899, 0.901, 0.901]),
            competitor_ratio=np.asarray([0.902, 0.903, 0.904]),
            possible_floor_min_ratio=np.full(3, 0.89),
            possible_floor_max_ratio=np.full(3, 0.91),
        )

    def test_zero_delta_uses_basis_price_floor(self) -> None:
        metrics = evaluate_delta(self.rows, 0.0)
        self.assertEqual(metrics.interval_hits, 1)
        self.assertEqual(metrics.below_floor, 2)
        self.assertEqual(metrics.above_competitor, 0)

    def test_grid_selects_delta_on_training_rows(self) -> None:
        best, _ = tune_delta(
            self.rows,
            minimum_bps=0.0,
            maximum_bps=30.0,
            coarse_step_bps=10.0,
            fine_window_bps=10.0,
            fine_step_bps=1.0,
        )
        self.assertEqual(best.interval_hits, 3)
        self.assertAlmostEqual(best.delta_bps, 10.0)

    def test_range_position_uses_a_normalized_floor_range(self) -> None:
        metrics = evaluate_range_position(self.rows, 0.55)
        self.assertEqual(metrics.interval_hits, 3)
        self.assertAlmostEqual(metrics.mean_bid_ratio, 0.901)

    def test_range_grid_selects_highest_tied_position(self) -> None:
        best, _ = tune_range_position(
            self.rows,
            minimum=0.5,
            maximum=0.6,
            step=0.01,
        )
        self.assertEqual(best.interval_hits, 3)
        self.assertAlmostEqual(best.position, 0.55)


if __name__ == "__main__":
    unittest.main()
