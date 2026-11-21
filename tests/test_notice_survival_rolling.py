from __future__ import annotations

import unittest

from construction_bid.evaluation.backtest_notice_survival_rolling import (
    outcome_metrics,
    rolling_periods,
)


class NoticeSurvivalRollingTests(unittest.TestCase):
    def test_periods_include_short_final_period(self) -> None:
        periods = rolling_periods("2025-04-01", "2026-08-01", 3)
        self.assertEqual(len(periods), 6)
        self.assertEqual(str(periods[0][0]), "2025-04-01")
        self.assertEqual(str(periods[0][1]), "2025-07-01")
        self.assertEqual(str(periods[-1][0]), "2026-07-01")
        self.assertEqual(str(periods[-1][1]), "2026-08-01")

    def test_outcome_metrics_aggregate_rows(self) -> None:
        metrics = outcome_metrics(
            ["interval_hit", "below_floor", "above_competitor", "interval_hit"]
        )
        self.assertEqual(metrics["rows"], 4)
        self.assertEqual(metrics["interval_hits"], 2)
        self.assertEqual(metrics["interval_hit_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
