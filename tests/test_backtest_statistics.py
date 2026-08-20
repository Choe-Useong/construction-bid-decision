from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import duckdb

from construction_bid.evaluation.backtest_statistics import (
    bootstrap_strategy_metrics,
    write_records_parquet,
)


class BacktestStatisticsTest(unittest.TestCase):
    def test_single_strategy_cluster_bootstrap_is_reproducible(self) -> None:
        outcomes = [
            "interval_hit",
            "below_floor",
            "above_competitor",
            "interval_hit",
        ]
        clusters = ["A", "B", "C", "A"]
        first = bootstrap_strategy_metrics(
            outcomes, clusters, resamples=500, random_state=7
        )
        second = bootstrap_strategy_metrics(
            outcomes, clusters, resamples=500, random_state=7
        )
        self.assertEqual(first, second)
        self.assertEqual(first["rows"], 4)
        self.assertEqual(first["clusters"], 3)
        self.assertEqual(first["point_counts"]["interval_hit"], 2)
        interval = first["intervals"]["interval_hit_rate"]
        self.assertLessEqual(interval["ci_lower"], 0.5)
        self.assertGreaterEqual(interval["ci_upper"], 0.5)

    def test_prediction_parquet_preserves_numeric_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.parquet"
            write_records_parquet(
                path,
                [
                    {
                        "bidNtceNo": "A",
                        "bid_amount": 123,
                        "bid_ratio": 0.89,
                        "outcome": "interval_hit",
                    }
                ],
            )
            connection = duckdb.connect()
            try:
                row = connection.execute(
                    "SELECT bid_amount, bid_ratio, outcome FROM read_parquet(?)",
                    [str(path)],
                ).fetchone()
                types = connection.execute(
                    "DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]
                ).fetchall()
            finally:
                connection.close()
            self.assertEqual(row, (123, 0.89, "interval_hit"))
            self.assertEqual(dict((name, kind) for name, kind, *_ in types)["bid_amount"], "BIGINT")


if __name__ == "__main__":
    unittest.main()
