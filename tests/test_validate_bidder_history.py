from __future__ import annotations

import unittest

import numpy as np

from construction_bid.evaluation.validate_bidder_history import strict_history_features


class BidderHistoryTest(unittest.TestCase):
    def test_history_excludes_current_and_same_time_rows(self) -> None:
        dates = np.asarray(
            [
                "2025-01-01T10:00",
                "2025-01-01T10:00",
                "2025-01-02T10:00",
                "2025-01-03T10:00",
            ],
            dtype="datetime64[m]",
        )
        companies = np.asarray(["A", "A", "A", "B"], dtype=object)
        targets = np.asarray([0.4, 0.6, 0.8, 0.3])

        history = strict_history_features(dates, companies, targets)

        self.assertEqual(history[0, 0], 0.0)
        self.assertEqual(history[1, 0], 0.0)
        self.assertAlmostEqual(history[2, 0], np.log1p(2))
        self.assertAlmostEqual(history[2, 1], 0.5)
        self.assertAlmostEqual(history[2, 3], 0.5)
        self.assertEqual(history[3, 0], 0.0)

    def test_history_requires_chronological_rows(self) -> None:
        with self.assertRaises(ValueError):
            strict_history_features(
                np.asarray(["2025-01-02", "2025-01-01"], dtype="datetime64[D]"),
                np.asarray(["A", "A"], dtype=object),
                np.asarray([0.4, 0.5]),
            )


if __name__ == "__main__":
    unittest.main()
