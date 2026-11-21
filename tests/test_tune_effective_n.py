from __future__ import annotations

import unittest

import numpy as np

from construction_bid.evaluation.tune_effective_n import (
    choose_validation_alpha,
    effective_competitor_counts,
    parse_alpha_grid,
)


class EffectiveNTests(unittest.TestCase):
    def test_alpha_one_preserves_counts(self) -> None:
        counts = np.asarray([1, 2, 10, 100, 900])
        np.testing.assert_array_equal(
            effective_competitor_counts(counts, 1.0), counts
        )

    def test_smaller_alpha_reduces_large_counts(self) -> None:
        counts = np.asarray([1, 10, 100])
        transformed = effective_competitor_counts(counts, 0.5)
        np.testing.assert_array_equal(transformed, [1, 3, 10])

    def test_validation_tie_prefers_independent_baseline(self) -> None:
        records = [
            {"alpha": 0.7, "interval_hit_rate": 0.05, "estimated_score": 0.2},
            {"alpha": 1.0, "interval_hit_rate": 0.05, "estimated_score": 0.1},
        ]
        self.assertEqual(choose_validation_alpha(records), 1.0)

    def test_alpha_parser_requires_one(self) -> None:
        with self.assertRaises(Exception):
            parse_alpha_grid("0.5,0.7")
        self.assertEqual(parse_alpha_grid("1,0.5"), (0.5, 1.0))


if __name__ == "__main__":
    unittest.main()
