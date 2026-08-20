from __future__ import annotations

import unittest
from decimal import Decimal, ROUND_CEILING, localcontext

from construction_bid.bid_mc.reserve_floor import (
    LOCAL_PM3_8DOWN_7UP_V1,
    ReserveFloorSpec,
    simulate_reserve_floor,
    simulate_reserve_floors,
)


class ReserveFloorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = ReserveFloorSpec(
            basis_amount=303_941_000,
            a_value_total=12_345_678,
            lower_rate_pct="87.745",
        )

    def test_seed_is_reproducible_and_selection_is_without_replacement(self) -> None:
        first = simulate_reserve_floor(self.spec, seed=20260814)
        second = simulate_reserve_floor(self.spec, seed=20260814)

        self.assertEqual(first, second)
        self.assertEqual(first.rule_version, LOCAL_PM3_8DOWN_7UP_V1)
        self.assertEqual(len(first.selected_candidate_numbers), 4)
        self.assertEqual(len(set(first.selected_candidate_numbers)), 4)
        self.assertTrue(
            all(1 <= number <= 15 for number in first.selected_candidate_numbers)
        )
        self.assertEqual(
            first.selected_candidate_amounts,
            tuple(
                first.candidate_amounts[number - 1]
                for number in first.selected_candidate_numbers
            ),
        )

    def test_candidates_obey_strata_bounds_and_amount_rounding(self) -> None:
        sample = simulate_reserve_floor(self.spec, seed=73)
        self.assertEqual(set(sample.candidate_strata), set(range(15)))

        for stratum, rate, amount in zip(
            sample.candidate_strata,
            sample.candidate_rates_pct,
            sample.candidate_amounts,
            strict=True,
        ):
            if stratum < 8:
                lower = Decimal("-3") + Decimal(stratum) * Decimal("0.375")
                upper = lower + Decimal("0.375")
                self.assertLessEqual(lower, rate)
                self.assertLess(rate, upper)
            else:
                positive_index = stratum - 8
                lower = Decimal(3 * positive_index) / Decimal(7)
                upper = Decimal(3 * (positive_index + 1)) / Decimal(7)
                self.assertLess(lower, rate)
                self.assertLessEqual(rate, upper)

            raw_amount = Decimal(self.spec.basis_amount) * (
                Decimal(1) + rate / Decimal(100)
            )
            expected = int(
                (raw_amount / Decimal(100)).to_integral_value(
                    rounding=ROUND_CEILING
                )
            ) * 100
            self.assertEqual(amount, expected)
            self.assertEqual(amount % 100, 0)

        self.assertEqual(
            sample.planned_amount * 4,
            sum(sample.selected_candidate_amounts),
        )
        self.assertGreaterEqual(sample.planned_ratio, Decimal("0.97"))
        self.assertLessEqual(sample.planned_ratio, Decimal("1.03"))

    def test_statistical_planned_price_mean_is_about_point_999(self) -> None:
        spec = ReserveFloorSpec(
            basis_amount=100_000_000,
            a_value_total=0,
            lower_rate_pct="87.745",
        )
        samples = simulate_reserve_floors(spec, samples=20_000, seed=1901)
        mean_ratio = sum(item.planned_ratio for item in samples) / Decimal(
            len(samples)
        )

        self.assertAlmostEqual(float(mean_ratio), 0.999, delta=0.0002)

    def test_a_adjusted_floor_formula_and_inclusive_rounding(self) -> None:
        sample = simulate_reserve_floor(self.spec, seed=91)
        expected_raw = Decimal(self.spec.a_value_total) + (
            (Decimal(sample.planned_amount) - Decimal(self.spec.a_value_total))
            * Decimal("87.745")
            / Decimal(100)
        )
        expected_floor = int(
            expected_raw.to_integral_value(rounding=ROUND_CEILING)
        )

        self.assertEqual(sample.floor_raw_amount, expected_raw)
        self.assertEqual(sample.floor_amount, expected_floor)
        with localcontext() as context:
            context.prec = 50
            expected_floor_ratio = expected_raw / Decimal(self.spec.basis_amount)
            expected_inclusive_ratio = Decimal(expected_floor) / Decimal(
                self.spec.basis_amount
            )
        self.assertEqual(sample.floor_ratio, expected_floor_ratio)
        self.assertEqual(sample.inclusive_floor_ratio, expected_inclusive_ratio)

    def test_spec_rejects_invalid_inputs_and_unknown_rule(self) -> None:
        with self.assertRaises(ValueError):
            ReserveFloorSpec(0, 0, "87.745")
        with self.assertRaises(ValueError):
            ReserveFloorSpec(1_000, 1_001, "87.745")
        with self.assertRaises(ValueError):
            ReserveFloorSpec(1_000, 0, "0")
        with self.assertRaises(ValueError):
            ReserveFloorSpec(1_000, 0, "87.745", rule_version="unknown")


if __name__ == "__main__":
    unittest.main()
