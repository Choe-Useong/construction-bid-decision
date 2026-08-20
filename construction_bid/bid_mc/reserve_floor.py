from __future__ import annotations

import random
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from typing import TypeAlias


LOCAL_PM3_8DOWN_7UP_V1 = "local_pm3_8down_7up_v1"

_CANDIDATE_COUNT = 15
_DRAW_COUNT = 4
_RATE_TICKS_PER_PERCENT = 1_000
_RATE_TICKS_PER_FACTOR = 100_000
_CANDIDATE_AMOUNT_UNIT = 100

DecimalLike: TypeAlias = Decimal | int | float | str


def _positive_tick_bins() -> tuple[tuple[int, ...], ...]:
    bins: list[tuple[int, ...]] = []
    for index in range(7):
        lower = Fraction(index * 3_000, 7)
        upper = Fraction((index + 1) * 3_000, 7)
        first = lower.numerator // lower.denominator + 1
        last = upper.numerator // upper.denominator
        bins.append(tuple(range(first, last + 1)))
    return tuple(bins)


_LOWER_RATE_TICK_BINS = tuple(
    tuple(range(-3_000 + index * 375, -3_000 + (index + 1) * 375))
    for index in range(8)
)
_UPPER_RATE_TICK_BINS = _positive_tick_bins()
_RATE_TICK_BINS = _LOWER_RATE_TICK_BINS + _UPPER_RATE_TICK_BINS


def _as_decimal(value: DecimalLike, name: str) -> Decimal:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be numeric, not bool")
    try:
        result = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception as exc:
        raise TypeError(f"{name} must be a finite decimal value") from exc
    if not result.is_finite():
        raise ValueError(f"{name} must be finite")
    return result


def _require_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _ceil_div(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


def _candidate_amount(basis_amount: int, rate_tick: int) -> int:
    # A rate tick is 0.001 percentage point, so its price factor denominator
    # is 100,000. Candidate prices are rounded upward to a 100-won unit.
    scaled = basis_amount * (_RATE_TICKS_PER_FACTOR + rate_tick)
    units = _ceil_div(
        scaled,
        _RATE_TICKS_PER_FACTOR * _CANDIDATE_AMOUNT_UNIT,
    )
    return units * _CANDIDATE_AMOUNT_UNIT


@dataclass(frozen=True, slots=True)
class ReserveFloorSpec:
    basis_amount: int
    a_value_total: int
    lower_rate_pct: DecimalLike
    rule_version: str = LOCAL_PM3_8DOWN_7UP_V1

    def __post_init__(self) -> None:
        basis_amount = _require_integer(self.basis_amount, "basis_amount")
        a_value_total = _require_integer(self.a_value_total, "a_value_total")
        lower_rate_pct = _as_decimal(self.lower_rate_pct, "lower_rate_pct")

        if basis_amount <= 0:
            raise ValueError("basis_amount must be positive")
        if a_value_total < 0 or a_value_total > basis_amount:
            raise ValueError("a_value_total must be between zero and basis_amount")
        if not Decimal("0") < lower_rate_pct <= Decimal("100"):
            raise ValueError("lower_rate_pct must be greater than 0 and at most 100")
        if self.rule_version != LOCAL_PM3_8DOWN_7UP_V1:
            raise ValueError(f"Unsupported reserve-price rule: {self.rule_version}")

        object.__setattr__(self, "lower_rate_pct", lower_rate_pct)


@dataclass(frozen=True, slots=True)
class ReserveFloorSample:
    rule_version: str
    basis_amount: int
    a_value_total: int
    lower_rate_pct: Decimal
    candidate_strata: tuple[int, ...]
    candidate_rates_pct: tuple[Decimal, ...]
    candidate_amounts: tuple[int, ...]
    selected_candidate_numbers: tuple[int, ...]
    selected_candidate_rates_pct: tuple[Decimal, ...]
    selected_candidate_amounts: tuple[int, ...]
    planned_amount: int
    planned_ratio: Decimal
    floor_raw_amount: Decimal
    floor_amount: int
    floor_ratio: Decimal
    inclusive_floor_ratio: Decimal


def _validate_seed(seed: int) -> int:
    return _require_integer(seed, "seed")


def _simulate_one(spec: ReserveFloorSpec, rng: random.Random) -> ReserveFloorSample:
    generated: list[tuple[int, int, int]] = []
    for stratum, rate_ticks in enumerate(_RATE_TICK_BINS):
        rate_tick = rng.choice(rate_ticks)
        generated.append(
            (stratum, rate_tick, _candidate_amount(spec.basis_amount, rate_tick))
        )

    # G2B candidate numbers are modeled as an independent random arrangement.
    rng.shuffle(generated)
    selected_numbers = tuple(sorted(rng.sample(range(1, _CANDIDATE_COUNT + 1), 4)))
    selected = tuple(generated[number - 1] for number in selected_numbers)

    candidate_strata = tuple(item[0] for item in generated)
    candidate_rates = tuple(
        Decimal(item[1]) / Decimal(_RATE_TICKS_PER_PERCENT) for item in generated
    )
    candidate_amounts = tuple(item[2] for item in generated)
    selected_rates = tuple(
        Decimal(item[1]) / Decimal(_RATE_TICKS_PER_PERCENT) for item in selected
    )
    selected_amounts = tuple(item[2] for item in selected)

    selected_total = sum(selected_amounts)
    if selected_total % _DRAW_COUNT:
        raise ArithmeticError("Selected 100-won candidate amounts must have an integer mean")
    planned_amount = selected_total // _DRAW_COUNT

    with localcontext() as context:
        context.prec = 50
        basis_decimal = Decimal(spec.basis_amount)
        a_value_decimal = Decimal(spec.a_value_total)
        planned_decimal = Decimal(planned_amount)
        floor_raw = a_value_decimal + (
            (planned_decimal - a_value_decimal)
            * spec.lower_rate_pct
            / Decimal(100)
        )
        floor_amount = int(floor_raw.to_integral_value(rounding=ROUND_CEILING))
        planned_ratio = planned_decimal / basis_decimal
        floor_ratio = floor_raw / basis_decimal
        inclusive_floor_ratio = Decimal(floor_amount) / basis_decimal

    return ReserveFloorSample(
        rule_version=spec.rule_version,
        basis_amount=spec.basis_amount,
        a_value_total=spec.a_value_total,
        lower_rate_pct=spec.lower_rate_pct,
        candidate_strata=candidate_strata,
        candidate_rates_pct=candidate_rates,
        candidate_amounts=candidate_amounts,
        selected_candidate_numbers=selected_numbers,
        selected_candidate_rates_pct=selected_rates,
        selected_candidate_amounts=selected_amounts,
        planned_amount=planned_amount,
        planned_ratio=planned_ratio,
        floor_raw_amount=floor_raw,
        floor_amount=floor_amount,
        floor_ratio=floor_ratio,
        inclusive_floor_ratio=inclusive_floor_ratio,
    )


def simulate_reserve_floor(spec: ReserveFloorSpec, *, seed: int) -> ReserveFloorSample:
    """Return one deterministic theoretical reserve-price and floor sample."""

    return _simulate_one(spec, random.Random(_validate_seed(seed)))


def simulate_reserve_floors(
    spec: ReserveFloorSpec,
    *,
    samples: int,
    seed: int,
) -> tuple[ReserveFloorSample, ...]:
    """Return a reproducible sequence drawn from one seeded random stream."""

    samples = _require_integer(samples, "samples")
    if samples <= 0:
        raise ValueError("samples must be positive")
    rng = random.Random(_validate_seed(seed))
    return tuple(_simulate_one(spec, rng) for _ in range(samples))


__all__ = [
    "LOCAL_PM3_8DOWN_7UP_V1",
    "ReserveFloorSample",
    "ReserveFloorSpec",
    "simulate_reserve_floor",
    "simulate_reserve_floors",
]
