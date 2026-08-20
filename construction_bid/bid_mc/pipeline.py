from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class MinimumGapSamples:
    """Monte Carlo draws of the minimum gap among clearing competitors."""

    gaps: FloatArray
    no_clear: BoolArray
    no_clear_probability: FloatArray
    clear_counts: IntArray


@dataclass(frozen=True)
class ConditionalMinimumGapSamples:
    """Minimum-gap draws conditional on at least one valid competitor."""

    gaps: FloatArray
    completion_probability: FloatArray


@dataclass(frozen=True)
class IntegerSuccessIntervals:
    """Inclusive integer bid intervals for independent Monte Carlo scenarios."""

    lower: IntArray
    upper: IntArray
    valid: BoolArray

    def __len__(self) -> int:
        return len(self.lower)


@dataclass(frozen=True)
class MaxCoverageBid:
    """Highest integer bid attaining maximum scenario coverage."""

    bid_amount: int | None
    covered_scenarios: int
    total_scenarios: int
    covered_weight: float
    total_weight: float

    @property
    def coverage_probability(self) -> float:
        if self.total_weight <= 0.0:
            return 0.0
        return self.covered_weight / self.total_weight


@dataclass(frozen=True)
class BidderTrainingMasks:
    """Masks and targets for the clearance and positive-gap models."""

    classifier_mask: BoolArray
    classifier_target: NDArray[np.int8]
    gap_mask: BoolArray
    floor_miss_mask: BoolArray


def monotonize_quantile_predictions(predictions: ArrayLike) -> FloatArray:
    """Make each row of quantile predictions nondecreasing.

    The correction is deliberately deterministic and minimal: every crossing
    value is raised to the greatest prediction at an earlier quantile.
    """

    values = np.asarray(predictions, dtype=np.float64)
    if values.ndim not in (1, 2):
        raise ValueError("quantile predictions must be one- or two-dimensional")
    if values.shape[-1] == 0:
        raise ValueError("quantile predictions must contain at least one quantile")
    if not np.isfinite(values).all():
        raise ValueError("quantile predictions must be finite")
    return np.maximum.accumulate(values, axis=-1)


def inverse_cdf_from_quantiles(
    quantile_levels: ArrayLike,
    quantile_predictions: ArrayLike,
    probabilities: ArrayLike,
    *,
    lower_anchor: float | None = 0.0,
) -> FloatArray:
    """Linearly invert row-wise predicted quantiles at CDF probabilities.

    Predictions are monotonized before interpolation. By default, a quantile
    curve beginning above probability zero is extended linearly from the
    non-negative gap anchor ``(0, 0)``; pass ``lower_anchor=None`` to clip the
    left tail instead. The right tail is always capped at the last predicted
    quantile. For multiple prediction rows, probabilities must be a scalar,
    one value per row, or an array whose first dimension is the row. A single
    prediction row may be evaluated on an arbitrary probability grid.
    """

    levels = _validated_quantile_levels(quantile_levels)
    raw_predictions = np.asarray(quantile_predictions, dtype=np.float64)
    predictions_were_1d = raw_predictions.ndim == 1
    monotone = monotonize_quantile_predictions(raw_predictions)
    if monotone.ndim == 1:
        monotone = monotone[None, :]
    if monotone.shape[1] != len(levels):
        raise ValueError(
            "quantile prediction width must equal the number of quantile levels"
        )
    interpolation_levels, interpolation_predictions = _anchored_quantiles(
        levels, monotone, lower_anchor
    )

    requested = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(requested).all():
        raise ValueError("CDF probabilities must be finite")
    if np.any((requested < 0.0) | (requested > 1.0)):
        raise ValueError("CDF probabilities must lie in [0, 1]")

    rows = monotone.shape[0]
    if requested.ndim == 0:
        output = np.asarray(
            [
                np.interp(float(requested), interpolation_levels, row)
                for row in interpolation_predictions
            ],
            dtype=np.float64,
        )
        return output[0] if predictions_were_1d else output

    if rows == 1:
        output = np.interp(
            requested.reshape(-1),
            interpolation_levels,
            interpolation_predictions[0],
        ).reshape(requested.shape)
        return output

    if requested.shape[0] != rows:
        raise ValueError(
            "CDF probability arrays must have one leading entry per prediction row"
        )
    if requested.ndim == 1:
        return np.asarray(
            [
                np.interp(
                    requested[index],
                    interpolation_levels,
                    interpolation_predictions[index],
                )
                for index in range(rows)
            ],
            dtype=np.float64,
        )

    flat = requested.reshape(rows, -1)
    output = np.empty_like(flat)
    for index in range(rows):
        output[index] = np.interp(
            flat[index], interpolation_levels, interpolation_predictions[index]
        )
    return output.reshape(requested.shape)


def sample_minimum_valid_gap(
    clear_probabilities: ArrayLike,
    participant_counts: ArrayLike,
    gap_quantile_levels: ArrayLike,
    conditional_gap_quantiles: ArrayLike,
    *,
    sample_count: int,
    random_state: int | np.random.Generator | None = None,
) -> MinimumGapSamples:
    """Sample the minimum positive gap among clearing competitors.

    Each scenario has ``N`` exchangeable competitors. A competitor clears the
    floor with probability ``p`` and, conditional on clearing, draws a positive
    gap from the supplied row-wise quantile curve. Clearance counts therefore
    follow ``Binomial(N, p)``. Zero-clear draws retain their exact probability
    ``(1-p)**N`` and are represented by ``gap=+inf`` rather than being silently
    conditioned away.
    """

    if not isinstance(sample_count, (int, np.integer)) or sample_count <= 0:
        raise ValueError("sample_count must be a positive integer")
    probabilities = _as_row_vector(clear_probabilities, "clear probabilities")
    counts_float = _as_row_vector(participant_counts, "participant counts")
    gap_predictions = np.asarray(conditional_gap_quantiles, dtype=np.float64)
    if gap_predictions.ndim == 1:
        gap_predictions = gap_predictions[None, :]
    if gap_predictions.ndim != 2 or gap_predictions.shape[1] == 0:
        raise ValueError("conditional gap quantiles must be one- or two-dimensional")

    rows = max(len(probabilities), len(counts_float), gap_predictions.shape[0])
    probabilities = _broadcast_rows(probabilities, rows, "clear probabilities")
    counts_float = _broadcast_rows(counts_float, rows, "participant counts")
    if gap_predictions.shape[0] == 1 and rows > 1:
        gap_predictions = np.broadcast_to(
            gap_predictions, (rows, gap_predictions.shape[1])
        )
    elif gap_predictions.shape[0] != rows:
        raise ValueError("conditional gap quantiles cannot be broadcast across rows")

    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("clear probabilities must lie in [0, 1]")
    if np.any(counts_float < 0.0) or not np.equal(
        counts_float, np.floor(counts_float)
    ).all():
        raise ValueError("participant counts must be non-negative integers")
    participant_counts_int = counts_float.astype(np.int64)

    levels = _validated_quantile_levels(gap_quantile_levels)
    if gap_predictions.shape[1] != len(levels):
        raise ValueError(
            "conditional gap prediction width must equal the quantile level count"
        )
    monotone_gaps = np.maximum(
        monotonize_quantile_predictions(gap_predictions), 0.0
    )

    generator = _random_generator(random_state)
    clear_counts = generator.binomial(
        participant_counts_int[:, None],
        probabilities[:, None],
        size=(rows, int(sample_count)),
    ).astype(np.int64, copy=False)
    no_clear = clear_counts == 0
    no_clear_probability = np.power(
        1.0 - probabilities, participant_counts_int, dtype=np.float64
    )

    uniforms = generator.random((rows, int(sample_count)))
    minimum_cdf_probabilities = np.zeros_like(uniforms)
    positive = ~no_clear
    minimum_cdf_probabilities[positive] = -np.expm1(
        np.log1p(-uniforms[positive]) / clear_counts[positive]
    )
    gaps = inverse_cdf_from_quantiles(
        levels,
        monotone_gaps,
        minimum_cdf_probabilities,
        lower_anchor=0.0,
    )
    gaps = np.asarray(gaps, dtype=np.float64)
    gaps[no_clear] = np.inf
    return MinimumGapSamples(
        gaps=gaps,
        no_clear=no_clear,
        no_clear_probability=no_clear_probability,
        clear_counts=clear_counts,
    )


def sample_minimum_valid_gap_given_clear(
    clear_probabilities: ArrayLike,
    participant_counts: ArrayLike,
    gap_quantile_levels: ArrayLike,
    conditional_gap_quantiles: ArrayLike,
    *,
    sample_count: int,
    random_state: int | np.random.Generator | None = None,
) -> ConditionalMinimumGapSamples:
    """Sample the minimum gap conditional on at least one valid competitor.

    The returned completion probability is ``1 - (1-p)**N``. It can be used
    as an importance weight when unconditional floor draws are evaluated on a
    completed-opening population. This avoids inventing an unconditional
    no-clear mass from bidder rows that are observed only after completion.
    """

    if not isinstance(sample_count, (int, np.integer)) or sample_count <= 0:
        raise ValueError("sample_count must be a positive integer")
    probabilities = _as_row_vector(clear_probabilities, "clear probabilities")
    counts_float = _as_row_vector(participant_counts, "participant counts")
    gap_predictions = np.asarray(conditional_gap_quantiles, dtype=np.float64)
    if gap_predictions.ndim == 1:
        gap_predictions = gap_predictions[None, :]
    if gap_predictions.ndim != 2 or gap_predictions.shape[1] == 0:
        raise ValueError("conditional gap quantiles must be one- or two-dimensional")

    rows = max(len(probabilities), len(counts_float), gap_predictions.shape[0])
    probabilities = _broadcast_rows(probabilities, rows, "clear probabilities")
    counts_float = _broadcast_rows(counts_float, rows, "participant counts")
    if gap_predictions.shape[0] == 1 and rows > 1:
        gap_predictions = np.broadcast_to(
            gap_predictions, (rows, gap_predictions.shape[1])
        )
    elif gap_predictions.shape[0] != rows:
        raise ValueError("conditional gap quantiles cannot be broadcast across rows")
    if np.any((probabilities <= 0.0) | (probabilities > 1.0)):
        raise ValueError("conditional clear probabilities must lie in (0, 1]")
    if np.any(counts_float < 1.0) or not np.equal(
        counts_float, np.floor(counts_float)
    ).all():
        raise ValueError("conditional participant counts must be positive integers")
    counts = counts_float.astype(np.int64)
    levels = _validated_quantile_levels(gap_quantile_levels)
    if gap_predictions.shape[1] != len(levels):
        raise ValueError(
            "conditional gap prediction width must equal the quantile level count"
        )
    monotone_gaps = np.maximum(
        monotonize_quantile_predictions(gap_predictions), 0.0
    )

    no_clear_probability = np.power(1.0 - probabilities, counts)
    completion_probability = 1.0 - no_clear_probability
    if np.any(completion_probability <= 0.0):
        raise ValueError("completion probability must be positive")
    generator = _random_generator(random_state)
    uniforms = generator.random((rows, int(sample_count)))
    conditional_survival = (
        no_clear_probability[:, None]
        + (1.0 - uniforms) * completion_probability[:, None]
    )
    minimum_cdf_probabilities = (
        1.0
        - np.power(conditional_survival, 1.0 / counts[:, None])
    ) / probabilities[:, None]
    minimum_cdf_probabilities = np.clip(
        minimum_cdf_probabilities, 0.0, 1.0
    )
    gaps = inverse_cdf_from_quantiles(
        levels,
        monotone_gaps,
        minimum_cdf_probabilities,
        lower_anchor=0.0,
    )
    return ConditionalMinimumGapSamples(
        gaps=np.asarray(gaps, dtype=np.float64),
        completion_probability=completion_probability,
    )


def recover_unconditional_clear_probability(
    conditional_valid_probabilities: ArrayLike,
    participant_counts: ArrayLike,
    *,
    iterations: int = 64,
) -> FloatArray:
    """Invert ``q=p/(1-(1-p)**N)`` for completed-opening bidder labels.

    Row-wise classifiers trained only on openings with at least one valid bid
    estimate the conditional marginal ``q=P(valid_i | K>=1)``. Under the
    exchangeable independent-competitor approximation this function recovers
    the unconditional Bernoulli probability ``p`` by monotone bisection.
    """

    conditional = _as_row_vector(
        conditional_valid_probabilities, "conditional valid probabilities"
    )
    counts_float = _as_row_vector(participant_counts, "participant counts")
    rows = max(len(conditional), len(counts_float))
    conditional = _broadcast_rows(
        conditional, rows, "conditional valid probabilities"
    )
    counts_float = _broadcast_rows(counts_float, rows, "participant counts")
    if np.any(counts_float < 2.0) or not np.equal(
        counts_float, np.floor(counts_float)
    ).all():
        raise ValueError("probability inversion requires integer N >= 2")
    if np.any((conditional < 0.0) | (conditional > 1.0)):
        raise ValueError("conditional valid probabilities must lie in [0, 1]")
    if not isinstance(iterations, (int, np.integer)) or iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    counts = counts_float.astype(np.int64)
    lower_bound = 1.0 / counts
    targets = np.clip(conditional, lower_bound, 1.0)
    low = np.zeros(rows, dtype=np.float64)
    high = np.ones(rows, dtype=np.float64)
    for _ in range(int(iterations)):
        middle = (low + high) / 2.0
        safe_middle = np.minimum(middle, 1.0 - np.finfo(np.float64).eps)
        completion = -np.expm1(counts * np.log1p(-safe_middle))
        implied = np.divide(
            middle,
            completion,
            out=lower_bound.copy(),
            where=completion > 0.0,
        )
        move_low = implied < targets
        low[move_low] = middle[move_low]
        high[~move_low] = middle[~move_low]
    result = (low + high) / 2.0
    result[targets <= lower_bound] = 0.0
    result[targets >= 1.0] = 1.0
    return result


def integer_success_intervals(
    floor_amounts: ArrayLike,
    competitor_amounts: ArrayLike,
    price_cap_amounts: ArrayLike,
) -> IntegerSuccessIntervals:
    """Convert continuous success bounds to inclusive integer-won intervals.

    For each scenario the returned interval is
    ``[ceil(F), min(ceil(C) - 1, floor(P))]``. A positive-infinite competitor
    amount represents a no-clear scenario, so only the price cap limits its
    upper endpoint. Empty intervals remain in the result with ``valid=False``.
    """

    floors, competitors, caps = np.broadcast_arrays(
        np.asarray(floor_amounts, dtype=np.float64),
        np.asarray(competitor_amounts, dtype=np.float64),
        np.asarray(price_cap_amounts, dtype=np.float64),
    )
    if floors.ndim == 0:
        floors = floors.reshape(1)
        competitors = competitors.reshape(1)
        caps = caps.reshape(1)
    else:
        floors = floors.reshape(-1)
        competitors = competitors.reshape(-1)
        caps = caps.reshape(-1)
    if not np.isfinite(floors).all() or not np.isfinite(caps).all():
        raise ValueError("floor and price-cap amounts must be finite")
    if np.isnan(competitors).any() or np.isneginf(competitors).any():
        raise ValueError("competitor amounts must be finite or positive infinity")
    _validate_int64_amount_range(floors, "floor amounts")
    _validate_int64_amount_range(caps, "price-cap amounts")
    finite_competitors = np.isfinite(competitors)
    _validate_int64_amount_range(
        competitors[finite_competitors], "competitor amounts"
    )

    floors = _snap_near_integers(floors)
    caps = _snap_near_integers(caps)
    competitors = competitors.copy()
    competitors[finite_competitors] = _snap_near_integers(
        competitors[finite_competitors]
    )
    lower = np.ceil(floors).astype(np.int64)
    cap_upper = np.floor(caps).astype(np.int64)
    competitor_upper = cap_upper.copy()
    competitor_upper[finite_competitors] = (
        np.ceil(competitors[finite_competitors]).astype(np.int64) - 1
    )
    upper = np.minimum(competitor_upper, cap_upper)
    return IntegerSuccessIntervals(lower=lower, upper=upper, valid=lower <= upper)


def maximize_interval_coverage(
    intervals: IntegerSuccessIntervals,
    *,
    scenario_weights: ArrayLike | None = None,
) -> MaxCoverageBid:
    """Select the highest integer amount with maximum inclusive coverage.

    Coverage is computed with a sweep line over interval start and ``end+1``
    events. Invalid intervals contribute to the denominator but never cover a
    bid. Optional non-negative weights may represent unequal scenario mass.
    """

    _validate_intervals(intervals)
    total = len(intervals)
    if scenario_weights is None:
        weights = np.ones(total, dtype=np.float64)
    else:
        weights = np.asarray(scenario_weights, dtype=np.float64)
        if weights.ndim != 1 or len(weights) != total:
            raise ValueError("scenario weights must contain one value per interval")
        if not np.isfinite(weights).all() or np.any(weights < 0.0):
            raise ValueError("scenario weights must be finite and non-negative")
    total_weight = float(np.sum(weights))
    if total_weight <= 0.0:
        raise ValueError("scenario weights must have positive total mass")

    active = intervals.valid & (weights > 0.0)
    if not np.any(active):
        return MaxCoverageBid(
            bid_amount=None,
            covered_scenarios=0,
            total_scenarios=total,
            covered_weight=0.0,
            total_weight=total_weight,
        )
    upper = intervals.upper[active]
    if np.any(upper == np.iinfo(np.int64).max):
        raise ValueError("interval upper endpoint is too large for a sweep event")
    points = np.concatenate((intervals.lower[active], upper + 1))
    deltas = np.concatenate((weights[active], -weights[active]))
    unique_points, inverse = np.unique(points, return_inverse=True)
    event_weights = np.zeros(len(unique_points), dtype=np.float64)
    np.add.at(event_weights, inverse, deltas)
    coverage = np.cumsum(event_weights)[:-1]
    segment_upper = unique_points[1:] - 1
    maximum = float(np.max(coverage))
    tied = np.isclose(coverage, maximum, rtol=1e-12, atol=1e-12)
    bid_amount = int(np.max(segment_upper[tied]))

    covered_mask = (
        intervals.valid
        & (intervals.lower <= bid_amount)
        & (bid_amount <= intervals.upper)
    )
    return MaxCoverageBid(
        bid_amount=bid_amount,
        covered_scenarios=int(np.count_nonzero(covered_mask)),
        total_scenarios=total,
        covered_weight=float(np.sum(weights[covered_mask])),
        total_weight=total_weight,
    )


def select_max_coverage_bid(
    floor_amounts: ArrayLike,
    competitor_amounts: ArrayLike,
    price_cap_amounts: ArrayLike,
    *,
    scenario_weights: ArrayLike | None = None,
) -> MaxCoverageBid:
    """Convert scenario bounds and select their maximum-coverage integer bid."""

    return maximize_interval_coverage(
        integer_success_intervals(
            floor_amounts, competitor_amounts, price_cap_amounts
        ),
        scenario_weights=scenario_weights,
    )


def build_bidder_training_masks(
    is_valid: ArrayLike,
    invalid_reason: ArrayLike,
    *,
    floor_miss_reasons: Iterable[str] = ("낙찰하한선 미달",),
    include_other_invalid_as_negative: bool = False,
) -> BidderTrainingMasks:
    """Build censor-aware masks for bidder-level model training.

    Valid rows are positive clearance labels and positive-gap targets. Explicit
    floor-miss rows are retained as negative clearance labels even when their
    bid amount is censored. Other invalid reasons are excluded by default, or
    retained as negative valid-competitor labels when requested. Only valid
    rows become positive-gap targets.
    """

    valid = _as_boolean_array(is_valid)
    reasons = np.asarray(invalid_reason, dtype=object)
    if reasons.ndim == 0:
        reasons = reasons.reshape(1)
    else:
        reasons = reasons.reshape(-1)
    if len(valid) != len(reasons):
        raise ValueError("is_valid and invalid_reason must have equal length")
    normalized_floor_misses = {
        str(reason).strip() for reason in floor_miss_reasons if str(reason).strip()
    }
    if not normalized_floor_misses:
        raise ValueError("floor_miss_reasons must contain at least one value")
    normalized_reasons = np.asarray(
        ["" if value is None else str(value).strip() for value in reasons],
        dtype=object,
    )
    floor_miss = (~valid) & np.isin(
        normalized_reasons, tuple(normalized_floor_misses)
    )
    classifier_mask = (
        np.ones(len(valid), dtype=np.bool_)
        if include_other_invalid_as_negative
        else valid | floor_miss
    )
    return BidderTrainingMasks(
        classifier_mask=classifier_mask,
        classifier_target=valid.astype(np.int8),
        gap_mask=valid.copy(),
        floor_miss_mask=floor_miss,
    )


def _validated_quantile_levels(levels: ArrayLike) -> FloatArray:
    values = np.asarray(levels, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("quantile levels must be a non-empty one-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError("quantile levels must be finite")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("quantile levels must lie in [0, 1]")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError("quantile levels must be strictly increasing")
    return values


def _anchored_quantiles(
    levels: FloatArray,
    predictions: FloatArray,
    lower_anchor: float | None,
) -> tuple[FloatArray, FloatArray]:
    if lower_anchor is None or levels[0] == 0.0:
        return levels, predictions
    anchor = float(lower_anchor)
    if not np.isfinite(anchor):
        raise ValueError("lower_anchor must be finite or None")
    if np.any(predictions[:, 0] < anchor):
        raise ValueError("lower_anchor cannot exceed the first predicted quantile")
    anchored_levels = np.concatenate((np.asarray([0.0]), levels))
    anchors = np.full((len(predictions), 1), anchor, dtype=np.float64)
    return anchored_levels, np.concatenate((anchors, predictions), axis=1)


def _as_row_vector(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        array = array.reshape(1)
    elif array.ndim != 1:
        raise ValueError(f"{name} must be scalar or one-dimensional")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _broadcast_rows(values: FloatArray, rows: int, name: str) -> FloatArray:
    if len(values) == rows:
        return values
    if len(values) == 1:
        return np.full(rows, values[0], dtype=np.float64)
    raise ValueError(f"{name} cannot be broadcast across rows")


def _random_generator(
    random_state: int | np.random.Generator | None,
) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def _validate_int64_amount_range(values: FloatArray, name: str) -> None:
    if values.size == 0:
        return
    limit = float(np.iinfo(np.int64).max - 1)
    if np.any(np.abs(values) > limit):
        raise ValueError(f"{name} exceed the supported int64 range")


def _snap_near_integers(values: FloatArray) -> FloatArray:
    output = np.asarray(values, dtype=np.float64).copy()
    nearest = np.rint(output)
    tolerance = np.maximum(1e-7, 8.0 * np.spacing(np.abs(output)))
    close = np.abs(output - nearest) <= tolerance
    output[close] = nearest[close]
    return output


def _validate_intervals(intervals: IntegerSuccessIntervals) -> None:
    if not isinstance(intervals, IntegerSuccessIntervals):
        raise TypeError("intervals must be an IntegerSuccessIntervals instance")
    if intervals.lower.ndim != 1 or intervals.upper.ndim != 1:
        raise ValueError("interval endpoints must be one-dimensional")
    if intervals.valid.ndim != 1:
        raise ValueError("interval validity mask must be one-dimensional")
    if not (len(intervals.lower) == len(intervals.upper) == len(intervals.valid)):
        raise ValueError("interval arrays must have equal length")


def _as_boolean_array(values: ArrayLike) -> BoolArray:
    array = np.asarray(values)
    if array.ndim == 0:
        array = array.reshape(1)
    else:
        array = array.reshape(-1)
    if np.issubdtype(array.dtype, np.bool_):
        return array.astype(np.bool_, copy=False)
    if np.issubdtype(array.dtype, np.number):
        numeric = np.asarray(array, dtype=np.float64)
        if not np.isfinite(numeric).all() or not np.isin(numeric, (0.0, 1.0)).all():
            raise ValueError("numeric is_valid values must be 0 or 1")
        return numeric.astype(np.bool_)

    true_values = {"1", "true", "t", "y", "yes"}
    false_values = {"0", "false", "f", "n", "no", "", "none", "null"}
    result = np.empty(len(array), dtype=np.bool_)
    for index, value in enumerate(array):
        normalized = "none" if value is None else str(value).strip().lower()
        if normalized in true_values:
            result[index] = True
        elif normalized in false_values:
            result[index] = False
        else:
            raise ValueError(f"unsupported is_valid value: {value!r}")
    return result
