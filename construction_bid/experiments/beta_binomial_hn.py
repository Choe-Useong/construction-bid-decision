from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import betaln, gammaln

from construction_bid.drf.pipeline import DRFPipelineError
from construction_bid.experiments.run_pooled_bid_cdf_baseline import (
    CompetitionOptimization,
    SmoothCdf,
)


@dataclass(frozen=True)
class BetaBinomialFit:
    concentration: float
    intraclass_correlation: float
    composite_log_likelihood: float
    independent_log_likelihood: float
    observations: int
    notices: int


@dataclass(frozen=True)
class IntervalCountObservations:
    probabilities: np.ndarray
    interval_counts: np.ndarray
    participant_counts: np.ndarray
    notice_indices: np.ndarray


def _log_combination(total: np.ndarray, selected: np.ndarray) -> np.ndarray:
    return (
        gammaln(total + 1.0)
        - gammaln(selected + 1.0)
        - gammaln(total - selected + 1.0)
    )


def beta_binomial_logpmf(
    selected: np.ndarray,
    total: np.ndarray,
    probabilities: np.ndarray,
    concentration: float,
) -> np.ndarray:
    k = np.asarray(selected, dtype=np.float64)
    n = np.asarray(total, dtype=np.float64)
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    if k.shape != n.shape or p.shape != n.shape:
        raise ValueError("beta-binomial arrays must have identical shapes")
    if (
        not math.isfinite(concentration)
        or concentration <= 0.0
        or np.any(n < 1.0)
        or np.any(k < 0.0)
        or np.any(k > n)
    ):
        raise ValueError("invalid beta-binomial parameters")
    alpha = p * concentration
    beta = (1.0 - p) * concentration
    return (
        _log_combination(n, k)
        + betaln(k + alpha, n - k + beta)
        - betaln(alpha, beta)
    )


def fit_beta_binomial(
    observations: IntervalCountObservations,
    *,
    minimum_concentration: float = 0.05,
    maximum_concentration: float = 100_000.0,
) -> BetaBinomialFit:
    p = np.asarray(observations.probabilities, dtype=np.float64)
    k = np.asarray(observations.interval_counts, dtype=np.int64)
    n = np.asarray(observations.participant_counts, dtype=np.int64)
    notice_indices = np.asarray(observations.notice_indices, dtype=np.int64)
    if not (p.shape == k.shape == n.shape == notice_indices.shape) or len(p) == 0:
        raise ValueError("beta-binomial fitting requires aligned observations")
    if minimum_concentration <= 0 or maximum_concentration <= minimum_concentration:
        raise ValueError("invalid beta-binomial concentration bounds")

    log_combination = _log_combination(n.astype(np.float64), k.astype(np.float64))
    clipped = np.clip(p, 1e-9, 1.0 - 1e-9)

    def negative_log_likelihood(log_concentration: float) -> float:
        concentration = math.exp(log_concentration)
        alpha = clipped * concentration
        beta = (1.0 - clipped) * concentration
        values = (
            log_combination
            + betaln(k + alpha, n - k + beta)
            - betaln(alpha, beta)
        )
        return -float(np.sum(values))

    result = minimize_scalar(
        negative_log_likelihood,
        bounds=(math.log(minimum_concentration), math.log(maximum_concentration)),
        method="bounded",
        options={"xatol": 1e-7},
    )
    if not result.success or not math.isfinite(float(result.fun)):
        raise DRFPipelineError("beta-binomial concentration fitting failed")
    concentration = float(math.exp(float(result.x)))
    independent_log_likelihood = float(
        np.sum(
            log_combination
            + k * np.log(clipped)
            + (n - k) * np.log1p(-clipped)
        )
    )
    return BetaBinomialFit(
        concentration=concentration,
        intraclass_correlation=float(1.0 / (concentration + 1.0)),
        composite_log_likelihood=float(-result.fun),
        independent_log_likelihood=independent_log_likelihood,
        observations=int(len(p)),
        notices=int(len(np.unique(notice_indices))),
    )


def build_interval_count_observations(
    actual_floor_positions: np.ndarray,
    exact_positions_by_notice: Sequence[np.ndarray],
    participant_counts: np.ndarray,
    bid_cdf: SmoothCdf,
    *,
    offsets: Sequence[float],
) -> IntervalCountObservations:
    floors = np.asarray(actual_floor_positions, dtype=np.float64)
    participants = np.asarray(participant_counts, dtype=np.int64)
    if (
        floors.shape != participants.shape
        or len(exact_positions_by_notice) != len(floors)
        or not np.isfinite(floors).all()
        or np.any(participants <= 0)
    ):
        raise ValueError("notice inputs do not align")
    selected_offsets = np.asarray(offsets, dtype=np.float64)
    if (
        selected_offsets.ndim != 1
        or len(selected_offsets) == 0
        or not np.isfinite(selected_offsets).all()
        or np.any(selected_offsets <= 0.0)
    ):
        raise ValueError("interval offsets must be finite and positive")

    probabilities: list[float] = []
    interval_counts: list[int] = []
    expanded_participants: list[int] = []
    notice_indices: list[int] = []
    for notice_index, (floor, raw_positions, participant_count) in enumerate(
        zip(floors, exact_positions_by_notice, participants, strict=True)
    ):
        positions = np.sort(np.asarray(raw_positions, dtype=np.float64))
        positions = positions[np.isfinite(positions)]
        floor_cdf = float(bid_cdf.evaluate(float(floor)))
        lower = int(np.searchsorted(positions, floor, side="right"))
        for offset in selected_offsets:
            candidate = min(float(floor + offset), 1.0)
            if candidate <= floor:
                continue
            probability = float(bid_cdf.evaluate(candidate)) - floor_cdf
            if not 1e-6 < probability < 1.0 - 1e-6:
                continue
            upper = int(np.searchsorted(positions, candidate, side="right"))
            count = max(upper - lower, 0)
            if count > participant_count:
                raise DRFPipelineError("interval count exceeds participant count")
            probabilities.append(probability)
            interval_counts.append(count)
            expanded_participants.append(int(participant_count))
            notice_indices.append(notice_index)
    if not probabilities:
        raise DRFPipelineError("no beta-binomial interval observations were built")
    return IntervalCountObservations(
        probabilities=np.asarray(probabilities, dtype=np.float64),
        interval_counts=np.asarray(interval_counts, dtype=np.int64),
        participant_counts=np.asarray(expanded_participants, dtype=np.int64),
        notice_indices=np.asarray(notice_indices, dtype=np.int64),
    )


def beta_binomial_zero_probability(
    probabilities: np.ndarray,
    participant_counts: np.ndarray,
    concentration: float,
) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    n = np.asarray(participant_counts, dtype=np.float64)
    p, n = np.broadcast_arrays(p, n)
    if concentration <= 0 or not math.isfinite(concentration) or np.any(n <= 0):
        raise ValueError("invalid beta-binomial zero-probability parameters")
    clipped = np.clip(p, 1e-9, 1.0 - 1e-9)
    alpha = clipped * concentration
    beta = (1.0 - clipped) * concentration
    values = np.exp(betaln(alpha, n + beta) - betaln(alpha, beta))
    return np.where(p <= 0.0, 1.0, np.where(p >= 1.0, 0.0, values))


def beta_binomial_zero_lookup(
    participant_counts: np.ndarray,
    concentration: float,
    *,
    size: int = 10_001,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(participant_counts, dtype=np.int64)
    counts = counts[counts > 0]
    if len(counts) == 0 or size < 1001:
        raise ValueError("zero lookup requires positive counts and size >= 1001")
    support, frequencies = np.unique(counts, return_counts=True)
    weights = frequencies.astype(np.float64) / len(counts)
    grid = np.linspace(0.0, 1.0, size, dtype=np.float64)
    values = np.zeros_like(grid)
    for count, weight in zip(support, weights, strict=True):
        values += weight * beta_binomial_zero_probability(
            grid, np.asarray(int(count)), concentration
        )
    values[0] = 1.0
    values[-1] = 0.0
    return grid, np.minimum.accumulate(np.clip(values, 0.0, 1.0))


def maximize_beta_binomial_score(
    floor_positions: np.ndarray,
    bid_cdf: SmoothCdf,
    candidate_positions: np.ndarray,
    participant_counts: np.ndarray,
    concentration: float,
    *,
    lookup_size: int = 10_001,
) -> CompetitionOptimization:
    floors = np.asarray(floor_positions, dtype=np.float64)
    floors = floors[np.isfinite(floors)]
    candidates = np.asarray(candidate_positions, dtype=np.float64)
    counts = np.asarray(participant_counts, dtype=np.int64)
    counts = counts[counts > 0]
    if len(floors) == 0 or len(candidates) == 0 or len(counts) == 0:
        raise DRFPipelineError("beta-binomial optimization inputs are empty")
    if np.any(candidates[1:] <= candidates[:-1]):
        raise DRFPipelineError("candidate positions must be strictly increasing")

    floor_bins = np.searchsorted(candidates, floors, side="left")
    inside = floor_bins < len(candidates)
    floor_bins = floor_bins[inside]
    floor_cdf = bid_cdf.evaluate(floors[inside])
    bin_counts = np.bincount(floor_bins, minlength=len(candidates)).astype(float)
    bin_cdf_sum = np.bincount(
        floor_bins, weights=floor_cdf, minlength=len(candidates)
    )
    representative_floor_cdf = np.divide(
        bin_cdf_sum,
        bin_counts,
        out=bid_cdf.evaluate(candidates),
        where=bin_counts > 0,
    )
    interval_probability = np.clip(
        bid_cdf.evaluate(candidates)[:, None]
        - representative_floor_cdf[None, :],
        0.0,
        1.0,
    )
    probability_grid, zero_values = beta_binomial_zero_lookup(
        counts, concentration, size=lookup_size
    )
    zero_probability = np.interp(
        interval_probability, probability_grid, zero_values
    )
    floor_probability = bin_counts / len(floors)
    lower_triangle = np.tri(len(candidates), len(candidates), dtype=float)
    scores = np.sum(
        zero_probability * lower_triangle * floor_probability[None, :], axis=1
    )
    scores = np.clip(scores, 0.0, 1.0)
    best_score = float(np.max(scores))
    ties = np.flatnonzero(np.isclose(scores, best_score, rtol=0.0, atol=1e-12))
    best_index = int(ties[-1])
    return CompetitionOptimization(
        positions=candidates,
        scores=scores,
        best_position=float(candidates[best_index]),
        best_score=best_score,
        competitor_count_mean=float(np.mean(counts)),
        competitor_count_median=float(np.median(counts)),
    )
