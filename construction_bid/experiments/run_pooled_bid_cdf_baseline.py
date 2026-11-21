from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import scipy
from scipy.ndimage import gaussian_filter1d

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import (
    bootstrap_strategy_metrics,
    write_records_parquet,
)
from construction_bid.evaluation.optimize_bid import exclusive_upper_amount
from construction_bid.experiments.run_conditional_gap_cdf import (
    _baseline_amounts,
    _evaluate_amounts,
    theoretical_floor_scenarios,
)
from construction_bid.experiments.run_linear_cdf_baseline import (
    paired_hit_bootstrap,
    time_partitions,
)


DEFAULT_CONFIG = (
    Path("configs")
    / "experiments"
    / "gangwon_ironcon_under400m_pooled_bid_cdf.json"
)
FLOOR_MISS_REASON = "낙찰하한선 미달"


@dataclass(frozen=True)
class ReverseKMMasses:
    positions: np.ndarray
    masses: np.ndarray
    unresolved_left_mass: float


@dataclass(frozen=True)
class SmoothCdf:
    grid: np.ndarray
    values: np.ndarray
    bandwidth: float
    method: str
    exact_rows: int
    censored_rows: int
    unresolved_left_mass: float

    def evaluate(self, positions: np.ndarray | Sequence[float] | float) -> np.ndarray:
        query = np.asarray(positions, dtype=np.float64)
        return np.interp(query, self.grid, self.values, left=0.0, right=1.0)


@dataclass(frozen=True)
class PairwiseOptimization:
    positions: np.ndarray
    scores: np.ndarray
    best_position: float
    best_score: float


@dataclass(frozen=True)
class CompetitionOptimization:
    positions: np.ndarray
    scores: np.ndarray
    best_position: float
    best_score: float
    competitor_count_mean: float
    competitor_count_median: float


@dataclass(frozen=True)
class OracleRecommendations:
    positions: np.ndarray
    scores: np.ndarray
    competitor_counts: np.ndarray


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pool all normalized bidder rows into one smooth CDF and choose the "
            "position maximizing the theoretical-F, single-competitor score."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DRFPipelineError(f"{name} must be an object")
    return value


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise DRFPipelineError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise DRFPipelineError(f"{name} must be finite")
    return result


def load_config(path: Path) -> dict[str, Any]:
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DRFPipelineError(f"could not read pooled-CDF config: {exc}") from exc
    if values.get("schema_version") != 1:
        raise DRFPipelineError("unsupported pooled-CDF config schema")
    for name in (
        "data",
        "scope",
        "distribution",
        "competition",
        "backtest",
        "output",
    ):
        _mapping(values.get(name), name)

    data = values["data"]
    scope = values["scope"]
    distribution = values["distribution"]
    competition = values["competition"]
    backtest = values["backtest"]
    output = values["output"]
    if not isinstance(data.get("bidder_events"), str) or not data[
        "bidder_events"
    ].strip():
        raise DRFPipelineError("data.bidder_events must be a path string")
    try:
        train_end = np.datetime64(data["train_end_exclusive"])
        validation_end = np.datetime64(data["validation_end_exclusive"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DRFPipelineError("split dates must use YYYY-MM-DD") from exc
    if train_end >= validation_end:
        raise DRFPipelineError("train end must precede validation end")

    tolerance = _finite(
        scope.get("reserve_range_tolerance_pct"),
        "scope.reserve_range_tolerance_pct",
    )
    if not 0.0 <= tolerance <= 0.1:
        raise DRFPipelineError("reserve range tolerance must lie in [0, 0.1]")
    max_price = scope.get("max_estimated_price_exclusive")
    if max_price is not None and (
        isinstance(max_price, bool)
        or not isinstance(max_price, int)
        or max_price <= 0
    ):
        raise DRFPipelineError("maximum estimated price must be a positive integer")

    if distribution.get("type") != "pooled_single_competitor_cdf":
        raise DRFPipelineError(
            "distribution.type must be 'pooled_single_competitor_cdf'"
        )
    bandwidth = distribution.get("bandwidth")
    if bandwidth is not None and _finite(bandwidth, "distribution.bandwidth") <= 0:
        raise DRFPipelineError("distribution.bandwidth must be positive or null")
    for name in ("floor_samples",):
        value = distribution.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 128:
            raise DRFPipelineError(f"distribution.{name} must be an integer >= 128")
    grid_min = _finite(distribution.get("grid_min"), "distribution.grid_min")
    grid_max = _finite(distribution.get("grid_max"), "distribution.grid_max")
    grid_step = _finite(distribution.get("grid_step"), "distribution.grid_step")
    if grid_max <= grid_min or not 0.0 < grid_step <= 0.02:
        raise DRFPipelineError("invalid decision grid")

    baseline = _finite(backtest.get("baseline_position"), "baseline_position")
    if not grid_min <= baseline <= grid_max:
        raise DRFPipelineError("baseline position must lie inside the decision grid")
    resamples = backtest.get("bootstrap_resamples")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples <= 0:
        raise DRFPipelineError("bootstrap resamples must be a positive integer")
    random_state = distribution.get("random_state")
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise DRFPipelineError("distribution.random_state must be an integer")
    fixed_counts = competition.get("fixed_counts")
    if (
        not isinstance(fixed_counts, list)
        or not fixed_counts
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in fixed_counts
        )
        or len(set(fixed_counts)) != len(fixed_counts)
    ):
        raise DRFPipelineError(
            "competition.fixed_counts must contain unique positive integers"
        )
    minimum = competition.get("empirical_minimum")
    maximum = competition.get("empirical_maximum")
    if (
        isinstance(minimum, bool)
        or not isinstance(minimum, int)
        or isinstance(maximum, bool)
        or not isinstance(maximum, int)
        or minimum <= 0
        or maximum < minimum
    ):
        raise DRFPipelineError("invalid empirical competitor-count range")
    pgf_size = competition.get("pgf_grid_size")
    if isinstance(pgf_size, bool) or not isinstance(pgf_size, int) or pgf_size < 1001:
        raise DRFPipelineError("competition.pgf_grid_size must be at least 1001")
    if not isinstance(competition.get("oracle_actual_n"), bool):
        raise DRFPipelineError("competition.oracle_actual_n must be a boolean")
    if not isinstance(output.get("artifact_root"), str) or not output[
        "artifact_root"
    ].strip():
        raise DRFPipelineError("output.artifact_root must be a path string")
    return values


def _default_artifact_dir(config: Mapping[str, Any]) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(config["output"]["artifact_root"]) / timestamp


def _scope_query(config: Mapping[str, Any]) -> tuple[str, list[Any]]:
    scope = config["scope"]
    conditions = [
        "bssamt > 0",
        "possible_floor_max_ratio > possible_floor_min_ratio",
        "target_actual_floor_ratio IS NOT NULL",
        "target_valid_bid_ratio IS NOT NULL",
        "prearngPrceDcsnMthdNm = '복수예가'",
        "reserve_total_count = 15",
        "reserve_drawn_count = 4",
        "sucsfbidLwltRate > 0",
        "abs((coalesce(a_value_ratio, 0) + "
        "(possible_floor_min_ratio - coalesce(a_value_ratio, 0)) / "
        "(sucsfbidLwltRate / 100.0)) - 0.97) <= ?",
        "abs((coalesce(a_value_ratio, 0) + "
        "(possible_floor_max_ratio - coalesce(a_value_ratio, 0)) / "
        "(sucsfbidLwltRate / 100.0)) - 1.03) <= ?",
    ]
    tolerance = float(scope["reserve_range_tolerance_pct"]) / 100.0
    parameters: list[Any] = [tolerance, tolerance]
    # bidder_events does not retain the raw range endpoints. Invert the
    # A-adjusted floor endpoints to verify the source ±3% planned-price range.
    required_license = scope.get("required_license")
    if required_license:
        conditions.append(
            "list_contains(string_split(coalesce(license_list, ''), ' | '), ?)"
        )
        parameters.append(str(required_license).strip())
    training_region = scope.get("training_region_prefix")
    if training_region:
        conditions.append("starts_with(coalesce(cnstrtsiteRgnNm, ''), ?)")
        parameters.append(str(training_region).strip())
    max_price = scope.get("max_estimated_price_exclusive")
    if max_price is not None:
        conditions.append("presmptPrce < ?")
        parameters.append(int(max_price))
    return " AND ".join(conditions), parameters


def load_rows(config: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    path = Path(config["data"]["bidder_events"]).resolve()
    if not path.is_file():
        raise DRFPipelineError(f"bidder events not found: {path}")
    conditions, parameters = _scope_query(config)
    query = f"""
        SELECT
            bidNtceNo::VARCHAR AS notice_no,
            bidNtceOrd::VARCHAR AS notice_order,
            bidClsfcNo::VARCHAR AS classification_no,
            rbidNo::VARCHAR AS rebid_no,
            rlOpengDt AS opening_date,
            cnstrtsiteRgnNm::VARCHAR AS site_region,
            bssamt::BIGINT AS basis_amount,
            coalesce(a_value_total, 0)::BIGINT AS a_value_total,
            sucsfbidLwltRate::DOUBLE AS lower_rate,
            possible_floor_min_ratio::DOUBLE AS floor_range_min,
            possible_floor_max_ratio::DOUBLE AS floor_range_max,
            target_actual_floor_ratio::DOUBLE AS actual_floor_ratio,
            target_valid_bid_ratio::DOUBLE AS actual_competitor_ratio,
            post_prtcptCnum::INTEGER AS participants,
            is_valid_bid::BOOLEAN AS is_exact,
            CASE WHEN is_valid_bid
                THEN bid_floor_range_position::DOUBLE END AS exact_position,
            CASE WHEN NOT is_valid_bid AND invalid_reason = ?
                THEN (
                    target_actual_floor_ratio - possible_floor_min_ratio
                ) / (
                    possible_floor_max_ratio - possible_floor_min_ratio
                )
            END AS censor_limit,
            company_id::VARCHAR AS company_id
        FROM read_parquet(?)
        WHERE {conditions}
          AND (
              is_valid_bid
              OR (NOT is_valid_bid AND invalid_reason = ?)
          )
        ORDER BY rlOpengDt, bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo, company_id
    """
    query_parameters = [FLOOR_MISS_REASON, str(path), *parameters, FLOOR_MISS_REASON]
    connection = duckdb.connect()
    try:
        result = connection.execute(query, query_parameters).fetchnumpy()
    except duckdb.Error as exc:
        raise DRFPipelineError(f"could not load bidder events: {exc}") from exc
    finally:
        connection.close()
    events = {
        name: np.asarray(values.filled(np.nan))
        if np.ma.isMaskedArray(values)
        else np.asarray(values)
        for name, values in result.items()
    }
    if not events or len(events["opening_date"]) == 0:
        raise DRFPipelineError("pooled bidder scope produced zero rows")

    keys = np.fromiter(
        (
            "\x1f".join(
                (
                    str(events["notice_no"][index]),
                    str(events["notice_order"][index]),
                    str(events["classification_no"][index]),
                    str(events["rebid_no"][index]),
                )
            )
            for index in range(len(events["opening_date"]))
        ),
        dtype=object,
        count=len(events["opening_date"]),
    )
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    notice_columns = (
        "notice_no",
        "notice_order",
        "classification_no",
        "rebid_no",
        "opening_date",
        "site_region",
        "basis_amount",
        "a_value_total",
        "lower_rate",
        "floor_range_min",
        "floor_range_max",
        "actual_floor_ratio",
        "actual_competitor_ratio",
        "participants",
    )
    notices = {name: np.asarray(events[name])[starts] for name in notice_columns}
    return events, notices


def reverse_km_masses(
    exact_positions: np.ndarray,
    censor_limits: np.ndarray,
) -> ReverseKMMasses:
    exact = np.asarray(exact_positions, dtype=np.float64)
    censored = np.asarray(censor_limits, dtype=np.float64)
    exact = exact[np.isfinite(exact)]
    censored = censored[np.isfinite(censored)]
    if len(exact) == 0:
        raise DRFPipelineError("at least one exact bid position is required")
    times = np.concatenate([-exact, -censored])
    events = np.concatenate(
        [np.ones(len(exact), dtype=bool), np.zeros(len(censored), dtype=bool)]
    )
    order = np.argsort(times, kind="mergesort")
    times = times[order]
    events = events[order]
    unique, first, counts = np.unique(times, return_index=True, return_counts=True)
    risk = len(times)
    survival = 1.0
    positions: list[float] = []
    masses: list[float] = []
    for time, offset, count in zip(unique, first, counts, strict=True):
        deaths = int(np.count_nonzero(events[offset : offset + count]))
        if deaths:
            mass = survival * deaths / risk
            positions.append(float(-time))
            masses.append(float(mass))
            survival *= 1.0 - deaths / risk
        risk -= int(count)
    ordered = np.argsort(np.asarray(positions, dtype=np.float64))
    return ReverseKMMasses(
        positions=np.asarray(positions, dtype=np.float64)[ordered],
        masses=np.asarray(masses, dtype=np.float64)[ordered],
        unresolved_left_mass=float(max(survival, 0.0)),
    )


def _automatic_bandwidth(exact_positions: np.ndarray) -> float:
    values = np.asarray(exact_positions, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return 0.01
    q25, q75 = np.quantile(values, (0.25, 0.75))
    standard_deviation = float(np.std(values, ddof=1))
    robust_scale = float((q75 - q25) / 1.349)
    positive = [value for value in (standard_deviation, robust_scale) if value > 0]
    scale = min(positive) if positive else 0.01
    bandwidth = 0.9 * scale * len(values) ** (-0.2)
    return float(np.clip(bandwidth, 0.002, 0.05))


def _deposit_linear(
    grid: np.ndarray,
    positions: np.ndarray,
    masses: np.ndarray,
) -> np.ndarray:
    output = np.zeros(len(grid), dtype=np.float64)
    step = float(grid[1] - grid[0])
    coordinates = (positions - grid[0]) / step
    lower = np.floor(coordinates).astype(np.int64)
    fraction = coordinates - lower
    lower = np.clip(lower, 0, len(grid) - 1)
    upper = np.clip(lower + 1, 0, len(grid) - 1)
    np.add.at(output, lower, masses * (1.0 - fraction))
    np.add.at(output, upper, masses * fraction)
    return output


def fit_smooth_cdf(
    exact_positions: np.ndarray,
    censor_limits: np.ndarray | None = None,
    *,
    bandwidth: float | None = None,
    decision_min: float = 0.0,
    decision_max: float = 1.0,
) -> SmoothCdf:
    exact = np.asarray(exact_positions, dtype=np.float64)
    exact = exact[np.isfinite(exact)]
    censored = (
        np.empty(0, dtype=np.float64)
        if censor_limits is None
        else np.asarray(censor_limits, dtype=np.float64)
    )
    censored = censored[np.isfinite(censored)]
    if len(exact) == 0:
        raise DRFPipelineError("smooth CDF requires exact bid positions")
    selected_bandwidth = (
        _automatic_bandwidth(exact)
        if bandwidth is None
        else float(bandwidth)
    )
    if not math.isfinite(selected_bandwidth) or selected_bandwidth <= 0:
        raise DRFPipelineError("CDF bandwidth must be positive")

    if len(censored):
        estimate = reverse_km_masses(exact, censored)
        support = estimate.positions
        masses = estimate.masses
        left_mass = estimate.unresolved_left_mass
        method = "reverse_km_left_censored_gaussian_smooth"
    else:
        support = np.sort(exact)
        masses = np.full(len(support), 1.0 / len(support), dtype=np.float64)
        left_mass = 0.0
        method = "visible_exact_gaussian_smooth"

    lower_reference = min(float(np.min(support)), decision_min)
    upper_reference = max(float(np.max(support)), decision_max)
    lookup_step = min(0.0005, selected_bandwidth / 8.0)
    grid_min = lower_reference - 12.0 * selected_bandwidth
    grid_max = upper_reference + 12.0 * selected_bandwidth
    count = int(math.ceil((grid_max - grid_min) / lookup_step)) + 1
    grid = np.linspace(grid_min, grid_max, count, dtype=np.float64)
    deposited = _deposit_linear(grid, support, masses)
    if left_mass > 0.0:
        left_index = min(
            int(round(6.0 * selected_bandwidth / (grid[1] - grid[0]))),
            len(grid) - 1,
        )
        deposited[left_index] += left_mass
    sigma = selected_bandwidth / float(grid[1] - grid[0])
    smoothed = gaussian_filter1d(deposited, sigma=sigma, mode="constant")
    total = float(np.sum(smoothed))
    if total <= 0.0 or not math.isfinite(total):
        raise DRFPipelineError("smoothed CDF has no finite probability mass")
    smoothed /= total
    cdf = np.maximum.accumulate(np.clip(np.cumsum(smoothed), 0.0, 1.0))
    cdf[-1] = 1.0
    return SmoothCdf(
        grid=grid,
        values=cdf,
        bandwidth=selected_bandwidth,
        method=method,
        exact_rows=int(len(exact)),
        censored_rows=int(len(censored)),
        unresolved_left_mass=float(left_mass),
    )


def maximize_pairwise_score(
    floor_positions: np.ndarray,
    bid_cdf: SmoothCdf,
    candidate_positions: np.ndarray,
) -> PairwiseOptimization:
    floors = np.asarray(floor_positions, dtype=np.float64)
    candidates = np.asarray(candidate_positions, dtype=np.float64)
    floors = floors[np.isfinite(floors)]
    if len(floors) == 0 or len(candidates) == 0:
        raise DRFPipelineError("pairwise optimization requires floors and candidates")
    if np.any(candidates[1:] <= candidates[:-1]):
        raise DRFPipelineError("candidate positions must be strictly increasing")
    ordered_floors = np.sort(floors)
    floor_cdf_values = bid_cdf.evaluate(ordered_floors)
    cumulative = np.r_[0.0, np.cumsum(floor_cdf_values)]
    candidate_cdf = bid_cdf.evaluate(candidates)
    included = np.searchsorted(ordered_floors, candidates, side="right")
    scores = (
        included * (1.0 - candidate_cdf) + cumulative[included]
    ) / len(ordered_floors)
    scores = np.clip(scores, 0.0, 1.0)
    best_score = float(np.max(scores))
    tied = np.flatnonzero(np.isclose(scores, best_score, rtol=0.0, atol=1e-12))
    best_index = int(tied[-1])
    return PairwiseOptimization(
        positions=candidates,
        scores=scores,
        best_position=float(candidates[best_index]),
        best_score=best_score,
    )


def _probability_generating_lookup(
    competitor_counts: np.ndarray,
    *,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray(competitor_counts, dtype=np.int64)
    counts = counts[counts > 0]
    if len(counts) == 0:
        raise DRFPipelineError("positive competitor counts are required")
    support, frequencies = np.unique(counts, return_counts=True)
    probabilities = frequencies.astype(np.float64) / len(counts)
    grid = np.linspace(0.0, 1.0, size, dtype=np.float64)
    values = np.zeros_like(grid)
    for count, probability in zip(support, probabilities, strict=True):
        values += probability * np.power(grid, int(count))
    values[0] = 0.0
    values[-1] = 1.0
    return grid, values


def maximize_competition_score(
    floor_positions: np.ndarray,
    bid_cdf: SmoothCdf,
    candidate_positions: np.ndarray,
    competitor_counts: np.ndarray,
    *,
    pgf_grid_size: int = 10_001,
    pgf_lookup: tuple[np.ndarray, np.ndarray] | None = None,
) -> CompetitionOptimization:
    floors = np.asarray(floor_positions, dtype=np.float64)
    floors = floors[np.isfinite(floors)]
    candidates = np.asarray(candidate_positions, dtype=np.float64)
    counts = np.asarray(competitor_counts, dtype=np.int64)
    counts = counts[counts > 0]
    if len(floors) == 0 or len(candidates) == 0 or len(counts) == 0:
        raise DRFPipelineError(
            "competition optimization requires floors, candidates and counts"
        )
    if np.any(candidates[1:] <= candidates[:-1]):
        raise DRFPipelineError("candidate positions must be strictly increasing")

    # Bin theoretical floors at the first candidate q that can clear them. The
    # 0.001-position decision grid keeps this approximation much finer than a
    # practical one-won bid boundary for the aggregate sensitivity experiment.
    floor_bins = np.searchsorted(candidates, floors, side="left")
    inside = floor_bins < len(candidates)
    floor_bins = floor_bins[inside]
    floor_cdf = bid_cdf.evaluate(floors[inside])
    bin_counts = np.bincount(floor_bins, minlength=len(candidates)).astype(
        np.float64
    )
    bin_cdf_sum = np.bincount(
        floor_bins, weights=floor_cdf, minlength=len(candidates)
    )
    representative_floor_cdf = np.divide(
        bin_cdf_sum,
        bin_counts,
        out=bid_cdf.evaluate(candidates),
        where=bin_counts > 0,
    )
    floor_probability = bin_counts / len(floors)

    bid_values = bid_cdf.evaluate(candidates)
    no_interval_probability = np.clip(
        1.0
        - bid_values[:, None]
        + representative_floor_cdf[None, :],
        0.0,
        1.0,
    )
    if np.all(counts == counts[0]):
        all_competitors_clear = np.power(
            no_interval_probability, int(counts[0])
        )
    else:
        if pgf_lookup is None:
            pgf_grid, pgf_values = _probability_generating_lookup(
                counts, size=pgf_grid_size
            )
        else:
            pgf_grid = np.asarray(pgf_lookup[0], dtype=np.float64)
            pgf_values = np.asarray(pgf_lookup[1], dtype=np.float64)
            if (
                pgf_grid.ndim != 1
                or pgf_values.shape != pgf_grid.shape
                or len(pgf_grid) < 2
                or not np.isfinite(pgf_grid).all()
                or not np.isfinite(pgf_values).all()
                or np.any(pgf_grid[1:] <= pgf_grid[:-1])
            ):
                raise DRFPipelineError("invalid probability-generating lookup")
        all_competitors_clear = np.interp(
            no_interval_probability, pgf_grid, pgf_values
        )
    lower_triangle = np.tri(
        len(candidates), len(candidates), dtype=np.float64
    )
    scores = np.sum(
        all_competitors_clear
        * lower_triangle
        * floor_probability[None, :],
        axis=1,
    )
    scores = np.clip(scores, 0.0, 1.0)
    best_score = float(np.max(scores))
    tied = np.flatnonzero(np.isclose(scores, best_score, rtol=0.0, atol=1e-12))
    best_index = int(tied[-1])
    return CompetitionOptimization(
        positions=candidates,
        scores=scores,
        best_position=float(candidates[best_index]),
        best_score=best_score,
        competitor_count_mean=float(np.mean(counts)),
        competitor_count_median=float(np.median(counts)),
    )


def _event_partition(
    events: Mapping[str, np.ndarray],
    cutoff_exclusive: str,
    *,
    smoke_test: bool,
) -> np.ndarray:
    dates = np.asarray(events["opening_date"], dtype="datetime64[us]")
    selected = np.flatnonzero(dates < np.datetime64(cutoff_exclusive))
    if smoke_test and len(selected) > 20_000:
        selected = selected[-20_000:]
    return selected


def _fit_variants(
    events: Mapping[str, np.ndarray],
    indices: np.ndarray,
    config: Mapping[str, Any],
) -> dict[str, SmoothCdf]:
    exact = np.asarray(events["exact_position"], dtype=np.float64)[indices]
    censored = np.asarray(events["censor_limit"], dtype=np.float64)[indices]
    distribution = config["distribution"]
    kwargs = {
        "bandwidth": distribution.get("bandwidth"),
        "decision_min": float(distribution["grid_min"]),
        "decision_max": float(distribution["grid_max"]),
    }
    return {
        "visible_only": fit_smooth_cdf(exact, **kwargs),
        "left_censored": fit_smooth_cdf(exact, censored, **kwargs),
    }


def _candidate_grid(config: Mapping[str, Any]) -> np.ndarray:
    distribution = config["distribution"]
    start = float(distribution["grid_min"])
    stop = float(distribution["grid_max"])
    step = float(distribution["grid_step"])
    count = int(math.floor((stop - start) / step + 1e-12))
    grid = start + np.arange(count + 1, dtype=np.float64) * step
    if grid[-1] < stop - 1e-12:
        grid = np.r_[grid, stop]
    return grid


def _floor_scenario_matrix(
    notices: dict[str, np.ndarray],
    indices: np.ndarray,
    config: Mapping[str, Any],
    *,
    seed_offset: int,
    smoke_test: bool,
) -> np.ndarray:
    distribution = config["distribution"]
    samples = int(distribution["floor_samples"])
    if smoke_test:
        samples = min(samples, 256)
    scenarios = theoretical_floor_scenarios(
        notices,
        np.asarray(indices, dtype=np.int64),
        samples=samples,
        seed=int(distribution["random_state"]) + seed_offset,
    )
    return scenarios.positions


def _strategy_result(
    position: float,
    score: float,
    notices: dict[str, np.ndarray],
    indices: np.ndarray,
) -> tuple[dict[str, Any], list[str], np.ndarray]:
    amounts = _baseline_amounts(notices, indices, position)
    metrics, outcomes, _ = _evaluate_amounts(amounts, notices, indices)
    metrics["position"] = float(position)
    metrics["estimated_score"] = float(score)
    return metrics, outcomes, amounts


def _amounts_from_positions(
    notices: Mapping[str, np.ndarray],
    indices: np.ndarray,
    positions: np.ndarray,
) -> np.ndarray:
    selected = np.asarray(indices, dtype=np.int64)
    normalized = np.asarray(positions, dtype=np.float64)
    if normalized.shape != (len(selected),) or not np.isfinite(normalized).all():
        raise DRFPipelineError("recommendation positions do not match notice rows")
    minimum = np.asarray(notices["floor_range_min"], dtype=np.float64)[selected]
    maximum = np.asarray(notices["floor_range_max"], dtype=np.float64)[selected]
    basis = np.asarray(notices["basis_amount"], dtype=np.int64)[selected]
    ratios = minimum + normalized * (maximum - minimum)
    return np.asarray(
        [
            max(exclusive_upper_amount(float(ratio), int(base)) - 1, 0)
            for ratio, base in zip(ratios, basis, strict=True)
        ],
        dtype=np.int64,
    )


def recommend_actual_n_oracle(
    floor_scenarios: np.ndarray,
    bid_cdf: SmoothCdf,
    candidate_positions: np.ndarray,
    actual_competitor_counts: np.ndarray,
    *,
    pgf_grid_size: int = 10_001,
) -> OracleRecommendations:
    floors = np.asarray(floor_scenarios, dtype=np.float64)
    counts = np.asarray(actual_competitor_counts, dtype=np.float64)
    if floors.ndim != 2 or counts.shape != (floors.shape[0],):
        raise DRFPipelineError("oracle floors and participant counts do not align")
    if not np.isfinite(counts).all() or np.any(counts <= 0):
        raise DRFPipelineError("oracle participant counts must be positive")
    integer_counts = np.rint(counts).astype(np.int64)
    positions = np.empty(len(floors), dtype=np.float64)
    scores = np.empty(len(floors), dtype=np.float64)
    for index in range(len(floors)):
        choice = maximize_competition_score(
            floors[index],
            bid_cdf,
            candidate_positions,
            np.asarray([integer_counts[index]], dtype=np.int64),
            pgf_grid_size=pgf_grid_size,
        )
        positions[index] = choice.best_position
        scores[index] = choice.best_score
    return OracleRecommendations(
        positions=positions,
        scores=scores,
        competitor_counts=integer_counts,
    )


def _historical_competitor_counts(
    notices: Mapping[str, np.ndarray],
    indices: np.ndarray,
    config: Mapping[str, Any],
) -> np.ndarray:
    competition = config["competition"]
    raw = np.asarray(notices["participants"], dtype=np.float64)[indices]
    finite = raw[np.isfinite(raw)]
    minimum = int(competition["empirical_minimum"])
    maximum = int(competition["empirical_maximum"])
    selected = finite[(finite >= minimum) & (finite <= maximum)]
    if len(selected) == 0:
        raise DRFPipelineError("historical participant scope produced zero counts")
    return np.rint(selected).astype(np.int64)


def _prediction_records(
    notices: dict[str, np.ndarray],
    indices: np.ndarray,
    *,
    primary_position: float,
    primary_score: float,
    primary_amounts: np.ndarray,
    primary_outcomes: Sequence[str],
    empirical_position: float,
    empirical_score: float,
    empirical_amounts: np.ndarray,
    empirical_outcomes: Sequence[str],
    visible_position: float,
    visible_amounts: np.ndarray,
    visible_outcomes: Sequence[str],
    baseline_position: float,
    baseline_amounts: np.ndarray,
    baseline_outcomes: Sequence[str],
    oracle_positions: np.ndarray | None = None,
    oracle_scores: np.ndarray | None = None,
    oracle_counts: np.ndarray | None = None,
    oracle_amounts: np.ndarray | None = None,
    oracle_outcomes: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    minimum = np.asarray(notices["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(notices["floor_range_max"], dtype=np.float64)
    actual_floor = np.asarray(notices["actual_floor_ratio"], dtype=np.float64)
    actual_competitor = np.asarray(
        notices["actual_competitor_ratio"], dtype=np.float64
    )
    for local, row_index in enumerate(indices):
        width = maximum[row_index] - minimum[row_index]
        record = {
                "notice_no": str(notices["notice_no"][row_index]),
                "notice_order": str(notices["notice_order"][row_index]),
                "classification_no": str(notices["classification_no"][row_index]),
                "rebid_no": str(notices["rebid_no"][row_index]),
                "opening_date": str(notices["opening_date"][row_index]),
                "basis_amount": int(notices["basis_amount"][row_index]),
                "actual_floor_position": float(
                    (actual_floor[row_index] - minimum[row_index]) / width
                ),
                "actual_competitor_position": float(
                    (actual_competitor[row_index] - minimum[row_index]) / width
                ),
                "left_censored_position": float(primary_position),
                "left_censored_pairwise_score": float(primary_score),
                "left_censored_bid_amount": int(primary_amounts[local]),
                "left_censored_outcome": str(primary_outcomes[local]),
                "empirical_n_position": float(empirical_position),
                "empirical_n_score": float(empirical_score),
                "empirical_n_bid_amount": int(empirical_amounts[local]),
                "empirical_n_outcome": str(empirical_outcomes[local]),
                "visible_only_position": float(visible_position),
                "visible_only_bid_amount": int(visible_amounts[local]),
                "visible_only_outcome": str(visible_outcomes[local]),
                "fixed_position": float(baseline_position),
                "fixed_bid_amount": int(baseline_amounts[local]),
                "fixed_outcome": str(baseline_outcomes[local]),
            }
        if oracle_positions is not None:
            if any(
                value is None
                for value in (
                    oracle_scores,
                    oracle_counts,
                    oracle_amounts,
                    oracle_outcomes,
                )
            ):
                raise DRFPipelineError("oracle prediction fields are incomplete")
            record.update(
                {
                    "oracle_actual_n": int(oracle_counts[local]),
                    "oracle_position": float(oracle_positions[local]),
                    "oracle_estimated_score": float(oracle_scores[local]),
                    "oracle_bid_amount": int(oracle_amounts[local]),
                    "oracle_outcome": str(oracle_outcomes[local]),
                }
            )
        output.append(record)
    return output


def _write_curves(
    path: Path,
    candidate_grid: np.ndarray,
    optimizations: Mapping[str, PairwiseOptimization],
    train_cdfs: Mapping[str, SmoothCdf],
    final_cdfs: Mapping[str, SmoothCdf],
    validation_floors: np.ndarray,
    test_floors: np.ndarray,
    validation_empirical: CompetitionOptimization,
    test_empirical: CompetitionOptimization,
) -> None:
    validation_floor_cdf = np.searchsorted(
        np.sort(validation_floors), candidate_grid, side="right"
    ) / len(validation_floors)
    test_floor_cdf = np.searchsorted(
        np.sort(test_floors), candidate_grid, side="right"
    ) / len(test_floors)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "position",
                "validation_theoretical_floor_cdf",
                "validation_visible_bid_cdf",
                "validation_left_censored_bid_cdf",
                "validation_visible_only_score",
                "validation_left_censored_score",
                "validation_empirical_n_score",
                "test_theoretical_floor_cdf",
                "test_visible_bid_cdf",
                "test_left_censored_bid_cdf",
                "test_visible_only_score",
                "test_left_censored_score",
                "test_empirical_n_score",
            )
        )
        for index, position in enumerate(candidate_grid):
            writer.writerow(
                (
                    float(position),
                    float(validation_floor_cdf[index]),
                    float(train_cdfs["visible_only"].evaluate(position)),
                    float(train_cdfs["left_censored"].evaluate(position)),
                    float(optimizations["validation_visible_only"].scores[index]),
                    float(optimizations["validation_left_censored"].scores[index]),
                    float(validation_empirical.scores[index]),
                    float(test_floor_cdf[index]),
                    float(final_cdfs["visible_only"].evaluate(position)),
                    float(final_cdfs["left_censored"].evaluate(position)),
                    float(optimizations["test_visible_only"].scores[index]),
                    float(optimizations["test_left_censored"].scores[index]),
                    float(test_empirical.scores[index]),
                )
            )


def _write_sensitivity(
    path: Path,
    records: Sequence[Mapping[str, Any]],
) -> None:
    if not records:
        raise DRFPipelineError("competition sensitivity produced no records")
    fieldnames = tuple(records[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    test = report["test"]
    lines = [
        "# Pooled Bid CDF Baseline",
        "",
        "All A-adjusted bidder positions are pooled into one smooth CDF. The "
        "report compares N=1 with a notice-level historical N distribution.",
        "",
        f"- Empirical-N position: {test['empirical_n']['position']:.4f}",
        f"- Empirical-N hit rate: {test['empirical_n']['interval_hit_rate']:.4%}",
        *(
            [
                f"- Actual-N oracle hit rate: "
                f"{test['actual_n_oracle']['interval_hit_rate']:.4%}"
            ]
            if "actual_n_oracle" in test
            else []
        ),
        f"- N=1 position: {test['left_censored']['position']:.4f}",
        f"- N=1 hit rate: {test['left_censored']['interval_hit_rate']:.4%}",
        f"- Visible-only position: {test['visible_only']['position']:.4f}",
        f"- Visible-only hit rate: {test['visible_only']['interval_hit_rate']:.4%}",
        f"- Fixed-position hit rate: {test['fixed']['interval_hit_rate']:.4%}",
        "",
        "## Interpretation",
        "",
        "- N=1 is a pairwise score; empirical-N applies the same pooled CDF to every competitor.",
        "- Floor-miss amounts are left-censored at the observed floor and are not imputed row by row.",
        "- Historical actual floors are used only as censoring limits; future actual floors are not inputs.",
        "- Backtesting is conditional on completed openings available in bidder_events.",
        "- Actual-N oracle uses post-opening participant counts and is not deployable.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    cli = build_parser().parse_args()
    config = load_config(cli.config)
    artifact_dir = cli.artifact_dir or _default_artifact_dir(config)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    events, notices = load_rows(config)
    data = config["data"]
    scope = config["scope"]
    distribution = config["distribution"]
    competition = config["competition"]
    backtest = config["backtest"]
    random_state = int(distribution["random_state"])

    train, validation, final_train, test = time_partitions(
        notices["opening_date"],
        notices["site_region"],
        train_end_exclusive=data["train_end_exclusive"],
        validation_end_exclusive=data["validation_end_exclusive"],
        evaluation_region_prefix=scope.get("evaluation_region_prefix"),
    )
    if min(len(train), len(validation), len(test)) == 0:
        raise DRFPipelineError(
            "empty date partition: "
            f"train={len(train)}, validation={len(validation)}, test={len(test)}"
        )
    if cli.smoke_test:
        validation = validation[: min(len(validation), 30)]
        test = test[: min(len(test), 30)]

    train_events = _event_partition(
        events, data["train_end_exclusive"], smoke_test=cli.smoke_test
    )
    final_events = _event_partition(
        events, data["validation_end_exclusive"], smoke_test=cli.smoke_test
    )
    train_cdfs = _fit_variants(events, train_events, config)
    final_cdfs = _fit_variants(events, final_events, config)
    candidates = _candidate_grid(config)

    validation_floor_matrix = _floor_scenario_matrix(
        notices,
        validation,
        config,
        seed_offset=100,
        smoke_test=cli.smoke_test,
    )
    test_floor_matrix = _floor_scenario_matrix(
        notices,
        test,
        config,
        seed_offset=200,
        smoke_test=cli.smoke_test,
    )
    validation_floors = validation_floor_matrix.reshape(-1)
    test_floors = test_floor_matrix.reshape(-1)
    optimizations = {
        "validation_visible_only": maximize_pairwise_score(
            validation_floors, train_cdfs["visible_only"], candidates
        ),
        "validation_left_censored": maximize_pairwise_score(
            validation_floors, train_cdfs["left_censored"], candidates
        ),
        "test_visible_only": maximize_pairwise_score(
            test_floors, final_cdfs["visible_only"], candidates
        ),
        "test_left_censored": maximize_pairwise_score(
            test_floors, final_cdfs["left_censored"], candidates
        ),
    }
    train_counts = _historical_competitor_counts(notices, train, config)
    final_counts = _historical_competitor_counts(notices, final_train, config)
    pgf_grid_size = int(competition["pgf_grid_size"])
    validation_empirical = maximize_competition_score(
        validation_floors,
        train_cdfs["left_censored"],
        candidates,
        train_counts,
        pgf_grid_size=pgf_grid_size,
    )
    test_empirical = maximize_competition_score(
        test_floors,
        final_cdfs["left_censored"],
        candidates,
        final_counts,
        pgf_grid_size=pgf_grid_size,
    )
    validation_oracle: OracleRecommendations | None = None
    test_oracle: OracleRecommendations | None = None
    if competition["oracle_actual_n"]:
        validation_oracle = recommend_actual_n_oracle(
            validation_floor_matrix,
            train_cdfs["left_censored"],
            candidates,
            np.asarray(notices["participants"], dtype=np.float64)[validation],
            pgf_grid_size=pgf_grid_size,
        )
        test_oracle = recommend_actual_n_oracle(
            test_floor_matrix,
            final_cdfs["left_censored"],
            candidates,
            np.asarray(notices["participants"], dtype=np.float64)[test],
            pgf_grid_size=pgf_grid_size,
        )

    baseline_position = float(backtest["baseline_position"])
    validation_results: dict[str, dict[str, Any]] = {}
    for variant in ("visible_only", "left_censored"):
        choice = optimizations[f"validation_{variant}"]
        metrics, _, _ = _strategy_result(
            choice.best_position,
            choice.best_score,
            notices,
            validation,
        )
        validation_results[variant] = metrics
    validation_empirical_metrics, _, _ = _strategy_result(
        validation_empirical.best_position,
        validation_empirical.best_score,
        notices,
        validation,
    )
    validation_results["empirical_n"] = validation_empirical_metrics
    validation_baseline_amounts = _baseline_amounts(
        notices, validation, baseline_position
    )
    validation_baseline_metrics, _, _ = _evaluate_amounts(
        validation_baseline_amounts, notices, validation
    )
    validation_baseline_metrics["position"] = baseline_position
    validation_results["fixed"] = validation_baseline_metrics
    validation_oracle_outcomes: list[str] | None = None
    if validation_oracle is not None:
        validation_oracle_amounts = _amounts_from_positions(
            notices, validation, validation_oracle.positions
        )
        (
            validation_oracle_metrics,
            validation_oracle_outcomes,
            _,
        ) = _evaluate_amounts(validation_oracle_amounts, notices, validation)
        validation_oracle_metrics.update(
            {
                "mean_position": float(np.mean(validation_oracle.positions)),
                "median_position": float(np.median(validation_oracle.positions)),
                "mean_estimated_score": float(np.mean(validation_oracle.scores)),
            }
        )
        validation_results["actual_n_oracle"] = validation_oracle_metrics

    test_results: dict[str, dict[str, Any]] = {}
    test_outcomes: dict[str, list[str]] = {}
    test_amounts: dict[str, np.ndarray] = {}
    for variant in ("visible_only", "left_censored"):
        choice = optimizations[f"test_{variant}"]
        metrics, outcomes, amounts = _strategy_result(
            choice.best_position,
            choice.best_score,
            notices,
            test,
        )
        test_results[variant] = metrics
        test_outcomes[variant] = outcomes
        test_amounts[variant] = amounts
    empirical_metrics, empirical_outcomes, empirical_amounts = _strategy_result(
        test_empirical.best_position,
        test_empirical.best_score,
        notices,
        test,
    )
    test_results["empirical_n"] = empirical_metrics
    test_outcomes["empirical_n"] = empirical_outcomes
    test_amounts["empirical_n"] = empirical_amounts
    oracle_outcomes: list[str] | None = None
    oracle_amounts: np.ndarray | None = None
    if test_oracle is not None:
        oracle_amounts = _amounts_from_positions(
            notices, test, test_oracle.positions
        )
        oracle_metrics, oracle_outcomes, _ = _evaluate_amounts(
            oracle_amounts, notices, test
        )
        oracle_metrics.update(
            {
                "mean_position": float(np.mean(test_oracle.positions)),
                "median_position": float(np.median(test_oracle.positions)),
                "mean_estimated_score": float(np.mean(test_oracle.scores)),
            }
        )
        test_results["actual_n_oracle"] = oracle_metrics

    sensitivity_records: list[dict[str, Any]] = []
    for split_name, floors, cdf, indices in (
        ("validation", validation_floors, train_cdfs["left_censored"], validation),
        ("test", test_floors, final_cdfs["left_censored"], test),
    ):
        for count in competition["fixed_counts"]:
            choice = maximize_competition_score(
                floors,
                cdf,
                candidates,
                np.asarray([int(count)], dtype=np.int64),
                pgf_grid_size=pgf_grid_size,
            )
            metrics, _, _ = _strategy_result(
                choice.best_position,
                choice.best_score,
                notices,
                indices,
            )
            sensitivity_records.append(
                {
                    "split": split_name,
                    "competitor_count": int(count),
                    "position": choice.best_position,
                    "estimated_score": choice.best_score,
                    "interval_hits": metrics["interval_hits"],
                    "rows": metrics["rows"],
                    "interval_hit_rate": metrics["interval_hit_rate"],
                    "below_floor_rate": metrics["below_floor_rate"],
                    "above_competitor_rate": metrics["above_competitor_rate"],
                }
            )

    baseline_amounts = _baseline_amounts(notices, test, baseline_position)
    baseline_metrics, baseline_outcomes, _ = _evaluate_amounts(
        baseline_amounts, notices, test
    )
    baseline_metrics["position"] = baseline_position
    test_results["fixed"] = baseline_metrics
    clusters = [str(notices["notice_no"][index]) for index in test]
    resamples = (
        min(int(backtest["bootstrap_resamples"]), 100)
        if cli.smoke_test
        else int(backtest["bootstrap_resamples"])
    )
    primary_outcomes = test_outcomes["empirical_n"]
    bootstrap = bootstrap_strategy_metrics(
        primary_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state,
    )
    paired = paired_hit_bootstrap(
        primary_outcomes,
        baseline_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state,
    )
    oracle_bootstrap: dict[str, Any] | None = None
    paired_oracle_minus_empirical: dict[str, Any] | None = None
    paired_oracle_minus_fixed: dict[str, Any] | None = None
    if oracle_outcomes is not None:
        oracle_bootstrap = bootstrap_strategy_metrics(
            oracle_outcomes,
            clusters,
            resamples=resamples,
            random_state=random_state + 1,
        )
        paired_oracle_minus_empirical = paired_hit_bootstrap(
            oracle_outcomes,
            primary_outcomes,
            clusters,
            resamples=resamples,
            random_state=random_state + 1,
        )
        paired_oracle_minus_fixed = paired_hit_bootstrap(
            oracle_outcomes,
            baseline_outcomes,
            clusters,
            resamples=resamples,
            random_state=random_state + 2,
        )

    records = _prediction_records(
        notices,
        test,
        primary_position=optimizations["test_left_censored"].best_position,
        primary_score=optimizations["test_left_censored"].best_score,
        primary_amounts=test_amounts["left_censored"],
        primary_outcomes=primary_outcomes,
        empirical_position=test_empirical.best_position,
        empirical_score=test_empirical.best_score,
        empirical_amounts=test_amounts["empirical_n"],
        empirical_outcomes=primary_outcomes,
        visible_position=optimizations["test_visible_only"].best_position,
        visible_amounts=test_amounts["visible_only"],
        visible_outcomes=test_outcomes["visible_only"],
        baseline_position=baseline_position,
        baseline_amounts=baseline_amounts,
        baseline_outcomes=baseline_outcomes,
        oracle_positions=None if test_oracle is None else test_oracle.positions,
        oracle_scores=None if test_oracle is None else test_oracle.scores,
        oracle_counts=(
            None if test_oracle is None else test_oracle.competitor_counts
        ),
        oracle_amounts=oracle_amounts,
        oracle_outcomes=oracle_outcomes,
    )
    save_json(artifact_dir / "resolved_config.json", config)
    write_records_parquet(artifact_dir / "test_predictions.parquet", records)
    _write_curves(
        artifact_dir / "score_curve.csv",
        candidates,
        optimizations,
        train_cdfs,
        final_cdfs,
        validation_floors,
        test_floors,
        validation_empirical,
        test_empirical,
    )
    _write_sensitivity(
        artifact_dir / "competition_sensitivity.csv", sensitivity_records
    )
    report = {
        "schema_version": 1,
        "experiment": "pooled_normalized_bid_cdf_competition_sensitivity",
        "smoke_test": bool(cli.smoke_test),
        "scope": dict(scope),
        "date_split": {
            "train_end_exclusive": data["train_end_exclusive"],
            "validation_end_exclusive": data["validation_end_exclusive"],
            "train_notices": int(len(train)),
            "validation_notices": int(len(validation)),
            "final_train_notices": int(len(final_train)),
            "test_notices": int(len(test)),
            "train_bidder_rows": int(len(train_events)),
            "final_train_bidder_rows": int(len(final_events)),
        },
        "distribution": {
            "coordinate": (
                "(bid_ratio-possible_floor_min_ratio)/"
                "(possible_floor_max_ratio-possible_floor_min_ratio)"
            ),
            "pairwise_objective": "E[1(F<=q) * (1 - (H(q)-H(F)))]",
            "empirical_n_objective": (
                "E[1(F<=q) * (1 - (H(q)-H(F)))**N]"
            ),
            "visible_only": {
                "bandwidth": final_cdfs["visible_only"].bandwidth,
                "exact_rows": final_cdfs["visible_only"].exact_rows,
            },
            "left_censored": {
                "bandwidth": final_cdfs["left_censored"].bandwidth,
                "exact_rows": final_cdfs["left_censored"].exact_rows,
                "censored_rows": final_cdfs["left_censored"].censored_rows,
                "unresolved_left_mass": final_cdfs[
                    "left_censored"
                ].unresolved_left_mass,
            },
            "theoretical_floor_samples_per_notice": (
                min(int(distribution["floor_samples"]), 256)
                if cli.smoke_test
                else int(distribution["floor_samples"])
            ),
        },
        "competition": {
            "mode": "historical_notice_level_empirical_distribution",
            "per_notice_participant_prediction": False,
            "train_count_rows": int(len(train_counts)),
            "train_count_mean": float(np.mean(train_counts)),
            "train_count_median": float(np.median(train_counts)),
            "final_train_count_rows": int(len(final_counts)),
            "final_train_count_mean": float(np.mean(final_counts)),
            "final_train_count_median": float(np.median(final_counts)),
            "fixed_count_sensitivity": sensitivity_records,
            "actual_n_oracle_enabled": bool(competition["oracle_actual_n"]),
        },
        "validation": validation_results,
        "test": test_results,
        "bootstrap_empirical_n": bootstrap,
        "paired_empirical_n_minus_fixed": paired,
        "bootstrap_actual_n_oracle": oracle_bootstrap,
        "paired_actual_n_oracle_minus_empirical_n": (
            paired_oracle_minus_empirical
        ),
        "paired_actual_n_oracle_minus_fixed": paired_oracle_minus_fixed,
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "duckdb": duckdb.__version__,
        },
        "interpretation_limits": {
            "single_competitor_pairwise_score": True,
            "empirical_competitor_count_score": True,
            "participant_count_used_only_as_historical_distribution": True,
            "participant_count_predicted_per_notice": False,
            "actual_n_oracle_uses_post_opening_information": bool(test_oracle),
            "all_bidder_rows_pooled_without_notice_features": True,
            "iid_competitor_draws_from_pooled_cdf_assumed": True,
            "estimated_score_is_not_empirically_calibrated_probability": True,
            "actual_floor_used_as_historical_censor_limit": True,
            "actual_future_floor_used": False,
            "conditional_on_completed_openings": True,
        },
    }
    save_json(artifact_dir / "report.json", report)
    _write_markdown(artifact_dir / "report.md", report)
    print(json.dumps(report["date_split"], ensure_ascii=False))
    print(
        "Empirical N: "
        f"position={test_results['empirical_n']['position']:.4f}, "
        f"score={test_results['empirical_n']['estimated_score']:.4%}, "
        f"hit={test_results['empirical_n']['interval_hit_rate']:.4%}"
    )
    if "actual_n_oracle" in test_results:
        print(
            "Actual-N oracle: "
            f"mean_position={test_results['actual_n_oracle']['mean_position']:.4f}, "
            f"hit={test_results['actual_n_oracle']['interval_hit_rate']:.4%}"
        )
    print(
        "Left-censored: "
        f"position={test_results['left_censored']['position']:.4f}, "
        f"score={test_results['left_censored']['estimated_score']:.4%}, "
        f"hit={test_results['left_censored']['interval_hit_rate']:.4%}"
    )
    print(
        "Visible-only: "
        f"position={test_results['visible_only']['position']:.4f}, "
        f"hit={test_results['visible_only']['interval_hit_rate']:.4%}"
    )
    print(
        f"Fixed {baseline_position:.3f}: "
        f"hit={test_results['fixed']['interval_hit_rate']:.4%}"
    )
    print(f"Artifacts: {artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
