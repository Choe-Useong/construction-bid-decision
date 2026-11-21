from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_robust_fixed_rolling import (
    _success_interval_indices,
    _weighted_hit_curve,
    block_bootstrap_hit_curves,
    exponential_time_weights,
    lower_confidence_position,
    wide_peak_position,
)
from construction_bid.experiments.run_notice_survival_baseline import (
    _actual_positions,
    _load_model_base_notices,
)
from construction_bid.experiments.run_pooled_bid_cdf_baseline import (
    DEFAULT_CONFIG,
    _baseline_amounts,
    _candidate_grid,
    _evaluate_amounts,
    load_config,
)


def circular_moving_block_indices(
    length: int,
    block_length: int,
    generator: np.random.Generator,
) -> np.ndarray:
    if length <= 0 or block_length <= 0:
        raise ValueError("length and block length must be positive")
    starts = generator.integers(
        0, length, size=int(math.ceil(length / block_length))
    )
    offsets = np.arange(block_length, dtype=np.int64)
    return ((starts[:, None] + offsets[None, :]) % length).reshape(-1)[:length]


def _month_curve_components(
    lower: np.ndarray,
    upper: np.ndarray,
    month_labels: Sequence[str],
    *,
    candidate_count: int,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low = np.asarray(lower, dtype=np.int64)
    high = np.asarray(upper, dtype=np.int64)
    labels = np.asarray([str(value) for value in month_labels], dtype=object)
    selected_weights = (
        np.ones(len(low), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    if (
        low.shape != high.shape
        or low.shape != labels.shape
        or low.shape != selected_weights.shape
        or candidate_count <= 0
        or np.any(selected_weights < 0.0)
    ):
        raise ValueError("monthly hit-curve inputs must align")
    months, inverse = np.unique(labels, return_inverse=True)
    numerators = np.zeros((len(months), candidate_count), dtype=np.float64)
    denominators = np.zeros(len(months), dtype=np.float64)
    for month_index in range(len(months)):
        mask = inverse == month_index
        denominators[month_index] = float(np.sum(selected_weights[mask]))
        valid = mask & (high > low)
        difference = np.zeros(candidate_count + 1, dtype=np.float64)
        np.add.at(difference, low[valid], selected_weights[valid])
        np.add.at(difference, high[valid], -selected_weights[valid])
        numerators[month_index] = np.cumsum(difference[:-1])
    if np.any(denominators <= 0.0):
        raise ValueError("each training month must have positive total weight")
    return months, numerators, denominators


def bootstrap_selector_indices(
    month_hit_numerators: np.ndarray,
    month_denominators: np.ndarray,
    *,
    resamples: int,
    block_months: int,
    random_state: int,
    batch_size: int = 256,
    wide_radius: float | None = None,
    candidates: np.ndarray | None = None,
) -> np.ndarray:
    hits = np.asarray(month_hit_numerators, dtype=np.float64)
    totals = np.asarray(month_denominators, dtype=np.float64)
    if (
        hits.ndim != 2
        or totals.shape != (hits.shape[0],)
        or hits.shape[0] < 2
        or resamples <= 0
        or block_months <= 0
        or batch_size <= 0
    ):
        raise ValueError("invalid selector bootstrap inputs")
    generator = np.random.default_rng(random_state)
    selected = np.empty(resamples, dtype=np.int64)
    for start in range(0, resamples, batch_size):
        stop = min(start + batch_size, resamples)
        counts = np.zeros((stop - start, hits.shape[0]), dtype=np.float64)
        for row in range(stop - start):
            sampled = circular_moving_block_indices(
                hits.shape[0], block_months, generator
            )
            counts[row] = np.bincount(sampled, minlength=hits.shape[0])
        scores = (counts @ hits) / (counts @ totals)[:, None]
        if wide_radius is None:
            maxima = np.max(scores, axis=1, keepdims=True)
            # Match the production selector: use the highest q when counts tie.
            ties = np.isclose(scores, maxima, rtol=0.0, atol=1e-12)
            selected[start:stop] = (
                hits.shape[1] - 1 - np.argmax(ties[:, ::-1], axis=1)
            )
        else:
            grid = np.asarray(candidates, dtype=np.float64)
            if grid.shape != (hits.shape[1],):
                raise ValueError("wide selector candidates do not align")
            for row, score in enumerate(scores):
                position, _ = wide_peak_position(
                    score, grid, radius=wide_radius
                )
                selected[start + row] = int(
                    np.searchsorted(grid, position, side="left")
                )
    return selected


def white_reality_check(
    strategy_month_hits: np.ndarray,
    benchmark_month_hits: np.ndarray,
    month_rows: np.ndarray,
    strategy_names: Sequence[str],
    *,
    block_months: int,
    resamples: int,
    random_state: int,
) -> dict[str, Any]:
    hits = np.asarray(strategy_month_hits, dtype=np.float64)
    benchmark = np.asarray(benchmark_month_hits, dtype=np.float64)
    rows = np.asarray(month_rows, dtype=np.float64)
    names = tuple(str(value) for value in strategy_names)
    if (
        hits.ndim != 2
        or hits.shape[1] != len(rows)
        or benchmark.shape != rows.shape
        or hits.shape[0] != len(names)
        or len(names) == 0
        or np.any(rows <= 0.0)
        or block_months <= 0
        or resamples <= 0
    ):
        raise ValueError("invalid White reality-check inputs")
    differences = hits - benchmark[None, :]
    total_rows = float(np.sum(rows))
    point = np.sum(differences, axis=1) / total_rows
    centered = differences - point[:, None] * rows[None, :]
    observed = float(np.max(point))
    generator = np.random.default_rng(random_state)
    bootstrap_maxima = np.empty(resamples, dtype=np.float64)
    for sample_index in range(resamples):
        sampled = circular_moving_block_indices(
            len(rows), block_months, generator
        )
        sampled_rows = float(np.sum(rows[sampled]))
        bootstrap_maxima[sample_index] = float(
            np.max(np.sum(centered[:, sampled], axis=1) / sampled_rows)
        )
    adjusted = {
        name: float(
            (1 + np.count_nonzero(bootstrap_maxima >= difference))
            / (resamples + 1)
        )
        for name, difference in zip(names, point, strict=True)
    }
    return {
        "method": "White-style centered circular moving-block reality check",
        "null": "no candidate strategy improves on the benchmark",
        "block_months": int(block_months),
        "months": int(len(rows)),
        "resamples": int(resamples),
        "benchmark_rows": int(total_rows),
        "observed_best_strategy": names[int(np.argmax(point))],
        "observed_best_difference": observed,
        "familywise_p_value": float(
            (1 + np.count_nonzero(bootstrap_maxima >= observed))
            / (resamples + 1)
        ),
        "strategy_point_differences": {
            name: float(value) for name, value in zip(names, point, strict=True)
        },
        "strategy_familywise_adjusted_p_values": adjusted,
    }


def _outcome_month_hits(
    notices: Mapping[str, np.ndarray],
    indices: np.ndarray,
    position: float,
    month_names: Sequence[str],
) -> np.ndarray:
    amounts = _baseline_amounts(dict(notices), indices, float(position))
    _, outcomes, _ = _evaluate_amounts(amounts, dict(notices), indices)
    dates = np.asarray(notices["opening_date"], dtype="datetime64[D]")[indices]
    lookup = {str(month): index for index, month in enumerate(month_names)}
    counts = np.zeros(len(month_names), dtype=np.int64)
    for outcome, month in zip(
        outcomes, dates.astype("datetime64[M]"), strict=True
    ):
        if outcome == "interval_hit":
            counts[lookup[str(month)]] += 1
    return counts


def _quantile_summary(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "standard_deviation": float(np.std(array, ddof=1)),
        "q025": float(np.quantile(array, 0.025)),
        "q10": float(np.quantile(array, 0.10)),
        "median": float(np.median(array)),
        "q90": float(np.quantile(array, 0.90)),
        "q975": float(np.quantile(array, 0.975)),
    }


def _default_artifact_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("artifacts") / "runs" / "strategy_uncertainty" / timestamp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Re-run rolling q selection inside a month-block bootstrap and "
            "apply a multiple-strategy White reality check."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--model-base", type=Path, default=Path("data/derived/model_base.parquet")
    )
    parser.add_argument(
        "--source-report",
        type=Path,
        default=Path(
            "artifacts/runs/robust_fixed_rolling/time_decay_full_latest/report.json"
        ),
    )
    parser.add_argument(
        "--required-license",
        default="\ucca0\uadfc\u318d\ucf58\ud06c\ub9ac\ud2b8\uacf5\uc0ac\uc5c5/4994",
    )
    parser.add_argument("--site-region-prefix", default="\uac15\uc6d0")
    parser.add_argument(
        "--max-estimated-price-exclusive", type=int, default=400_000_000
    )
    parser.add_argument("--selection-resamples", type=int, default=5000)
    parser.add_argument("--reality-resamples", type=int, default=50000)
    parser.add_argument("--training-block-months", type=int, default=3)
    parser.add_argument("--deletion-block-months", type=int, default=3)
    parser.add_argument("--deletion-inner-resamples", type=int, default=2000)
    parser.add_argument(
        "--evaluation-block-months", type=int, nargs="+", default=(3, 6)
    )
    parser.add_argument("--decay-half-life-months", type=float, default=18.0)
    parser.add_argument("--random-state", type=int, default=20260821)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if (
        args.selection_resamples <= 0
        or args.reality_resamples <= 0
        or args.deletion_inner_resamples <= 0
    ):
        raise DRFPipelineError("bootstrap resamples must be positive")
    if args.training_block_months <= 0 or args.deletion_block_months <= 0 or any(
        value <= 0 for value in args.evaluation_block_months
    ):
        raise DRFPipelineError("block lengths must be positive")
    if args.decay_half_life_months <= 0.0:
        raise DRFPipelineError("decay half-life must be positive")
    if not args.source_report.is_file():
        raise DRFPipelineError(f"source report not found: {args.source_report}")

    config = load_config(args.config)
    notices = _load_model_base_notices(
        args.model_base,
        config,
        required_license=args.required_license,
        site_region_prefix=args.site_region_prefix,
        max_estimated_price_exclusive=args.max_estimated_price_exclusive,
    )
    source = json.loads(args.source_report.read_text(encoding="utf-8"))
    periods = source.get("periods")
    if not isinstance(periods, list) or not periods:
        raise DRFPipelineError("source report has no rolling periods")
    candidates = _candidate_grid(config)
    dates = np.asarray(notices["opening_date"], dtype="datetime64[D]")
    all_months = sorted(
        {
            str(month)
            for period in periods
            for month in np.arange(
                np.datetime64(period["start"], "M"),
                np.datetime64(period["end_exclusive"], "M"),
                dtype="datetime64[M]",
            )
        }
    )
    month_lookup = {month: index for index, month in enumerate(all_months)}
    month_rows = np.zeros(len(all_months), dtype=np.int64)
    selection_resamples = (
        min(args.selection_resamples, 100)
        if args.smoke_test
        else args.selection_resamples
    )
    reality_resamples = (
        min(args.reality_resamples, 500)
        if args.smoke_test
        else args.reality_resamples
    )
    deletion_inner_resamples = (
        min(args.deletion_inner_resamples, 100)
        if args.smoke_test
        else args.deletion_inner_resamples
    )

    strategy_names = tuple(source["overall"].keys())
    benchmark_name = "initial_history_fixed"
    if benchmark_name not in strategy_names:
        raise DRFPipelineError("source report lacks initial-history benchmark")
    candidate_names = tuple(name for name in strategy_names if name != benchmark_name)
    deterministic_month_hits = {
        name: np.zeros(len(all_months), dtype=np.int64) for name in strategy_names
    }
    nested_hits = {
        "rolling_12m_maximum": np.zeros(
            (selection_resamples, len(all_months)), dtype=np.int32
        ),
        "wide_peak": np.zeros(
            (selection_resamples, len(all_months)), dtype=np.int32
        ),
        "decay_18m_expanding": np.zeros(
            (selection_resamples, len(all_months)), dtype=np.int32
        ),
    }
    selected_positions = {
        name: np.empty((selection_resamples, len(periods)), dtype=np.float64)
        for name in nested_hits
    }
    period_selection_reports: list[dict[str, Any]] = []
    deletion_periods: list[dict[str, Any]] = []

    for period_index, period in enumerate(periods):
        start = np.datetime64(period["start"], "D")
        end = np.datetime64(period["end_exclusive"], "D")
        history_start = np.datetime64(period["history_start"], "D")
        rolling_history = np.flatnonzero(
            (dates >= history_start) & (dates < start)
        )
        expanding_history = np.flatnonzero(dates < start)
        evaluation = np.flatnonzero((dates >= start) & (dates < end))
        if not len(rolling_history) or not len(expanding_history) or not len(evaluation):
            raise DRFPipelineError(f"empty source period: {period['start']}")
        for month in dates[evaluation].astype("datetime64[M]"):
            month_rows[month_lookup[str(month)]] += 1

        for name in strategy_names:
            position = float(period["selections"][name])
            deterministic_month_hits[name] += _outcome_month_hits(
                notices, evaluation, position, all_months
            )

        rolling_floor, rolling_competitor = _actual_positions(
            notices, rolling_history
        )
        rolling_lower, rolling_upper = _success_interval_indices(
            rolling_floor, rolling_competitor, candidates
        )
        _, rolling_numerators, rolling_denominators = _month_curve_components(
            rolling_lower,
            rolling_upper,
            dates[rolling_history].astype("datetime64[M]"),
            candidate_count=len(candidates),
        )
        rolling_indices = bootstrap_selector_indices(
            rolling_numerators,
            rolling_denominators,
            resamples=selection_resamples,
            block_months=args.training_block_months,
            random_state=args.random_state + period_index * 20,
        )
        wide_indices = bootstrap_selector_indices(
            rolling_numerators,
            rolling_denominators,
            resamples=selection_resamples,
            block_months=args.training_block_months,
            random_state=args.random_state + period_index * 20,
            wide_radius=float(source["design"]["wide_radius"]),
            candidates=candidates,
        )

        expanding_floor, expanding_competitor = _actual_positions(
            notices, expanding_history
        )
        expanding_lower, expanding_upper = _success_interval_indices(
            expanding_floor, expanding_competitor, candidates
        )
        _, decay_numerators, decay_denominators = _month_curve_components(
            expanding_lower,
            expanding_upper,
            dates[expanding_history].astype("datetime64[M]"),
            candidate_count=len(candidates),
            weights=exponential_time_weights(
                dates[expanding_history],
                start,
                half_life_months=args.decay_half_life_months,
            ),
        )
        decay_indices = bootstrap_selector_indices(
            decay_numerators,
            decay_denominators,
            resamples=selection_resamples,
            block_months=args.training_block_months,
            random_state=args.random_state + period_index * 20 + 1,
        )
        index_by_strategy = {
            "rolling_12m_maximum": rolling_indices,
            "wide_peak": wide_indices,
            "decay_18m_expanding": decay_indices,
        }
        for name, sampled_indices in index_by_strategy.items():
            sampled_positions = candidates[sampled_indices]
            selected_positions[name][:, period_index] = sampled_positions
            for candidate_index in np.unique(sampled_indices):
                mask = sampled_indices == candidate_index
                hit_counts = _outcome_month_hits(
                    notices,
                    evaluation,
                    float(candidates[candidate_index]),
                    all_months,
                )
                nested_hits[name][mask] += hit_counts
        period_selection_reports.append(
            {
                "start": period["start"],
                "end_exclusive": period["end_exclusive"],
                "rolling_history_notices": int(len(rolling_history)),
                "expanding_history_notices": int(len(expanding_history)),
                "evaluation_notices": int(len(evaluation)),
                "rolling_12m_maximum": {
                    "observed_position": float(
                        period["selections"]["rolling_12m_maximum"]
                    ),
                    "bootstrap_position": _quantile_summary(
                        candidates[rolling_indices]
                    ),
                },
                "wide_peak": {
                    "observed_position": float(
                        period["selections"]["wide_peak"]
                    ),
                    "bootstrap_position": _quantile_summary(
                        candidates[wide_indices]
                    ),
                },
                "decay_18m_expanding": {
                    "observed_position": float(
                        period["selections"]["decay_18m_expanding"]
                    ),
                    "bootstrap_position": _quantile_summary(
                        candidates[decay_indices]
                    ),
                },
            }
        )

        rolling_months = np.asarray(
            [str(value) for value in dates[rolling_history].astype("datetime64[M]")],
            dtype=object,
        )
        unique_rolling_months = np.unique(rolling_months)
        if len(unique_rolling_months) <= args.deletion_block_months:
            raise DRFPipelineError(
                f"too few rolling months for deletion check: {period['start']}"
            )
        expanding_months = np.asarray(
            [str(value) for value in dates[expanding_history].astype("datetime64[M]")],
            dtype=object,
        )
        decay_weights = exponential_time_weights(
            dates[expanding_history],
            start,
            half_life_months=args.decay_half_life_months,
        )
        deletion_variants: list[dict[str, Any]] = []
        for deletion_start in range(
            len(unique_rolling_months) - args.deletion_block_months + 1
        ):
            deleted = unique_rolling_months[
                deletion_start : deletion_start + args.deletion_block_months
            ]
            rolling_keep = ~np.isin(rolling_months, deleted)
            kept_lower = rolling_lower[rolling_keep]
            kept_upper = rolling_upper[rolling_keep]
            kept_months = rolling_months[rolling_keep]
            point_curve, _ = _weighted_hit_curve(
                kept_lower, kept_upper, len(candidates)
            )
            wide_position, _ = wide_peak_position(
                point_curve,
                candidates,
                radius=float(source["design"]["wide_radius"]),
            )
            inner_curves = block_bootstrap_hit_curves(
                kept_lower,
                kept_upper,
                kept_months,
                candidate_count=len(candidates),
                resamples=deletion_inner_resamples,
                random_state=(
                    args.random_state + 10_000 + period_index * 100 + deletion_start
                ),
            )
            lower_position, _ = lower_confidence_position(
                inner_curves,
                candidates,
                quantile=float(source["design"]["lower_quantile"]),
            )
            decay_keep = ~np.isin(expanding_months, deleted)
            decay_curve, _ = _weighted_hit_curve(
                expanding_lower[decay_keep],
                expanding_upper[decay_keep],
                len(candidates),
                decay_weights[decay_keep],
            )
            decay_index = np.flatnonzero(
                np.isclose(
                    decay_curve, np.max(decay_curve), rtol=0.0, atol=1e-12
                )
            )[-1]
            variant_positions = {
                "wide_peak": float(wide_position),
                "month_block_lower_bound": float(lower_position),
                "decay_18m_expanding": float(candidates[decay_index]),
            }
            variant_hits = {}
            for name, position in variant_positions.items():
                amounts = _baseline_amounts(notices, evaluation, position)
                metrics, _, _ = _evaluate_amounts(amounts, notices, evaluation)
                variant_hits[name] = int(metrics["interval_hits"])
            deletion_variants.append(
                {
                    "deleted_months": [str(value) for value in deleted],
                    "positions": variant_positions,
                    "future_interval_hits": variant_hits,
                }
            )
        deletion_periods.append(
            {
                "start": period["start"],
                "end_exclusive": period["end_exclusive"],
                "evaluation_notices": int(len(evaluation)),
                "variants": deletion_variants,
            }
        )

    if np.any(month_rows <= 0):
        raise DRFPipelineError("evaluation timeline contains empty months")

    nested_results: dict[str, Any] = {}
    for block_months in args.evaluation_block_months:
        generator = np.random.default_rng(args.random_state + 1000 + block_months)
        rates = {
            name: np.empty(selection_resamples, dtype=np.float64)
            for name in nested_hits
        }
        for sample_index in range(selection_resamples):
            sampled = circular_moving_block_indices(
                len(all_months), block_months, generator
            )
            denominator = float(np.sum(month_rows[sampled]))
            for name in nested_hits:
                rates[name][sample_index] = float(
                    np.sum(nested_hits[name][sample_index, sampled]) / denominator
                )
        rolling_difference = (
            rates["rolling_12m_maximum"] - rates["decay_18m_expanding"]
        )
        wide_difference = rates["wide_peak"] - rates["decay_18m_expanding"]
        nested_results[f"{block_months}_month"] = {
            "evaluation_block_months": int(block_months),
            "rolling_12m_maximum_rate": _quantile_summary(
                rates["rolling_12m_maximum"]
            ),
            "decay_18m_expanding_rate": _quantile_summary(
                rates["decay_18m_expanding"]
            ),
            "wide_peak_rate": _quantile_summary(rates["wide_peak"]),
            "rolling_minus_decay_rate": _quantile_summary(rolling_difference),
            "wide_peak_minus_decay_rate": _quantile_summary(wide_difference),
            "probability_rolling_better_than_decay": float(
                np.mean(rolling_difference > 0.0)
            ),
            "probability_wide_peak_better_than_decay": float(
                np.mean(wide_difference > 0.0)
            ),
        }

    deletion_names = (
        "wide_peak",
        "month_block_lower_bound",
        "decay_18m_expanding",
    )
    deletion_generator = np.random.default_rng(args.random_state + 3000)
    deletion_scenario_hits = {
        name: np.empty(selection_resamples, dtype=np.int64)
        for name in deletion_names
    }
    deletion_scenario_position_std = {
        name: np.empty(selection_resamples, dtype=np.float64)
        for name in deletion_names
    }
    for sample_index in range(selection_resamples):
        hits_by_name = {name: 0 for name in deletion_names}
        positions_by_name = {name: [] for name in deletion_names}
        for period in deletion_periods:
            variants = period["variants"]
            selected_variant = variants[
                int(deletion_generator.integers(0, len(variants)))
            ]
            for name in deletion_names:
                hits_by_name[name] += selected_variant["future_interval_hits"][name]
                positions_by_name[name].append(selected_variant["positions"][name])
        for name in deletion_names:
            deletion_scenario_hits[name][sample_index] = hits_by_name[name]
            deletion_scenario_position_std[name][sample_index] = float(
                np.std(positions_by_name[name])
            )
    total_evaluation_rows = int(np.sum(month_rows))
    deletion_rates = {
        name: deletion_scenario_hits[name] / total_evaluation_rows
        for name in deletion_names
    }
    deletion_maximum = np.max(
        np.column_stack([deletion_scenario_hits[name] for name in deletion_names]),
        axis=1,
    )
    deletion_summary = {
        "method": "leave one contiguous recent-history month block out",
        "deleted_months": int(args.deletion_block_months),
        "inner_month_bootstrap_resamples": int(deletion_inner_resamples),
        "scenario_resamples": int(selection_resamples),
        "strategies": {
            name: {
                "interval_hits": _quantile_summary(
                    deletion_scenario_hits[name].astype(np.float64)
                ),
                "interval_hit_rate": _quantile_summary(deletion_rates[name]),
                "position_standard_deviation": _quantile_summary(
                    deletion_scenario_position_std[name]
                ),
                "probability_best_or_tied": float(
                    np.mean(deletion_scenario_hits[name] == deletion_maximum)
                ),
            }
            for name in deletion_names
        },
        "periods": deletion_periods,
    }

    reality_checks = {}
    candidate_matrix = np.asarray(
        [deterministic_month_hits[name] for name in candidate_names],
        dtype=np.float64,
    )
    benchmark_hits = deterministic_month_hits[benchmark_name]
    for block_months in args.evaluation_block_months:
        reality_checks[f"{block_months}_month"] = white_reality_check(
            candidate_matrix,
            benchmark_hits,
            month_rows,
            candidate_names,
            block_months=block_months,
            resamples=reality_resamples,
            random_state=args.random_state + 2000 + block_months,
        )

    position_stability = {}
    for name, values in selected_positions.items():
        per_resample_std = np.std(values, axis=1)
        per_resample_max_jump = np.max(np.abs(np.diff(values, axis=1)), axis=1)
        observed = np.asarray(
            [float(period["selections"][name]) for period in periods]
        )
        position_stability[name] = {
            "observed_standard_deviation": float(np.std(observed)),
            "bootstrap_standard_deviation": _quantile_summary(per_resample_std),
            "observed_maximum_quarter_jump": float(
                np.max(np.abs(np.diff(observed)))
            ),
            "bootstrap_maximum_quarter_jump": _quantile_summary(
                per_resample_max_jump
            ),
        }

    report = {
        "schema_version": 1,
        "experiment": "rolling_selection_uncertainty_and_reality_check",
        "scope": source["scope"],
        "source_report": str(args.source_report.resolve()),
        "design": {
            "selection_resamples": int(selection_resamples),
            "reality_check_resamples": int(reality_resamples),
            "training_block_months": int(args.training_block_months),
            "deletion_block_months": int(args.deletion_block_months),
            "deletion_inner_resamples": int(deletion_inner_resamples),
            "evaluation_block_months": list(args.evaluation_block_months),
            "selection_recomputed_inside_each_training_bootstrap": True,
            "strictly_prior_history_for_every_period": True,
            "reality_check_benchmark": benchmark_name,
            "reality_check_candidates": list(candidate_names),
        },
        "period_selection_uncertainty": period_selection_reports,
        "position_stability": position_stability,
        "nested_selection_bootstrap": nested_results,
        "recent_history_block_deletion": deletion_summary,
        "white_reality_check": reality_checks,
        "interpretation_limits": {
            "conditional_on_completed_openings": True,
            "month_block_bootstrap_approximates_temporal_dependence": True,
            "bootstrap_does_not_create_new_market_regimes": True,
            "reality_check_corrects_selection_across_listed_strategies": True,
            "future_shadow_evaluation_remains_strongest_confirmation": True,
        },
    }
    artifact_dir = args.artifact_dir or _default_artifact_dir()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    save_json(artifact_dir / "report.json", report)
    save_json(artifact_dir / "resolved_config.json", config)
    print(
        json.dumps(
            {
                "periods": len(periods),
                "evaluation_months": len(all_months),
                "evaluation_notices": int(np.sum(month_rows)),
            },
            ensure_ascii=False,
        )
    )
    for name, result in nested_results.items():
        difference = result["rolling_minus_decay_rate"]
        print(
            f"nested {name}: median difference={difference['median']:.4%}, "
            f"95%=[{difference['q025']:.4%}, {difference['q975']:.4%}]"
        )
    for name, result in reality_checks.items():
        print(
            f"reality check {name}: best={result['observed_best_strategy']}, "
            f"familywise p={result['familywise_p_value']:.4f}"
        )
    print(f"Artifacts: {artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
