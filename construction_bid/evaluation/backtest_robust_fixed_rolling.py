from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_notice_survival_rolling import (
    _date_text,
    outcome_metrics,
    rolling_periods,
)
from construction_bid.evaluation.backtest_statistics import bootstrap_strategy_metrics
from construction_bid.experiments.run_linear_cdf_baseline import paired_hit_bootstrap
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
    load_rows,
)


def _success_interval_indices(
    floors: np.ndarray,
    competitors: np.ndarray,
    candidates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    floor = np.asarray(floors, dtype=np.float64)
    competitor = np.asarray(competitors, dtype=np.float64)
    grid = np.asarray(candidates, dtype=np.float64)
    if floor.shape != competitor.shape or floor.ndim != 1:
        raise ValueError("floor and competitor positions must align")
    if len(grid) == 0 or np.any(grid[1:] <= grid[:-1]):
        raise ValueError("candidate grid must be strictly increasing")
    lower = np.searchsorted(grid, floor, side="left")
    upper = np.searchsorted(grid, competitor, side="left")
    return np.clip(lower, 0, len(grid)), np.clip(upper, 0, len(grid))


def _weighted_hit_curve(
    lower: np.ndarray,
    upper: np.ndarray,
    candidate_count: int,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    low = np.asarray(lower, dtype=np.int64)
    high = np.asarray(upper, dtype=np.int64)
    if low.shape != high.shape or candidate_count <= 0:
        raise ValueError("invalid success intervals")
    selected_weights = (
        np.ones(len(low), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    if selected_weights.shape != low.shape or np.any(selected_weights < 0.0):
        raise ValueError("invalid hit-curve weights")
    valid = high > low
    difference = np.zeros(candidate_count + 1, dtype=np.float64)
    np.add.at(difference, low[valid], selected_weights[valid])
    np.add.at(difference, high[valid], -selected_weights[valid])
    denominator = float(np.sum(selected_weights))
    if denominator <= 0.0:
        raise ValueError("hit-curve weights sum to zero")
    return np.cumsum(difference[:-1]) / denominator, denominator


def _choose_with_secondary(
    primary: np.ndarray,
    secondary: np.ndarray | None = None,
) -> int:
    values = np.asarray(primary, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("selection scores must be a finite vector")
    candidates = np.flatnonzero(
        np.isclose(values, np.max(values), rtol=0.0, atol=1e-12)
    )
    if secondary is not None and len(candidates) > 1:
        tie_values = np.asarray(secondary, dtype=np.float64)[candidates]
        candidates = candidates[
            np.isclose(tie_values, np.max(tie_values), rtol=0.0, atol=1e-12)
        ]
    return int(candidates[len(candidates) // 2])


def exponential_time_weights(
    history_dates: np.ndarray,
    cutoff: np.datetime64,
    *,
    half_life_months: float,
) -> np.ndarray:
    dates = np.asarray(history_dates, dtype="datetime64[D]")
    boundary = np.datetime64(cutoff, "D")
    if dates.ndim != 1 or len(dates) == 0:
        raise ValueError("time-decay history dates must be a non-empty vector")
    if not math.isfinite(half_life_months) or half_life_months <= 0.0:
        raise ValueError("time-decay half-life must be finite and positive")
    age_days = (boundary - dates).astype("timedelta64[D]").astype(np.float64)
    if np.any(age_days < 0.0):
        raise ValueError("time-decay history cannot contain future dates")
    days_per_month = 365.2425 / 12.0
    return np.exp2(-age_days / (half_life_months * days_per_month))


def block_bootstrap_hit_curves(
    lower: np.ndarray,
    upper: np.ndarray,
    block_labels: Sequence[str],
    *,
    candidate_count: int,
    resamples: int,
    random_state: int,
) -> np.ndarray:
    labels = np.asarray([str(value) for value in block_labels], dtype=object)
    if labels.shape != np.asarray(lower).shape or resamples <= 0:
        raise ValueError("bootstrap blocks must align with success intervals")
    unique, inverse = np.unique(labels, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("at least two bootstrap blocks are required")
    generator = np.random.default_rng(random_state)
    curves = np.empty((resamples, candidate_count), dtype=np.float64)
    for sample_index in range(resamples):
        sampled = generator.integers(0, len(unique), size=len(unique))
        block_weights = np.bincount(sampled, minlength=len(unique)).astype(float)
        curves[sample_index], _ = _weighted_hit_curve(
            lower,
            upper,
            candidate_count,
            block_weights[inverse],
        )
    return curves


def bootstrap_median_position(
    curves: np.ndarray, candidates: np.ndarray
) -> tuple[float, dict[str, float]]:
    values = np.asarray(curves, dtype=np.float64)
    grid = np.asarray(candidates, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(grid):
        raise ValueError("bootstrap curves and candidate grid do not align")
    best_indices = np.asarray(
        [
            np.flatnonzero(
                np.isclose(row, np.max(row), rtol=0.0, atol=1e-12)
            )[-1]
            for row in values
        ],
        dtype=np.int64,
    )
    selected_index = int(np.rint(np.median(best_indices)))
    selected_index = int(np.clip(selected_index, 0, len(grid) - 1))
    positions = grid[best_indices]
    return float(grid[selected_index]), {
        "bootstrap_optimum_q10": float(np.quantile(positions, 0.10)),
        "bootstrap_optimum_median": float(np.median(positions)),
        "bootstrap_optimum_q90": float(np.quantile(positions, 0.90)),
    }


def wide_peak_position(
    hit_curve: np.ndarray,
    candidates: np.ndarray,
    *,
    radius: float,
) -> tuple[float, dict[str, float]]:
    curve = np.asarray(hit_curve, dtype=np.float64)
    grid = np.asarray(candidates, dtype=np.float64)
    if len(grid) < 2 or radius <= 0.0:
        raise ValueError("wide-peak selection requires a positive radius")
    step = float(np.median(np.diff(grid)))
    radius_steps = max(int(round(radius / step)), 1)
    kernel = np.ones(2 * radius_steps + 1, dtype=np.float64)
    numerator = np.convolve(curve, kernel, mode="same")
    denominator = np.convolve(np.ones_like(curve), kernel, mode="same")
    smoothed = numerator / denominator
    selected = _choose_with_secondary(smoothed, curve)
    return float(grid[selected]), {
        "radius": float(radius),
        "smoothed_training_hit_rate": float(smoothed[selected]),
        "point_training_hit_rate": float(curve[selected]),
    }


def lower_confidence_position(
    curves: np.ndarray,
    candidates: np.ndarray,
    *,
    quantile: float,
) -> tuple[float, dict[str, float]]:
    values = np.asarray(curves, dtype=np.float64)
    grid = np.asarray(candidates, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(grid) or not 0.0 < quantile < 0.5:
        raise ValueError("invalid lower-confidence selection inputs")
    lower = np.quantile(values, quantile, axis=0)
    mean = np.mean(values, axis=0)
    selected = _choose_with_secondary(lower, mean)
    return float(grid[selected]), {
        "quantile": float(quantile),
        "lower_training_hit_rate": float(lower[selected]),
        "mean_bootstrap_hit_rate": float(mean[selected]),
    }


def _default_artifact_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("artifacts") / "runs" / "robust_fixed_rolling" / timestamp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rolling future backtest for three robust fixed-position selectors."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--model-base",
        type=Path,
        help="Use the one-row-per-notice model base instead of bidder_events.",
    )
    parser.add_argument(
        "--required-license",
        default="\ucca0\uadfc\u318d\ucf58\ud06c\ub9ac\ud2b8\uacf5\uc0ac\uc5c5/4994",
    )
    parser.add_argument("--site-region-prefix", default="\uac15\uc6d0")
    parser.add_argument(
        "--max-estimated-price-exclusive", type=int, default=400_000_000
    )
    parser.add_argument("--start", default="2025-04-01")
    parser.add_argument("--end-exclusive", default="2026-08-01")
    parser.add_argument("--period-months", type=int, default=3)
    parser.add_argument("--history-months", type=int, default=12)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--wide-radius", type=float, default=0.01)
    parser.add_argument("--lower-quantile", type=float, default=0.10)
    parser.add_argument("--fixed-position", type=float, default=0.319)
    parser.add_argument(
        "--decay-half-lives",
        type=float,
        nargs="+",
        default=(6.0, 12.0, 18.0, 24.0),
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.history_months <= 0 or args.bootstrap_resamples <= 0:
        raise DRFPipelineError("history months and bootstrap resamples must be positive")
    if not 0.0 <= args.fixed_position <= 1.0:
        raise DRFPipelineError("fixed position must lie in [0, 1]")
    if not 0.0 < args.lower_quantile < 0.5:
        raise DRFPipelineError("lower quantile must lie in (0, 0.5)")
    if args.wide_radius <= 0.0 or not math.isfinite(args.wide_radius):
        raise DRFPipelineError("wide radius must be finite and positive")
    decay_half_lives = tuple(float(value) for value in args.decay_half_lives)
    if not decay_half_lives or any(
        not math.isfinite(value) or value <= 0.0 for value in decay_half_lives
    ):
        raise DRFPipelineError("decay half-lives must be finite and positive")
    if len(set(decay_half_lives)) != len(decay_half_lives):
        raise DRFPipelineError("decay half-lives must be unique")
    if args.max_estimated_price_exclusive is not None and (
        args.max_estimated_price_exclusive <= 0
    ):
        raise DRFPipelineError("maximum estimated price must be positive")

    config = load_config(args.config)
    if args.model_base is None:
        _, notices = load_rows(config)
        data_source = str(config["data"]["bidder_events"])
        applied_scope = dict(config["scope"])
    else:
        notices = _load_model_base_notices(
            args.model_base,
            config,
            required_license=args.required_license,
            site_region_prefix=args.site_region_prefix,
            max_estimated_price_exclusive=args.max_estimated_price_exclusive,
        )
        data_source = str(args.model_base.resolve())
        applied_scope = {
            "required_license": args.required_license,
            "site_region_prefix": args.site_region_prefix,
            "max_estimated_price_exclusive": args.max_estimated_price_exclusive,
            "reserve_range_start_pct": -3.0,
            "reserve_range_end_pct": 3.0,
            "reserve_total_count": 15,
            "reserve_drawn_count": 4,
        }
    dates = np.asarray(notices["opening_date"], dtype="datetime64[D]")
    candidates = _candidate_grid(config)
    periods = rolling_periods(args.start, args.end_exclusive, args.period_months)
    resamples = min(args.bootstrap_resamples, 100) if args.smoke_test else args.bootstrap_resamples

    first_evaluation_start = periods[0][0]
    initial_history = np.flatnonzero(dates < first_evaluation_start)
    if len(initial_history) == 0:
        raise DRFPipelineError("initial fixed strategy has no prior history")
    initial_floor, initial_competitor = _actual_positions(notices, initial_history)
    initial_lower, initial_upper = _success_interval_indices(
        initial_floor, initial_competitor, candidates
    )
    initial_curve, _ = _weighted_hit_curve(
        initial_lower, initial_upper, len(candidates)
    )
    initial_maximum_index = np.flatnonzero(
        np.isclose(initial_curve, np.max(initial_curve), rtol=0.0, atol=1e-12)
    )[-1]
    initial_fixed_position = float(candidates[initial_maximum_index])

    decay_names = tuple(
        f"decay_{value:g}m_expanding" for value in decay_half_lives
    )
    strategy_names = (
        "bootstrap_median",
        "wide_peak",
        "month_block_lower_bound",
        "rolling_12m_maximum",
        "expanding_maximum",
        *decay_names,
        "initial_history_fixed",
        "reference_0319",
    )
    outcomes: dict[str, list[str]] = {name: [] for name in strategy_names}
    evaluation_months: list[str] = []
    period_reports: list[dict[str, Any]] = []

    for period_index, (start, end) in enumerate(periods):
        history_start = (
            start.astype("datetime64[M]") - np.timedelta64(args.history_months, "M")
        ).astype("datetime64[D]")
        history = np.flatnonzero((dates >= history_start) & (dates < start))
        expanding_history = np.flatnonzero(dates < start)
        evaluation = np.flatnonzero((dates >= start) & (dates < end))
        if args.smoke_test:
            if len(history) > 250:
                history = history[
                    np.linspace(0, len(history) - 1, 250, dtype=np.int64)
                ]
            if len(expanding_history) > 500:
                expanding_history = expanding_history[
                    np.linspace(0, len(expanding_history) - 1, 500, dtype=np.int64)
                ]
            evaluation = evaluation[: min(len(evaluation), 30)]
        if len(history) == 0 or len(expanding_history) == 0 or len(evaluation) == 0:
            continue
        floor, competitor = _actual_positions(notices, history)
        lower, upper = _success_interval_indices(floor, competitor, candidates)
        point_curve, _ = _weighted_hit_curve(lower, upper, len(candidates))
        notice_curves = block_bootstrap_hit_curves(
            lower,
            upper,
            np.asarray(notices["notice_no"], dtype=object)[history],
            candidate_count=len(candidates),
            resamples=resamples,
            random_state=args.random_state + period_index * 10,
        )
        month_curves = block_bootstrap_hit_curves(
            lower,
            upper,
            [str(value) for value in dates[history].astype("datetime64[M]")],
            candidate_count=len(candidates),
            resamples=resamples,
            random_state=args.random_state + period_index * 10 + 1,
        )
        bootstrap_position, bootstrap_diagnostics = bootstrap_median_position(
            notice_curves, candidates
        )
        wide_position, wide_diagnostics = wide_peak_position(
            point_curve, candidates, radius=args.wide_radius
        )
        lower_position, lower_diagnostics = lower_confidence_position(
            month_curves, candidates, quantile=args.lower_quantile
        )
        naive_index = np.flatnonzero(
            np.isclose(point_curve, np.max(point_curve), rtol=0.0, atol=1e-12)
        )[-1]
        expanding_floor, expanding_competitor = _actual_positions(
            notices, expanding_history
        )
        expanding_lower, expanding_upper = _success_interval_indices(
            expanding_floor, expanding_competitor, candidates
        )
        expanding_curve, _ = _weighted_hit_curve(
            expanding_lower, expanding_upper, len(candidates)
        )
        expanding_index = np.flatnonzero(
            np.isclose(
                expanding_curve, np.max(expanding_curve), rtol=0.0, atol=1e-12
            )
        )[-1]
        decay_positions: dict[str, float] = {}
        expanding_dates = dates[expanding_history]
        for name, half_life in zip(
            decay_names, decay_half_lives, strict=True
        ):
            decay_curve, _ = _weighted_hit_curve(
                expanding_lower,
                expanding_upper,
                len(candidates),
                exponential_time_weights(
                    expanding_dates,
                    start,
                    half_life_months=half_life,
                ),
            )
            decay_index = np.flatnonzero(
                np.isclose(
                    decay_curve, np.max(decay_curve), rtol=0.0, atol=1e-12
                )
            )[-1]
            decay_positions[name] = float(candidates[decay_index])
        selected_positions = {
            "bootstrap_median": bootstrap_position,
            "wide_peak": wide_position,
            "month_block_lower_bound": lower_position,
            "rolling_12m_maximum": float(candidates[naive_index]),
            "expanding_maximum": float(candidates[expanding_index]),
            **decay_positions,
            "initial_history_fixed": initial_fixed_position,
            "reference_0319": float(args.fixed_position),
        }
        metrics: dict[str, Any] = {}
        for name, position in selected_positions.items():
            amounts = _baseline_amounts(notices, evaluation, position)
            result, selected_outcomes, _ = _evaluate_amounts(
                amounts, notices, evaluation
            )
            result["position"] = float(position)
            metrics[name] = result
            outcomes[name].extend(selected_outcomes)
        evaluation_months.extend(
            str(value) for value in dates[evaluation].astype("datetime64[M]")
        )
        period_reports.append(
            {
                "start": _date_text(start),
                "end_exclusive": _date_text(end),
                "history_start": _date_text(history_start),
                "history_notices": int(len(history)),
                "expanding_history_notices": int(len(expanding_history)),
                "evaluation_notices": int(len(evaluation)),
                "selections": selected_positions,
                "bootstrap_median_diagnostics": bootstrap_diagnostics,
                "wide_peak_diagnostics": wide_diagnostics,
                "month_block_lower_bound_diagnostics": lower_diagnostics,
                "metrics": metrics,
            }
        )

    if not period_reports:
        raise DRFPipelineError("robust fixed rolling evaluation produced no periods")
    overall = {name: outcome_metrics(values) for name, values in outcomes.items()}
    paired = {}
    for offset, name in enumerate(strategy_names):
        if name == "initial_history_fixed":
            continue
        comparison = paired_hit_bootstrap(
            outcomes[name],
            outcomes["initial_history_fixed"],
            evaluation_months,
            resamples=resamples,
            random_state=args.random_state + 100 + offset,
        )
        comparison["resampling_unit"] = "opening_month"
        paired[f"{name}_minus_initial_history_fixed"] = comparison
    rolling_minus_expanding = paired_hit_bootstrap(
        outcomes["rolling_12m_maximum"],
        outcomes["expanding_maximum"],
        evaluation_months,
        resamples=resamples,
        random_state=args.random_state + 180,
    )
    rolling_minus_expanding["resampling_unit"] = "opening_month"
    rolling_minus_decay = {}
    decay_minus_expanding = {}
    for offset, name in enumerate(decay_names):
        comparison = paired_hit_bootstrap(
            outcomes["rolling_12m_maximum"],
            outcomes[name],
            evaluation_months,
            resamples=resamples,
            random_state=args.random_state + 181 + offset,
        )
        comparison["resampling_unit"] = "opening_month"
        rolling_minus_decay[name] = comparison
        comparison = paired_hit_bootstrap(
            outcomes[name],
            outcomes["expanding_maximum"],
            evaluation_months,
            resamples=resamples,
            random_state=args.random_state + 191 + offset,
        )
        comparison["resampling_unit"] = "opening_month"
        decay_minus_expanding[name] = comparison
    stability = {}
    for name in strategy_names:
        positions = np.asarray(
            [period["selections"][name] for period in period_reports], dtype=float
        )
        stability[name] = {
            "minimum": float(np.min(positions)),
            "maximum": float(np.max(positions)),
            "median": float(np.median(positions)),
            "standard_deviation": float(np.std(positions)),
        }
    report = {
        "schema_version": 1,
        "experiment": "gangwon_robust_fixed_position_rolling",
        "scope": applied_scope,
        "design": {
            "data_source": data_source,
            "history_months": int(args.history_months),
            "evaluation_period_months": int(args.period_months),
            "bootstrap_resamples": int(resamples),
            "wide_radius": float(args.wide_radius),
            "lower_quantile": float(args.lower_quantile),
            "all_selection_uses_strictly_prior_history": True,
            "initial_history_end_exclusive": _date_text(first_evaluation_start),
            "initial_history_notices": int(len(initial_history)),
            "initial_history_fixed_position": initial_fixed_position,
            "reference_0319_provenance_verified": False,
            "decay_half_lives_months": list(decay_half_lives),
            "decay_weight_formula": "2 ** (-age_months / half_life_months)",
        },
        "periods": period_reports,
        "overall": overall,
        "position_stability": stability,
        "paired_against_initial_history_fixed": paired,
        "paired_rolling_12m_minus_expanding": rolling_minus_expanding,
        "paired_rolling_12m_minus_decay": rolling_minus_decay,
        "paired_decay_minus_expanding": decay_minus_expanding,
        "strategy_bootstrap": {
            name: bootstrap_strategy_metrics(
                outcomes[name],
                evaluation_months,
                resamples=resamples,
                random_state=args.random_state + 200 + offset,
            )
            for offset, name in enumerate(strategy_names)
        },
        "interpretation_limits": {
            "conditional_on_completed_openings": True,
            "same_future_notices_for_all_strategies": True,
            "monthly_block_uncertainty": True,
            "final_short_period_can_be_noisy": True,
            "reference_0319_is_descriptive_not_a_clean_baseline": True,
        },
    }
    artifact_dir = args.artifact_dir or _default_artifact_dir()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    save_json(artifact_dir / "report.json", report)
    save_json(artifact_dir / "resolved_config.json", config)
    print(json.dumps({"periods": len(period_reports), "test_notices": len(evaluation_months)}, ensure_ascii=False))
    for name, metrics in overall.items():
        print(
            f"{name}: {metrics['interval_hits']}/{metrics['rows']} "
            f"({metrics['interval_hit_rate']:.4%})"
        )
    print(f"Artifacts: {artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
