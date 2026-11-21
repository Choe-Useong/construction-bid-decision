from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import bootstrap_strategy_metrics
from construction_bid.experiments.run_linear_cdf_baseline import paired_hit_bootstrap
from construction_bid.experiments.run_notice_survival_baseline import (
    _actual_positions,
    _combined_floor_samples,
    estimate_notice_survival,
    maximize_notice_survival_score,
)
from construction_bid.experiments.run_pooled_bid_cdf_baseline import (
    DEFAULT_CONFIG,
    _baseline_amounts,
    _candidate_grid,
    _evaluate_amounts,
    _event_partition,
    _fit_variants,
    _historical_competitor_counts,
    _strategy_result,
    load_config,
    load_rows,
    maximize_competition_score,
)


def rolling_periods(
    start: str, end_exclusive: str, months: int
) -> tuple[tuple[np.datetime64, np.datetime64], ...]:
    if months <= 0:
        raise ValueError("rolling period months must be positive")
    try:
        current = np.datetime64(start, "M")
        end = np.datetime64(end_exclusive, "M")
    except ValueError as exc:
        raise ValueError("rolling dates must be valid ISO dates") from exc
    if current >= end:
        raise ValueError("rolling start must precede end")
    periods: list[tuple[np.datetime64, np.datetime64]] = []
    step = np.timedelta64(months, "M")
    while current < end:
        stop = min(current + step, end)
        periods.append((current.astype("datetime64[D]"), stop.astype("datetime64[D]")))
        current = stop
    return tuple(periods)


def outcome_metrics(outcomes: Sequence[str]) -> dict[str, Any]:
    if not outcomes:
        raise ValueError("outcomes must be non-empty")
    rows = len(outcomes)
    hits = outcomes.count("interval_hit")
    below = outcomes.count("below_floor")
    above = outcomes.count("above_competitor")
    return {
        "rows": rows,
        "interval_hits": hits,
        "below_floor": below,
        "above_competitor": above,
        "interval_hit_rate": hits / rows,
        "below_floor_rate": below / rows,
        "above_competitor_rate": above / rows,
    }


def _date_text(value: np.datetime64) -> str:
    return str(value.astype("datetime64[D]"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Expanding-quarter backtest of notice survival, pooled H+N, and a "
            "fixed position on the same Gangwon bidder-event notices."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--start", default="2025-04-01")
    parser.add_argument("--end-exclusive", default="2026-08-01")
    parser.add_argument("--period-months", type=int, default=3)
    parser.add_argument("--fixed-position", type=float, default=0.319)
    parser.add_argument("--floor-seed-repetitions", type=int, default=8)
    parser.add_argument("--minimum-floor-passes", type=int, default=30)
    parser.add_argument("--prior-weight", type=float, default=1.0)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _default_artifact_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("artifacts") / "runs" / "notice_survival_rolling" / timestamp


def main() -> int:
    args = build_parser().parse_args()
    if not 0.0 <= args.fixed_position <= 1.0:
        raise DRFPipelineError("fixed position must lie in [0, 1]")
    if args.floor_seed_repetitions <= 0:
        raise DRFPipelineError("floor seed repetitions must be positive")
    if args.minimum_floor_passes <= 0:
        raise DRFPipelineError("minimum floor passes must be positive")
    if args.prior_weight < 0 or not np.isfinite(args.prior_weight):
        raise DRFPipelineError("prior weight must be finite and non-negative")
    try:
        periods = rolling_periods(args.start, args.end_exclusive, args.period_months)
    except ValueError as exc:
        raise DRFPipelineError(str(exc)) from exc

    config = load_config(args.config)
    events, notices = load_rows(config)
    dates = np.asarray(notices["opening_date"], dtype="datetime64[D]")
    candidates = _candidate_grid(config)
    distribution = config["distribution"]
    competition = config["competition"]
    backtest = config["backtest"]
    repetitions = 1 if args.smoke_test else args.floor_seed_repetitions
    minimum_floor_passes = (
        min(args.minimum_floor_passes, 5)
        if args.smoke_test
        else args.minimum_floor_passes
    )

    period_reports: list[dict[str, Any]] = []
    survival_outcomes_all: list[str] = []
    hn_outcomes_all: list[str] = []
    fixed_outcomes_all: list[str] = []
    month_clusters: list[str] = []
    notice_clusters: list[str] = []
    for period_index, (start, end) in enumerate(periods):
        history = np.flatnonzero(dates < start)
        evaluation = np.flatnonzero((dates >= start) & (dates < end))
        if args.smoke_test:
            history = history[-min(len(history), 200) :]
            evaluation = evaluation[: min(len(evaluation), 30)]
        if len(history) == 0 or len(evaluation) == 0:
            continue

        history_f, history_c = _actual_positions(notices, history)
        survival_curve = estimate_notice_survival(
            history_f,
            history_c,
            candidates,
            prior_weight=float(args.prior_weight),
        )
        floors = _combined_floor_samples(
            notices,
            evaluation,
            config,
            base_seed_offset=3700 + period_index * 100,
            repetitions=repetitions,
            smoke_test=args.smoke_test,
        )
        survival_choice = maximize_notice_survival_score(
            floors,
            survival_curve,
            minimum_floor_passes=minimum_floor_passes,
        )
        survival_metrics, survival_outcomes, _ = _strategy_result(
            survival_choice.best_position,
            survival_choice.best_score,
            notices,
            evaluation,
        )

        cutoff = _date_text(start)
        history_events = _event_partition(
            events, cutoff, smoke_test=args.smoke_test
        )
        bid_cdf = _fit_variants(events, history_events, config)["left_censored"]
        competitor_counts = _historical_competitor_counts(
            notices, history, config
        )
        hn_choice = maximize_competition_score(
            floors,
            bid_cdf,
            candidates,
            competitor_counts,
            pgf_grid_size=int(competition["pgf_grid_size"]),
        )
        hn_metrics, hn_outcomes, _ = _strategy_result(
            hn_choice.best_position,
            hn_choice.best_score,
            notices,
            evaluation,
        )
        fixed_amounts = _baseline_amounts(
            notices, evaluation, float(args.fixed_position)
        )
        fixed_metrics, fixed_outcomes, _ = _evaluate_amounts(
            fixed_amounts, notices, evaluation
        )
        fixed_metrics["position"] = float(args.fixed_position)

        survival_outcomes_all.extend(survival_outcomes)
        hn_outcomes_all.extend(hn_outcomes)
        fixed_outcomes_all.extend(fixed_outcomes)
        month_clusters.extend(
            str(value.astype("datetime64[M]")) for value in dates[evaluation]
        )
        notice_clusters.extend(
            str(notices["notice_no"][index]) for index in evaluation
        )
        period_reports.append(
            {
                "start": _date_text(start),
                "end_exclusive": _date_text(end),
                "history_notices": int(len(history)),
                "evaluation_notices": int(len(evaluation)),
                "notice_survival": survival_metrics,
                "pooled_hn_alpha_1": hn_metrics,
                "fixed_0319": fixed_metrics,
            }
        )

    if not survival_outcomes_all:
        raise DRFPipelineError("rolling evaluation produced no test rows")
    resamples = (
        min(int(backtest["bootstrap_resamples"]), 200)
        if args.smoke_test
        else int(backtest["bootstrap_resamples"])
    )
    random_state = int(distribution["random_state"])
    bootstrap = bootstrap_strategy_metrics(
        survival_outcomes_all,
        month_clusters,
        resamples=resamples,
        random_state=random_state,
    )
    bootstrap["resampling_unit"] = "opening_month"
    paired_minus_hn = paired_hit_bootstrap(
        survival_outcomes_all,
        hn_outcomes_all,
        month_clusters,
        resamples=resamples,
        random_state=random_state,
    )
    paired_minus_hn["resampling_unit"] = "opening_month"
    paired_minus_fixed = paired_hit_bootstrap(
        survival_outcomes_all,
        fixed_outcomes_all,
        month_clusters,
        resamples=resamples,
        random_state=random_state + 1,
    )
    paired_minus_fixed["resampling_unit"] = "opening_month"
    paired_hn_minus_fixed = paired_hit_bootstrap(
        hn_outcomes_all,
        fixed_outcomes_all,
        month_clusters,
        resamples=resamples,
        random_state=random_state + 2,
    )
    paired_hn_minus_fixed["resampling_unit"] = "opening_month"
    report = {
        "schema_version": 1,
        "experiment": "gangwon_notice_survival_expanding_rolling",
        "scope": dict(config["scope"]),
        "rolling": {
            "start": args.start,
            "end_exclusive": args.end_exclusive,
            "period_months": int(args.period_months),
            "periods_evaluated": len(period_reports),
            "expanding_history": True,
            "floor_seed_repetitions": int(repetitions),
            "floor_samples_per_notice": int(
                distribution["floor_samples"] * repetitions
            ),
        },
        "periods": period_reports,
        "overall": {
            "notice_survival": outcome_metrics(survival_outcomes_all),
            "pooled_hn_alpha_1": outcome_metrics(hn_outcomes_all),
            "fixed_0319": outcome_metrics(fixed_outcomes_all),
        },
        "bootstrap_notice_survival": bootstrap,
        "paired_notice_survival_minus_hn": paired_minus_hn,
        "paired_notice_survival_minus_fixed": paired_minus_fixed,
        "paired_hn_minus_fixed": paired_hn_minus_fixed,
        "interpretation_limits": {
            "conditional_on_completed_openings": True,
            "same_evaluation_notices_for_all_strategies": True,
            "each_period_uses_strictly_prior_history": True,
            "month_cluster_bootstrap": True,
        },
    }
    artifact_dir = args.artifact_dir or _default_artifact_dir()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    save_json(artifact_dir / "report.json", report)
    save_json(artifact_dir / "resolved_config.json", config)
    print(
        json.dumps(
            {
                "periods": len(period_reports),
                "test_notices": len(survival_outcomes_all),
            },
            ensure_ascii=False,
        )
    )
    for name, metrics in report["overall"].items():
        print(
            f"{name}: {metrics['interval_hits']}/{metrics['rows']} "
            f"({metrics['interval_hit_rate']:.4%})"
        )
    print(f"Artifacts: {artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
