from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import (
    bootstrap_strategy_metrics,
)
from construction_bid.experiments.run_linear_cdf_baseline import (
    paired_hit_bootstrap,
    time_partitions,
)
from construction_bid.experiments.run_pooled_bid_cdf_baseline import (
    DEFAULT_CONFIG,
    _baseline_amounts,
    _candidate_grid,
    _evaluate_amounts,
    _event_partition,
    _fit_variants,
    _floor_scenario_matrix,
    _historical_competitor_counts,
    _strategy_result,
    load_config,
    load_rows,
    maximize_competition_score,
)


DEFAULT_ALPHA_GRID = tuple(np.round(np.arange(0.40, 1.001, 0.05), 2))


def parse_alpha_grid(value: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "alpha grid must contain comma-separated numbers"
        ) from exc
    if (
        not values
        or any(not math.isfinite(item) or not 0.0 < item <= 1.0 for item in values)
        or len(set(values)) != len(values)
        or 1.0 not in values
    ):
        raise argparse.ArgumentTypeError(
            "alpha grid must contain unique values in (0, 1], including 1"
        )
    return tuple(sorted(values))


def effective_competitor_counts(
    competitor_counts: np.ndarray,
    alpha: float,
) -> np.ndarray:
    counts = np.asarray(competitor_counts, dtype=np.int64)
    if np.any(counts <= 0):
        raise ValueError("competitor counts must be positive")
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must lie in (0, 1]")
    return np.maximum(1, np.rint(np.power(counts, alpha))).astype(np.int64)


def choose_validation_alpha(records: Sequence[Mapping[str, Any]]) -> float:
    if not records:
        raise ValueError("validation alpha records are empty")
    best = max(
        records,
        key=lambda record: (
            float(record["interval_hit_rate"]),
            -abs(float(record["alpha"]) - 1.0),
            float(record["estimated_score"]),
        ),
    )
    return float(best["alpha"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tune N_eff=N**alpha on validation only, then compare the selected "
            "effective-count pooled-H strategy with alpha=1 on future data."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument(
        "--alpha-grid",
        type=parse_alpha_grid,
        default=DEFAULT_ALPHA_GRID,
    )
    parser.add_argument("--floor-seed-repetitions", type=int, default=8)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _default_artifact_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("artifacts") / "runs" / "effective_n" / timestamp


def _write_grid(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = tuple(records[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _combined_floor_samples(
    notices: dict[str, np.ndarray],
    indices: np.ndarray,
    config: Mapping[str, Any],
    *,
    base_seed_offset: int,
    repetitions: int,
    smoke_test: bool,
) -> np.ndarray:
    matrices = [
        _floor_scenario_matrix(
            notices,
            indices,
            config,
            seed_offset=base_seed_offset + repetition * 10_000,
            smoke_test=smoke_test,
        )
        for repetition in range(repetitions)
    ]
    return np.concatenate(matrices, axis=1).reshape(-1)


def main() -> int:
    args = build_parser().parse_args()
    if args.floor_seed_repetitions <= 0:
        raise DRFPipelineError("floor seed repetitions must be positive")
    config = load_config(args.config)
    artifact_dir = args.artifact_dir or _default_artifact_dir()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    events, notices = load_rows(config)
    data = config["data"]
    scope = config["scope"]
    competition = config["competition"]
    backtest = config["backtest"]
    distribution = config["distribution"]
    random_state = int(distribution["random_state"])

    train, validation, final_train, test = time_partitions(
        notices["opening_date"],
        notices["site_region"],
        train_end_exclusive=data["train_end_exclusive"],
        validation_end_exclusive=data["validation_end_exclusive"],
        evaluation_region_prefix=scope.get("evaluation_region_prefix"),
    )
    if args.smoke_test:
        validation = validation[: min(len(validation), 30)]
        test = test[: min(len(test), 30)]
    if min(len(train), len(validation), len(test)) == 0:
        raise DRFPipelineError("effective-N time partition is empty")

    train_events = _event_partition(
        events, data["train_end_exclusive"], smoke_test=args.smoke_test
    )
    final_events = _event_partition(
        events, data["validation_end_exclusive"], smoke_test=args.smoke_test
    )
    train_cdf = _fit_variants(events, train_events, config)["left_censored"]
    final_cdf = _fit_variants(events, final_events, config)["left_censored"]
    candidates = _candidate_grid(config)
    floor_seed_repetitions = 1 if args.smoke_test else args.floor_seed_repetitions
    validation_floors = _combined_floor_samples(
        notices,
        validation,
        config,
        base_seed_offset=700,
        repetitions=floor_seed_repetitions,
        smoke_test=args.smoke_test,
    )
    test_floors = _combined_floor_samples(
        notices,
        test,
        config,
        base_seed_offset=800,
        repetitions=floor_seed_repetitions,
        smoke_test=args.smoke_test,
    )
    train_counts = _historical_competitor_counts(notices, train, config)
    final_counts = _historical_competitor_counts(notices, final_train, config)
    pgf_grid_size = int(competition["pgf_grid_size"])

    validation_records: list[dict[str, Any]] = []
    for alpha in args.alpha_grid:
        effective = effective_competitor_counts(train_counts, float(alpha))
        choice = maximize_competition_score(
            validation_floors,
            train_cdf,
            candidates,
            effective,
            pgf_grid_size=pgf_grid_size,
        )
        metrics, _, _ = _strategy_result(
            choice.best_position,
            choice.best_score,
            notices,
            validation,
        )
        validation_records.append(
            {
                "alpha": float(alpha),
                "effective_count_mean": float(np.mean(effective)),
                "effective_count_median": float(np.median(effective)),
                "position": choice.best_position,
                "estimated_score": choice.best_score,
                "rows": metrics["rows"],
                "interval_hits": metrics["interval_hits"],
                "interval_hit_rate": metrics["interval_hit_rate"],
                "below_floor_rate": metrics["below_floor_rate"],
                "above_competitor_rate": metrics["above_competitor_rate"],
            }
        )
    selected_alpha = choose_validation_alpha(validation_records)

    def evaluate_test(alpha: float) -> tuple[dict[str, Any], list[str]]:
        effective = effective_competitor_counts(final_counts, alpha)
        choice = maximize_competition_score(
            test_floors,
            final_cdf,
            candidates,
            effective,
            pgf_grid_size=pgf_grid_size,
        )
        metrics, outcomes, _ = _strategy_result(
            choice.best_position,
            choice.best_score,
            notices,
            test,
        )
        metrics.update(
            {
                "alpha": alpha,
                "effective_count_mean": float(np.mean(effective)),
                "effective_count_median": float(np.median(effective)),
            }
        )
        return metrics, outcomes

    selected_metrics, selected_outcomes = evaluate_test(selected_alpha)
    independent_metrics, independent_outcomes = evaluate_test(1.0)
    baseline_position = float(backtest["baseline_position"])
    baseline_amounts = _baseline_amounts(notices, test, baseline_position)
    baseline_metrics, baseline_outcomes, _ = _evaluate_amounts(
        baseline_amounts, notices, test
    )
    baseline_metrics["position"] = baseline_position
    clusters = [str(notices["notice_no"][index]) for index in test]
    resamples = (
        min(int(backtest["bootstrap_resamples"]), 200)
        if args.smoke_test
        else int(backtest["bootstrap_resamples"])
    )
    selected_bootstrap = bootstrap_strategy_metrics(
        selected_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state,
    )
    paired_selected_minus_independent = paired_hit_bootstrap(
        selected_outcomes,
        independent_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state,
    )
    paired_selected_minus_fixed = paired_hit_bootstrap(
        selected_outcomes,
        baseline_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state + 1,
    )
    report = {
        "schema_version": 1,
        "experiment": "pooled_h_effective_n_validation_selection",
        "smoke_test": bool(args.smoke_test),
        "scope": dict(scope),
        "date_split": {
            "train_end_exclusive": data["train_end_exclusive"],
            "validation_end_exclusive": data["validation_end_exclusive"],
            "train_notices": int(len(train)),
            "validation_notices": int(len(validation)),
            "final_train_notices": int(len(final_train)),
            "test_notices": int(len(test)),
        },
        "selection": {
            "rule": (
                "maximize validation hit rate; ties prefer alpha closest to 1, "
                "then estimated score"
            ),
            "selected_alpha": selected_alpha,
            "validation_grid": validation_records,
            "floor_seed_repetitions": floor_seed_repetitions,
            "floor_samples_per_notice": int(
                distribution["floor_samples"] * floor_seed_repetitions
            ),
        },
        "test": {
            "selected_effective_n": selected_metrics,
            "independent_alpha_1": independent_metrics,
            "fixed_position": baseline_metrics,
        },
        "bootstrap_selected": selected_bootstrap,
        "paired_selected_minus_independent": paired_selected_minus_independent,
        "paired_selected_minus_fixed": paired_selected_minus_fixed,
        "interpretation_limits": {
            "alpha_selected_without_test_labels": True,
            "effective_n_is_a_heuristic_not_an_identified_dependence_model": True,
            "pooled_h_is_unchanged": True,
            "conditional_on_completed_openings": True,
        },
    }
    save_json(artifact_dir / "report.json", report)
    save_json(artifact_dir / "resolved_config.json", config)
    _write_grid(artifact_dir / "validation_alpha_grid.csv", validation_records)
    print(json.dumps(report["date_split"], ensure_ascii=False))
    print(
        f"Selected alpha={selected_alpha:.2f}: "
        f"position={selected_metrics['position']:.4f}, "
        f"hit={selected_metrics['interval_hit_rate']:.4%}"
    )
    print(
        f"Independent alpha=1.00: position={independent_metrics['position']:.4f}, "
        f"hit={independent_metrics['interval_hit_rate']:.4%}"
    )
    print(
        f"Fixed {baseline_position:.3f}: "
        f"hit={baseline_metrics['interval_hit_rate']:.4%}"
    )
    print(f"Artifacts: {artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
