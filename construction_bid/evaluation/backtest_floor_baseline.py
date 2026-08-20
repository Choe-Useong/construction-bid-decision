from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import (
    bootstrap_strategy_metrics,
    write_records_parquet,
)
from construction_bid.experiments.config import load_experiment_config


@dataclass(frozen=True)
class BaselineRows:
    bid_notice_no: np.ndarray
    bid_notice_order: np.ndarray
    opening_date: np.ndarray
    basis_amount: np.ndarray
    a_value_total: np.ndarray
    lower_rate: np.ndarray
    actual_floor_ratio: np.ndarray
    competitor_ratio: np.ndarray
    possible_floor_min_ratio: np.ndarray
    possible_floor_max_ratio: np.ndarray

    def __len__(self) -> int:
        return int(self.basis_amount.shape[0])


@dataclass(frozen=True)
class BaselineMetrics:
    delta_bps: float
    rows: int
    interval_hits: int
    below_floor: int
    above_competitor: int
    interval_hit_rate: float
    below_floor_rate: float
    above_competitor_rate: float
    mean_bid_ratio: float


@dataclass(frozen=True)
class RangePositionMetrics:
    position: float
    empirical_floor_quantile: float
    rows: int
    interval_hits: int
    below_floor: int
    above_competitor: int
    interval_hit_rate: float
    below_floor_rate: float
    above_competitor_rate: float
    mean_bid_ratio: float


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tune a fixed offset from the A-adjusted floor calculated with "
            "planned price equal to basis amount."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/ironcon_under400m_drf.json"),
    )
    parser.add_argument(
        "--strategy",
        choices=("fixed-delta", "range-position"),
        default="fixed-delta",
    )
    parser.add_argument("--delta-min-bps", type=float, default=-200.0)
    parser.add_argument("--delta-max-bps", type=float, default=200.0)
    parser.add_argument("--delta-step-bps", type=float, default=1.0)
    parser.add_argument("--fine-window-bps", type=float, default=2.0)
    parser.add_argument("--fine-step-bps", type=float, default=0.01)
    parser.add_argument("--position-min", type=float, default=0.0)
    parser.add_argument("--position-max", type=float, default=1.0)
    parser.add_argument("--position-step", type=float, default=0.001)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-random-state", type=int, default=42)
    parser.add_argument(
        "--bootstrap-confidence-level", type=float, default=0.95
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path. Nothing is written when omitted.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.delta_min_bps >= args.delta_max_bps:
        raise DRFPipelineError("delta-min-bps must be below delta-max-bps")
    for name in ("delta_step_bps", "fine_window_bps", "fine_step_bps"):
        if getattr(args, name) <= 0:
            raise DRFPipelineError(f"{name.replace('_', '-')} must be positive")
    if args.top <= 0:
        raise DRFPipelineError("top must be positive")
    if not 0.0 <= args.position_min < args.position_max <= 1.0:
        raise DRFPipelineError(
            "position bounds must satisfy 0 <= min < max <= 1"
        )
    if args.position_step <= 0:
        raise DRFPipelineError("position-step must be positive")
    if args.bootstrap_resamples <= 0:
        raise DRFPipelineError("bootstrap-resamples must be positive")
    if not 0.0 < args.bootstrap_confidence_level < 1.0:
        raise DRFPipelineError(
            "bootstrap-confidence-level must be between 0 and 1"
        )


def _load_period_rows(
    config: dict[str, Any],
    *,
    start: str | None,
    end: str,
) -> BaselineRows:
    data = config["data"]
    scope = config["scope"]
    conditions = [
        "is_competitor_model_eligible",
        "is_standard_bid_scope",
        "rlOpengDt < ?::TIMESTAMP",
    ]
    parameters: list[Any] = [data["model_base"], end]
    if start is not None:
        conditions.append("rlOpengDt >= ?::TIMESTAMP")
        parameters.append(start)
    required_license = scope.get("required_license")
    if required_license is not None:
        conditions.append(
            "list_contains(string_split(coalesce(license_list, ''), ' | '), ?)"
        )
        parameters.append(required_license)
    max_price = scope.get("max_estimated_price_exclusive")
    if max_price is not None:
        conditions.append("presmptPrce < ?")
        parameters.append(int(max_price))
    site_region_prefix = scope.get("site_region_prefix")
    if site_region_prefix is not None:
        conditions.append(
            "starts_with(coalesce(cast(cnstrtsiteRgnNm AS VARCHAR), ''), ?)"
        )
        parameters.append(site_region_prefix)

    query = f"""
        SELECT
            bidNtceNo::VARCHAR AS bid_notice_no,
            bidNtceOrd::VARCHAR AS bid_notice_order,
            rlOpengDt AS opening_date,
            bssamt::BIGINT AS basis_amount,
            a_value_total::DOUBLE AS a_value_total,
            sucsfbidLwltRate::DOUBLE AS lower_rate,
            target_actual_floor_ratio::DOUBLE AS actual_floor_ratio,
            target_valid_bid_ratio::DOUBLE AS competitor_ratio,
            possible_floor_min_ratio::DOUBLE AS possible_floor_min_ratio,
            possible_floor_max_ratio::DOUBLE AS possible_floor_max_ratio
        FROM read_parquet(?)
        WHERE {' AND '.join(conditions)}
        ORDER BY rlOpengDt, bidNtceNo, bidNtceOrd
    """
    connection = duckdb.connect()
    try:
        result = connection.execute(query, parameters).fetchnumpy()
    except duckdb.Error as exc:
        raise DRFPipelineError(f"Could not read baseline rows: {exc}") from exc
    finally:
        connection.close()

    rows = BaselineRows(
        bid_notice_no=np.asarray(result["bid_notice_no"], dtype=object),
        bid_notice_order=np.asarray(result["bid_notice_order"], dtype=object),
        opening_date=np.asarray(result["opening_date"]),
        basis_amount=np.asarray(result["basis_amount"], dtype=np.int64),
        a_value_total=np.asarray(result["a_value_total"], dtype=np.float64),
        lower_rate=np.asarray(result["lower_rate"], dtype=np.float64),
        actual_floor_ratio=np.asarray(
            result["actual_floor_ratio"], dtype=np.float64
        ),
        competitor_ratio=np.asarray(result["competitor_ratio"], dtype=np.float64),
        possible_floor_min_ratio=np.asarray(
            result["possible_floor_min_ratio"], dtype=np.float64
        ),
        possible_floor_max_ratio=np.asarray(
            result["possible_floor_max_ratio"], dtype=np.float64
        ),
    )
    if len(rows) == 0:
        raise DRFPipelineError(f"No baseline rows found for period {start} to {end}")
    arrays = (
        rows.a_value_total,
        rows.lower_rate,
        rows.actual_floor_ratio,
        rows.competitor_ratio,
        rows.possible_floor_min_ratio,
        rows.possible_floor_max_ratio,
    )
    if np.any(rows.basis_amount <= 0) or not all(
        np.isfinite(values).all() for values in arrays
    ):
        raise DRFPipelineError("Baseline rows contain invalid numeric values")
    if np.any(rows.possible_floor_max_ratio <= rows.possible_floor_min_ratio):
        raise DRFPipelineError("Baseline rows contain an invalid possible floor range")
    return rows


def _inclusive_integer_amount(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    nearest = np.rint(values)
    tolerance = np.maximum(1e-7, 8.0 * np.spacing(np.abs(values)))
    snapped = np.where(np.abs(values - nearest) <= tolerance, nearest, values)
    return np.ceil(snapped).astype(np.int64)


def _outcomes_for_amounts(
    rows: BaselineRows,
    bid_amount: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    actual_floor_amount = _inclusive_integer_amount(
        rows.actual_floor_ratio * rows.basis_amount
    )
    competitor_amount = _inclusive_integer_amount(
        rows.competitor_ratio * rows.basis_amount
    )
    below = bid_amount < actual_floor_amount
    above = bid_amount >= competitor_amount
    outcomes = np.full(len(rows), "interval_hit", dtype=object)
    outcomes[below] = "below_floor"
    outcomes[above] = "above_competitor"
    return outcomes, below, above


def _delta_bid_amounts(rows: BaselineRows, delta_bps: float) -> np.ndarray:
    delta_ratio = float(delta_bps) / 10_000.0
    baseline_amount = (
        rows.a_value_total
        + (rows.basis_amount - rows.a_value_total) * rows.lower_rate / 100.0
        + delta_ratio * rows.basis_amount
    )
    return _inclusive_integer_amount(baseline_amount)


def _range_position_bid_amounts(
    rows: BaselineRows,
    position: float,
) -> np.ndarray:
    bid_ratio = rows.possible_floor_min_ratio + position * (
        rows.possible_floor_max_ratio - rows.possible_floor_min_ratio
    )
    return _inclusive_integer_amount(bid_ratio * rows.basis_amount)


def evaluate_delta(rows: BaselineRows, delta_bps: float) -> BaselineMetrics:
    bid_amount = _delta_bid_amounts(rows, delta_bps)
    _, below, above = _outcomes_for_amounts(rows, bid_amount)
    hit = ~(below | above)
    total = len(rows)
    return BaselineMetrics(
        delta_bps=float(delta_bps),
        rows=total,
        interval_hits=int(hit.sum()),
        below_floor=int(below.sum()),
        above_competitor=int(above.sum()),
        interval_hit_rate=float(hit.mean()),
        below_floor_rate=float(below.mean()),
        above_competitor_rate=float(above.mean()),
        mean_bid_ratio=float(np.mean(bid_amount / rows.basis_amount)),
    )


def evaluate_range_position(
    rows: BaselineRows,
    position: float,
) -> RangePositionMetrics:
    if not 0.0 <= position <= 1.0:
        raise DRFPipelineError("range position must be between 0 and 1")
    bid_amount = _range_position_bid_amounts(rows, position)
    _, below, above = _outcomes_for_amounts(rows, bid_amount)
    hit = ~(below | above)
    widths = rows.possible_floor_max_ratio - rows.possible_floor_min_ratio
    actual_positions = (
        rows.actual_floor_ratio - rows.possible_floor_min_ratio
    ) / widths
    total = len(rows)
    return RangePositionMetrics(
        position=float(position),
        empirical_floor_quantile=float(np.mean(actual_positions <= position)),
        rows=total,
        interval_hits=int(hit.sum()),
        below_floor=int(below.sum()),
        above_competitor=int(above.sum()),
        interval_hit_rate=float(hit.mean()),
        below_floor_rate=float(below.mean()),
        above_competitor_rate=float(above.mean()),
        mean_bid_ratio=float(np.mean(bid_amount / rows.basis_amount)),
    )


def _grid(start: float, end: float, step: float) -> list[float]:
    count = int(np.floor((end - start) / step + 1e-12))
    values = [start + index * step for index in range(count + 1)]
    if values[-1] < end - step * 1e-9:
        values.append(end)
    return values


def _best(metrics: list[BaselineMetrics]) -> BaselineMetrics:
    if not metrics:
        raise DRFPipelineError("Delta grid is empty")
    return max(metrics, key=lambda item: (item.interval_hits, item.delta_bps))


def tune_delta(
    rows: BaselineRows,
    *,
    minimum_bps: float,
    maximum_bps: float,
    coarse_step_bps: float,
    fine_window_bps: float,
    fine_step_bps: float,
) -> tuple[BaselineMetrics, list[BaselineMetrics]]:
    coarse = [
        evaluate_delta(rows, delta)
        for delta in _grid(minimum_bps, maximum_bps, coarse_step_bps)
    ]
    coarse_best = _best(coarse)
    fine_minimum = max(minimum_bps, coarse_best.delta_bps - fine_window_bps)
    fine_maximum = min(maximum_bps, coarse_best.delta_bps + fine_window_bps)
    fine = [
        evaluate_delta(rows, delta)
        for delta in _grid(fine_minimum, fine_maximum, fine_step_bps)
    ]
    return _best(fine), fine


def tune_range_position(
    rows: BaselineRows,
    *,
    minimum: float,
    maximum: float,
    step: float,
) -> tuple[RangePositionMetrics, list[RangePositionMetrics]]:
    metrics = [
        evaluate_range_position(rows, position)
        for position in _grid(minimum, maximum, step)
    ]
    best = max(
        metrics,
        key=lambda item: (item.interval_hits, item.position),
    )
    return best, metrics


def _print_metrics(label: str, metrics: BaselineMetrics) -> None:
    print(
        f"{label}: delta={metrics.delta_bps:+.4f} bp "
        f"({metrics.delta_bps / 100.0:+.6f}%p), "
        f"hit={metrics.interval_hits:,}/{metrics.rows:,} "
        f"({metrics.interval_hit_rate:.6%}), "
        f"below={metrics.below_floor_rate:.6%}, "
        f"above={metrics.above_competitor_rate:.6%}"
    )


def _print_range_metrics(label: str, metrics: RangePositionMetrics) -> None:
    print(
        f"{label}: z={metrics.position:.4f}, "
        f"empirical_quantile={metrics.empirical_floor_quantile:.2%}, "
        f"hit={metrics.interval_hits:,}/{metrics.rows:,} "
        f"({metrics.interval_hit_rate:.6%}), "
        f"below={metrics.below_floor_rate:.6%}, "
        f"above={metrics.above_competitor_rate:.6%}"
    )


def _save_test_evaluation(
    args: argparse.Namespace,
    config: dict[str, Any],
    rows: BaselineRows,
    *,
    strategy: str,
    selected_parameter_name: str,
    selected_parameter_value: float,
    metrics: BaselineMetrics | RangePositionMetrics,
    bid_amount: np.ndarray,
) -> dict[str, Any]:
    outcomes, _, _ = _outcomes_for_amounts(rows, bid_amount)
    artifact_dir = args.artifact_dir or (
        Path(config["output"]["artifact_root"])
        / "baselines"
        / config["experiment_name"]
        / strategy
    )
    prediction_rows: list[dict[str, Any]] = []
    for index in range(len(rows)):
        prediction_rows.append(
            {
                "strategy": strategy,
                "experiment_name": config["experiment_name"],
                "bidNtceNo": str(rows.bid_notice_no[index]),
                "bidNtceOrd": str(rows.bid_notice_order[index]),
                "rlOpengDt": str(rows.opening_date[index]),
                "bssamt": int(rows.basis_amount[index]),
                "possible_floor_min_ratio": float(
                    rows.possible_floor_min_ratio[index]
                ),
                "possible_floor_max_ratio": float(
                    rows.possible_floor_max_ratio[index]
                ),
                "actual_floor_ratio": float(rows.actual_floor_ratio[index]),
                "actual_competitor_ratio": float(rows.competitor_ratio[index]),
                "selected_parameter_name": selected_parameter_name,
                "selected_parameter_value": float(selected_parameter_value),
                "recommended_bid_amount": int(bid_amount[index]),
                "recommended_bid_ratio": float(
                    bid_amount[index] / rows.basis_amount[index]
                ),
                "outcome": str(outcomes[index]),
            }
        )
    bootstrap = bootstrap_strategy_metrics(
        [str(value) for value in outcomes],
        [str(value) for value in rows.bid_notice_no],
        resamples=args.bootstrap_resamples,
        random_state=args.bootstrap_random_state,
        confidence_level=args.bootstrap_confidence_level,
    )
    predictions_output = artifact_dir / "backtest_predictions.parquet"
    bootstrap_output = artifact_dir / "bootstrap_metrics.json"
    metrics_output = artifact_dir / "backtest_metrics.json"
    write_records_parquet(predictions_output, prediction_rows)
    save_json(bootstrap_output, bootstrap)
    report = {
        "schema_version": 1,
        "experiment_name": config["experiment_name"],
        "strategy": strategy,
        "test_period_from": config["data"]["validation_end_exclusive"],
        "selected_parameter": {
            "name": selected_parameter_name,
            "value": float(selected_parameter_value),
            "selected_on": "validation",
        },
        "metrics": asdict(metrics),
        "predictions_path": str(predictions_output.resolve()),
        "bootstrap_path": str(bootstrap_output.resolve()),
    }
    save_json(metrics_output, report)
    interval = bootstrap["intervals"]["interval_hit_rate"]
    confidence_percent = args.bootstrap_confidence_level * 100.0
    print(f"Saved baseline Test artifacts: {artifact_dir.resolve()}")
    print(
        f"Bootstrap hit {confidence_percent:g}% CI: "
        f"{interval['ci_lower']:.6f} .. {interval['ci_upper']:.6f}"
    )
    return report


def _run_range_position(
    args: argparse.Namespace,
    config: dict[str, Any],
    train_rows: BaselineRows,
    validation_rows: BaselineRows,
) -> dict[str, Any]:
    train_best, train_grid = tune_range_position(
        train_rows,
        minimum=args.position_min,
        maximum=args.position_max,
        step=args.position_step,
    )
    validation_best, validation_grid = tune_range_position(
        validation_rows,
        minimum=args.position_min,
        maximum=args.position_max,
        step=args.position_step,
    )
    train_center = evaluate_range_position(train_rows, 0.5)
    validation_center = evaluate_range_position(validation_rows, 0.5)
    validation_at_train_best = evaluate_range_position(
        validation_rows, train_best.position
    )
    train_at_validation_best = evaluate_range_position(
        train_rows, validation_best.position
    )
    _print_range_metrics("Train z=0.5", train_center)
    _print_range_metrics("Train selected", train_best)
    _print_range_metrics("Validation z=0.5", validation_center)
    _print_range_metrics("Validation at Train z", validation_at_train_best)
    print("Validation tuning candidate (not a Test result):")
    _print_range_metrics("  Validation selected", validation_best)
    _print_range_metrics("  Train at Validation z", train_at_validation_best)
    print("Top Validation tuning positions:")
    ranked_validation = sorted(
        validation_grid,
        key=lambda item: (item.interval_hits, item.position),
        reverse=True,
    )
    for metrics in ranked_validation[: args.top]:
        _print_range_metrics("  Validation", metrics)
    return {
        "experiment_name": config["experiment_name"],
        "strategy": "possible_floor_range_position",
        "grid": {
            "minimum": args.position_min,
            "maximum": args.position_max,
            "step": args.position_step,
        },
        "train_center": asdict(train_center),
        "train_selected": asdict(train_best),
        "validation_center": asdict(validation_center),
        "validation_at_train_position": asdict(validation_at_train_best),
        "validation_tuning_candidate": asdict(validation_best),
        "train_at_validation_position": asdict(train_at_validation_best),
        "top_validation_positions": [
            asdict(metrics) for metrics in ranked_validation[: args.top]
        ],
        "train_grid_size": len(train_grid),
    }


def main() -> int:
    args = build_parser().parse_args()
    _validate_args(args)
    config = load_experiment_config(args.config)
    data = config["data"]
    train_rows = _load_period_rows(
        config,
        start=None,
        end=data["train_end_exclusive"],
    )
    validation_rows = _load_period_rows(
        config,
        start=data["train_end_exclusive"],
        end=data["validation_end_exclusive"],
    )
    print(
        f"Rows: train={len(train_rows):,}, validation={len(validation_rows):,}; "
        "Test period was not used for selection"
    )
    if args.strategy == "range-position":
        report = _run_range_position(
            args,
            config,
            train_rows,
            validation_rows,
        )
        if args.evaluate_test:
            selected_position = float(
                report["validation_tuning_candidate"]["position"]
            )
            test_rows = _load_period_rows(
                config,
                start=data["validation_end_exclusive"],
                end="9999-12-31",
            )
            test_metrics = evaluate_range_position(test_rows, selected_position)
            _print_range_metrics("Test fixed Validation z", test_metrics)
            report["test"] = _save_test_evaluation(
                args,
                config,
                test_rows,
                strategy="range_position",
                selected_parameter_name="position",
                selected_parameter_value=selected_position,
                metrics=test_metrics,
                bid_amount=_range_position_bid_amounts(
                    test_rows, selected_position
                ),
            )
        if args.output is not None:
            data = config["data"]
            report["selection_period"] = {
                "from": None,
                "to_exclusive": data["train_end_exclusive"],
            }
            report["tuning_period"] = {
                "from": data["train_end_exclusive"],
                "to_exclusive": data["validation_end_exclusive"],
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"Saved: {args.output.resolve()}")
        return 0

    best_train, fine_results = tune_delta(
        train_rows,
        minimum_bps=args.delta_min_bps,
        maximum_bps=args.delta_max_bps,
        coarse_step_bps=args.delta_step_bps,
        fine_window_bps=args.fine_window_bps,
        fine_step_bps=args.fine_step_bps,
    )
    zero_train = evaluate_delta(train_rows, 0.0)
    zero_validation = evaluate_delta(validation_rows, 0.0)
    selected_validation = evaluate_delta(validation_rows, best_train.delta_bps)

    _print_metrics("Train delta=0", zero_train)
    _print_metrics("Train selected", best_train)
    _print_metrics("Validation delta=0", zero_validation)
    _print_metrics("Validation selected", selected_validation)
    print("Top Train deltas from the fine grid:")
    ranked = sorted(
        fine_results,
        key=lambda item: (item.interval_hits, item.delta_bps),
        reverse=True,
    )
    for metrics in ranked[: args.top]:
        _print_metrics("  Train", metrics)

    report = {
        "experiment_name": config["experiment_name"],
        "strategy": "basis_planned_price_a_adjusted_floor_plus_fixed_delta",
        "selection_period": {
            "from": None,
            "to_exclusive": data["train_end_exclusive"],
        },
        "evaluation_period": {
            "from": data["train_end_exclusive"],
            "to_exclusive": data["validation_end_exclusive"],
        },
        "grid": {
            "minimum_bps": args.delta_min_bps,
            "maximum_bps": args.delta_max_bps,
            "coarse_step_bps": args.delta_step_bps,
            "fine_window_bps": args.fine_window_bps,
            "fine_step_bps": args.fine_step_bps,
        },
        "train_zero": asdict(zero_train),
        "train_selected": asdict(best_train),
        "validation_zero": asdict(zero_validation),
        "validation_at_train_delta": asdict(selected_validation),
        "top_train_fine_grid": [
            asdict(metrics) for metrics in ranked[: args.top]
        ],
    }
    if args.evaluate_test:
        best_validation, _ = tune_delta(
            validation_rows,
            minimum_bps=args.delta_min_bps,
            maximum_bps=args.delta_max_bps,
            coarse_step_bps=args.delta_step_bps,
            fine_window_bps=args.fine_window_bps,
            fine_step_bps=args.fine_step_bps,
        )
        _print_metrics("Validation tuning candidate", best_validation)
        test_rows = _load_period_rows(
            config,
            start=data["validation_end_exclusive"],
            end="9999-12-31",
        )
        test_metrics = evaluate_delta(test_rows, best_validation.delta_bps)
        _print_metrics("Test fixed Validation delta", test_metrics)
        report["validation_tuning_candidate"] = asdict(best_validation)
        report["test"] = _save_test_evaluation(
            args,
            config,
            test_rows,
            strategy="fixed_delta",
            selected_parameter_name="delta_bps",
            selected_parameter_value=best_validation.delta_bps,
            metrics=test_metrics,
            bid_amount=_delta_bid_amounts(test_rows, best_validation.delta_bps),
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Saved: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
