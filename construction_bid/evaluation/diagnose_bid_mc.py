from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import write_records_parquet
from construction_bid.evaluation.optimize_bid import assess_bid


OUTCOMES = ("below_floor", "interval_hit", "above_competitor")
DEFAULT_FIXED_POSITIONS = (0.319, 0.4807, 0.5)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a saved bid-MC test run with a like-for-like rolling range-position "
            "baseline without retraining either model."
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--rolling-predictions", type=Path, required=True)
    parser.add_argument(
        "--model-base",
        type=Path,
        default=Path("data") / "derived" / "model_base.parquet",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--position-step", type=float, default=0.001)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-random-state", type=int, default=20260820)
    return parser


def _require_file(path: Path, label: str) -> Path:
    path = Path(path).resolve()
    if not path.is_file():
        raise DRFPipelineError(f"{label} not found: {path}")
    return path


def load_comparison_rows(
    v2_predictions: Path,
    rolling_predictions: Path,
    model_base: Path,
) -> dict[str, np.ndarray]:
    v2_predictions = _require_file(v2_predictions, "v2 predictions")
    rolling_predictions = _require_file(rolling_predictions, "rolling predictions")
    model_base = _require_file(model_base, "model base")
    query = """
        SELECT
            v.notice_key::VARCHAR AS notice_key,
            v.notice_no::VARCHAR AS notice_no,
            v.notice_order::VARCHAR AS notice_order,
            v.classification_no::VARCHAR AS classification_no,
            v.rebid_no::VARCHAR AS rebid_no,
            CAST(v.opening_date AS TIMESTAMP) AS opening_date,
            v.basis_amount::BIGINT AS basis_amount,
            v.actual_floor_ratio::DOUBLE AS actual_floor_ratio,
            v.actual_floor_position::DOUBLE AS actual_floor_position,
            v.actual_competitor_ratio::DOUBLE AS actual_competitor_ratio,
            v.actual_participants_diagnostic_only::DOUBLE AS actual_participants,
            v.recommended_bid_amount::BIGINT AS v2_bid_amount,
            v.recommended_bid_ratio::DOUBLE AS v2_bid_ratio,
            v.estimated_success_probability::DOUBLE AS estimated_success_probability,
            v.simulated_completion_weighted_floor_position_mean::DOUBLE
                AS simulated_floor_position_mean,
            v.simulated_completion_weighted_participant_mean::DOUBLE
                AS simulated_participants_mean,
            v.outcome::VARCHAR AS v2_outcome,
            r.period::VARCHAR AS rolling_period,
            r.selected_position::DOUBLE AS rolling_position,
            r.recommended_bid_amount::BIGINT AS rolling_bid_amount,
            r.recommended_bid_ratio::DOUBLE AS rolling_bid_ratio,
            r.outcome::VARCHAR AS rolling_outcome,
            m.possible_floor_min_ratio::DOUBLE AS possible_floor_min_ratio,
            m.possible_floor_max_ratio::DOUBLE AS possible_floor_max_ratio
        FROM read_parquet(?) AS v
        JOIN read_parquet(?) AS r
          ON v.notice_no::VARCHAR = r.bidNtceNo::VARCHAR
         AND v.notice_order::VARCHAR = r.bidNtceOrd::VARCHAR
         AND CAST(v.opening_date AS TIMESTAMP) = CAST(r.rlOpengDt AS TIMESTAMP)
        JOIN read_parquet(?) AS m
          ON v.notice_no::VARCHAR = m.bidNtceNo::VARCHAR
         AND v.notice_order::VARCHAR = m.bidNtceOrd::VARCHAR
         AND v.classification_no::VARCHAR = m.bidClsfcNo::VARCHAR
         AND v.rebid_no::VARCHAR = m.rbidNo::VARCHAR
        ORDER BY opening_date, notice_no, notice_order, classification_no, rebid_no
    """
    connection = duckdb.connect()
    try:
        expected_rows = int(
            connection.execute(
                "SELECT count(*) FROM read_parquet(?)", [str(v2_predictions)]
            ).fetchone()[0]
        )
        result = connection.execute(
            query,
            [str(v2_predictions), str(rolling_predictions), str(model_base)],
        ).fetchnumpy()
    except duckdb.Error as exc:
        raise DRFPipelineError(f"Could not join diagnostic inputs: {exc}") from exc
    finally:
        connection.close()

    rows = {name: np.asarray(values) for name, values in result.items()}
    actual_rows = len(rows.get("notice_key", ()))
    if actual_rows != expected_rows:
        raise DRFPipelineError(
            f"Diagnostic join retained {actual_rows:,}/{expected_rows:,} v2 rows"
        )
    keys = np.asarray(rows["notice_key"], dtype=object)
    if len(set(map(str, keys))) != actual_rows:
        raise DRFPipelineError("Diagnostic join produced duplicate notice keys")
    _validate_comparison_rows(rows)
    return rows


def _validate_comparison_rows(rows: Mapping[str, np.ndarray]) -> None:
    basis = np.asarray(rows["basis_amount"], dtype=np.int64)
    minimum = np.asarray(rows["possible_floor_min_ratio"], dtype=np.float64)
    maximum = np.asarray(rows["possible_floor_max_ratio"], dtype=np.float64)
    numeric = (
        minimum,
        maximum,
        np.asarray(rows["actual_floor_ratio"], dtype=np.float64),
        np.asarray(rows["actual_competitor_ratio"], dtype=np.float64),
        np.asarray(rows["actual_participants"], dtype=np.float64),
        np.asarray(rows["estimated_success_probability"], dtype=np.float64),
    )
    if len(basis) == 0:
        raise DRFPipelineError("Diagnostic input is empty")
    if np.any(basis <= 0) or not all(np.isfinite(values).all() for values in numeric):
        raise DRFPipelineError("Diagnostic input contains invalid numeric values")
    if np.any(maximum <= minimum):
        raise DRFPipelineError("Diagnostic input contains an invalid floor range")
    for prefix in ("v2", "rolling"):
        calculated = outcomes_for_amounts(
            rows, np.asarray(rows[f"{prefix}_bid_amount"], dtype=np.int64)
        )
        saved = np.asarray(rows[f"{prefix}_outcome"], dtype=object)
        if not np.array_equal(calculated, saved):
            mismatches = int(np.sum(calculated != saved))
            raise DRFPipelineError(
                f"{prefix} saved outcomes disagree with exact won boundaries: "
                f"{mismatches:,} rows"
            )


def _inclusive_integer_amount(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    nearest = np.rint(values)
    tolerance = np.maximum(1e-7, 8.0 * np.spacing(np.abs(values)))
    snapped = np.where(np.abs(values - nearest) <= tolerance, nearest, values)
    return np.ceil(snapped).astype(np.int64)


def position_bid_amounts(rows: Mapping[str, np.ndarray], position: float) -> np.ndarray:
    if not math.isfinite(position) or not 0.0 <= position <= 1.0:
        raise DRFPipelineError("range position must be between 0 and 1")
    minimum = np.asarray(rows["possible_floor_min_ratio"], dtype=np.float64)
    maximum = np.asarray(rows["possible_floor_max_ratio"], dtype=np.float64)
    basis = np.asarray(rows["basis_amount"], dtype=np.int64)
    ratios = minimum + position * (maximum - minimum)
    return _inclusive_integer_amount(ratios * basis)


def outcomes_for_amounts(
    rows: Mapping[str, np.ndarray], bid_amounts: Sequence[int] | np.ndarray
) -> np.ndarray:
    amounts = np.asarray(bid_amounts, dtype=np.int64)
    basis = np.asarray(rows["basis_amount"], dtype=np.int64)
    floor = np.asarray(rows["actual_floor_ratio"], dtype=np.float64)
    competitor = np.asarray(rows["actual_competitor_ratio"], dtype=np.float64)
    if not (len(amounts) == len(basis) == len(floor) == len(competitor)):
        raise DRFPipelineError("Outcome arrays have different row counts")
    return np.asarray(
        [
            assess_bid(int(amount), float(f), float(c), int(b))
            for amount, f, c, b in zip(
                amounts, floor, competitor, basis, strict=True
            )
        ],
        dtype=object,
    )


def strategy_metrics(outcomes: Sequence[str] | np.ndarray) -> dict[str, float | int]:
    values = np.asarray(outcomes, dtype=object)
    if len(values) == 0 or not set(map(str, values)).issubset(OUTCOMES):
        raise DRFPipelineError("Strategy outcomes are empty or invalid")
    counts = {name: int(np.sum(values == name)) for name in OUTCOMES}
    total = len(values)
    return {
        "rows": total,
        "interval_hits": counts["interval_hit"],
        "interval_hit_rate": counts["interval_hit"] / total,
        "below_floor": counts["below_floor"],
        "below_floor_rate": counts["below_floor"] / total,
        "above_competitor": counts["above_competitor"],
        "above_competitor_rate": counts["above_competitor"] / total,
    }


def _exact_discordant_binomial_pvalue(first_only: int, second_only: int) -> float:
    discordant = first_only + second_only
    if discordant == 0:
        return 1.0
    lower = min(first_only, second_only)
    tail = sum(math.comb(discordant, index) for index in range(lower + 1)) / (
        2**discordant
    )
    return min(1.0, 2.0 * tail)


def paired_hit_bootstrap(
    first_outcomes: Sequence[str],
    second_outcomes: Sequence[str],
    cluster_ids: Sequence[str],
    *,
    resamples: int,
    random_state: int,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    if not (
        len(first_outcomes) == len(second_outcomes) == len(cluster_ids)
        and len(first_outcomes) > 0
    ):
        raise DRFPipelineError("Paired bootstrap inputs have different row counts")
    if resamples <= 0 or not 0.0 < confidence_level < 1.0:
        raise DRFPipelineError("Paired bootstrap settings are invalid")

    first_hit = np.asarray(first_outcomes, dtype=object) == "interval_hit"
    second_hit = np.asarray(second_outcomes, dtype=object) == "interval_hit"
    cluster_values: dict[str, list[float]] = {}
    for first, second, raw_cluster in zip(
        first_hit, second_hit, cluster_ids, strict=True
    ):
        cluster = str(raw_cluster).strip()
        if not cluster:
            raise DRFPipelineError("Paired bootstrap cluster IDs must be non-blank")
        cluster_values.setdefault(cluster, []).append(float(first) - float(second))
    sums = np.asarray([sum(values) for values in cluster_values.values()])
    sizes = np.asarray([len(values) for values in cluster_values.values()])
    rng = np.random.default_rng(random_state)
    differences = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sampled = rng.integers(0, len(sums), size=len(sums))
        differences[index] = sums[sampled].sum() / sizes[sampled].sum()
    alpha = 1.0 - confidence_level
    first_only = int(np.sum(first_hit & ~second_hit))
    second_only = int(np.sum(~first_hit & second_hit))
    both = int(np.sum(first_hit & second_hit))
    return {
        "point_difference": float(np.mean(first_hit) - np.mean(second_hit)),
        "ci_lower": float(np.quantile(differences, alpha / 2.0)),
        "ci_upper": float(np.quantile(differences, 1.0 - alpha / 2.0)),
        "probability_first_better": float(np.mean(differences > 0.0)),
        "probability_first_not_worse": float(np.mean(differences >= 0.0)),
        "first_only_hits": first_only,
        "second_only_hits": second_only,
        "both_hit": both,
        "neither_hit": int(len(first_hit) - first_only - second_only - both),
        "exact_discordant_binomial_pvalue": _exact_discordant_binomial_pvalue(
            first_only, second_only
        ),
        "clusters": len(cluster_values),
        "resamples": resamples,
        "confidence_level": confidence_level,
    }


def _array_summary(values: Sequence[float] | np.ndarray) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if len(finite) == 0:
        raise DRFPipelineError("Cannot summarize an empty numeric array")
    quantiles = np.quantile(finite, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "rows": len(finite),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "minimum": float(np.min(finite)),
        "q05": float(quantiles[0]),
        "q25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "q75": float(quantiles[3]),
        "q95": float(quantiles[4]),
        "maximum": float(np.max(finite)),
    }


def _paired_numeric_diagnostics(
    actual: Sequence[float] | np.ndarray,
    simulated: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    actual_array = np.asarray(actual, dtype=np.float64)
    simulated_array = np.asarray(simulated, dtype=np.float64)
    if len(actual_array) != len(simulated_array):
        raise DRFPipelineError("Numeric diagnostic arrays have different row counts")
    error = simulated_array - actual_array
    if np.std(actual_array) == 0.0 or np.std(simulated_array) == 0.0:
        correlation = None
    else:
        correlation = float(np.corrcoef(actual_array, simulated_array)[0, 1])
    return {
        "actual": _array_summary(actual_array),
        "simulated_per_notice_mean": _array_summary(simulated_array),
        "mean_error_simulated_minus_actual": float(np.mean(error)),
        "mean_absolute_error": float(np.mean(np.abs(error))),
        "root_mean_squared_error": float(np.sqrt(np.mean(np.square(error)))),
        "pearson_correlation": correlation,
    }


def _position_grid(step: float) -> np.ndarray:
    if not math.isfinite(step) or not 0.0 < step <= 1.0:
        raise DRFPipelineError("position step must be between 0 and 1")
    values = np.arange(0.0, 1.0 + step / 2.0, step, dtype=np.float64)
    values = np.clip(values, 0.0, 1.0)
    return np.unique(np.round(values, 12))


def evaluate_position_curve(
    rows: Mapping[str, np.ndarray], positions: Sequence[float] | np.ndarray
) -> list[dict[str, float | int]]:
    actual_floor_position = np.asarray(rows["actual_floor_position"], dtype=np.float64)
    minimum = np.asarray(rows["possible_floor_min_ratio"], dtype=np.float64)
    maximum = np.asarray(rows["possible_floor_max_ratio"], dtype=np.float64)
    competitor_position = (
        np.asarray(rows["actual_competitor_ratio"], dtype=np.float64) - minimum
    ) / (maximum - minimum)
    basis = np.asarray(rows["basis_amount"], dtype=np.int64)
    records: list[dict[str, float | int]] = []
    for raw_position in positions:
        position = float(raw_position)
        amounts = position_bid_amounts(rows, position)
        outcomes = outcomes_for_amounts(rows, amounts)
        metrics = strategy_metrics(outcomes)
        records.append(
            {
                "position": position,
                **metrics,
                "actual_floor_cdf": float(np.mean(actual_floor_position <= position)),
                "actual_competitor_cdf": float(np.mean(competitor_position <= position)),
                "mean_bid_ratio": float(np.mean(amounts / basis)),
            }
        )
    return records


def _probability_calibration(
    probabilities: Sequence[float] | np.ndarray,
    outcomes: Sequence[str] | np.ndarray,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    predicted = np.asarray(probabilities, dtype=np.float64)
    observed = (np.asarray(outcomes, dtype=object) == "interval_hit").astype(np.float64)
    positive = predicted[observed == 1.0]
    negative = predicted[observed == 0.0]
    if len(positive) == 0 or len(negative) == 0:
        roc_auc = None
    else:
        comparisons = positive[:, None] - negative[None, :]
        roc_auc = float(
            np.mean(comparisons > 0.0) + 0.5 * np.mean(comparisons == 0.0)
        )
    order = np.argsort(predicted)
    records: list[dict[str, float | int]] = []
    for index, members in enumerate(np.array_split(order, min(bins, len(order))), start=1):
        records.append(
            {
                "bin": index,
                "rows": len(members),
                "predicted_mean": float(np.mean(predicted[members])),
                "observed_hit_rate": float(np.mean(observed[members])),
                "hits": int(np.sum(observed[members])),
                "predicted_min": float(np.min(predicted[members])),
                "predicted_max": float(np.max(predicted[members])),
            }
        )
    return {
        "overall_predicted_mean": float(np.mean(predicted)),
        "overall_observed_hit_rate": float(np.mean(observed)),
        "mean_prediction_error": float(np.mean(predicted) - np.mean(observed)),
        "brier_score": float(np.mean(np.square(predicted - observed))),
        "roc_auc": roc_auc,
        "quantile_bins": records,
    }


def _monthly_metrics(rows: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    months = np.asarray(rows["opening_date"]).astype("datetime64[M]").astype(str)
    v2 = np.asarray(rows["v2_outcome"], dtype=object)
    rolling = np.asarray(rows["rolling_outcome"], dtype=object)
    records: list[dict[str, Any]] = []
    for month in sorted(set(months)):
        mask = months == month
        records.append(
            {
                "month": month,
                "v2": strategy_metrics(v2[mask]),
                "rolling": strategy_metrics(rolling[mask]),
            }
        )
    return records


def build_diagnostic_report(
    rows: Mapping[str, np.ndarray],
    *,
    position_step: float,
    bootstrap_resamples: int,
    bootstrap_random_state: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    v2_outcomes = np.asarray(rows["v2_outcome"], dtype=object)
    rolling_outcomes = np.asarray(rows["rolling_outcome"], dtype=object)
    clusters = [str(value) for value in rows["notice_no"]]
    minimum = np.asarray(rows["possible_floor_min_ratio"], dtype=np.float64)
    maximum = np.asarray(rows["possible_floor_max_ratio"], dtype=np.float64)
    width = maximum - minimum
    v2_position = (np.asarray(rows["v2_bid_ratio"], dtype=np.float64) - minimum) / width
    fixed_positions: list[tuple[str, float]] = [
        (f"fixed_position_{position:.4f}".replace(".", "_"), position)
        for position in DEFAULT_FIXED_POSITIONS
    ]
    fixed_positions.extend(
        [
            ("fixed_v2_mean_position", float(np.mean(v2_position))),
            ("fixed_v2_median_position", float(np.median(v2_position))),
        ]
    )
    fixed: dict[str, dict[str, Any]] = {}
    fixed_outcomes: dict[str, np.ndarray] = {}
    for name, position in fixed_positions:
        outcomes = outcomes_for_amounts(rows, position_bid_amounts(rows, position))
        fixed_outcomes[name] = outcomes
        fixed[name] = {"position": position, **strategy_metrics(outcomes)}

    curve = evaluate_position_curve(rows, _position_grid(position_step))
    ranked_curve = sorted(
        curve,
        key=lambda record: (int(record["interval_hits"]), float(record["position"])),
        reverse=True,
    )
    maximum_hits = int(ranked_curve[0]["interval_hits"])
    near_peak = [
        float(record["position"])
        for record in curve
        if int(record["interval_hits"]) >= maximum_hits - 1
    ]

    actual_competitor_position = (
        np.asarray(rows["actual_competitor_ratio"], dtype=np.float64) - minimum
    ) / width

    report: dict[str, Any] = {
        "schema_version": 1,
        "common_sample": {
            "rows": len(v2_outcomes),
            "opening_start": str(np.min(rows["opening_date"]).astype("datetime64[D]")),
            "opening_end": str(np.max(rows["opening_date"]).astype("datetime64[D]")),
            "all_v2_rows_matched_to_rolling": True,
        },
        "strategy_metrics": {
            "v2_bid_mc": strategy_metrics(v2_outcomes),
            "rolling_range_position": strategy_metrics(rolling_outcomes),
            **fixed,
        },
        "paired_comparisons": {
            "v2_minus_rolling": paired_hit_bootstrap(
                v2_outcomes,
                rolling_outcomes,
                clusters,
                resamples=bootstrap_resamples,
                random_state=bootstrap_random_state,
            ),
            **{
                f"v2_minus_{name}": paired_hit_bootstrap(
                    v2_outcomes,
                    outcomes,
                    clusters,
                    resamples=bootstrap_resamples,
                    random_state=bootstrap_random_state + index + 1,
                )
                for index, (name, outcomes) in enumerate(fixed_outcomes.items())
            },
        },
        "decision_positions": {
            "v2": _array_summary(v2_position),
            "rolling": _array_summary(rows["rolling_position"]),
            "actual_floor": _array_summary(rows["actual_floor_position"]),
            "actual_competitor": _array_summary(actual_competitor_position),
            "v2_outside_possible_floor_range_rows": int(
                np.sum((v2_position < 0.0) | (v2_position > 1.0))
            ),
        },
        "test_position_curve": {
            "warning": (
                "This curve uses the same test outcomes and is diagnostic only; its "
                "best position must not be reported as an out-of-sample strategy."
            ),
            "step": position_step,
            "grid_rows": len(curve),
            "empirical_best": ranked_curve[0],
            "top_10": ranked_curve[:10],
            "positions_within_one_hit_of_peak": {
                "count": len(near_peak),
                "minimum": min(near_peak),
                "maximum": max(near_peak),
            },
        },
        "floor_position_diagnostics": _paired_numeric_diagnostics(
            rows["actual_floor_position"], rows["simulated_floor_position_mean"]
        ),
        "participant_count_diagnostics": _paired_numeric_diagnostics(
            rows["actual_participants"], rows["simulated_participants_mean"]
        ),
        "estimated_probability_calibration": _probability_calibration(
            rows["estimated_success_probability"], v2_outcomes
        ),
        "monthly_metrics": _monthly_metrics(rows),
        "interpretation_limits": {
            "test_reuse": (
                "The 311-row period has already been inspected repeatedly and is now a "
                "development diagnostic set, not an untouched final holdout."
            ),
            "floor_distribution": (
                "The simulated value stored per notice is a completion-weighted mean, not "
                "the full scenario distribution; shape diagnostics require scenario export."
            ),
            "rolling_baseline": "Rolling positions were selected only from prior periods.",
            "retraining": False,
        },
    }

    comparison_records: list[dict[str, Any]] = []
    for index in range(len(v2_outcomes)):
        comparison_records.append(
            {
                "notice_key": str(rows["notice_key"][index]),
                "notice_no": str(rows["notice_no"][index]),
                "opening_date": str(rows["opening_date"][index]),
                "basis_amount": int(rows["basis_amount"][index]),
                "actual_floor_position": float(rows["actual_floor_position"][index]),
                "actual_competitor_position": float(actual_competitor_position[index]),
                "actual_participants": float(rows["actual_participants"][index]),
                "simulated_participants_mean": float(
                    rows["simulated_participants_mean"][index]
                ),
                "v2_position": float(v2_position[index]),
                "v2_bid_amount": int(rows["v2_bid_amount"][index]),
                "v2_outcome": str(v2_outcomes[index]),
                "v2_estimated_success_probability": float(
                    rows["estimated_success_probability"][index]
                ),
                "rolling_period": str(rows["rolling_period"][index]),
                "rolling_position": float(rows["rolling_position"][index]),
                "rolling_bid_amount": int(rows["rolling_bid_amount"][index]),
                "rolling_outcome": str(rolling_outcomes[index]),
            }
        )
    return report, comparison_records, curve


def _format_rate(value: float) -> str:
    return f"{100.0 * value:.3f}%"


def render_markdown(report: Mapping[str, Any]) -> str:
    strategies = report["strategy_metrics"]
    paired = report["paired_comparisons"]["v2_minus_rolling"]
    floor = report["floor_position_diagnostics"]
    participants = report["participant_count_diagnostics"]
    probability = report["estimated_probability_calibration"]
    lines = [
        "# Bid MC diagnostic",
        "",
        f"Common rows: {report['common_sample']['rows']}",
        "",
        "| Strategy | Hits | Hit rate | Below floor | Above competitor |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, metrics in strategies.items():
        lines.append(
            f"| {name} | {metrics['interval_hits']} | "
            f"{_format_rate(metrics['interval_hit_rate'])} | "
            f"{metrics['below_floor']} | {metrics['above_competitor']} |"
        )
    lines.extend(
        [
            "",
            "## V2 minus rolling",
            "",
            f"- Point difference: {_format_rate(paired['point_difference'])}",
            f"- Bootstrap CI: {_format_rate(paired['ci_lower'])} to "
            f"{_format_rate(paired['ci_upper'])}",
            f"- V2-only / rolling-only hits: {paired['first_only_hits']} / "
            f"{paired['second_only_hits']}",
            f"- Exact discordant p-value: {paired['exact_discordant_binomial_pvalue']:.6f}",
            "",
            "## Calibration diagnostics",
            "",
            f"- Actual / simulated floor-position mean: "
            f"{floor['actual']['mean']:.4f} / "
            f"{floor['simulated_per_notice_mean']['mean']:.4f}",
            f"- Actual / simulated participant mean: "
            f"{participants['actual']['mean']:.2f} / "
            f"{participants['simulated_per_notice_mean']['mean']:.2f}",
            f"- Estimated / observed hit probability: "
            f"{_format_rate(probability['overall_predicted_mean'])} / "
            f"{_format_rate(probability['overall_observed_hit_rate'])}",
            "",
            "The position curve is diagnostic test reuse, not a deployable selected strategy.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = build_parser().parse_args()
    if args.bootstrap_resamples <= 0:
        raise DRFPipelineError("bootstrap resamples must be positive")
    run_dir = args.run_dir.resolve()
    v2_predictions = run_dir / "test_predictions.parquet"
    rows = load_comparison_rows(
        v2_predictions, args.rolling_predictions, args.model_base
    )
    report, comparisons, curve = build_diagnostic_report(
        rows,
        position_step=args.position_step,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_random_state=args.bootstrap_random_state,
    )
    report["sources"] = {
        "run_dir": str(run_dir),
        "v2_predictions": str(v2_predictions.resolve()),
        "rolling_predictions": str(args.rolling_predictions.resolve()),
        "model_base": str(args.model_base.resolve()),
    }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "report.json", report)
    write_records_parquet(output_dir / "comparison_predictions.parquet", comparisons)
    write_records_parquet(output_dir / "position_curve.parquet", curve)
    (output_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")

    v2 = report["strategy_metrics"]["v2_bid_mc"]
    rolling = report["strategy_metrics"]["rolling_range_position"]
    paired = report["paired_comparisons"]["v2_minus_rolling"]
    print(
        f"Common rows: {v2['rows']:,}; v2={v2['interval_hits']}/{v2['rows']} "
        f"({_format_rate(v2['interval_hit_rate'])}); "
        f"rolling={rolling['interval_hits']}/{rolling['rows']} "
        f"({_format_rate(rolling['interval_hit_rate'])})"
    )
    print(
        f"Paired difference: {_format_rate(paired['point_difference'])}; "
        f"95% CI {_format_rate(paired['ci_lower'])} to "
        f"{_format_rate(paired['ci_upper'])}"
    )
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
