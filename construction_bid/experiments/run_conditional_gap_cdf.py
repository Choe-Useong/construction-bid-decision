from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import sklearn

from construction_bid.bid_mc.pipeline import (
    inverse_cdf_from_quantiles,
    select_max_coverage_bid,
)
from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import (
    bootstrap_strategy_metrics,
    write_records_parquet,
)
from construction_bid.evaluation.optimize_bid import (
    assess_bid,
    exclusive_upper_amount,
)
from construction_bid.experiments.run_linear_cdf_baseline import (
    DEFAULT_MODEL_BASE,
    DEFAULT_QUANTILES,
    LinearQuantileBundle,
    _selected_rate_ticks,
    build_feature_matrix,
    fit_linear_quantile_models,
    load_rows,
    multi_quantile_pinball_loss,
    paired_hit_bootstrap,
    parse_alpha_grid,
    parse_quantiles,
    predict_quantiles,
    select_alpha,
    theoretical_floor_distribution,
    time_partitions,
)


@dataclass(frozen=True)
class FloorScenarios:
    positions: np.ndarray
    raw_amounts: np.ndarray
    planned_amounts: np.ndarray


DEFAULT_FLOOR_SPLINE_KNOTS = (0.2, 0.4, 0.6, 0.8)


def parse_spline_knots(value: str) -> tuple[float, ...]:
    try:
        knots = tuple(float(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "spline knots must be comma-separated numbers"
        ) from exc
    if (
        not knots
        or any(not 0.0 < knot < 1.0 for knot in knots)
        or any(right <= left for left, right in zip(knots, knots[1:]))
    ):
        raise argparse.ArgumentTypeError(
            "spline knots must be strictly increasing values in (0, 1)"
        )
    return knots


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit the conditional distribution of G=C-F without categorical "
            "features, combine it with official theoretical F scenarios, and "
            "select the integer bid maximizing P(F <= q < C)."
        )
    )
    parser.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument(
        "--required-license", default="철근ㆍ콘크리트공사업/4994"
    )
    parser.add_argument("--evaluation-region-prefix", default="강원")
    parser.add_argument(
        "--max-estimated-price-exclusive", type=int, default=400_000_000
    )
    parser.add_argument("--reserve-range-tolerance-pct", type=float, default=0.02)
    parser.add_argument("--train-end-exclusive", default="2026-01-01")
    parser.add_argument("--validation-end-exclusive", default="2026-04-01")
    parser.add_argument("--quantiles", type=parse_quantiles, default=DEFAULT_QUANTILES)
    parser.add_argument("--alpha", type=float, default=0.001)
    parser.add_argument(
        "--alpha-grid",
        type=parse_alpha_grid,
        default=(0.0001, 0.0003, 0.001),
    )
    parser.add_argument("--theory-samples", type=int, default=1_024)
    parser.add_argument("--decision-samples", type=int, default=4_096)
    parser.add_argument("--decision-chunk-notices", type=int, default=16)
    parser.add_argument(
        "--floor-transform",
        choices=("linear", "spline"),
        default="spline",
        help="Use a straight F effect or a fixed piecewise-linear F spline.",
    )
    parser.add_argument(
        "--floor-spline-knots",
        type=parse_spline_knots,
        default=DEFAULT_FLOOR_SPLINE_KNOTS,
    )
    parser.add_argument("--baseline-position", type=float, default=0.319)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _default_artifact_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("artifacts") / "runs" / "conditional_gap_cdf" / timestamp


def build_numeric_base_features(
    rows: dict[str, np.ndarray],
    theoretical: Any,
) -> tuple[np.ndarray, tuple[str, ...]]:
    matrix, names, numeric_indices, _ = build_feature_matrix(
        rows,
        theoretical,
        market_stats="none",
    )
    numeric = np.asarray(matrix[:, numeric_indices], dtype=np.float64)
    numeric_names = tuple(names[index] for index in numeric_indices)
    if not np.isfinite(numeric).all():
        raise DRFPipelineError("numeric conditional-gap features are not finite")
    return numeric, numeric_names


def build_conditional_features(
    numeric_base: np.ndarray,
    floor_positions: np.ndarray,
    *,
    floor_transform: str = "linear",
    spline_knots: Sequence[float] = DEFAULT_FLOOR_SPLINE_KNOTS,
) -> np.ndarray:
    base = np.asarray(numeric_base, dtype=np.float64)
    floors = np.asarray(floor_positions, dtype=np.float64)
    if base.ndim != 2 or floors.shape != (len(base),):
        raise ValueError("conditional feature inputs have incompatible shapes")
    if not np.isfinite(base).all() or not np.isfinite(floors).all():
        raise ValueError("conditional feature inputs must be finite")
    floor_basis, _ = floor_transform_features(
        floors,
        transform=floor_transform,
        spline_knots=spline_knots,
    )
    return np.column_stack([base, floor_basis]).astype(object)


def floor_transform_features(
    floor_positions: np.ndarray,
    *,
    transform: str,
    spline_knots: Sequence[float] = DEFAULT_FLOOR_SPLINE_KNOTS,
) -> tuple[np.ndarray, tuple[str, ...]]:
    floors = np.asarray(floor_positions, dtype=np.float64)
    if floors.ndim != 1 or not np.isfinite(floors).all():
        raise ValueError("floor positions must be a finite vector")
    if transform == "linear":
        return floors[:, None], ("scenario_floor_position",)
    if transform != "spline":
        raise ValueError(f"unsupported floor transform: {transform}")
    knots = tuple(float(value) for value in spline_knots)
    if (
        not knots
        or any(not 0.0 < knot < 1.0 for knot in knots)
        or any(right <= left for left, right in zip(knots, knots[1:]))
    ):
        raise ValueError("spline knots must be strictly increasing in (0, 1)")
    columns = [floors]
    names = ["scenario_floor_position"]
    for knot in knots:
        columns.append(np.maximum(floors - knot, 0.0))
        names.append(f"scenario_floor_hinge_{knot:g}")
    return np.column_stack(columns), tuple(names)


def theoretical_floor_scenarios(
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> FloorScenarios:
    selected = np.asarray(indices, dtype=np.int64)
    ticks = _selected_rate_ticks(samples=samples, seed=seed)
    positions = np.empty((len(selected), samples), dtype=np.float64)
    raw_amounts = np.empty_like(positions)
    planned_amounts = np.empty((len(selected), samples), dtype=np.int64)
    basis_values = np.asarray(rows["basis_amount"], dtype=np.int64)
    a_values = np.asarray(rows["a_value_total"], dtype=np.int64)
    lower_rates = np.asarray(rows["lower_rate"], dtype=np.float64)
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    denominator = 100_000 * 100
    for local_index, row_index in enumerate(selected):
        basis = int(basis_values[row_index])
        a_value = int(a_values[row_index])
        lower_rate = float(lower_rates[row_index])
        scaled = basis * (100_000 + ticks)
        candidates = ((scaled + denominator - 1) // denominator) * 100
        planned = candidates.sum(axis=1) // 4
        raw_floor = a_value + (planned - a_value) * lower_rate / 100.0
        floor_ratio = raw_floor / basis
        width = maximum[row_index] - minimum[row_index]
        if basis <= 0 or width <= 0.0:
            raise DRFPipelineError("invalid theoretical floor scenario input")
        positions[local_index] = (floor_ratio - minimum[row_index]) / width
        raw_amounts[local_index] = raw_floor
        planned_amounts[local_index] = planned
    return FloorScenarios(positions, raw_amounts, planned_amounts)


def gap_distribution_metrics(
    bundle: LinearQuantileBundle,
    numeric_base: np.ndarray,
    floor_positions: np.ndarray,
    actual_gaps: np.ndarray,
    *,
    floor_transform: str = "linear",
    spline_knots: Sequence[float] = DEFAULT_FLOOR_SPLINE_KNOTS,
) -> dict[str, Any]:
    features = build_conditional_features(
        numeric_base,
        floor_positions,
        floor_transform=floor_transform,
        spline_knots=spline_knots,
    )
    predictions = np.maximum(predict_quantiles(bundle, features), 0.0)
    actual = np.asarray(actual_gaps, dtype=np.float64)
    levels = np.asarray(bundle.quantiles, dtype=np.float64)
    median_index = int(np.argmin(np.abs(levels - 0.5)))
    median = predictions[:, median_index]
    correlation: float | None
    if np.std(median) > 0.0 and np.std(actual) > 0.0:
        correlation = float(np.corrcoef(actual, median)[0, 1])
    else:
        correlation = None
    return {
        "rows": int(len(actual)),
        "multi_quantile_pinball_loss": multi_quantile_pinball_loss(
            actual, predictions, bundle.quantiles
        ),
        "median_mae": float(np.mean(np.abs(actual - median))),
        "median_prediction_std": float(np.std(median)),
        "median_actual_correlation": correlation,
        "coverage": {
            f"q{int(round(level * 100)):02d}": float(
                np.mean(actual <= predictions[:, index])
            )
            for index, level in enumerate(levels)
        },
    }


def _evaluate_amounts(
    amounts: np.ndarray,
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
) -> tuple[dict[str, Any], list[str], np.ndarray]:
    bids = np.asarray(amounts, dtype=np.int64)
    basis = np.asarray(rows["basis_amount"], dtype=np.int64)[indices]
    floors = np.asarray(rows["actual_floor_ratio"], dtype=np.float64)[indices]
    competitors = np.asarray(
        rows["actual_competitor_ratio"], dtype=np.float64
    )[indices]
    outcomes = [
        assess_bid(int(q), float(floor), float(competitor), int(base))
        for q, floor, competitor, base in zip(
            bids, floors, competitors, basis, strict=True
        )
    ]
    hits = outcomes.count("interval_hit")
    below = outcomes.count("below_floor")
    above = outcomes.count("above_competitor")
    ratios = bids / basis
    return (
        {
            "rows": len(outcomes),
            "interval_hits": hits,
            "below_floor": below,
            "above_competitor": above,
            "interval_hit_rate": hits / len(outcomes),
            "below_floor_rate": below / len(outcomes),
            "above_competitor_rate": above / len(outcomes),
            "mean_bid_ratio": float(np.mean(ratios)),
        },
        outcomes,
        ratios,
    )


def recommend_partition(
    bundle: LinearQuantileBundle,
    numeric_base: np.ndarray,
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
    scenarios: FloorScenarios,
    *,
    chunk_notices: int,
    random_state: int,
    floor_transform: str = "linear",
    spline_knots: Sequence[float] = DEFAULT_FLOOR_SPLINE_KNOTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = np.asarray(indices, dtype=np.int64)
    if scenarios.positions.shape[0] != len(selected):
        raise ValueError("scenario rows do not match partition rows")
    sample_count = scenarios.positions.shape[1]
    bids = np.empty(len(selected), dtype=np.int64)
    probabilities = np.empty(len(selected), dtype=np.float64)
    recommended_positions = np.empty(len(selected), dtype=np.float64)
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    basis_values = np.asarray(rows["basis_amount"], dtype=np.int64)
    generator = np.random.default_rng(random_state)
    for start in range(0, len(selected), chunk_notices):
        stop = min(start + chunk_notices, len(selected))
        chunk_indices = selected[start:stop]
        chunk_floors = scenarios.positions[start:stop]
        repeated_base = np.repeat(
            numeric_base[chunk_indices], sample_count, axis=0
        )
        flat_floors = chunk_floors.reshape(-1)
        conditional = build_conditional_features(
            repeated_base,
            flat_floors,
            floor_transform=floor_transform,
            spline_knots=spline_knots,
        )
        predicted_gaps = np.maximum(
            predict_quantiles(bundle, conditional), 0.0
        )
        uniforms = generator.random(len(predicted_gaps))
        sampled_gaps = inverse_cdf_from_quantiles(
            bundle.quantiles,
            predicted_gaps,
            uniforms,
            lower_anchor=0.0,
        ).reshape(stop - start, sample_count)
        competitor_positions = chunk_floors + sampled_gaps
        for local in range(stop - start):
            row_index = int(chunk_indices[local])
            width = maximum[row_index] - minimum[row_index]
            basis = int(basis_values[row_index])
            competitor_amounts = (
                minimum[row_index] + competitor_positions[local] * width
            ) * basis
            choice = select_max_coverage_bid(
                scenarios.raw_amounts[start + local],
                competitor_amounts,
                scenarios.planned_amounts[start + local],
            )
            if choice.bid_amount is None:
                raise DRFPipelineError("no valid bid interval in simulated scenarios")
            bids[start + local] = choice.bid_amount
            probabilities[start + local] = choice.coverage_probability
            recommended_positions[start + local] = (
                choice.bid_amount / basis - minimum[row_index]
            ) / width
    return bids, probabilities, recommended_positions


def _baseline_amounts(
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
    position: float,
) -> np.ndarray:
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)[indices]
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)[indices]
    basis = np.asarray(rows["basis_amount"], dtype=np.int64)[indices]
    ratios = minimum + position * (maximum - minimum)
    return np.asarray(
        [
            max(exclusive_upper_amount(float(ratio), int(base)) - 1, 0)
            for ratio, base in zip(ratios, basis, strict=True)
        ],
        dtype=np.int64,
    )


def _records(
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
    bids: np.ndarray,
    positions: np.ndarray,
    probabilities: np.ndarray,
    outcomes: Sequence[str],
) -> list[dict[str, Any]]:
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    actual_floor = np.asarray(rows["actual_floor_ratio"], dtype=np.float64)
    actual_competitor = np.asarray(
        rows["actual_competitor_ratio"], dtype=np.float64
    )
    output: list[dict[str, Any]] = []
    for local, row_index in enumerate(indices):
        width = maximum[row_index] - minimum[row_index]
        output.append(
            {
                "notice_no": str(rows["notice_no"][row_index]),
                "notice_order": str(rows["notice_order"][row_index]),
                "classification_no": str(rows["classification_no"][row_index]),
                "rebid_no": str(rows["rebid_no"][row_index]),
                "opening_date": str(rows["opening_date"][row_index]),
                "basis_amount": int(rows["basis_amount"][row_index]),
                "recommended_bid_amount": int(bids[local]),
                "recommended_position": float(positions[local]),
                "estimated_success_probability": float(probabilities[local]),
                "actual_floor_position": float(
                    (actual_floor[row_index] - minimum[row_index]) / width
                ),
                "actual_competitor_position": float(
                    (actual_competitor[row_index] - minimum[row_index]) / width
                ),
                "actual_gap_position": float(
                    (actual_competitor[row_index] - actual_floor[row_index]) / width
                ),
                "outcome": outcomes[local],
            }
        )
    return output


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    validation = report["validation_decision_metrics"]
    test = report["test_decision_metrics"]
    baseline = report["fixed_position_baseline_metrics"]
    paired = report["paired_model_minus_baseline"]
    lines = [
        "# Conditional Gap CDF",
        "",
        "The model estimates the conditional distribution of G=C-F from numeric "
        "pre-bid features and each theoretical F scenario.",
        "",
        f"- Validation hit rate: {validation['interval_hit_rate']:.4%}",
        f"- Test hit rate: {test['interval_hit_rate']:.4%}",
        f"- Test below-floor rate: {test['below_floor_rate']:.4%}",
        f"- Test above-competitor rate: {test['above_competitor_rate']:.4%}",
        f"- Fixed-position hit rate: {baseline['interval_hit_rate']:.4%}",
        f"- Paired difference: {paired['point_difference']:.4%}",
        f"- Paired 95% CI: {paired['ci_lower']:.4%} to {paired['ci_upper']:.4%}",
        "",
        "## Limits",
        "",
        "- No categorical or company-identity features are used.",
        "- C and G are observed only for completed openings with a valid bid.",
        "- The test period is a development diagnostic, not a fresh holdout.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_parser().parse_args()
    if args.artifact_dir is None:
        args.artifact_dir = _default_artifact_dir()
    if args.alpha < 0.0 or not math.isfinite(args.alpha):
        raise DRFPipelineError("alpha must be finite and non-negative")
    if not 0.0 <= args.reserve_range_tolerance_pct <= 0.1:
        raise DRFPipelineError("reserve range tolerance must be between 0 and 0.1")
    if min(args.theory_samples, args.decision_samples) < 128:
        raise DRFPipelineError("scenario sample counts must be at least 128")
    if args.decision_chunk_notices <= 0:
        raise DRFPipelineError("decision chunk size must be positive")
    if not 0.0 <= args.baseline_position <= 1.0:
        raise DRFPipelineError("baseline position must lie in [0, 1]")
    if args.bootstrap_resamples <= 0:
        raise DRFPipelineError("bootstrap resamples must be positive")
    if args.smoke_test:
        args.theory_samples = min(args.theory_samples, 256)
        args.decision_samples = min(args.decision_samples, 256)
        args.bootstrap_resamples = min(args.bootstrap_resamples, 100)

    # Nationwide training pool; the region restriction applies only to evaluation.
    args.site_region_prefix = None
    rows = load_rows(args)
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    width = maximum - minimum
    actual_floor_position = (
        np.asarray(rows["actual_floor_ratio"], dtype=np.float64) - minimum
    ) / width
    actual_competitor_position = (
        np.asarray(rows["actual_competitor_ratio"], dtype=np.float64) - minimum
    ) / width
    actual_gap = actual_competitor_position - actual_floor_position
    if np.min(actual_gap) < -1e-8:
        raise DRFPipelineError("observed C lies below F in the training scope")
    actual_gap = np.maximum(actual_gap, 0.0)

    theoretical = theoretical_floor_distribution(
        rows,
        args.quantiles,
        samples=args.theory_samples,
        seed=args.random_state,
    )
    numeric_base, numeric_names = build_numeric_base_features(rows, theoretical)
    floor_basis, floor_feature_names = floor_transform_features(
        actual_floor_position,
        transform=args.floor_transform,
        spline_knots=args.floor_spline_knots,
    )
    features = np.column_stack([numeric_base, floor_basis]).astype(object)
    feature_names = (*numeric_names, *floor_feature_names)
    numeric_indices = tuple(range(features.shape[1]))
    categorical_indices: tuple[int, ...] = ()
    train, validation, final_train, test = time_partitions(
        rows["opening_date"],
        rows["site_region"],
        train_end_exclusive=args.train_end_exclusive,
        validation_end_exclusive=args.validation_end_exclusive,
        evaluation_region_prefix=args.evaluation_region_prefix,
    )
    if min(len(train), len(validation), len(test)) == 0:
        raise DRFPipelineError(
            "empty date partition: "
            f"train={len(train)}, validation={len(validation)}, test={len(test)}"
        )
    if args.smoke_test:
        train = train[-min(len(train), 800) :]
        validation = validation[: min(len(validation), 100)]
        test = test[: min(len(test), 100)]
        final_train = np.unique(np.concatenate([train, validation]))

    selected_alpha = args.alpha
    alpha_selection: dict[str, Any] | None = None
    if args.alpha_grid:
        selected_alpha, alpha_selection = select_alpha(
            features[train],
            actual_gap[train],
            features[validation],
            actual_gap[validation],
            feature_names=feature_names,
            numeric_indices=numeric_indices,
            categorical_indices=categorical_indices,
            alpha_grid=args.alpha_grid,
            category_min_frequency=10,
        )
        print(f"[gap alpha screen] selected alpha={selected_alpha:g}")

    validation_bundle = fit_linear_quantile_models(
        features[train],
        actual_gap[train],
        feature_names=feature_names,
        numeric_indices=numeric_indices,
        categorical_indices=categorical_indices,
        quantiles=args.quantiles,
        alpha=selected_alpha,
        category_min_frequency=10,
    )
    validation_gap_metrics = gap_distribution_metrics(
        validation_bundle,
        numeric_base[validation],
        actual_floor_position[validation],
        actual_gap[validation],
        floor_transform=args.floor_transform,
        spline_knots=args.floor_spline_knots,
    )
    validation_scenarios = theoretical_floor_scenarios(
        rows,
        validation,
        samples=args.decision_samples,
        seed=args.random_state + 101,
    )
    validation_bids, validation_probabilities, validation_positions = (
        recommend_partition(
            validation_bundle,
            numeric_base,
            rows,
            validation,
            validation_scenarios,
            chunk_notices=args.decision_chunk_notices,
            random_state=args.random_state + 201,
            floor_transform=args.floor_transform,
            spline_knots=args.floor_spline_knots,
        )
    )
    validation_decision, _, _ = _evaluate_amounts(
        validation_bids, rows, validation
    )
    validation_decision["mean_estimated_success_probability"] = float(
        np.mean(validation_probabilities)
    )

    final_bundle = fit_linear_quantile_models(
        features[final_train],
        actual_gap[final_train],
        feature_names=feature_names,
        numeric_indices=numeric_indices,
        categorical_indices=categorical_indices,
        quantiles=args.quantiles,
        alpha=selected_alpha,
        category_min_frequency=10,
    )
    test_gap_metrics = gap_distribution_metrics(
        final_bundle,
        numeric_base[test],
        actual_floor_position[test],
        actual_gap[test],
        floor_transform=args.floor_transform,
        spline_knots=args.floor_spline_knots,
    )
    test_scenarios = theoretical_floor_scenarios(
        rows,
        test,
        samples=args.decision_samples,
        seed=args.random_state + 301,
    )
    test_bids, test_probabilities, test_positions = recommend_partition(
        final_bundle,
        numeric_base,
        rows,
        test,
        test_scenarios,
        chunk_notices=args.decision_chunk_notices,
        random_state=args.random_state + 401,
        floor_transform=args.floor_transform,
        spline_knots=args.floor_spline_knots,
    )
    test_decision, test_outcomes, _ = _evaluate_amounts(test_bids, rows, test)
    test_decision["mean_estimated_success_probability"] = float(
        np.mean(test_probabilities)
    )
    baseline_bids = _baseline_amounts(
        rows, test, args.baseline_position
    )
    baseline_metrics, baseline_outcomes, _ = _evaluate_amounts(
        baseline_bids, rows, test
    )
    cluster_ids = [str(rows["notice_no"][index]) for index in test]
    bootstrap = bootstrap_strategy_metrics(
        test_outcomes,
        cluster_ids,
        resamples=args.bootstrap_resamples,
        random_state=args.random_state,
    )
    paired = paired_hit_bootstrap(
        test_outcomes,
        baseline_outcomes,
        cluster_ids,
        resamples=args.bootstrap_resamples,
        random_state=args.random_state,
    )
    records = _records(
        rows,
        test,
        test_bids,
        test_positions,
        test_probabilities,
        test_outcomes,
    )

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "preprocessor": final_bundle.preprocessor,
            "models": final_bundle.models,
            "quantiles": final_bundle.quantiles,
            "feature_names": final_bundle.feature_names,
            "target": "gap_position=(C-F)/floor_range_width",
        },
        args.artifact_dir / "conditional_gap_quantile_model.joblib",
    )
    write_records_parquet(args.artifact_dir / "test_predictions.parquet", records)
    save_json(args.artifact_dir / "bootstrap_metrics.json", bootstrap)
    report = {
        "schema_version": 1,
        "experiment": "theoretical_f_plus_conditional_gap_distribution",
        "scope": {
            "required_license": args.required_license,
            "training_region": "nationwide",
            "evaluation_region_prefix": args.evaluation_region_prefix,
            "max_estimated_price_exclusive": args.max_estimated_price_exclusive,
            "reserve_range_tolerance_pct": args.reserve_range_tolerance_pct,
        },
        "date_split": {
            "train_end_exclusive": args.train_end_exclusive,
            "validation_end_exclusive": args.validation_end_exclusive,
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "final_train_rows": int(len(final_train)),
            "test_rows": int(len(test)),
        },
        "model": {
            "type": "sklearn_linear_multi_quantile",
            "target": "gap_position=(C-F)/floor_range_width",
            "condition": "scenario_floor_position",
            "floor_transform": args.floor_transform,
            "floor_spline_knots": list(args.floor_spline_knots),
            "categorical_features": False,
            "alpha": selected_alpha,
            "alpha_selection": alpha_selection,
            "quantiles": list(args.quantiles),
        },
        "feature_names": list(feature_names),
        "theoretical_floor": {
            "rule": "local_pm3_8down_7up_v1",
            "feature_samples": args.theory_samples,
            "decision_samples": args.decision_samples,
        },
        "validation_gap_distribution_metrics": validation_gap_metrics,
        "test_gap_distribution_metrics": test_gap_metrics,
        "validation_decision_metrics": validation_decision,
        "test_decision_metrics": test_decision,
        "fixed_position_baseline": args.baseline_position,
        "fixed_position_baseline_metrics": baseline_metrics,
        "bootstrap": bootstrap,
        "paired_model_minus_baseline": paired,
        "versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "interpretation_limits": {
            "conditional_on_completed_openings": True,
            "fresh_untouched_test": False,
            "actual_floor_used_at_prediction": False,
            "theoretical_floor_scenarios_used_at_prediction": True,
            "actual_participant_count_feature": False,
            "categorical_features": False,
        },
    }
    save_json(args.artifact_dir / "report.json", report)
    _write_markdown(args.artifact_dir / "report.md", report)
    print(json.dumps(report["date_split"], ensure_ascii=False))
    print(
        f"Validation hit={validation_decision['interval_hit_rate']:.4%}; "
        f"test hit={test_decision['interval_hit_rate']:.4%}, "
        f"below={test_decision['below_floor_rate']:.4%}, "
        f"above={test_decision['above_competitor_rate']:.4%}"
    )
    print(
        f"Fixed position {args.baseline_position:.3f}: "
        f"{baseline_metrics['interval_hit_rate']:.4%}"
    )
    print(f"Artifacts: {args.artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
