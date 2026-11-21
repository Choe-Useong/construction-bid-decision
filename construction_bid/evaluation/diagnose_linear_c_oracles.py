from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.experiments.run_linear_cdf_baseline import (
    DEFAULT_MODEL_BASE,
    build_feature_matrix,
    fit_linear_quantile_models,
    load_rows,
    multi_quantile_pinball_loss,
    predict_quantiles,
    theoretical_floor_distribution,
    time_partitions,
)


DIAGNOSTIC_QUANTILES = (0.10, 0.50, 0.90)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure how much realized participant count and realized floor F "
            "would improve the linear C-distribution model. Oracle inputs are "
            "post-opening diagnostics and are not deployable features."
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
    parser.add_argument("--alpha", type=float, default=0.001)
    parser.add_argument("--category-min-frequency", type=int, default=10)
    parser.add_argument("--theory-samples", type=int, default=1_024)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _default_artifact_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("artifacts") / "diagnostics" / "linear_c_oracles" / timestamp


def append_numeric_features(
    features: np.ndarray,
    feature_names: Sequence[str],
    numeric_indices: Sequence[int],
    categorical_indices: Sequence[int],
    additions: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...], tuple[int, ...]]:
    matrix = np.asarray(features, dtype=object)
    names = list(feature_names)
    numeric = list(numeric_indices)
    for name, raw_values in additions.items():
        values = np.asarray(raw_values, dtype=np.float64)
        if values.shape != (len(matrix),):
            raise ValueError(f"oracle feature {name!r} has the wrong shape")
        matrix = np.column_stack([matrix, values.astype(object)])
        names.append(name)
        numeric.append(matrix.shape[1] - 1)
    return matrix, tuple(names), tuple(numeric), tuple(categorical_indices)


def distribution_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    quantiles: Sequence[float],
) -> dict[str, Any]:
    targets = np.asarray(actual, dtype=np.float64)
    estimates = np.asarray(predicted, dtype=np.float64)
    levels = np.asarray(quantiles, dtype=np.float64)
    median_index = int(np.argmin(np.abs(levels - 0.5)))
    median = estimates[:, median_index]
    if np.std(median) > 0.0 and np.std(targets) > 0.0:
        correlation: float | None = float(np.corrcoef(targets, median)[0, 1])
    else:
        correlation = None
    return {
        "rows": int(len(targets)),
        "multi_quantile_pinball_loss": multi_quantile_pinball_loss(
            targets, estimates, levels
        ),
        "median_mae": float(np.mean(np.abs(targets - median))),
        "median_prediction_std": float(np.std(median)),
        "median_actual_correlation": correlation,
        "coverage": {
            f"q{int(round(level * 100)):02d}": float(
                np.mean(targets <= estimates[:, index])
            )
            for index, level in enumerate(levels)
        },
    }


def _oracle_coefficients(
    bundle: Any,
    numeric_indices: Sequence[int],
    oracle_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    if not oracle_names:
        return {}
    first_oracle = len(numeric_indices) - len(oracle_names)
    output: dict[str, dict[str, float]] = {}
    for offset, name in enumerate(oracle_names):
        transformed_index = first_oracle + offset
        output[name] = {
            f"q{int(round(level * 100)):02d}": float(
                bundle.models[model_index].coef_[transformed_index]
            )
            for model_index, level in enumerate(bundle.quantiles)
        }
    return output


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Linear C Oracle Diagnostic",
        "",
        "Post-opening oracle variables measure available signal; they are not "
        "valid production inputs.",
        "",
        "| Variant | Validation pinball | Test pinball | Test median MAE | Test correlation |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in report["variants"].items():
        validation = result["validation"]
        test = result["test"]
        correlation = test["median_actual_correlation"]
        correlation_text = "n/a" if correlation is None else f"{correlation:.4f}"
        lines.append(
            f"| {name} | {validation['multi_quantile_pinball_loss']:.6f} | "
            f"{test['multi_quantile_pinball_loss']:.6f} | "
            f"{test['median_mae']:.6f} | {correlation_text} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `actual_participants` uses the realized post-opening participant count.",
            "- `actual_floor` uses the realized post-opening F position.",
            "- Improvement over `base` diagnoses missing information; it is not a "
            "deployable backtest gain.",
            "- The test period has already been inspected during development.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_parser().parse_args()
    if args.alpha < 0.0 or not math.isfinite(args.alpha):
        raise DRFPipelineError("alpha must be finite and non-negative")
    if not 0.0 <= args.reserve_range_tolerance_pct <= 0.1:
        raise DRFPipelineError("reserve range tolerance must be between 0 and 0.1")
    if args.theory_samples < 128:
        raise DRFPipelineError("theory samples must be at least 128")
    if args.category_min_frequency <= 0:
        raise DRFPipelineError("category minimum frequency must be positive")
    if args.artifact_dir is None:
        args.artifact_dir = _default_artifact_dir()
    if args.smoke_test:
        args.theory_samples = min(args.theory_samples, 256)

    # Load the nationwide pool. Region is applied only to validation/test below.
    args.site_region_prefix = None
    rows = load_rows(args)
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    width = maximum - minimum
    actual_c_position = (
        np.asarray(rows["actual_competitor_ratio"], dtype=np.float64) - minimum
    ) / width
    actual_floor_position = (
        np.asarray(rows["actual_floor_ratio"], dtype=np.float64) - minimum
    ) / width
    participants = np.asarray(rows["participants"], dtype=np.float64)

    theoretical = theoretical_floor_distribution(
        rows,
        DIAGNOSTIC_QUANTILES,
        samples=args.theory_samples,
        seed=args.random_state,
    )
    base_features, base_names, base_numeric, base_categorical = build_feature_matrix(
        rows,
        theoretical,
        market_stats="none",
    )
    train, validation, _, test = time_partitions(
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

    variants: dict[str, Mapping[str, np.ndarray]] = {
        "base": {},
        "actual_participants": {
            "oracle_log_actual_participants": np.log1p(participants),
        },
        "actual_floor": {
            "oracle_actual_floor_position": actual_floor_position,
        },
        "actual_floor_and_participants": {
            "oracle_actual_floor_position": actual_floor_position,
            "oracle_log_actual_participants": np.log1p(participants),
        },
    }
    results: dict[str, Any] = {}
    for variant_name, additions in variants.items():
        print(f"[oracle diagnostic] fitting {variant_name}")
        features, names, numeric, categorical = append_numeric_features(
            base_features,
            base_names,
            base_numeric,
            base_categorical,
            additions,
        )
        bundle = fit_linear_quantile_models(
            features[train],
            actual_c_position[train],
            feature_names=names,
            numeric_indices=numeric,
            categorical_indices=categorical,
            quantiles=DIAGNOSTIC_QUANTILES,
            alpha=args.alpha,
            category_min_frequency=args.category_min_frequency,
        )
        validation_predictions = predict_quantiles(bundle, features[validation])
        test_predictions = predict_quantiles(bundle, features[test])
        results[variant_name] = {
            "oracle_features": list(additions),
            "validation": distribution_metrics(
                actual_c_position[validation],
                validation_predictions,
                DIAGNOSTIC_QUANTILES,
            ),
            "test": distribution_metrics(
                actual_c_position[test],
                test_predictions,
                DIAGNOSTIC_QUANTILES,
            ),
            "nonzero_coefficients": [
                int(np.count_nonzero(np.abs(model.coef_) > 1e-12))
                for model in bundle.models
            ],
            "standardized_oracle_coefficients": _oracle_coefficients(
                bundle, numeric, tuple(additions)
            ),
        }

    finite_participants = np.isfinite(participants[test])
    raw_correlations = {
        "test_c_vs_actual_floor_position": float(
            np.corrcoef(
                actual_c_position[test], actual_floor_position[test]
            )[0, 1]
        ),
        "test_c_vs_log_actual_participants": float(
            np.corrcoef(
                actual_c_position[test][finite_participants],
                np.log1p(participants[test][finite_participants]),
            )[0, 1]
        ),
        "test_gap_vs_log_actual_participants": float(
            np.corrcoef(
                (actual_c_position[test] - actual_floor_position[test])[
                    finite_participants
                ],
                np.log1p(participants[test][finite_participants]),
            )[0, 1]
        ),
    }
    report = {
        "schema_version": 1,
        "diagnostic": "linear_c_post_opening_oracle_signal",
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
            "test_rows": int(len(test)),
        },
        "model": {
            "type": "sklearn_linear_multi_quantile",
            "alpha": args.alpha,
            "quantiles": list(DIAGNOSTIC_QUANTILES),
            "category_min_frequency": args.category_min_frequency,
        },
        "theoretical_floor_samples": args.theory_samples,
        "raw_test_correlations": raw_correlations,
        "variants": results,
        "interpretation_limits": {
            "post_opening_oracle_inputs": True,
            "deployable_performance_claim": False,
            "conditional_on_completed_openings": True,
            "fresh_untouched_test": False,
        },
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.artifact_dir / "report.json", report)
    _write_markdown(args.artifact_dir / "report.md", report)
    print(json.dumps(report["date_split"], ensure_ascii=False))
    for name, result in results.items():
        test_result = result["test"]
        print(
            f"{name}: test pinball="
            f"{test_result['multi_quantile_pinball_loss']:.6f}, "
            f"median MAE={test_result['median_mae']:.6f}, "
            f"median correlation={test_result['median_actual_correlation']}"
        )
    print(f"Artifacts: {args.artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
