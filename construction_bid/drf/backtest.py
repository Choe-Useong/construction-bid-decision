from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from construction_bid.drf.pipeline import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_MODEL_BASE,
    RAW_RATIO,
    DRFPipelineError,
    DRFPreprocessor,
    load_artifact,
    load_model_rows,
    matrix_size_mib,
    sample_rows,
    save_json,
    split_model_rows,
    validate_model_base_fingerprint,
)
from construction_bid.evaluation.backtest_statistics import (
    bootstrap_strategy_metrics,
    write_records_parquet,
)
from construction_bid.evaluation.optimize_bid import backtest_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an untouched-period historical bid backtest."
    )
    parser.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--test-limit", type=int, help="Development-only Test row limit")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-random-state", type=int, default=42)
    parser.add_argument(
        "--bootstrap-confidence-level", type=float, default=0.95
    )
    parser.add_argument(
        "--allow-limited-artifact",
        action="store_true",
        help="Permit evaluation of an artifact trained with row limits.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    model, metadata = load_artifact(args.artifact_dir)
    if metadata.get("limited_run") and not args.allow_limited_artifact:
        raise DRFPipelineError(
            "Artifact was trained with development row limits; "
            "pass --allow-limited-artifact only for a smoke test"
        )
    validate_model_base_fingerprint(args.model_base, metadata["model_base"])

    training_scope = metadata.get("training_scope", {})
    rows = load_model_rows(
        args.model_base,
        required_license=training_scope.get("required_license"),
        max_estimated_price=training_scope.get(
            "max_estimated_price_exclusive"
        ),
    )
    date_split = metadata["date_split"]
    test_rows = split_model_rows(
        rows,
        train_end=date_split["train_end_exclusive"],
        validation_end=date_split["validation_end_exclusive"],
    ).test
    test_rows = sample_rows(test_rows, args.test_limit, args.random_state)
    preprocessor = DRFPreprocessor.from_dict(metadata["preprocessing"])
    test_features = preprocessor.transform(test_rows)
    if test_features.shape[1] != model.n_features_in_:
        raise DRFPipelineError(
            f"Model expects {model.n_features_in_} features, got {test_features.shape[1]}"
        )
    print(
        f"Backtest: rows={len(test_rows):,}, features={test_features.shape[1]}, "
        f"matrix={matrix_size_mib(test_features):.2f} MiB"
    )
    metrics, predictions = backtest_model(
        model,
        test_features,
        test_rows.targets(),
        test_rows.columns["bssamt"],
        batch_size=args.batch_size,
        target_coordinate=metadata.get("target_coordinate", RAW_RATIO),
        possible_floor_min_ratios=test_rows.columns["possible_floor_min_ratio"],
        possible_floor_max_ratios=test_rows.columns["possible_floor_max_ratio"],
        include_predictions=True,
    )
    prediction_rows: list[dict[str, object]] = []
    for index in range(len(test_rows)):
        prediction_rows.append(
            {
                "strategy": "drf",
                "experiment_name": metadata.get("experiment_name"),
                "run_id": metadata.get("run_id"),
                "target_coordinate": metadata.get("target_coordinate", RAW_RATIO),
                "bidNtceNo": str(test_rows.columns["bidNtceNo"][index]),
                "bidNtceOrd": str(test_rows.columns["bidNtceOrd"][index]),
                "rlOpengDt": str(test_rows.columns["rlOpengDt"][index]),
                "bssamt": int(test_rows.columns["bssamt"][index]),
                "possible_floor_min_ratio": float(
                    test_rows.columns["possible_floor_min_ratio"][index]
                ),
                "possible_floor_max_ratio": float(
                    test_rows.columns["possible_floor_max_ratio"][index]
                ),
                "actual_floor_ratio": float(
                    test_rows.columns["target_actual_floor_ratio"][index]
                ),
                "actual_competitor_ratio": float(
                    test_rows.columns["target_valid_bid_ratio"][index]
                ),
                "recommended_bid_amount": int(
                    predictions["recommended_bid_amount"][index]
                ),
                "recommended_bid_ratio": float(
                    predictions["recommended_bid_ratio"][index]
                ),
                "predicted_score": float(predictions["predicted_score"][index]),
                "outcome": str(predictions["outcome"][index]),
            }
        )
    bootstrap = bootstrap_strategy_metrics(
        predictions["outcome"],
        [row["bidNtceNo"] for row in prediction_rows],
        resamples=args.bootstrap_resamples,
        random_state=args.bootstrap_random_state,
        confidence_level=args.bootstrap_confidence_level,
    )
    predictions_output = args.artifact_dir / "backtest_predictions.parquet"
    bootstrap_output = args.artifact_dir / "bootstrap_metrics.json"
    write_records_parquet(predictions_output, prediction_rows)
    save_json(bootstrap_output, bootstrap)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_name": metadata.get("experiment_name"),
        "run_id": metadata.get("run_id"),
        "target_coordinate": metadata.get("target_coordinate", RAW_RATIO),
        "test_period_from": date_split["validation_end_exclusive"],
        "test_rows_limited": args.test_limit is not None,
        "training_scope": training_scope,
        "metrics": metrics,
        "prediction_rows": len(prediction_rows),
        "predictions_path": str(predictions_output.resolve()),
        "bootstrap_path": str(bootstrap_output.resolve()),
    }
    output = args.artifact_dir / "backtest_metrics.json"
    save_json(output, report)
    print(
        f"Result: hit={metrics['interval_hit_rate']:.6f}, "
        f"below={metrics['below_floor_rate']:.6f}, "
        f"above={metrics['above_competitor_rate']:.6f}, "
        f"brier={metrics['brier_score']:.6f}"
    )
    print(f"Saved backtest report: {output.resolve()}")
    interval = bootstrap["intervals"]["interval_hit_rate"]
    confidence_percent = args.bootstrap_confidence_level * 100.0
    print(
        f"Bootstrap hit {confidence_percent:g}% CI: "
        f"{interval['ci_lower']:.6f} .. {interval['ci_upper']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
