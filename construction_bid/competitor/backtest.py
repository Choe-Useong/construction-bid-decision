from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from construction_bid.competitor.pipeline import (
    backtest_competitor_model,
    load_competitor_preprocessor,
)
from construction_bid.drf.pipeline import (
    DEFAULT_MODEL_BASE,
    DRFPipelineError,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Backtest a saved C-only competitor model.")
    parser.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-random-state", type=int, default=42)
    parser.add_argument("--bootstrap-confidence-level", type=float, default=0.95)
    parser.add_argument("--allow-limited-artifact", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    model, metadata = load_artifact(args.artifact_dir)
    if metadata.get("limited_run") and not args.allow_limited_artifact:
        raise DRFPipelineError(
            "Artifact was trained with row limits; use --allow-limited-artifact only for smoke tests"
        )
    validate_model_base_fingerprint(args.model_base, metadata["model_base"])
    scope = metadata["training_scope"]
    rows = load_model_rows(
        args.model_base,
        required_license=scope.get("required_license"),
        max_estimated_price=scope.get("max_estimated_price_exclusive"),
    )
    split = metadata["date_split"]
    test_rows = split_model_rows(
        rows,
        train_end=split["train_end_exclusive"],
        validation_end=split["validation_end_exclusive"],
    ).test
    test_rows = sample_rows(test_rows, args.test_limit, args.random_state)
    preprocessor = load_competitor_preprocessor(metadata["preprocessing"])
    features = preprocessor.transform(test_rows)
    if features.shape[1] != model.n_features_in_:
        raise DRFPipelineError(
            f"Model expects {model.n_features_in_} features, got {features.shape[1]}"
        )
    print(
        f"Backtest {metadata['model_type']}: rows={len(test_rows):,}, "
        f"features={features.shape[1]}, matrix={matrix_size_mib(features):.2f} MiB"
    )
    params = metadata["selected_params"]
    metrics, predictions = backtest_competitor_model(
        model,
        features,
        test_rows.columns["target_actual_floor_ratio"],
        test_rows.columns["target_valid_bid_ratio"],
        test_rows.columns["bssamt"],
        safety_margin_bps=float(params["safety_margin_bps"]),
        batch_size=args.batch_size,
        include_predictions=True,
    )
    records = []
    for index in range(len(test_rows)):
        records.append(
            {
                "strategy": "competitor_only",
                "model_type": metadata["model_type"],
                "experiment_name": metadata.get("experiment_name"),
                "run_id": metadata.get("run_id"),
                "bidNtceNo": str(test_rows.columns["bidNtceNo"][index]),
                "bidNtceOrd": str(test_rows.columns["bidNtceOrd"][index]),
                "rlOpengDt": str(test_rows.columns["rlOpengDt"][index]),
                "bssamt": int(test_rows.columns["bssamt"][index]),
                "possible_floor_min_ratio": float(test_rows.columns["possible_floor_min_ratio"][index]),
                "possible_floor_max_ratio": float(test_rows.columns["possible_floor_max_ratio"][index]),
                "actual_floor_ratio": float(test_rows.columns["target_actual_floor_ratio"][index]),
                "actual_competitor_ratio": float(test_rows.columns["target_valid_bid_ratio"][index]),
                "predicted_competitor_ratio": float(predictions["predicted_competitor_ratio"][index]),
                "quantile": float(params["quantile"]),
                "safety_margin_bps": float(params["safety_margin_bps"]),
                "recommended_bid_amount": int(predictions["recommended_bid_amount"][index]),
                "recommended_bid_ratio": float(predictions["recommended_bid_ratio"][index]),
                "outcome": str(predictions["outcome"][index]),
            }
        )
    bootstrap = bootstrap_strategy_metrics(
        predictions["outcome"],
        [record["bidNtceNo"] for record in records],
        resamples=args.bootstrap_resamples,
        random_state=args.bootstrap_random_state,
        confidence_level=args.bootstrap_confidence_level,
    )
    predictions_path = args.artifact_dir / "backtest_predictions.parquet"
    bootstrap_path = args.artifact_dir / "bootstrap_metrics.json"
    write_records_parquet(predictions_path, records)
    save_json(bootstrap_path, bootstrap)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_name": metadata.get("experiment_name"),
        "run_id": metadata.get("run_id"),
        "model_type": metadata["model_type"],
        "categorical_mode": metadata.get("categorical_mode", "onehot"),
        "target": metadata["target"],
        "test_period_from": split["validation_end_exclusive"],
        "test_rows_limited": args.test_limit is not None,
        "training_scope": scope,
        "decision": {
            "quantile": float(params["quantile"]),
            "safety_margin_bps": float(params["safety_margin_bps"]),
        },
        "metrics": metrics,
        "prediction_rows": len(records),
        "predictions_path": str(predictions_path.resolve()),
        "bootstrap_path": str(bootstrap_path.resolve()),
    }
    save_json(args.artifact_dir / "backtest_metrics.json", report)
    print(
        f"Result: hit={metrics['interval_hit_rate']:.6f}, "
        f"below={metrics['below_floor_rate']:.6f}, "
        f"above={metrics['above_competitor_rate']:.6f}, "
        f"C_MAE={metrics['competitor_mae_bps']:.2f}bp"
    )
    interval = bootstrap["intervals"]["interval_hit_rate"]
    print(
        f"Bootstrap hit {args.bootstrap_confidence_level * 100:g}% CI: "
        f"{interval['ci_lower']:.6f} .. {interval['ci_upper']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
