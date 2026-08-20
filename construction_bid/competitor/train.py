from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from construction_bid.competitor.pipeline import (
    build_competitor_model,
    build_competitor_preprocessor,
    preprocessor_metadata,
)
from construction_bid.drf.pipeline import (
    DEFAULT_MODEL_BASE,
    DRFPipelineError,
    combine_rows,
    load_model_rows,
    matrix_size_mib,
    model_base_fingerprint,
    sample_rows,
    save_json,
    save_model,
    split_model_rows,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a final C-only competitor model.")
    parser.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    parser.add_argument("--params-file", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--experiment-name")
    parser.add_argument("--run-id")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--allow-limited-params", action="store_true")
    return parser


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main() -> int:
    args = build_parser().parse_args()
    with args.params_file.open("r", encoding="utf-8") as handle:
        tuning = json.load(handle)
    if tuning.get("search", {}).get("limited_run") and not args.allow_limited_params:
        raise DRFPipelineError(
            "Parameters were selected with row limits; use --allow-limited-params only for smoke tests"
        )
    expected = tuning["model_base"]
    actual = model_base_fingerprint(args.model_base)
    if actual["sha256"] != expected["sha256"]:
        raise DRFPipelineError("model_base.parquet differs from tuning input")

    scope = tuning["training_scope"]
    split = tuning["date_split"]
    rows = load_model_rows(
        args.model_base,
        required_license=scope.get("required_license"),
        max_estimated_price=scope.get("max_estimated_price_exclusive"),
    )
    parts = split_model_rows(
        rows,
        train_end=split["train_end_exclusive"],
        validation_end=split["validation_end_exclusive"],
    )
    train_rows = sample_rows(parts.train, args.train_limit, args.random_state)
    validation_rows = sample_rows(
        parts.validation, args.validation_limit, args.random_state
    )
    final_rows = combine_rows(train_rows, validation_rows)
    params = dict(tuning["selected_params"])
    categorical_mode = tuning.get("categorical_mode", "onehot")
    preprocessor = build_competitor_preprocessor(
        tuning["model_type"],
        categorical_mode,
        license_min_count=int(params["license_min_count"]),
    )
    features = preprocessor.fit_transform(final_rows)
    target = np.asarray(
        final_rows.columns["target_valid_bid_ratio"], dtype=np.float64
    )
    model = build_competitor_model(
        tuning["model_type"],
        params,
        n_estimators=int(params["n_estimators"]),
        random_state=args.random_state,
        categorical_feature_indices=getattr(
            preprocessor, "categorical_feature_indices", ()
        ),
    ).fit(features, target)
    print(
        f"Final {tuning['model_type']}: rows={len(final_rows):,}, "
        f"features={features.shape[1]}, matrix={matrix_size_mib(features):.2f} MiB"
    )

    selected_confirmation = next(
        item
        for item in tuning["confirmation"]
        if item["trial_number"] == tuning["selected_trial_number"]
    )
    metadata = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_name": args.experiment_name,
        "run_id": args.run_id,
        "model_type": tuning["model_type"],
        "categorical_mode": categorical_mode,
        "target": "target_valid_bid_ratio",
        "decision_rule": "predicted_C_quantile_minus_safety_margin",
        "python": platform.python_version(),
        "packages": {
            name: package_version(name)
            for name in (
                "scikit-learn",
                "quantile-forest",
                "catboost",
                "lightgbm",
                "numpy",
                "duckdb",
                "optuna",
            )
        },
        "model_base": actual,
        "training_scope": scope,
        "date_split": split,
        "source_partition_rows": {
            "train": len(parts.train),
            "validation": len(parts.validation),
            "test": len(parts.test),
        },
        "used_rows": {
            "train": len(train_rows),
            "validation": len(validation_rows),
            "final_train_validation": len(final_rows),
        },
        "limited_run": args.train_limit is not None or args.validation_limit is not None,
        "preprocessing": preprocessor_metadata(preprocessor),
        "selected_params": params,
        "final_iteration_selection": tuning.get("final_iteration_selection"),
        "fitted_estimators": model.fitted_estimators_,
        "validation_metrics": selected_confirmation,
        "tuning_params_file": str(args.params_file.resolve()),
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    save_model(args.artifact_dir / "model.pkl", model)
    save_json(args.artifact_dir / "metadata.json", metadata)
    print(f"Saved competitor artifact: {args.artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
