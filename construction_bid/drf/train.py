from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

from construction_bid.drf.criterion import (
    estimate_median_bandwidth,
    threshold_repair_count,
)
from construction_bid.drf.pipeline import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_MODEL_BASE,
    RAW_RATIO,
    TARGET_COORDINATES,
    TRAIN_END,
    VALIDATION_END,
    DRFPipelineError,
    DRFPreprocessor,
    combine_rows,
    load_model_rows,
    matrix_size_mib,
    model_base_fingerprint,
    sample_rows,
    save_json,
    save_model,
    split_model_rows,
)
from construction_bid.drf.training import fit_drf
from construction_bid.evaluation.optimize_bid import backtest_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and validation-tune a two-response distributional forest."
    )
    parser.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--experiment-name")
    parser.add_argument("--run-id")
    parser.add_argument("--train-end")
    parser.add_argument("--validation-end")
    parser.add_argument("--target-coordinate", choices=TARGET_COORDINATES)
    parser.add_argument(
        "--params-file",
        type=Path,
        help="Optuna best_params.json used for the final training configuration.",
    )
    parser.add_argument(
        "--allow-limited-params",
        action="store_true",
        help="Permit parameters selected with development row limits.",
    )
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--tune-configs", type=int, default=6)
    parser.add_argument("--license-min-count", type=int, default=100)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--subsample", type=float, default=0.5)
    parser.add_argument("--min-samples-leaf", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--honesty-fraction", type=float, default=0.5)
    parser.add_argument("--colsample", type=float, default=0.7)
    parser.add_argument("--max-cutpoints", type=int, default=64)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--bandwidth-pairs",
        type=int,
        default=1_000_000,
        help="Maximum target pairs used to estimate the MMD bandwidth.",
    )
    parser.add_argument(
        "--required-license",
        help="Keep rows containing this exact license_list item.",
    )
    parser.add_argument(
        "--max-estimated-price",
        type=int,
        help="Keep rows whose presmptPrce is strictly below this amount.",
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        help="Development-only random Train row limit.",
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        help="Development-only random Validation row limit.",
    )
    return parser


def _base_params(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "n_estimators": args.n_estimators,
        "subsample": args.subsample,
        "bootstrap": False,
        "min_samples_leaf": args.min_samples_leaf,
        "alpha": args.alpha,
        "honesty_fraction": args.honesty_fraction,
        "colsample": args.colsample,
        "max_cutpoints": args.max_cutpoints,
        "random_state": args.random_state,
    }


def _tuning_candidates(
    base: dict[str, Any],
    maximum: int,
) -> list[dict[str, Any]]:
    if maximum <= 0:
        raise ValueError("tune-configs must be positive")
    variants = [
        {},
        {"min_samples_leaf": max(10, base["min_samples_leaf"] // 2)},
        {"min_samples_leaf": base["min_samples_leaf"] * 2},
        {"colsample": 0.5},
        {"colsample": 0.9},
        {"subsample": 0.7},
        {"max_cutpoints": 32},
        {"max_cutpoints": 128},
    ]
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, Any], ...]] = set()
    for changes in variants:
        candidate = {**base, **changes}
        key = tuple(sorted(candidate.items()))
        if key in seen:
            continue
        seen.add(key)
        candidates.append(candidate)
        if len(candidates) >= maximum:
            break
    return candidates


def _load_tuned_configuration(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DRFPipelineError(f"Tuning parameter file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    if values.get("schema_version") != 1:
        raise DRFPipelineError("Unsupported tuning parameter schema")
    parameters = values.get("parameters")
    if not isinstance(parameters, dict):
        raise DRFPipelineError("Tuning parameter file has no parameters object")
    for section in ("model", "mmd", "preprocessing"):
        if not isinstance(parameters.get(section), dict):
            raise DRFPipelineError(
                f"Tuning parameter file has no parameters.{section} object"
            )
    return values


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    tuned = (
        _load_tuned_configuration(args.params_file)
        if args.params_file is not None
        else None
    )
    if tuned is not None and args.tune:
        parser.error("--params-file cannot be combined with the legacy --tune mode")
    if (
        tuned is not None
        and tuned.get("search", {}).get("limited_run")
        and not args.allow_limited_params
    ):
        raise DRFPipelineError(
            "Optuna parameters were selected with development row limits; "
            "pass --allow-limited-params only for a smoke test"
        )

    required_license = args.required_license
    max_estimated_price = args.max_estimated_price
    train_end = args.train_end
    validation_end = args.validation_end
    license_min_count = args.license_min_count
    sigma_multiplier = 1.0
    n_random_features = 128
    base_params = _base_params(args)
    target_coordinate = args.target_coordinate or RAW_RATIO
    current_fingerprint: dict[str, Any] | None = None
    if tuned is not None:
        tuned_coordinate = tuned.get("target_coordinate", RAW_RATIO)
        if (
            args.target_coordinate is not None
            and args.target_coordinate != tuned_coordinate
        ):
            raise DRFPipelineError(
                "--target-coordinate differs from the Optuna tuning target"
            )
        target_coordinate = tuned_coordinate
        saved_scope = tuned.get("training_scope", {})
        saved_split = tuned.get("date_split", {})
        saved_license = saved_scope.get("required_license")
        saved_max_price = saved_scope.get("max_estimated_price_exclusive")
        if required_license is not None and required_license != saved_license:
            raise DRFPipelineError(
                "--required-license differs from the Optuna tuning scope"
            )
        if (
            max_estimated_price is not None
            and max_estimated_price != saved_max_price
        ):
            raise DRFPipelineError(
                "--max-estimated-price differs from the Optuna tuning scope"
            )
        required_license = saved_license
        max_estimated_price = saved_max_price
        saved_train_end = saved_split.get("train_end_exclusive")
        saved_validation_end = saved_split.get("validation_end_exclusive")
        if train_end is not None and train_end != saved_train_end:
            raise DRFPipelineError("--train-end differs from the Optuna date split")
        if validation_end is not None and validation_end != saved_validation_end:
            raise DRFPipelineError(
                "--validation-end differs from the Optuna date split"
            )
        train_end = saved_train_end
        validation_end = saved_validation_end
        tuned_parameters = tuned["parameters"]
        base_params = dict(tuned_parameters["model"])
        base_params["random_state"] = args.random_state
        license_min_count = int(
            tuned_parameters["preprocessing"]["license_min_count"]
        )
        sigma_multiplier = float(
            tuned_parameters["mmd"]["sigma_multiplier"]
        )
        n_random_features = int(
            tuned_parameters["mmd"]["n_random_features"]
        )
        current_fingerprint = model_base_fingerprint(args.model_base)
        if current_fingerprint["sha256"] != tuned["model_base"].get("sha256"):
            raise DRFPipelineError(
                "model_base.parquet differs from the data used by Optuna; "
                "rerun tuning before final training"
            )

    train_end = train_end or TRAIN_END
    validation_end = validation_end or VALIDATION_END
    rows = load_model_rows(
        args.model_base,
        required_license=required_license,
        max_estimated_price=max_estimated_price,
    )
    splits = split_model_rows(
        rows,
        train_end=train_end,
        validation_end=validation_end,
    )
    original_counts = {
        "train": len(splits.train),
        "validation": len(splits.validation),
        "test": len(splits.test),
    }
    train_rows = sample_rows(splits.train, args.train_limit, args.random_state)
    validation_rows = sample_rows(
        splits.validation,
        args.validation_limit,
        args.random_state + 1,
    )
    print(
        "Rows: "
        f"train={len(train_rows):,}, validation={len(validation_rows):,}, "
        f"untouched_test={len(splits.test):,}"
    )

    tuning_preprocessor = DRFPreprocessor(
        license_min_count=license_min_count
    )
    train_features = tuning_preprocessor.fit_transform(train_rows)
    validation_features = tuning_preprocessor.transform(validation_rows)
    train_targets = train_rows.targets(target_coordinate)
    validation_targets = validation_rows.targets()
    validation_basis = validation_rows.columns["bssamt"]
    validation_floor_min = validation_rows.columns["possible_floor_min_ratio"]
    validation_floor_max = validation_rows.columns["possible_floor_max_ratio"]
    tuning_bandwidth = estimate_median_bandwidth(
        train_targets,
        max_pairs=args.bandwidth_pairs,
        random_state=args.random_state,
    )
    print(
        f"Tuning features: {train_features.shape[1]} columns, "
        f"train_matrix={matrix_size_mib(train_features):.2f} MiB"
    )
    print(
        f"Train-only common licenses: {len(tuning_preprocessor.common_licenses)}"
    )
    print(
        f"Train MMD bandwidth: sigma={tuning_bandwidth.sigma:.12g}, "
        f"effective={tuning_bandwidth.sigma * sigma_multiplier:.12g}, "
        f"pairs={tuning_bandwidth.evaluated_pairs:,}/"
        f"{tuning_bandwidth.total_pairs:,}"
    )

    candidates = (
        _tuning_candidates(base_params, args.tune_configs)
        if args.tune
        else [base_params]
    )
    tuning_results: list[dict[str, Any]] = []
    best_model: Any | None = None
    best_params: dict[str, Any] | None = None
    best_metrics: dict[str, Any] | None = None

    for index, params in enumerate(candidates, start=1):
        print(f"Fit {index}/{len(candidates)}: {params}")
        model, fit_seconds = fit_drf(
            params,
            train_features,
            train_targets,
            sigma=tuning_bandwidth.sigma * sigma_multiplier,
            n_random_features=n_random_features,
        )
        metrics = backtest_model(
            model,
            validation_features,
            validation_targets,
            validation_basis,
            batch_size=args.batch_size,
            target_coordinate=target_coordinate,
            possible_floor_min_ratios=validation_floor_min,
            possible_floor_max_ratios=validation_floor_max,
        )
        result = {
            "params": params,
            "fit_seconds": fit_seconds,
            "threshold_repairs": threshold_repair_count(model),
            "validation": metrics,
        }
        tuning_results.append(result)
        print(
            f"  hit={metrics['interval_hit_rate']:.6f}, "
            f"below={metrics['below_floor_rate']:.6f}, "
            f"brier={metrics['brier_score']:.6f}, fit={fit_seconds:.1f}s"
        )
        score = (metrics["interval_hit_rate"], -metrics["brier_score"])
        if best_metrics is None or score > (
            best_metrics["interval_hit_rate"],
            -best_metrics["brier_score"],
        ):
            best_model = model
            best_params = params
            best_metrics = metrics

    assert best_model is not None and best_params is not None and best_metrics is not None
    print(f"Selected parameters: {best_params}")

    final_rows = combine_rows(train_rows, validation_rows)
    final_preprocessor = DRFPreprocessor(
        license_min_count=license_min_count
    )
    final_features = final_preprocessor.fit_transform(final_rows)
    final_targets = final_rows.targets(target_coordinate)
    final_bandwidth = estimate_median_bandwidth(
        final_targets,
        max_pairs=args.bandwidth_pairs,
        random_state=args.random_state,
    )
    print(
        f"Refit Train+Validation: rows={len(final_rows):,}, "
        f"features={final_features.shape[1]}, "
        f"matrix={matrix_size_mib(final_features):.2f} MiB"
    )
    final_model, final_fit_seconds = fit_drf(
        best_params,
        final_features,
        final_targets,
        sigma=final_bandwidth.sigma * sigma_multiplier,
        n_random_features=n_random_features,
    )

    fingerprint = current_fingerprint or model_base_fingerprint(args.model_base)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_name": args.experiment_name,
        "run_id": args.run_id,
        "python": platform.python_version(),
        "packages": {
            "drforest": version("drforest"),
            "duckdb": version("duckdb"),
            "numpy": version("numpy"),
            "optuna": version("optuna"),
            "scipy": version("scipy"),
        },
        "model_base": fingerprint,
        "training_scope": {
            "required_license": required_license,
            "max_estimated_price_exclusive": max_estimated_price,
        },
        "date_split": {
            "train_end_exclusive": train_end,
            "validation_end_exclusive": validation_end,
        },
        "source_partition_rows": original_counts,
        "used_rows": {
            "train": len(train_rows),
            "validation": len(validation_rows),
            "final_train_validation": len(final_rows),
        },
        "limited_run": args.train_limit is not None
        or args.validation_limit is not None,
        "target_coordinate": target_coordinate,
        "targets": [
            "target_actual_floor_ratio",
            "target_valid_bid_ratio",
        ],
        "preprocessing": final_preprocessor.to_dict(),
        "selected_params": best_params,
        "selected_mmd_params": {
            "sigma_multiplier": sigma_multiplier,
            "n_random_features": n_random_features,
        },
        "tuning_params_file": (
            str(args.params_file.resolve()) if args.params_file is not None else None
        ),
        "mmd_bandwidth": {
            "tuning_train": {
                **tuning_bandwidth.to_dict(),
                "effective_sigma": tuning_bandwidth.sigma * sigma_multiplier,
            },
            "final_train_validation": {
                **final_bandwidth.to_dict(),
                "effective_sigma": final_bandwidth.sigma * sigma_multiplier,
            },
        },
        "final_threshold_repairs": threshold_repair_count(final_model),
        "validation_metrics": best_metrics,
        "tuning_results": tuning_results,
        "final_fit_seconds": final_fit_seconds,
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    save_model(args.artifact_dir / "model.pkl", final_model)
    save_json(args.artifact_dir / "metadata.json", metadata)
    print(f"Saved DRF artifact: {args.artifact_dir.resolve()}")
    print(f"Final fit: {final_fit_seconds:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
