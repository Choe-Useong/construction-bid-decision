from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import optuna
from optuna.trial import FrozenTrial, TrialState

from construction_bid.drf.criterion import (
    BandwidthEstimate,
    estimate_median_bandwidth,
    threshold_repair_count,
)
from construction_bid.drf.pipeline import (
    DEFAULT_MODEL_BASE,
    RAW_RATIO,
    TARGET_COORDINATES,
    TRAIN_END,
    VALIDATION_END,
    DRFPipelineError,
    DRFPreprocessor,
    ModelRows,
    load_model_rows,
    matrix_size_mib,
    model_base_fingerprint,
    sample_rows,
    save_json,
    split_model_rows,
)
from construction_bid.drf.training import fit_drf
from construction_bid.evaluation.optimize_bid import backtest_model
from construction_bid.experiments.config import (
    load_experiment_config,
    validate_search_space,
)


DEFAULT_OUTPUT_DIR = Path("artifacts") / "drf_tuning"
DEFAULT_SEARCH_SPACE: dict[str, dict[str, Any]] = {
    "min_samples_leaf": {"type": "int", "low": 20, "high": 250, "log": True},
    "alpha": {"type": "float", "low": 0.01, "high": 0.15, "log": True},
    "max_cutpoints": {
        "type": "categorical",
        "choices": [32, 64, 128, 256],
    },
    "subsample": {"type": "float", "low": 0.4, "high": 0.8, "step": 0.05},
    "honesty_fraction": {
        "type": "float",
        "low": 0.35,
        "high": 0.65,
        "step": 0.05,
    },
    "colsample": {"type": "float", "low": 0.4, "high": 1.0, "step": 0.1},
    "sigma_multiplier": {
        "type": "float",
        "low": 0.5,
        "high": 2.0,
        "log": True,
    },
    "n_random_features": {
        "type": "categorical",
        "choices": [64, 128, 256],
    },
    "license_min_count": {
        "type": "categorical",
        "choices": [50, 100, 200],
    },
}


@dataclass(frozen=True)
class PreparedFeatures:
    train: np.ndarray
    validation: np.ndarray
    feature_count: int


@dataclass(frozen=True)
class SearchFold:
    name: str
    train_rows: ModelRows
    validation_rows: ModelRows
    bandwidth: BandwidthEstimate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tune the two-response DRF with a resumable Optuna study."
    )
    parser.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--study-name", default="drf_company_scope")
    parser.add_argument("--required-license")
    parser.add_argument("--max-estimated-price", type=int)
    parser.add_argument("--train-end", default=TRAIN_END)
    parser.add_argument("--validation-end", default=VALIDATION_END)
    parser.add_argument(
        "--target-coordinate",
        choices=TARGET_COORDINATES,
        default=RAW_RATIO,
    )
    parser.add_argument(
        "--search-space-file",
        type=Path,
        help="Experiment config supplying tuning.search_space.",
    )
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--search-estimators", type=int, default=75)
    parser.add_argument("--confirm-top", type=int, default=3)
    parser.add_argument("--confirm-estimators", type=int, default=300)
    parser.add_argument("--confirm-seeds", type=int, default=3)
    parser.add_argument("--final-estimators", type=int, default=300)
    parser.add_argument("--bandwidth-pairs", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--timeout-seconds", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument(
        "--validation-method",
        choices=("holdout", "kfold"),
        default="holdout",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--shuffle",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--fold-random-state", type=int, default=42)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    positive_names = (
        "n_trials",
        "search_estimators",
        "confirm_top",
        "confirm_estimators",
        "confirm_seeds",
        "final_estimators",
        "bandwidth_pairs",
        "batch_size",
    )
    for name in positive_names:
        if getattr(args, name) <= 0:
            raise DRFPipelineError(f"{name.replace('_', '-')} must be positive")
    if args.timeout_seconds is not None and args.timeout_seconds <= 0:
        raise DRFPipelineError("timeout-seconds must be positive")
    if args.folds < 2:
        raise DRFPipelineError("folds must be at least 2")


def _kfold_indices(
    row_count: int,
    *,
    folds: int,
    shuffle: bool,
    random_state: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if folds < 2:
        raise DRFPipelineError("folds must be at least 2")
    if folds > row_count:
        raise DRFPipelineError("folds cannot exceed the tuning row count")
    indices = np.arange(row_count, dtype=np.int64)
    if shuffle:
        np.random.default_rng(random_state).shuffle(indices)
    fold_sizes = np.full(folds, row_count // folds, dtype=np.int64)
    fold_sizes[: row_count % folds] += 1
    result: list[tuple[np.ndarray, np.ndarray]] = []
    start = 0
    for fold_size in fold_sizes:
        stop = start + int(fold_size)
        validation = indices[start:stop]
        train = np.concatenate((indices[:start], indices[stop:]))
        result.append((train, validation))
        start = stop
    return result


def _aggregate_fold_metrics(metrics: list[dict[str, Any]]) -> dict[str, float | int]:
    if not metrics:
        raise DRFPipelineError("K-Fold search produced no metrics")
    rows = sum(int(item["rows"]) for item in metrics)
    if rows <= 0:
        raise DRFPipelineError("K-Fold search produced no validation rows")

    def weighted(name: str) -> float:
        return sum(float(item[name]) * int(item["rows"]) for item in metrics) / rows

    interval_hits = sum(int(item["interval_hits"]) for item in metrics)
    below_floor = sum(int(item["below_floor"]) for item in metrics)
    above_competitor = sum(int(item["above_competitor"]) for item in metrics)
    return {
        "rows": rows,
        "interval_hits": interval_hits,
        "below_floor": below_floor,
        "above_competitor": above_competitor,
        "interval_hit_rate": interval_hits / rows,
        "below_floor_rate": below_floor / rows,
        "above_competitor_rate": above_competitor / rows,
        "brier_score": weighted("brier_score"),
        "mean_predicted_score": weighted("mean_predicted_score"),
        "mean_recommended_ratio": weighted("mean_recommended_ratio"),
        "mean_floor_margin_bps": weighted("mean_floor_margin_bps"),
        "mean_competitor_margin_bps": weighted("mean_competitor_margin_bps"),
    }


def _suggest_parameters(
    trial: optuna.Trial,
    search_space: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for name, spec in search_space.items():
        kind = spec["type"]
        if kind == "categorical":
            values[name] = trial.suggest_categorical(name, spec["choices"])
        elif kind == "int":
            values[name] = trial.suggest_int(
                name,
                int(spec["low"]),
                int(spec["high"]),
                step=int(spec.get("step", 1)),
                log=bool(spec.get("log", False)),
            )
        else:
            values[name] = trial.suggest_float(
                name,
                float(spec["low"]),
                float(spec["high"]),
                step=(float(spec["step"]) if "step" in spec else None),
                log=bool(spec.get("log", False)),
            )
    return values


def _model_params(
    values: dict[str, Any],
    *,
    n_estimators: int,
    random_state: int,
) -> dict[str, Any]:
    return {
        "n_estimators": n_estimators,
        "subsample": float(values["subsample"]),
        "bootstrap": False,
        "min_samples_leaf": int(values["min_samples_leaf"]),
        "alpha": float(values["alpha"]),
        "honesty_fraction": float(values["honesty_fraction"]),
        "colsample": float(values["colsample"]),
        "max_cutpoints": int(values["max_cutpoints"]),
        "random_state": random_state,
    }


def _honest_folds_are_feasible(
    row_count: int,
    *,
    subsample: float,
    honesty_fraction: float,
    min_samples_leaf: int,
) -> bool:
    sampled = min(max(math.ceil(subsample * row_count), 1), row_count)
    split_size = min(max(round(honesty_fraction * sampled), 1), sampled - 1)
    leaf_size = sampled - split_size
    return min(split_size, leaf_size) >= min_samples_leaf


def _storage_url(path: Path) -> str:
    return f"sqlite:///{path.resolve().as_posix()}"


def _top_unique_trials(study: optuna.Study, maximum: int) -> list[FrozenTrial]:
    completed = [
        trial
        for trial in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if trial.value is not None
    ]
    completed.sort(
        key=lambda trial: (
            float(trial.value),
            -float(trial.user_attrs.get("below_floor_rate", 1.0)),
            -float(trial.user_attrs.get("brier_score", 1.0)),
        ),
        reverse=True,
    )
    selected: list[FrozenTrial] = []
    seen: set[tuple[tuple[str, Any], ...]] = set()
    for trial in completed:
        key = tuple(sorted(trial.params.items()))
        if key in seen:
            continue
        seen.add(key)
        selected.append(trial)
        if len(selected) >= maximum:
            break
    return selected


def main() -> int:
    args = build_parser().parse_args()
    _validate_args(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    search_space = (
        load_experiment_config(args.search_space_file)["tuning"]["search_space"]
        if args.search_space_file is not None
        else DEFAULT_SEARCH_SPACE
    )
    search_space = validate_search_space(search_space)

    rows = load_model_rows(
        args.model_base,
        required_license=args.required_license,
        max_estimated_price=args.max_estimated_price,
    )
    splits = split_model_rows(
        rows,
        train_end=args.train_end,
        validation_end=args.validation_end,
    )
    train_rows = sample_rows(splits.train, args.train_limit, args.random_state)
    validation_rows = sample_rows(
        splits.validation,
        args.validation_limit,
        args.random_state + 1,
    )
    train_targets = train_rows.targets(args.target_coordinate)
    validation_targets = validation_rows.targets()
    validation_basis = validation_rows.columns["bssamt"]
    validation_floor_min = validation_rows.columns["possible_floor_min_ratio"]
    validation_floor_max = validation_rows.columns["possible_floor_max_ratio"]
    bandwidth = estimate_median_bandwidth(
        train_targets,
        max_pairs=args.bandwidth_pairs,
        random_state=args.random_state,
    )
    print(
        f"Rows: train={len(train_rows):,}, validation={len(validation_rows):,}, "
        f"untouched_test={len(splits.test):,}"
    )
    print(
        f"Base MMD bandwidth: sigma={bandwidth.sigma:.12g}, "
        f"pairs={bandwidth.evaluated_pairs:,}/{bandwidth.total_pairs:,}"
    )

    if args.validation_method == "holdout":
        search_folds = [
            SearchFold(
                name="holdout",
                train_rows=train_rows,
                validation_rows=validation_rows,
                bandwidth=bandwidth,
            )
        ]
    else:
        search_folds = []
        indices = _kfold_indices(
            len(train_rows),
            folds=args.folds,
            shuffle=args.shuffle,
            random_state=args.fold_random_state,
        )
        for fold_index, (fit_indices, score_indices) in enumerate(indices, start=1):
            fold_train = train_rows.subset(fit_indices)
            fold_validation = train_rows.subset(score_indices)
            fold_bandwidth = estimate_median_bandwidth(
                fold_train.targets(args.target_coordinate),
                max_pairs=args.bandwidth_pairs,
                random_state=args.random_state + fold_index,
            )
            search_folds.append(
                SearchFold(
                    name=f"fold_{fold_index}",
                    train_rows=fold_train,
                    validation_rows=fold_validation,
                    bandwidth=fold_bandwidth,
                )
            )
            print(
                f"K-Fold {fold_index}/{args.folds}: "
                f"train={len(fold_train):,}, validation={len(fold_validation):,}, "
                f"sigma={fold_bandwidth.sigma:.12g}"
            )

    feature_cache: dict[int, PreparedFeatures] = {}
    search_feature_cache: dict[tuple[int, str], PreparedFeatures] = {}

    def prepared_features(license_min_count: int) -> PreparedFeatures:
        cached = feature_cache.get(license_min_count)
        if cached is not None:
            return cached
        preprocessor = DRFPreprocessor(license_min_count=license_min_count)
        train_features = preprocessor.fit_transform(train_rows)
        validation_features = preprocessor.transform(validation_rows)
        cached = PreparedFeatures(
            train=train_features,
            validation=validation_features,
            feature_count=train_features.shape[1],
        )
        feature_cache[license_min_count] = cached
        print(
            f"Prepared license_min_count={license_min_count}: "
            f"features={cached.feature_count}, "
            f"train_matrix={matrix_size_mib(cached.train):.2f} MiB"
        )
        return cached

    def search_features(
        license_min_count: int,
        fold: SearchFold,
    ) -> PreparedFeatures:
        key = (license_min_count, fold.name)
        cached = search_feature_cache.get(key)
        if cached is not None:
            return cached
        preprocessor = DRFPreprocessor(license_min_count=license_min_count)
        train_features = preprocessor.fit_transform(fold.train_rows)
        validation_features = preprocessor.transform(fold.validation_rows)
        cached = PreparedFeatures(
            train=train_features,
            validation=validation_features,
            feature_count=train_features.shape[1],
        )
        search_feature_cache[key] = cached
        print(
            f"Prepared {fold.name} license_min_count={license_min_count}: "
            f"features={cached.feature_count}, "
            f"train_matrix={matrix_size_mib(cached.train):.2f} MiB"
        )
        return cached

    fingerprint = model_base_fingerprint(args.model_base)
    context = {
        "model_base_sha256": fingerprint["sha256"],
        "required_license": args.required_license,
        "max_estimated_price_exclusive": args.max_estimated_price,
        "train_end_exclusive": args.train_end,
        "validation_end_exclusive": args.validation_end,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_limit": args.train_limit,
        "validation_limit": args.validation_limit,
        "random_state": args.random_state,
        "search_estimators": args.search_estimators,
        "bandwidth_pairs": args.bandwidth_pairs,
        "bandwidth_sigma": bandwidth.sigma,
        "target_coordinate": args.target_coordinate,
        "validation_method": args.validation_method,
        "folds": args.folds,
        "shuffle": args.shuffle,
        "fold_random_state": args.fold_random_state,
        "search_fold_bandwidth_sigmas": [
            fold.bandwidth.sigma for fold in search_folds
        ],
        "limited_run": args.train_limit is not None
        or args.validation_limit is not None,
        "search_space": search_space,
    }
    storage_path = args.output_dir / "study.sqlite3"
    sampler = optuna.samplers.TPESampler(
        seed=args.random_state,
        n_startup_trials=min(10, max(5, args.n_trials // 3)),
    )
    study = optuna.create_study(
        study_name=args.study_name,
        storage=_storage_url(storage_path),
        sampler=sampler,
        direction="maximize",
        load_if_exists=True,
    )
    saved_context = study.user_attrs.get("context")
    if saved_context is not None:
        compatible_context = dict(saved_context)
        compatible_context.setdefault("target_coordinate", RAW_RATIO)
        compatible_context.setdefault("validation_method", "holdout")
        compatible_context.setdefault("folds", 5)
        compatible_context.setdefault("shuffle", True)
        compatible_context.setdefault("fold_random_state", 42)
        compatible_context.setdefault(
            "search_fold_bandwidth_sigmas",
            [compatible_context["bandwidth_sigma"]],
        )
        if compatible_context != context:
            raise DRFPipelineError(
                "Existing Optuna study uses different data or scope; "
                "choose a new --study-name or --output-dir"
            )
    study.set_user_attr("context", context)
    objective_name = (
        "validation_interval_hit_rate"
        if args.validation_method == "holdout"
        else "kfold_interval_hit_rate"
    )
    study.set_user_attr("objective", objective_name)

    def objective(trial: optuna.Trial) -> float:
        values = _suggest_parameters(trial, search_space)
        if any(
            not _honest_folds_are_feasible(
                len(fold.train_rows),
                subsample=float(values["subsample"]),
                honesty_fraction=float(values["honesty_fraction"]),
                min_samples_leaf=int(values["min_samples_leaf"]),
            )
            for fold in search_folds
        ):
            raise optuna.TrialPruned("honest folds are smaller than the leaf floor")
        fold_metrics: list[dict[str, Any]] = []
        fit_seconds = 0.0
        repairs = 0
        feature_counts: list[int] = []
        for fold_index, fold in enumerate(search_folds):
            prepared = search_features(int(values["license_min_count"]), fold)
            params = _model_params(
                values,
                n_estimators=args.search_estimators,
                random_state=args.random_state + fold_index,
            )
            model, fold_fit_seconds = fit_drf(
                params,
                prepared.train,
                fold.train_rows.targets(args.target_coordinate),
                sigma=fold.bandwidth.sigma * float(values["sigma_multiplier"]),
                n_random_features=int(values["n_random_features"]),
            )
            fold_metrics.append(
                backtest_model(
                    model,
                    prepared.validation,
                    fold.validation_rows.targets(),
                    fold.validation_rows.columns["bssamt"],
                    batch_size=args.batch_size,
                    target_coordinate=args.target_coordinate,
                    possible_floor_min_ratios=fold.validation_rows.columns[
                        "possible_floor_min_ratio"
                    ],
                    possible_floor_max_ratios=fold.validation_rows.columns[
                        "possible_floor_max_ratio"
                    ],
                )
            )
            fit_seconds += fold_fit_seconds
            repairs += threshold_repair_count(model)
            feature_counts.append(prepared.feature_count)
        metrics = _aggregate_fold_metrics(fold_metrics)
        trial.set_user_attr("below_floor_rate", metrics["below_floor_rate"])
        trial.set_user_attr(
            "above_competitor_rate", metrics["above_competitor_rate"]
        )
        trial.set_user_attr("brier_score", metrics["brier_score"])
        trial.set_user_attr("fit_seconds", fit_seconds)
        trial.set_user_attr("threshold_repairs", repairs)
        trial.set_user_attr("feature_count", max(feature_counts))
        trial.set_user_attr(
            "fold_interval_hit_rates",
            [item["interval_hit_rate"] for item in fold_metrics],
        )
        return float(metrics["interval_hit_rate"])

    completed_before = len(
        study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    )
    remaining = max(0, args.n_trials - completed_before)
    print(
        f"Optuna study={args.study_name!r}: complete={completed_before}, "
        f"target={args.n_trials}, remaining={remaining}"
    )
    if remaining:
        study.optimize(
            objective,
            n_trials=remaining,
            timeout=args.timeout_seconds,
            gc_after_trial=True,
        )

    completed_now = len(
        study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    )
    output = args.output_dir / "best_params.json"
    if output.is_file():
        with output.open("r", encoding="utf-8") as handle:
            cached_result = json.load(handle)
        cached_search = cached_result.get("search", {})
        cache_matches = (
            cached_result.get("study_name") == args.study_name
            and cached_result.get("model_base", {}).get("sha256")
            == fingerprint["sha256"]
            and cached_result.get("training_scope")
            == {
                "required_license": args.required_license,
                "max_estimated_price_exclusive": args.max_estimated_price,
            }
            and cached_result.get("date_split")
            == {
                "train_end_exclusive": args.train_end,
                "validation_end_exclusive": args.validation_end,
            }
            and cached_result.get("target_coordinate", RAW_RATIO)
            == args.target_coordinate
            and cached_search.get("completed_trials") == completed_now
            and cached_search.get("search_estimators") == args.search_estimators
            and cached_search.get("confirm_top") == args.confirm_top
            and cached_search.get("confirm_estimators") == args.confirm_estimators
            and cached_search.get("confirm_seeds") == args.confirm_seeds
            and cached_search.get("final_estimators") == args.final_estimators
            and cached_search.get("random_state") == args.random_state
            and cached_search.get("bandwidth_pairs") == args.bandwidth_pairs
            and cached_search.get("validation_method", "holdout")
            == args.validation_method
            and cached_search.get("folds", 5) == args.folds
            and cached_search.get("shuffle", True) == args.shuffle
            and cached_search.get("fold_random_state", 42)
            == args.fold_random_state
            and cached_search.get("search_space") == search_space
        )
        if cache_matches:
            print(f"Reusing confirmed parameters: {output.resolve()}")
            return 0

    finalists = _top_unique_trials(study, args.confirm_top)
    if not finalists:
        raise DRFPipelineError("Optuna study has no completed trials")

    confirmation: list[dict[str, Any]] = []
    best_rank: tuple[float, float, float] | None = None
    selected_trial: FrozenTrial | None = None
    for position, trial in enumerate(finalists, start=1):
        values = dict(trial.params)
        prepared = prepared_features(int(values["license_min_count"]))
        seed_results: list[dict[str, Any]] = []
        print(
            f"Confirm {position}/{len(finalists)}: trial={trial.number}, "
            f"validation_hit={float(trial.value):.6f}"
        )
        for seed_offset in range(args.confirm_seeds):
            seed = args.random_state + seed_offset
            params = _model_params(
                values,
                n_estimators=args.confirm_estimators,
                random_state=seed,
            )
            model, fit_seconds = fit_drf(
                params,
                prepared.train,
                train_targets,
                sigma=bandwidth.sigma * float(values["sigma_multiplier"]),
                n_random_features=int(values["n_random_features"]),
            )
            metrics = backtest_model(
                model,
                prepared.validation,
                validation_targets,
                validation_basis,
                batch_size=args.batch_size,
                target_coordinate=args.target_coordinate,
                possible_floor_min_ratios=validation_floor_min,
                possible_floor_max_ratios=validation_floor_max,
            )
            seed_results.append(
                {
                    "random_state": seed,
                    "fit_seconds": fit_seconds,
                    "threshold_repairs": threshold_repair_count(model),
                    "metrics": metrics,
                }
            )
            print(
                f"  seed={seed}: hit={metrics['interval_hit_rate']:.6f}, "
                f"below={metrics['below_floor_rate']:.6f}, "
                f"brier={metrics['brier_score']:.6f}"
            )
        mean_hit = mean(
            result["metrics"]["interval_hit_rate"] for result in seed_results
        )
        mean_below = mean(
            result["metrics"]["below_floor_rate"] for result in seed_results
        )
        mean_brier = mean(
            result["metrics"]["brier_score"] for result in seed_results
        )
        rank = (mean_hit, -mean_below, -mean_brier)
        confirmation.append(
            {
                "trial_number": trial.number,
                "search_value": trial.value,
                "params": values,
                "mean_interval_hit_rate": mean_hit,
                "mean_below_floor_rate": mean_below,
                "mean_brier_score": mean_brier,
                "seed_results": seed_results,
            }
        )
        if best_rank is None or rank > best_rank:
            best_rank = rank
            selected_trial = trial

    assert selected_trial is not None
    selected = dict(selected_trial.params)
    final_model_params = _model_params(
        selected,
        n_estimators=args.final_estimators,
        random_state=args.random_state,
    )
    result = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_name": args.study_name,
        "storage": str(storage_path.resolve()),
        "objective": objective_name,
        "target_coordinate": args.target_coordinate,
        "model_base": fingerprint,
        "training_scope": {
            "required_license": args.required_license,
            "max_estimated_price_exclusive": args.max_estimated_price,
        },
        "date_split": {
            "train_end_exclusive": args.train_end,
            "validation_end_exclusive": args.validation_end,
        },
        "search": {
            "target_trials": args.n_trials,
            "completed_trials": completed_now,
            "search_estimators": args.search_estimators,
            "confirm_top": args.confirm_top,
            "confirm_estimators": args.confirm_estimators,
            "confirm_seeds": args.confirm_seeds,
            "final_estimators": args.final_estimators,
            "random_state": args.random_state,
            "bandwidth_pairs": args.bandwidth_pairs,
            "validation_method": args.validation_method,
            "folds": args.folds,
            "shuffle": args.shuffle,
            "fold_random_state": args.fold_random_state,
            "limited_run": context["limited_run"],
            "search_space": search_space,
        },
        "selected_trial_number": selected_trial.number,
        "parameters": {
            "model": final_model_params,
            "mmd": {
                "sigma_multiplier": float(selected["sigma_multiplier"]),
                "n_random_features": int(selected["n_random_features"]),
            },
            "preprocessing": {
                "license_min_count": int(selected["license_min_count"]),
            },
        },
        "base_bandwidth": bandwidth.to_dict(),
        "search_fold_bandwidths": [
            {
                "name": fold.name,
                **fold.bandwidth.to_dict(),
            }
            for fold in search_folds
        ],
        "confirmation": confirmation,
    }
    save_json(output, result)
    print(f"Selected trial: {selected_trial.number}")
    print(f"Saved best parameters: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
