from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import catboost
import numpy as np
import optuna
from catboost import CatBoostRegressor, Pool

from construction_bid.bid_mc.pipeline import (
    inverse_cdf_from_quantiles,
    monotonize_quantile_predictions,
    select_max_coverage_bid,
)
from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import (
    bootstrap_strategy_metrics,
    write_records_parquet,
)
from construction_bid.evaluation.validate_c_distribution import expanding_time_folds
from construction_bid.experiments.run_conditional_gap_cdf import (
    FloorScenarios,
    _baseline_amounts,
    _evaluate_amounts,
    _records,
    theoretical_floor_scenarios,
)
from construction_bid.experiments.run_linear_cdf_baseline import (
    build_feature_matrix,
    load_rows,
    multi_quantile_pinball_loss,
    paired_hit_bootstrap,
    theoretical_floor_distribution,
    time_partitions,
)


DEFAULT_CONFIG = (
    Path("configs") / "experiments" / "ironcon_under400m_catboost_gap.json"
)


@dataclass(frozen=True)
class CatBoostGapBundle:
    model: CatBoostRegressor
    quantiles: tuple[float, ...]
    feature_names: tuple[str, ...]
    categorical_indices: tuple[int, ...]


@dataclass(frozen=True)
class CandidateResult:
    trial_number: int
    params: dict[str, Any]
    distribution_metrics: dict[str, Any]
    decision_metrics: dict[str, Any]
    outcomes: tuple[str, ...]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit a CatBoost MultiQuantile model for G=C-F conditional on each "
            "theoretical F scenario, then select the exact integer bid maximizing "
            "simulated interval coverage."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Use model.default_params without running Optuna.",
    )
    return parser


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DRFPipelineError(f"{name} must be an object")
    return value


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DRFPipelineError(f"{name} must be a positive integer")
    return value


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise DRFPipelineError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise DRFPipelineError(f"{name} must be finite")
    return result


def load_config(path: Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise DRFPipelineError(f"CatBoost gap config not found: {config_path}")
    try:
        values = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DRFPipelineError(f"Could not read CatBoost gap config: {exc}") from exc
    return validate_config(values)


def validate_config(values: dict[str, Any]) -> dict[str, Any]:
    if values.get("schema_version") != 1:
        raise DRFPipelineError("Unsupported CatBoost gap config schema")
    for name in ("data", "scope", "model", "tuning", "backtest", "output"):
        _require_mapping(values.get(name), name)

    data = values["data"]
    scope = values["scope"]
    model = values["model"]
    tuning = values["tuning"]
    backtest = values["backtest"]
    output = values["output"]
    if not isinstance(data.get("model_base"), str) or not data["model_base"].strip():
        raise DRFPipelineError("data.model_base must be a path string")
    try:
        train_end = np.datetime64(data["train_end_exclusive"])
        validation_end = np.datetime64(data["validation_end_exclusive"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DRFPipelineError("split dates must use YYYY-MM-DD") from exc
    if train_end >= validation_end:
        raise DRFPipelineError("train end must precede validation end")
    if scope.get("required_license") is not None and not str(
        scope["required_license"]
    ).strip():
        raise DRFPipelineError("scope.required_license must be non-blank or null")
    max_price = scope.get("max_estimated_price_exclusive")
    if max_price is not None:
        _positive_int(max_price, "scope.max_estimated_price_exclusive")
    tolerance = _finite_float(
        scope.get("reserve_range_tolerance_pct"),
        "scope.reserve_range_tolerance_pct",
    )
    if not 0.0 <= tolerance <= 0.1:
        raise DRFPipelineError("reserve range tolerance must be between 0 and 0.1")

    if model.get("type") != "catboost_multi_quantile_gap":
        raise DRFPipelineError(
            "model.type must be 'catboost_multi_quantile_gap'"
        )
    quantiles = model.get("quantiles")
    if (
        not isinstance(quantiles, list)
        or len(quantiles) < 3
        or any(isinstance(item, bool) or not isinstance(item, int | float) for item in quantiles)
    ):
        raise DRFPipelineError("model.quantiles must contain at least three numbers")
    normalized = tuple(float(item) for item in quantiles)
    if any(not 0.0 < item < 1.0 for item in normalized) or any(
        right <= left for left, right in zip(normalized, normalized[1:])
    ):
        raise DRFPipelineError(
            "model.quantiles must be strictly increasing values in (0, 1)"
        )
    _validate_model_params(
        _require_mapping(model.get("default_params"), "model.default_params")
    )
    _positive_int(model.get("feature_floor_samples"), "model.feature_floor_samples")
    if not isinstance(model.get("random_state"), int) or isinstance(
        model.get("random_state"), bool
    ):
        raise DRFPipelineError("model.random_state must be an integer")

    if not isinstance(tuning.get("enabled"), bool):
        raise DRFPipelineError("tuning.enabled must be a boolean")
    for name in ("trials", "folds", "confirm_top", "confirm_samples"):
        _positive_int(tuning.get(name), f"tuning.{name}")
    if tuning["folds"] < 2:
        raise DRFPipelineError("tuning.folds must be at least two")
    initial_fraction = _finite_float(
        tuning.get("initial_fraction"), "tuning.initial_fraction"
    )
    if not 0.0 < initial_fraction < 1.0:
        raise DRFPipelineError("tuning.initial_fraction must lie in (0, 1)")
    _validate_search_space(
        _require_mapping(tuning.get("search_space"), "tuning.search_space")
    )

    for name in ("decision_samples", "decision_chunk_notices", "bootstrap_resamples"):
        _positive_int(backtest.get(name), f"backtest.{name}")
    baseline = _finite_float(backtest.get("baseline_position"), "baseline_position")
    if not 0.0 <= baseline <= 1.0:
        raise DRFPipelineError("backtest.baseline_position must lie in [0, 1]")
    if not isinstance(output.get("artifact_root"), str) or not output[
        "artifact_root"
    ].strip():
        raise DRFPipelineError("output.artifact_root must be a path string")
    return values


def _validate_model_params(params: Mapping[str, Any]) -> None:
    expected = {
        "iterations",
        "depth",
        "learning_rate",
        "l2_leaf_reg",
        "random_strength",
        "bagging_temperature",
        "border_count",
        "rsm",
    }
    if set(params) != expected:
        missing = sorted(expected - set(params))
        extra = sorted(set(params) - expected)
        raise DRFPipelineError(
            f"model parameters differ: missing={missing}, extra={extra}"
        )
    for name in ("iterations", "depth", "border_count"):
        _positive_int(params[name], f"model.default_params.{name}")
    learning_rate = _finite_float(params["learning_rate"], "learning_rate")
    if not 0.0 < learning_rate < 1.0:
        raise DRFPipelineError("learning_rate must lie in (0, 1)")
    for name in ("l2_leaf_reg", "random_strength", "bagging_temperature"):
        if _finite_float(params[name], name) < 0.0:
            raise DRFPipelineError(f"{name} must be non-negative")
    rsm = _finite_float(params["rsm"], "rsm")
    if not 0.0 < rsm <= 1.0:
        raise DRFPipelineError("rsm must lie in (0, 1]")


def _validate_search_space(search_space: Mapping[str, Any]) -> None:
    expected = {
        "iterations",
        "depth",
        "learning_rate",
        "l2_leaf_reg",
        "random_strength",
        "bagging_temperature",
        "border_count",
        "rsm",
    }
    if set(search_space) != expected:
        raise DRFPipelineError(
            "tuning.search_space must define exactly: " + ", ".join(sorted(expected))
        )
    for name, raw_spec in search_space.items():
        spec = _require_mapping(raw_spec, f"tuning.search_space.{name}")
        kind = spec.get("type")
        if kind == "categorical":
            if not isinstance(spec.get("choices"), list) or not spec["choices"]:
                raise DRFPipelineError(f"search choices are missing for {name}")
            continue
        if kind not in {"int", "float"}:
            raise DRFPipelineError(f"unsupported search type for {name}: {kind}")
        low = spec.get("low")
        high = spec.get("high")
        if (
            isinstance(low, bool)
            or isinstance(high, bool)
            or not isinstance(low, int | float)
            or not isinstance(high, int | float)
            or low >= high
        ):
            raise DRFPipelineError(f"invalid search bounds for {name}")
        if kind == "int" and (not isinstance(low, int) or not isinstance(high, int)):
            raise DRFPipelineError(f"integer search bounds required for {name}")
        if spec.get("log") and "step" in spec:
            raise DRFPipelineError(f"{name} cannot combine log and step")


def _suggest(trial: optuna.Trial, name: str, spec: Mapping[str, Any]) -> Any:
    kind = spec["type"]
    if kind == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    if kind == "int":
        return trial.suggest_int(
            name,
            int(spec["low"]),
            int(spec["high"]),
            step=int(spec.get("step", 1)),
            log=bool(spec.get("log", False)),
        )
    return trial.suggest_float(
        name,
        float(spec["low"]),
        float(spec["high"]),
        step=None if "step" not in spec else float(spec["step"]),
        log=bool(spec.get("log", False)),
    )


def build_conditional_features(
    base_features: np.ndarray,
    floor_positions: np.ndarray,
) -> np.ndarray:
    base = np.asarray(base_features, dtype=object)
    floors = np.asarray(floor_positions, dtype=np.float64)
    if base.ndim != 2 or floors.shape != (len(base),):
        raise ValueError("conditional feature inputs have incompatible shapes")
    if not np.isfinite(floors).all():
        raise ValueError("floor positions must be finite")
    return np.column_stack([base, floors]).astype(object)


def fit_gap_model(
    base_features: np.ndarray,
    floor_positions: np.ndarray,
    targets: np.ndarray,
    *,
    feature_names: Sequence[str],
    categorical_indices: Sequence[int],
    quantiles: Sequence[float],
    params: Mapping[str, Any],
    random_state: int,
) -> CatBoostGapBundle:
    _validate_model_params(params)
    target_values = np.asarray(targets, dtype=np.float64)
    if target_values.ndim != 1 or len(target_values) != len(base_features):
        raise ValueError("gap target shape differs from feature rows")
    if not np.isfinite(target_values).all() or np.any(target_values < -1e-8):
        raise DRFPipelineError("gap targets must be finite and non-negative")
    features = build_conditional_features(base_features, floor_positions)
    names = (*tuple(feature_names), "scenario_floor_position")
    categories = tuple(int(value) for value in categorical_indices)
    loss = "MultiQuantile:alpha=" + ",".join(
        f"{float(value):g}" for value in quantiles
    )
    model = CatBoostRegressor(
        loss_function=loss,
        iterations=int(params["iterations"]),
        depth=int(params["depth"]),
        learning_rate=float(params["learning_rate"]),
        l2_leaf_reg=float(params["l2_leaf_reg"]),
        random_strength=float(params["random_strength"]),
        bagging_temperature=float(params["bagging_temperature"]),
        border_count=int(params["border_count"]),
        rsm=float(params["rsm"]),
        random_seed=int(random_state),
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )
    pool = Pool(
        features,
        np.maximum(target_values, 0.0),
        cat_features=list(categories),
        feature_names=list(names),
    )
    model.fit(pool)
    return CatBoostGapBundle(
        model=model,
        quantiles=tuple(float(value) for value in quantiles),
        feature_names=names,
        categorical_indices=categories,
    )


def predict_gap_quantiles(
    bundle: CatBoostGapBundle,
    base_features: np.ndarray,
    floor_positions: np.ndarray,
) -> np.ndarray:
    features = build_conditional_features(base_features, floor_positions)
    predictions = np.asarray(
        bundle.model.predict(
            Pool(
                features,
                cat_features=list(bundle.categorical_indices),
                feature_names=list(bundle.feature_names),
            )
        ),
        dtype=np.float64,
    )
    if predictions.ndim == 1:
        predictions = predictions[:, None]
    if predictions.shape != (len(features), len(bundle.quantiles)):
        raise DRFPipelineError("CatBoost returned an unexpected quantile shape")
    return np.maximum(monotonize_quantile_predictions(predictions), 0.0)


def gap_distribution_metrics(
    bundle: CatBoostGapBundle,
    base_features: np.ndarray,
    floor_positions: np.ndarray,
    actual_gaps: np.ndarray,
) -> dict[str, Any]:
    predictions = predict_gap_quantiles(bundle, base_features, floor_positions)
    actual = np.asarray(actual_gaps, dtype=np.float64)
    levels = np.asarray(bundle.quantiles, dtype=np.float64)
    coverage = np.mean(actual[:, None] <= predictions, axis=0)
    median_index = int(np.argmin(np.abs(levels - 0.5)))
    median = predictions[:, median_index]
    correlation = None
    if len(actual) > 1 and np.std(actual) > 0.0 and np.std(median) > 0.0:
        correlation = float(np.corrcoef(actual, median)[0, 1])
    return {
        "rows": int(len(actual)),
        "multi_quantile_pinball_loss": multi_quantile_pinball_loss(
            actual, predictions, levels
        ),
        "quantile_mean_absolute_calibration_error": float(
            np.mean(np.abs(coverage - levels))
        ),
        "median_mae": float(np.mean(np.abs(actual - median))),
        "median_prediction_std": float(np.std(median)),
        "median_actual_correlation": correlation,
        "coverage": {
            f"q{int(round(level * 1000)):03d}": float(value)
            for level, value in zip(levels, coverage, strict=True)
        },
    }


def recommend_partition(
    bundle: CatBoostGapBundle,
    base_features: np.ndarray,
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
    scenarios: FloorScenarios,
    *,
    chunk_notices: int,
    random_state: int,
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
        repeated_base = np.repeat(base_features[chunk_indices], sample_count, axis=0)
        flat_floors = chunk_floors.reshape(-1)
        predicted_gaps = predict_gap_quantiles(
            bundle, repeated_base, flat_floors
        )
        sampled_gaps = inverse_cdf_from_quantiles(
            bundle.quantiles,
            predicted_gaps,
            generator.random(len(predicted_gaps)),
            lower_anchor=0.0,
        ).reshape(stop - start, sample_count)
        competitor_positions = chunk_floors + sampled_gaps
        for local, row_index_value in enumerate(chunk_indices):
            row_index = int(row_index_value)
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


def _tune_distribution(
    rows: dict[str, np.ndarray],
    base_features: np.ndarray,
    feature_names: tuple[str, ...],
    categorical_indices: tuple[int, ...],
    actual_floor_position: np.ndarray,
    actual_gap: np.ndarray,
    train_indices: np.ndarray,
    config: dict[str, Any],
    artifact_dir: Path,
    *,
    smoke_test: bool,
) -> tuple[list[optuna.trial.FrozenTrial], dict[str, Any]]:
    model = config["model"]
    tuning = config["tuning"]
    quantiles = tuple(float(value) for value in model["quantiles"])
    levels = np.asarray(quantiles, dtype=np.float64)
    trials = min(int(tuning["trials"]), 1) if smoke_test else int(tuning["trials"])
    fold_count = 2 if smoke_test else int(tuning["folds"])
    folds = expanding_time_folds(
        rows["opening_date"],
        train_indices,
        folds=fold_count,
        initial_fraction=float(tuning["initial_fraction"]),
    )
    database = (artifact_dir / "optuna.db").resolve().as_posix()
    study = optuna.create_study(
        study_name="catboost_gap_distribution_v1",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=int(model["random_state"])),
        storage=f"sqlite:///{database}",
        load_if_exists=False,
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            name: _suggest(trial, name, spec)
            for name, spec in tuning["search_space"].items()
        }
        if smoke_test:
            params["iterations"] = min(int(params["iterations"]), 24)
            params["depth"] = min(int(params["depth"]), 6)
        fold_reports: list[dict[str, Any]] = []
        for fold_number, (fold_train, fold_validation) in enumerate(folds, 1):
            bundle = fit_gap_model(
                base_features[fold_train],
                actual_floor_position[fold_train],
                actual_gap[fold_train],
                feature_names=feature_names,
                categorical_indices=categorical_indices,
                quantiles=quantiles,
                params=params,
                random_state=int(model["random_state"]) + fold_number,
            )
            predictions = predict_gap_quantiles(
                bundle,
                base_features[fold_validation],
                actual_floor_position[fold_validation],
            )
            pinball = multi_quantile_pinball_loss(
                actual_gap[fold_validation], predictions, levels
            )
            coverage = np.mean(
                actual_gap[fold_validation, None] <= predictions, axis=0
            )
            calibration = float(np.mean(np.abs(coverage - levels)))
            fold_reports.append(
                {
                    "fold": fold_number,
                    "train_rows": int(len(fold_train)),
                    "validation_rows": int(len(fold_validation)),
                    "pinball_loss": pinball,
                    "calibration_error": calibration,
                }
            )
        mean_pinball = float(np.mean([item["pinball_loss"] for item in fold_reports]))
        mean_calibration = float(
            np.mean([item["calibration_error"] for item in fold_reports])
        )
        pinball_std = float(np.std([item["pinball_loss"] for item in fold_reports]))
        score = mean_pinball + 0.01 * mean_calibration + 0.01 * pinball_std
        trial.set_user_attr("mean_pinball_loss", mean_pinball)
        trial.set_user_attr("mean_calibration_error", mean_calibration)
        trial.set_user_attr("fold_pinball_std", pinball_std)
        trial.set_user_attr("folds", fold_reports)
        return score

    study.optimize(objective, n_trials=trials, show_progress_bar=not smoke_test)
    completed = sorted(
        (
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE
        ),
        key=lambda trial: float(trial.value),
    )
    if not completed:
        raise DRFPipelineError("Optuna completed no CatBoost gap trials")
    report = {
        "study_name": study.study_name,
        "storage": str(artifact_dir / "optuna.db"),
        "objective": "mean_pinball + 0.01*calibration + 0.01*fold_pinball_std",
        "fold_method": "expanding_time",
        "folds": fold_count,
        "completed_trials": len(completed),
        "best_trial_number": int(completed[0].number),
        "best_score": float(completed[0].value),
        "best_params": dict(completed[0].params),
        "best_metrics": dict(completed[0].user_attrs),
    }
    save_json(artifact_dir / "tuning_report.json", report)
    return completed, report


def _confirm_candidates(
    trials: Sequence[optuna.trial.FrozenTrial],
    rows: dict[str, np.ndarray],
    base_features: np.ndarray,
    feature_names: tuple[str, ...],
    categorical_indices: tuple[int, ...],
    actual_floor_position: np.ndarray,
    actual_gap: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    config: dict[str, Any],
    *,
    smoke_test: bool,
) -> tuple[dict[str, Any], CandidateResult, CatBoostGapBundle]:
    model = config["model"]
    tuning = config["tuning"]
    backtest = config["backtest"]
    quantiles = tuple(float(value) for value in model["quantiles"])
    confirm_top = min(int(tuning["confirm_top"]), len(trials))
    confirm_samples = 128 if smoke_test else int(tuning["confirm_samples"])
    scenarios = theoretical_floor_scenarios(
        rows,
        validation_indices,
        samples=confirm_samples,
        seed=int(model["random_state"]) + 1000,
    )
    candidates: list[tuple[CandidateResult, CatBoostGapBundle]] = []
    for rank, trial in enumerate(trials[:confirm_top], 1):
        params = dict(trial.params)
        if smoke_test:
            params["iterations"] = min(int(params["iterations"]), 24)
            params["depth"] = min(int(params["depth"]), 6)
        print(f"[confirm {rank}/{confirm_top}] trial={trial.number}, params={params}")
        bundle = fit_gap_model(
            base_features[train_indices],
            actual_floor_position[train_indices],
            actual_gap[train_indices],
            feature_names=feature_names,
            categorical_indices=categorical_indices,
            quantiles=quantiles,
            params=params,
            random_state=int(model["random_state"]) + 2000 + rank,
        )
        distribution = gap_distribution_metrics(
            bundle,
            base_features[validation_indices],
            actual_floor_position[validation_indices],
            actual_gap[validation_indices],
        )
        bids, probabilities, _ = recommend_partition(
            bundle,
            base_features,
            rows,
            validation_indices,
            scenarios,
            chunk_notices=int(backtest["decision_chunk_notices"]),
            random_state=int(model["random_state"]) + 3000,
        )
        decision, outcomes, _ = _evaluate_amounts(
            bids, rows, validation_indices
        )
        decision["mean_estimated_success_probability"] = float(
            np.mean(probabilities)
        )
        result = CandidateResult(
            trial_number=int(trial.number),
            params=params,
            distribution_metrics=distribution,
            decision_metrics=decision,
            outcomes=tuple(outcomes),
        )
        candidates.append((result, bundle))
    selected_result, selected_bundle = min(
        candidates,
        key=lambda item: (
            -int(item[0].decision_metrics["interval_hits"]),
            float(item[0].distribution_metrics["multi_quantile_pinball_loss"]),
            float(
                item[0].distribution_metrics[
                    "quantile_mean_absolute_calibration_error"
                ]
            ),
        ),
    )
    report = {
        "method": "validation_hit_then_pinball_then_calibration",
        "confirm_samples": confirm_samples,
        "selected_trial_number": selected_result.trial_number,
        "selected_params": selected_result.params,
        "candidates": [
            {
                "trial_number": result.trial_number,
                "params": result.params,
                "distribution_metrics": result.distribution_metrics,
                "decision_metrics": result.decision_metrics,
            }
            for result, _ in candidates
        ],
    }
    return report, selected_result, selected_bundle


def _default_artifact_dir(config: dict[str, Any]) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(config["output"]["artifact_root"]) / timestamp


def _write_feature_importance(path: Path, bundle: CatBoostGapBundle) -> None:
    values = np.asarray(bundle.model.get_feature_importance(), dtype=np.float64)
    ordered = sorted(
        zip(bundle.feature_names, values, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("feature", "importance"))
        writer.writerows(ordered)


def _write_calibration(path: Path, metrics: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("quantile", "observed_coverage"))
        for name, value in metrics["coverage"].items():
            writer.writerow((name, value))


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    validation = report["validation_decision_metrics"]
    test = report["test_decision_metrics"]
    baseline = report["fixed_position_baseline_metrics"]
    lines = [
        "# CatBoost Conditional Gap CDF",
        "",
        "The model learns P(G=C-F | X,F) and uses only theoretical F scenarios "
        "when selecting a future bid.",
        "",
        f"- Validation hit rate: {validation['interval_hit_rate']:.4%}",
        f"- Test hit rate: {test['interval_hit_rate']:.4%}",
        f"- Fixed-position test hit rate: {baseline['interval_hit_rate']:.4%}",
        "",
        "## Limits",
        "",
        "- C and G are observed only for completed openings with a valid bid.",
        "- Actual future F and actual participant count are not prediction inputs.",
        "- The current test period has been inspected previously and is a development diagnostic.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    cli = build_parser().parse_args()
    config = load_config(cli.config)
    artifact_dir = cli.artifact_dir or _default_artifact_dir(config)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_config = config["model"]
    scope = config["scope"]
    data = config["data"]
    tuning = config["tuning"]
    backtest = config["backtest"]
    quantiles = tuple(float(value) for value in model_config["quantiles"])
    random_state = int(model_config["random_state"])

    loader_args = SimpleNamespace(
        model_base=Path(data["model_base"]),
        reserve_range_tolerance_pct=float(scope["reserve_range_tolerance_pct"]),
        required_license=scope.get("required_license"),
        site_region_prefix=scope.get("training_region_prefix"),
        max_estimated_price_exclusive=scope.get("max_estimated_price_exclusive"),
    )
    rows = load_rows(loader_args)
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

    feature_samples = (
        min(int(model_config["feature_floor_samples"]), 128)
        if cli.smoke_test
        else int(model_config["feature_floor_samples"])
    )
    theoretical = theoretical_floor_distribution(
        rows, quantiles, samples=feature_samples, seed=random_state
    )
    base_features, feature_names, _, categorical_indices = build_feature_matrix(
        rows, theoretical, market_stats="none"
    )
    train, validation, final_train, test = time_partitions(
        rows["opening_date"],
        rows["site_region"],
        train_end_exclusive=data["train_end_exclusive"],
        validation_end_exclusive=data["validation_end_exclusive"],
        evaluation_region_prefix=scope.get("evaluation_region_prefix"),
    )
    if min(len(train), len(validation), len(test)) == 0:
        raise DRFPipelineError(
            "empty date partition: "
            f"train={len(train)}, validation={len(validation)}, test={len(test)}"
        )
    if cli.smoke_test:
        train = train[-min(len(train), 600) :]
        validation = validation[: min(len(validation), 30)]
        test = test[: min(len(test), 30)]
        final_train = np.unique(np.concatenate([train, validation]))

    tune_enabled = bool(tuning["enabled"]) and not cli.no_tune
    if tune_enabled:
        completed_trials, tuning_report = _tune_distribution(
            rows,
            base_features,
            feature_names,
            categorical_indices,
            actual_floor_position,
            actual_gap,
            train,
            config,
            artifact_dir,
            smoke_test=cli.smoke_test,
        )
        confirmation_report, selected_result, _ = _confirm_candidates(
            completed_trials,
            rows,
            base_features,
            feature_names,
            categorical_indices,
            actual_floor_position,
            actual_gap,
            train,
            validation,
            config,
            smoke_test=cli.smoke_test,
        )
        selected_params = selected_result.params
        validation_distribution = selected_result.distribution_metrics
        validation_decision = selected_result.decision_metrics
    else:
        selected_params = dict(model_config["default_params"])
        if cli.smoke_test:
            selected_params["iterations"] = min(
                int(selected_params["iterations"]), 24
            )
            selected_params["depth"] = min(int(selected_params["depth"]), 6)
        selected_bundle = fit_gap_model(
            base_features[train],
            actual_floor_position[train],
            actual_gap[train],
            feature_names=feature_names,
            categorical_indices=categorical_indices,
            quantiles=quantiles,
            params=selected_params,
            random_state=random_state + 10,
        )
        validation_distribution = gap_distribution_metrics(
            selected_bundle,
            base_features[validation],
            actual_floor_position[validation],
            actual_gap[validation],
        )
        confirmation_samples = 128 if cli.smoke_test else int(
            tuning["confirm_samples"]
        )
        scenarios = theoretical_floor_scenarios(
            rows,
            validation,
            samples=confirmation_samples,
            seed=random_state + 1000,
        )
        validation_bids, validation_probabilities, _ = recommend_partition(
            selected_bundle,
            base_features,
            rows,
            validation,
            scenarios,
            chunk_notices=int(backtest["decision_chunk_notices"]),
            random_state=random_state + 3000,
        )
        validation_decision, _, _ = _evaluate_amounts(
            validation_bids, rows, validation
        )
        validation_decision["mean_estimated_success_probability"] = float(
            np.mean(validation_probabilities)
        )
        tuning_report = None
        confirmation_report = {
            "method": "fixed_default_params",
            "selected_params": selected_params,
        }

    final_bundle = fit_gap_model(
        base_features[final_train],
        actual_floor_position[final_train],
        actual_gap[final_train],
        feature_names=feature_names,
        categorical_indices=categorical_indices,
        quantiles=quantiles,
        params=selected_params,
        random_state=random_state + 4000,
    )
    test_distribution = gap_distribution_metrics(
        final_bundle,
        base_features[test],
        actual_floor_position[test],
        actual_gap[test],
    )
    decision_samples = 128 if cli.smoke_test else int(backtest["decision_samples"])
    test_scenarios = theoretical_floor_scenarios(
        rows, test, samples=decision_samples, seed=random_state + 5000
    )
    test_bids, test_probabilities, test_positions = recommend_partition(
        final_bundle,
        base_features,
        rows,
        test,
        test_scenarios,
        chunk_notices=int(backtest["decision_chunk_notices"]),
        random_state=random_state + 6000,
    )
    test_decision, test_outcomes, _ = _evaluate_amounts(test_bids, rows, test)
    test_decision["mean_estimated_success_probability"] = float(
        np.mean(test_probabilities)
    )
    baseline_bids = _baseline_amounts(
        rows, test, float(backtest["baseline_position"])
    )
    baseline_metrics, baseline_outcomes, _ = _evaluate_amounts(
        baseline_bids, rows, test
    )
    clusters = [str(rows["notice_no"][index]) for index in test]
    bootstrap_resamples = (
        min(int(backtest["bootstrap_resamples"]), 100)
        if cli.smoke_test
        else int(backtest["bootstrap_resamples"])
    )
    bootstrap = bootstrap_strategy_metrics(
        test_outcomes,
        clusters,
        resamples=bootstrap_resamples,
        random_state=random_state,
    )
    paired = paired_hit_bootstrap(
        test_outcomes,
        baseline_outcomes,
        clusters,
        resamples=bootstrap_resamples,
        random_state=random_state,
    )
    records = _records(
        rows,
        test,
        test_bids,
        test_positions,
        test_probabilities,
        test_outcomes,
    )

    final_bundle.model.save_model(str(artifact_dir / "catboost_gap_model.cbm"))
    save_json(artifact_dir / "resolved_config.json", config)
    write_records_parquet(artifact_dir / "test_predictions.parquet", records)
    save_json(artifact_dir / "bootstrap_metrics.json", bootstrap)
    _write_feature_importance(artifact_dir / "feature_importance.csv", final_bundle)
    _write_calibration(artifact_dir / "quantile_calibration.csv", test_distribution)
    report = {
        "schema_version": 1,
        "experiment": "catboost_theoretical_f_conditional_gap_distribution",
        "smoke_test": bool(cli.smoke_test),
        "scope": {
            "required_license": scope.get("required_license"),
            "training_region_prefix": scope.get("training_region_prefix"),
            "evaluation_region_prefix": scope.get("evaluation_region_prefix"),
            "max_estimated_price_exclusive": scope.get(
                "max_estimated_price_exclusive"
            ),
        },
        "date_split": {
            "train_end_exclusive": data["train_end_exclusive"],
            "validation_end_exclusive": data["validation_end_exclusive"],
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "final_train_rows": int(len(final_train)),
            "test_rows": int(len(test)),
        },
        "model": {
            "type": model_config["type"],
            "target": "gap_position=(C-F)/floor_range_width",
            "condition": "scenario_floor_position",
            "quantiles": list(quantiles),
            "selected_params": selected_params,
            "feature_names": list(final_bundle.feature_names),
            "categorical_feature_indices": list(categorical_indices),
        },
        "tuning": tuning_report,
        "candidate_confirmation": confirmation_report,
        "theoretical_floor": {
            "rule": "local_pm3_8down_7up_v1",
            "feature_samples": feature_samples,
            "decision_samples": decision_samples,
        },
        "validation_gap_distribution_metrics": validation_distribution,
        "test_gap_distribution_metrics": test_distribution,
        "validation_decision_metrics": validation_decision,
        "test_decision_metrics": test_decision,
        "fixed_position_baseline": float(backtest["baseline_position"]),
        "fixed_position_baseline_metrics": baseline_metrics,
        "bootstrap": bootstrap,
        "paired_model_minus_baseline": paired,
        "versions": {
            "numpy": np.__version__,
            "catboost": catboost.__version__,
            "optuna": optuna.__version__,
        },
        "interpretation_limits": {
            "conditional_on_completed_openings": True,
            "fresh_untouched_test": False,
            "actual_floor_used_for_historical_training": True,
            "actual_floor_used_at_prediction": False,
            "theoretical_floor_scenarios_used_at_prediction": True,
            "actual_participant_count_feature": False,
        },
    }
    save_json(artifact_dir / "report.json", report)
    _write_markdown(artifact_dir / "report.md", report)
    print(json.dumps(report["date_split"], ensure_ascii=False))
    print(
        f"Validation hit={validation_decision['interval_hit_rate']:.4%}; "
        f"test hit={test_decision['interval_hit_rate']:.4%}, "
        f"below={test_decision['below_floor_rate']:.4%}, "
        f"above={test_decision['above_competitor_rate']:.4%}"
    )
    print(
        f"Fixed position {float(backtest['baseline_position']):.3f}: "
        f"{baseline_metrics['interval_hit_rate']:.4%}"
    )
    print(f"Artifacts: {artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
