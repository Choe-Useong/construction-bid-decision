from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import optuna

from construction_bid.competitor.config import load_competitor_config
from construction_bid.competitor.pipeline import (
    backtest_competitor_model,
    build_competitor_model,
    build_competitor_preprocessor,
)
from construction_bid.drf.pipeline import (
    DEFAULT_MODEL_BASE,
    DRFPipelineError,
    load_model_rows,
    model_base_fingerprint,
    sample_rows,
    save_json,
    split_model_rows,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tune a C-only competitor bid model with interval-hit validation."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--study-name", required=True)
    parser.add_argument("--n-trials", type=int)
    parser.add_argument("--search-estimators", type=int)
    parser.add_argument("--confirm-top", type=int)
    parser.add_argument("--confirm-estimators", type=int)
    parser.add_argument("--confirm-seeds", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    return parser


def suggest_parameters(
    trial: optuna.Trial, search_space: dict[str, dict[str, Any]]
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
            kwargs: dict[str, Any] = {"log": bool(spec.get("log", False))}
            if "step" in spec:
                kwargs["step"] = float(spec["step"])
            values[name] = trial.suggest_float(
                name, float(spec["low"]), float(spec["high"]), **kwargs
            )
    return values


def kfold_indices(
    row_count: int, folds: int, *, shuffle: bool, random_state: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    if row_count < folds:
        raise DRFPipelineError("Training rows must be at least the number of folds")
    indices = np.arange(row_count)
    if shuffle:
        np.random.default_rng(random_state).shuffle(indices)
    sizes = np.full(folds, row_count // folds, dtype=np.int64)
    sizes[: row_count % folds] += 1
    result: list[tuple[np.ndarray, np.ndarray]] = []
    start = 0
    for size in sizes:
        end = start + int(size)
        score = indices[start:end]
        fit = np.concatenate((indices[:start], indices[end:]))
        result.append((fit, score))
        start = end
    return result


def evaluate(
    model_type: str,
    params: dict[str, Any],
    fit_rows: Any,
    score_rows: Any,
    *,
    n_estimators: int,
    random_state: int,
    batch_size: int,
    early_stopping_rounds: int | None,
    categorical_mode: str,
) -> dict[str, Any]:
    preprocessor = build_competitor_preprocessor(
        model_type,
        categorical_mode,
        license_min_count=int(params["license_min_count"]),
    )
    fit_features = preprocessor.fit_transform(fit_rows)
    score_features = preprocessor.transform(score_rows)
    effective_estimators = (
        int(params["n_estimators"])
        if model_type == "random_forest"
        else n_estimators
    )
    model = build_competitor_model(
        model_type,
        params,
        n_estimators=effective_estimators,
        random_state=random_state,
        categorical_feature_indices=getattr(
            preprocessor, "categorical_feature_indices", ()
        ),
    )
    model.fit(
        fit_features,
        np.asarray(fit_rows.columns["target_valid_bid_ratio"], dtype=np.float64),
        eval_features=(score_features if early_stopping_rounds is not None else None),
        eval_target=(
            np.asarray(
                score_rows.columns["target_valid_bid_ratio"], dtype=np.float64
            )
            if early_stopping_rounds is not None
            else None
        ),
        early_stopping_rounds=early_stopping_rounds,
    )
    metrics = backtest_competitor_model(
        model,
        score_features,
        score_rows.columns["target_actual_floor_ratio"],
        score_rows.columns["target_valid_bid_ratio"],
        score_rows.columns["bssamt"],
        safety_margin_bps=float(params["safety_margin_bps"]),
        batch_size=batch_size,
    )
    metrics["best_iteration"] = model.fitted_estimators_
    return metrics


def aggregate_metrics(parts: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(int(part["rows"]) for part in parts)
    result: dict[str, Any] = {"rows": total}
    for name in ("interval_hits", "below_floor", "above_competitor"):
        result[name] = sum(int(part[name]) for part in parts)
    for count_name, rate_name in (
        ("interval_hits", "interval_hit_rate"),
        ("below_floor", "below_floor_rate"),
        ("above_competitor", "above_competitor_rate"),
    ):
        result[rate_name] = result[count_name] / total
    for name in (
        "competitor_mae_bps",
        "competitor_bias_bps",
        "quantile_coverage",
        "pinball_loss_bps",
        "mean_predicted_competitor_ratio",
        "mean_recommended_ratio",
        "mean_floor_margin_bps",
        "mean_competitor_margin_bps",
    ):
        result[name] = sum(float(part[name]) * int(part["rows"]) for part in parts) / total
    result["mean_best_iteration"] = float(
        np.mean([int(part["best_iteration"]) for part in parts])
    )
    return result


def candidate_sort_key(
    interval_hit_rate: float,
    pinball_loss_bps: float,
    quantile_coverage: float,
    quantile: float,
) -> tuple[float, float, float]:
    return (
        float(interval_hit_rate),
        -float(pinball_loss_bps),
        -abs(float(quantile_coverage) - float(quantile)),
    )


def main() -> int:
    args = build_parser().parse_args()
    config_path = args.config.resolve()
    config = load_competitor_config(config_path)
    data = config["data"]
    scope = config["scope"]
    model_config = config["model"]
    tuning = config["tuning"]
    model_type = model_config["type"]
    categorical_mode = model_config.get("categorical_mode", "onehot")
    early_stopping_rounds = tuning.get("early_stopping_rounds")
    n_trials = args.n_trials or tuning["trials"]
    confirm_top = args.confirm_top or tuning["confirm_top"]
    confirm_seeds = args.confirm_seeds or tuning["confirm_seeds"]
    if model_type == "random_forest":
        search_estimators = 1
        confirm_estimators = 1
    else:
        search_estimators = args.search_estimators or tuning["search_estimators"]
        confirm_estimators = args.confirm_estimators or tuning["confirm_estimators"]
    if min(n_trials, search_estimators, confirm_top, confirm_estimators, confirm_seeds) <= 0:
        raise DRFPipelineError("Tuning counts must be positive")

    model_base = Path(data["model_base"])
    if not model_base.is_absolute():
        model_base = (config_path.parent.parent.parent / model_base).resolve()
    rows = load_model_rows(
        model_base,
        required_license=scope.get("required_license"),
        max_estimated_price=scope.get("max_estimated_price_exclusive"),
    )
    splits = split_model_rows(
        rows,
        train_end=data["train_end_exclusive"],
        validation_end=data["validation_end_exclusive"],
    )
    train_rows = sample_rows(splits.train, args.train_limit, model_config["random_state"])
    validation_rows = sample_rows(
        splits.validation, args.validation_limit, model_config["random_state"]
    )
    fold_splits = kfold_indices(
        len(train_rows),
        tuning["folds"],
        shuffle=tuning["shuffle"],
        random_state=tuning["fold_random_state"],
    )
    print(
        f"Tune {model_type}: train={len(train_rows):,}, "
        f"validation={len(validation_rows):,}, folds={len(fold_splits)}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(args.output_dir / 'study.sqlite3').resolve().as_posix()}"
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=model_config["random_state"]),
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_parameters(trial, tuning["search_space"])
        fold_metrics = []
        for fold_number, (fit_indices, score_indices) in enumerate(fold_splits, start=1):
            fold_metrics.append(
                evaluate(
                    model_type,
                    params,
                    train_rows.subset(fit_indices),
                    train_rows.subset(score_indices),
                    n_estimators=search_estimators,
                    random_state=model_config["random_state"] + fold_number,
                    batch_size=tuning["batch_size"],
                    early_stopping_rounds=early_stopping_rounds,
                    categorical_mode=categorical_mode,
                )
            )
        metrics = aggregate_metrics(fold_metrics)
        for name, value in metrics.items():
            if isinstance(value, int | float):
                trial.set_user_attr(name, value)
        return float(metrics["interval_hit_rate"])

    completed = sum(
        trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
    )
    remaining = max(0, n_trials - completed)
    if remaining:
        study.optimize(objective, n_trials=remaining, catch=(MemoryError,))
    completed_trials = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None
    ]
    if not completed_trials:
        raise DRFPipelineError("No competitor tuning trial completed")
    candidates = sorted(
        completed_trials,
        key=lambda trial: candidate_sort_key(
            float(trial.value),
            float(trial.user_attrs.get("pinball_loss_bps", float("inf"))),
            float(trial.user_attrs.get("quantile_coverage", float("inf"))),
            float(trial.params["quantile"]),
        ),
        reverse=True,
    )[:confirm_top]

    confirmations: list[dict[str, Any]] = []
    for candidate in candidates:
        seed_results = []
        for seed_offset in range(confirm_seeds):
            metrics = evaluate(
                model_type,
                dict(candidate.params),
                train_rows,
                validation_rows,
                n_estimators=confirm_estimators,
                random_state=model_config["random_state"] + seed_offset,
                batch_size=tuning["batch_size"],
                early_stopping_rounds=early_stopping_rounds,
                categorical_mode=categorical_mode,
            )
            seed_results.append(
                {"random_state": model_config["random_state"] + seed_offset, "metrics": metrics}
            )
        mean_hit = float(np.mean([item["metrics"]["interval_hit_rate"] for item in seed_results]))
        mean_mae = float(np.mean([item["metrics"]["competitor_mae_bps"] for item in seed_results]))
        mean_pinball = float(
            np.mean([item["metrics"]["pinball_loss_bps"] for item in seed_results])
        )
        mean_coverage = float(
            np.mean([item["metrics"]["quantile_coverage"] for item in seed_results])
        )
        coverage_error = abs(mean_coverage - float(candidate.params["quantile"]))
        best_iterations = [
            int(item["metrics"]["best_iteration"]) for item in seed_results
        ]
        confirmations.append(
            {
                "trial_number": candidate.number,
                "search_value": float(candidate.value),
                "params": dict(candidate.params),
                "mean_interval_hit_rate": mean_hit,
                "mean_competitor_mae_bps": mean_mae,
                "mean_pinball_loss_bps": mean_pinball,
                "mean_quantile_coverage": mean_coverage,
                "quantile_coverage_error": coverage_error,
                "best_iterations": best_iterations,
                "seed_results": seed_results,
            }
        )
        print(
            f"Confirm trial {candidate.number}: hit={mean_hit:.6f}, "
            f"C_MAE={mean_mae:.2f}bp"
        )
    selected = max(
        confirmations,
        key=lambda item: candidate_sort_key(
            item["mean_interval_hit_rate"],
            item["mean_pinball_loss_bps"],
            item["mean_quantile_coverage"],
            item["params"]["quantile"],
        ),
    )
    selected_params = dict(selected["params"])
    if model_type == "random_forest":
        final_estimators = int(selected["params"]["n_estimators"])
        iteration_source = "selected_trial_n_estimators"
    elif early_stopping_rounds is None:
        raise DRFPipelineError("Boosting model requires early stopping")
    else:
        final_estimators = int(round(float(np.median(selected["best_iterations"]))))
        final_estimators = max(1, final_estimators)
        iteration_source = "median_confirmation_best_iteration"
    selected_params["n_estimators"] = final_estimators
    result = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": model_type,
        "categorical_mode": categorical_mode,
        "objective": "kfold_interval_hit_rate",
        "selection_order": [
            "interval_hit_rate_max",
            "pinball_loss_bps_min",
            "quantile_coverage_error_min",
        ],
        "selected_trial_number": selected["trial_number"],
        "selected_params": selected_params,
        "confirmation": confirmations,
        "search": {
            "target_trials": n_trials,
            "completed_trials": len(completed_trials),
            "search_estimators": (
                None if model_type == "random_forest" else search_estimators
            ),
            "confirm_top": confirm_top,
            "confirm_estimators": (
                None if model_type == "random_forest" else confirm_estimators
            ),
            "confirm_seeds": confirm_seeds,
            "folds": tuning["folds"],
            "shuffle": tuning["shuffle"],
            "fold_random_state": tuning["fold_random_state"],
            "early_stopping_rounds": early_stopping_rounds,
            "qrf_n_estimators_choices": (
                tuning["search_space"]["n_estimators"]["choices"]
                if model_type == "random_forest"
                else None
            ),
            "limited_run": args.train_limit is not None or args.validation_limit is not None,
        },
        "final_iteration_selection": {
            "source": iteration_source,
            "confirmation_best_iterations": selected["best_iterations"],
            "n_estimators": final_estimators,
        },
        "model_base": model_base_fingerprint(model_base),
        "date_split": {
            "train_end_exclusive": data["train_end_exclusive"],
            "validation_end_exclusive": data["validation_end_exclusive"],
        },
        "training_scope": {
            "required_license": scope.get("required_license"),
            "max_estimated_price_exclusive": scope.get("max_estimated_price_exclusive"),
        },
        "study_name": args.study_name,
        "storage": str((args.output_dir / "study.sqlite3").resolve()),
    }
    save_json(args.output_dir / "best_params.json", result)
    print(f"Selected trial {selected['trial_number']}: {selected_params}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
