from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from construction_bid.competitor.pipeline import (
    CATEGORICAL_MODES,
    MODEL_TYPES,
    parameter_names,
)
from construction_bid.drf.pipeline import DRFPipelineError
from construction_bid.experiments.config import (
    _positive_int,
    _safe_name,
    _validate_search_spec,
)


def load_competitor_config(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise DRFPipelineError(f"Experiment config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    if values.get("schema_version") != 1:
        raise DRFPipelineError("Unsupported competitor config schema")
    _safe_name(values.get("experiment_name"), "experiment_name")

    for name in ("data", "scope", "model", "tuning", "backtest", "output"):
        if not isinstance(values.get(name), dict):
            raise DRFPipelineError(f"{name} must be an object")
    data = values["data"]
    scope = values["scope"]
    model = values["model"]
    tuning = values["tuning"]
    backtest = values["backtest"]
    output = values["output"]

    if not isinstance(data.get("model_base"), str) or not data["model_base"]:
        raise DRFPipelineError("data.model_base must be a path string")
    try:
        train_end = date.fromisoformat(data["train_end_exclusive"])
        validation_end = date.fromisoformat(data["validation_end_exclusive"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DRFPipelineError("Experiment split dates must use YYYY-MM-DD") from exc
    if train_end >= validation_end:
        raise DRFPipelineError("train_end_exclusive must precede validation_end_exclusive")

    _safe_name(scope.get("name"), "scope.name")
    required_license = scope.get("required_license")
    if required_license is not None and (
        not isinstance(required_license, str) or not required_license.strip()
    ):
        raise DRFPipelineError("scope.required_license must be non-blank")
    max_price = scope.get("max_estimated_price_exclusive")
    if max_price is not None:
        _positive_int(max_price, "scope.max_estimated_price_exclusive")

    model_type = model.get("type")
    if model_type not in MODEL_TYPES:
        raise DRFPipelineError(
            "model.type must be random_forest, catboost_quantile or lightgbm_quantile"
        )
    categorical_mode = model.get("categorical_mode", "onehot")
    if categorical_mode not in CATEGORICAL_MODES:
        raise DRFPipelineError("model.categorical_mode must be onehot or native")
    if model_type != "catboost_quantile" and categorical_mode != "onehot":
        raise DRFPipelineError("Native categorical mode requires CatBoost")
    if model.get("final_estimators") is not None:
        raise DRFPipelineError(
            "Final iterations come from tuning or validation; "
            "remove model.final_estimators"
        )
    if isinstance(model.get("random_state"), bool) or not isinstance(
        model.get("random_state"), int
    ):
        raise DRFPipelineError("model.random_state must be an integer")

    if tuning.get("method") != "optuna_tpe":
        raise DRFPipelineError("Only tuning.method='optuna_tpe' is implemented")
    for field in (
        "trials",
        "confirm_top",
        "confirm_seeds",
        "folds",
        "batch_size",
    ):
        _positive_int(tuning.get(field), f"tuning.{field}")
    if model_type == "random_forest":
        for field in ("search_estimators", "confirm_estimators"):
            if field in tuning:
                raise DRFPipelineError(
                    f"tuning.{field} is not used by QRF; tune n_estimators instead"
                )
    else:
        for field in ("search_estimators", "confirm_estimators"):
            _positive_int(tuning.get(field), f"tuning.{field}")
    if tuning["folds"] < 2:
        raise DRFPipelineError("tuning.folds must be at least 2")
    if not isinstance(tuning.get("shuffle"), bool):
        raise DRFPipelineError("tuning.shuffle must be a boolean")
    fold_seed = tuning.get("fold_random_state")
    if isinstance(fold_seed, bool) or not isinstance(fold_seed, int):
        raise DRFPipelineError("tuning.fold_random_state must be an integer")
    early_stopping_rounds = tuning.get("early_stopping_rounds")
    if model_type in {"catboost_quantile", "lightgbm_quantile"}:
        _positive_int(
            early_stopping_rounds,
            "tuning.early_stopping_rounds",
        )
    elif early_stopping_rounds is not None:
        raise DRFPipelineError(
            "tuning.early_stopping_rounds is only valid for boosting models"
        )

    search_space = tuning.get("search_space")
    if not isinstance(search_space, dict):
        raise DRFPipelineError("tuning.search_space must be an object")
    expected = parameter_names(model_type)
    names = set(search_space)
    if names != expected:
        missing = sorted(expected - names)
        extra = sorted(names - expected)
        raise DRFPipelineError(
            f"Invalid {model_type} search space: missing={missing}; unknown={extra}"
        )
    for name, spec in search_space.items():
        _validate_search_spec(name, spec)

    _positive_int(backtest.get("batch_size"), "backtest.batch_size")
    test_limit = backtest.get("test_limit")
    if test_limit is not None:
        _positive_int(test_limit, "backtest.test_limit")
    _positive_int(backtest.get("bootstrap_resamples", 10_000), "backtest.bootstrap_resamples")
    confidence = backtest.get("bootstrap_confidence_level", 0.95)
    if isinstance(confidence, bool) or not isinstance(confidence, int | float) or not 0 < confidence < 1:
        raise DRFPipelineError("bootstrap_confidence_level must be between 0 and 1")
    if not isinstance(output.get("artifact_root"), str) or not output["artifact_root"]:
        raise DRFPipelineError("output.artifact_root must be a path string")
    return values
