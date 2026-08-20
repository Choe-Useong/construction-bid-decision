from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from construction_bid.drf.pipeline import RAW_RATIO, TARGET_COORDINATES, DRFPipelineError


_SAFE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_SEARCH_PARAMETER_NAMES = frozenset(
    {
        "min_samples_leaf",
        "alpha",
        "max_cutpoints",
        "subsample",
        "honesty_fraction",
        "colsample",
        "sigma_multiplier",
        "n_random_features",
        "license_min_count",
    }
)


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DRFPipelineError(f"{field} must be a positive integer")
    return value


def _safe_name(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value):
        raise DRFPipelineError(
            f"{field} must contain only lowercase letters, digits, '_' or '-'"
        )
    return value


def _validate_search_spec(name: str, spec: Any) -> None:
    if not isinstance(spec, dict):
        raise DRFPipelineError(f"tuning.search_space.{name} must be an object")
    kind = spec.get("type")
    if kind == "categorical":
        choices = spec.get("choices")
        if not isinstance(choices, list) or not choices:
            raise DRFPipelineError(
                f"tuning.search_space.{name}.choices must be a non-empty list"
            )
        return
    if kind not in {"int", "float"}:
        raise DRFPipelineError(
            f"tuning.search_space.{name}.type must be int, float or categorical"
        )
    low = spec.get("low")
    high = spec.get("high")
    if isinstance(low, bool) or isinstance(high, bool):
        raise DRFPipelineError(f"tuning.search_space.{name} bounds must be numeric")
    if not isinstance(low, int | float) or not isinstance(high, int | float):
        raise DRFPipelineError(f"tuning.search_space.{name} bounds must be numeric")
    if low >= high:
        raise DRFPipelineError(f"tuning.search_space.{name} requires low < high")
    if kind == "int" and (not isinstance(low, int) or not isinstance(high, int)):
        raise DRFPipelineError(f"tuning.search_space.{name} integer bounds required")
    if spec.get("log") and "step" in spec:
        raise DRFPipelineError(
            f"tuning.search_space.{name} cannot combine log and step"
        )


def validate_search_space(search_space: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(search_space, dict):
        raise DRFPipelineError("tuning.search_space must be an object")
    names = set(search_space)
    missing = sorted(_SEARCH_PARAMETER_NAMES - names)
    extra = sorted(names - _SEARCH_PARAMETER_NAMES)
    if missing or extra:
        details = []
        if missing:
            details.append("missing=" + ",".join(missing))
        if extra:
            details.append("unknown=" + ",".join(extra))
        raise DRFPipelineError("Invalid tuning search space: " + "; ".join(details))
    for name, spec in search_space.items():
        _validate_search_spec(name, spec)
    return search_space


def load_experiment_config(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise DRFPipelineError(f"Experiment config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    if values.get("schema_version") != 1:
        raise DRFPipelineError("Unsupported experiment config schema")

    _safe_name(values.get("experiment_name"), "experiment_name")
    data = values.get("data")
    scope = values.get("scope")
    model = values.get("model")
    tuning = values.get("tuning")
    output = values.get("output")
    backtest = values.get("backtest")
    for name, section in (
        ("data", data),
        ("scope", scope),
        ("model", model),
        ("tuning", tuning),
        ("output", output),
        ("backtest", backtest),
    ):
        if not isinstance(section, dict):
            raise DRFPipelineError(f"{name} must be an object")

    if not isinstance(data.get("model_base"), str) or not data["model_base"]:
        raise DRFPipelineError("data.model_base must be a path string")
    try:
        train_end = date.fromisoformat(data["train_end_exclusive"])
        validation_end = date.fromisoformat(data["validation_end_exclusive"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DRFPipelineError("Experiment split dates must use YYYY-MM-DD") from exc
    if train_end >= validation_end:
        raise DRFPipelineError(
            "data.train_end_exclusive must precede validation_end_exclusive"
        )

    _safe_name(scope.get("name"), "scope.name")
    required_license = scope.get("required_license")
    if required_license is not None and (
        not isinstance(required_license, str) or not required_license.strip()
    ):
        raise DRFPipelineError("scope.required_license must be non-blank")
    max_price = scope.get("max_estimated_price_exclusive")
    if max_price is not None:
        _positive_int(max_price, "scope.max_estimated_price_exclusive")
    site_region_prefix = scope.get("site_region_prefix")
    if site_region_prefix is not None and (
        not isinstance(site_region_prefix, str) or not site_region_prefix.strip()
    ):
        raise DRFPipelineError("scope.site_region_prefix must be non-blank")

    if model.get("type") != "drf":
        raise DRFPipelineError(
            "Only model.type='drf' is implemented; add an adapter before using another type"
        )
    target_coordinate = model.get("target_coordinate", RAW_RATIO)
    if target_coordinate not in TARGET_COORDINATES:
        raise DRFPipelineError(
            "model.target_coordinate must be raw_ratio or floor_range_position"
        )
    _positive_int(model.get("final_estimators"), "model.final_estimators")
    if isinstance(model.get("random_state"), bool) or not isinstance(
        model.get("random_state"), int
    ):
        raise DRFPipelineError("model.random_state must be an integer")

    if tuning.get("method") != "optuna_tpe":
        raise DRFPipelineError("Only tuning.method='optuna_tpe' is implemented")
    for field in (
        "trials",
        "search_estimators",
        "confirm_top",
        "confirm_estimators",
        "confirm_seeds",
        "bandwidth_pairs",
        "batch_size",
    ):
        _positive_int(tuning.get(field), f"tuning.{field}")
    validation_method = tuning.get("validation_method", "holdout")
    if validation_method not in {"holdout", "kfold"}:
        raise DRFPipelineError(
            "tuning.validation_method must be holdout or kfold"
        )
    folds = _positive_int(tuning.get("folds", 5), "tuning.folds")
    if folds < 2:
        raise DRFPipelineError("tuning.folds must be at least 2")
    shuffle = tuning.get("shuffle", True)
    if not isinstance(shuffle, bool):
        raise DRFPipelineError("tuning.shuffle must be a boolean")
    fold_random_state = tuning.get("fold_random_state", 42)
    if isinstance(fold_random_state, bool) or not isinstance(
        fold_random_state, int
    ):
        raise DRFPipelineError("tuning.fold_random_state must be an integer")
    validate_search_space(tuning.get("search_space"))

    if not isinstance(output.get("artifact_root"), str) or not output["artifact_root"]:
        raise DRFPipelineError("output.artifact_root must be a path string")
    _positive_int(backtest.get("batch_size"), "backtest.batch_size")
    test_limit = backtest.get("test_limit")
    if test_limit is not None:
        _positive_int(test_limit, "backtest.test_limit")
    bootstrap_resamples = backtest.get("bootstrap_resamples", 10_000)
    _positive_int(bootstrap_resamples, "backtest.bootstrap_resamples")
    bootstrap_random_state = backtest.get("bootstrap_random_state", 42)
    if isinstance(bootstrap_random_state, bool) or not isinstance(
        bootstrap_random_state, int
    ):
        raise DRFPipelineError("backtest.bootstrap_random_state must be an integer")
    confidence_level = backtest.get("bootstrap_confidence_level", 0.95)
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, int | float)
        or not 0.0 < confidence_level < 1.0
    ):
        raise DRFPipelineError(
            "backtest.bootstrap_confidence_level must be between 0 and 1"
        )
    return values


def experiment_config_hash(values: dict[str, Any]) -> str:
    canonical = json.dumps(
        values,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
