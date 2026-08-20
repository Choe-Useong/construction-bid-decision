from __future__ import annotations

import json
import math
import re
from datetime import date
from pathlib import Path
from typing import Any

from construction_bid.drf.pipeline import DRFPipelineError


SCHEMA_VERSION = 2
MODEL_TYPE = "catboost_censored_bid_mc"
PARTICIPANT_MODE = "historical_anonymous"
TUNING_METHOD = "optuna_tpe_expanding_time"
RESERVE_RULE = "local_pm3_8down_7up_v1"

_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "data",
        "scope",
        "model",
        "participants",
        "simulation",
        "tuning",
        "backtest",
        "output",
    }
)
_SECTION_KEYS = {
    "data": frozenset(
        {
            "events",
            "participant_history_glob",
            "train_end_exclusive",
            "validation_end_exclusive",
        }
    ),
    "scope": frozenset(
        {
            "name",
            "required_license",
            "site_region_prefix",
            "max_estimated_price_exclusive",
            "reserve_rule",
            "reserve_range_tolerance_pct",
        }
    ),
    "model": frozenset(
        {
            "type",
            "random_state",
            "quantiles",
        }
    ),
    "participants": frozenset(
        {"mode", "regional_min_notices", "min_count", "max_count"}
    ),
    "simulation": frozenset({"search_samples", "final_samples", "seed"}),
    "tuning": frozenset(
        {
            "method",
            "trials",
            "folds",
            "initial_fraction",
            "decision_validation_limit",
            "search_space",
        }
    ),
    "backtest": frozenset(
        {"test_limit", "bootstrap_resamples", "random_state", "confidence"}
    ),
    "output": frozenset({"artifact_root"}),
}
_SEARCH_PARAMETER_NAMES = frozenset(
    {
        "depth",
        "learning_rate",
        "l2_leaf_reg",
        "random_strength",
        "bagging_temperature",
        "border_count",
        "effective_count_power",
        "iterations",
    }
)
_INTEGER_SEARCH_PARAMETERS = frozenset({"depth", "border_count", "iterations"})
_STRICTLY_POSITIVE_SEARCH_PARAMETERS = frozenset(
    {
        "depth",
        "learning_rate",
        "border_count",
        "effective_count_power",
        "iterations",
    }
)


def _require_object(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DRFPipelineError(f"{field} must be an object")
    return value


def _require_exact_keys(
    value: dict[str, Any], expected: frozenset[str], field: str
) -> None:
    names = set(value)
    missing = sorted(expected - names)
    unknown = sorted(names - expected)
    if not missing and not unknown:
        return
    details = []
    if missing:
        details.append("missing=" + ",".join(missing))
    if unknown:
        details.append("unknown=" + ",".join(unknown))
    raise DRFPipelineError(f"Invalid {field}: " + "; ".join(details))


def _non_blank_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DRFPipelineError(f"{field} must be a non-blank string")
    return value


def _nullable_non_blank_string(value: Any, field: str) -> None:
    if value is not None:
        _non_blank_string(value, field)


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DRFPipelineError(f"{field} must be a positive integer")
    return value


def _non_negative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DRFPipelineError(f"{field} must be a non-negative integer")
    return value


def _finite_number(value: Any, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
    ):
        raise DRFPipelineError(f"{field} must be a finite number")
    return float(value)


def _parse_date(value: Any, field: str) -> date:
    if not isinstance(value, str) or not _DATE_PATTERN.fullmatch(value):
        raise DRFPipelineError(f"{field} must use YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise DRFPipelineError(f"{field} must be a valid calendar date") from exc


def _validate_nullable_positive_int(value: Any, field: str) -> None:
    if value is not None:
        _positive_int(value, field)


def _validate_search_value(name: str, value: Any, field: str) -> float:
    if name in _INTEGER_SEARCH_PARAMETERS:
        if isinstance(value, bool) or not isinstance(value, int):
            raise DRFPipelineError(f"{field} must be an integer")
        numeric_value = float(value)
    else:
        numeric_value = _finite_number(value, field)
    if not math.isfinite(numeric_value):
        raise DRFPipelineError(f"{field} must be finite")
    if name in _STRICTLY_POSITIVE_SEARCH_PARAMETERS and numeric_value <= 0:
        raise DRFPipelineError(f"{field} must be greater than 0")
    if name not in _STRICTLY_POSITIVE_SEARCH_PARAMETERS and numeric_value < 0:
        raise DRFPipelineError(f"{field} must be at least 0")
    if name == "effective_count_power" and numeric_value > 1:
        raise DRFPipelineError(f"{field} must be at most 1")
    return numeric_value


def _validate_search_spec(name: str, value: Any) -> None:
    field = f"tuning.search_space.{name}"
    spec = _require_object(value, field)
    kind = spec.get("type")
    if kind == "categorical":
        _require_exact_keys(spec, frozenset({"type", "choices"}), field)
        choices = spec["choices"]
        if not isinstance(choices, list) or not choices:
            raise DRFPipelineError(f"{field}.choices must be a non-empty list")
        normalized = [
            _validate_search_value(name, choice, f"{field}.choices[{index}]")
            for index, choice in enumerate(choices)
        ]
        if len(set(normalized)) != len(normalized):
            raise DRFPipelineError(f"{field}.choices must not contain duplicates")
        return

    expected_kind = "int" if name in _INTEGER_SEARCH_PARAMETERS else "float"
    if kind != expected_kind:
        raise DRFPipelineError(f"{field}.type must be {expected_kind} or categorical")
    allowed = frozenset({"type", "low", "high", "log", "step"})
    required = frozenset({"type", "low", "high"})
    names = set(spec)
    missing = sorted(required - names)
    unknown = sorted(names - allowed)
    if missing or unknown:
        details = []
        if missing:
            details.append("missing=" + ",".join(missing))
        if unknown:
            details.append("unknown=" + ",".join(unknown))
        raise DRFPipelineError(f"Invalid {field}: " + "; ".join(details))

    low = _validate_search_value(name, spec["low"], f"{field}.low")
    high = _validate_search_value(name, spec["high"], f"{field}.high")
    if low >= high:
        raise DRFPipelineError(f"{field} requires low < high")
    if "log" in spec and not isinstance(spec["log"], bool):
        raise DRFPipelineError(f"{field}.log must be a boolean")
    if spec.get("log") and low <= 0:
        raise DRFPipelineError(f"{field}.low must be greater than 0 with log=true")
    if "step" in spec:
        step = _validate_search_value(name, spec["step"], f"{field}.step")
        if step <= 0:
            raise DRFPipelineError(f"{field}.step must be greater than 0")
    if spec.get("log") and "step" in spec:
        raise DRFPipelineError(f"{field} cannot combine log and step")


def _validate_search_space(value: Any) -> None:
    search_space = _require_object(value, "tuning.search_space")
    _require_exact_keys(
        search_space, _SEARCH_PARAMETER_NAMES, "tuning.search_space"
    )
    for name, spec in search_space.items():
        _validate_search_spec(name, spec)


def load_bid_mc_config(path: Path) -> dict[str, Any]:
    """Load and validate a schema-version-2 bid Monte Carlo configuration."""

    path = Path(path)
    if not path.is_file():
        raise DRFPipelineError(f"Bid MC config not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            values = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise DRFPipelineError(f"Could not read bid MC config: {path}") from exc

    root = _require_object(values, "config")
    _require_exact_keys(root, _TOP_LEVEL_KEYS, "config")
    schema_version = root["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != SCHEMA_VERSION
    ):
        raise DRFPipelineError(
            f"Unsupported bid MC config schema; expected {SCHEMA_VERSION}"
        )

    sections: dict[str, dict[str, Any]] = {}
    for name, expected_keys in _SECTION_KEYS.items():
        section = _require_object(root[name], name)
        _require_exact_keys(section, expected_keys, name)
        sections[name] = section

    data = sections["data"]
    _non_blank_string(data["events"], "data.events")
    _non_blank_string(
        data["participant_history_glob"], "data.participant_history_glob"
    )
    train_end = _parse_date(
        data["train_end_exclusive"], "data.train_end_exclusive"
    )
    validation_end = _parse_date(
        data["validation_end_exclusive"], "data.validation_end_exclusive"
    )
    if train_end >= validation_end:
        raise DRFPipelineError(
            "data.train_end_exclusive must precede "
            "data.validation_end_exclusive"
        )

    scope = sections["scope"]
    _non_blank_string(scope["name"], "scope.name")
    _nullable_non_blank_string(scope["required_license"], "scope.required_license")
    _nullable_non_blank_string(
        scope["site_region_prefix"], "scope.site_region_prefix"
    )
    _validate_nullable_positive_int(
        scope["max_estimated_price_exclusive"],
        "scope.max_estimated_price_exclusive",
    )
    if scope["reserve_rule"] != RESERVE_RULE:
        raise DRFPipelineError(f"scope.reserve_rule must be '{RESERVE_RULE}'")
    tolerance = _finite_number(
        scope["reserve_range_tolerance_pct"],
        "scope.reserve_range_tolerance_pct",
    )
    if not 0 <= tolerance <= 0.1:
        raise DRFPipelineError(
            "scope.reserve_range_tolerance_pct must be between 0 and 0.1"
        )

    model = sections["model"]
    if model["type"] != MODEL_TYPE:
        raise DRFPipelineError(f"model.type must be '{MODEL_TYPE}'")
    _non_negative_int(model["random_state"], "model.random_state")
    quantiles = model["quantiles"]
    if not isinstance(quantiles, list) or len(quantiles) < 3:
        raise DRFPipelineError("model.quantiles must contain at least 3 values")
    parsed_quantiles = [
        _finite_number(value, f"model.quantiles[{index}]")
        for index, value in enumerate(quantiles)
    ]
    if any(not 0 < value < 1 for value in parsed_quantiles):
        raise DRFPipelineError("model.quantiles values must be between 0 and 1")
    if any(
        left >= right
        for left, right in zip(parsed_quantiles, parsed_quantiles[1:])
    ):
        raise DRFPipelineError(
            "model.quantiles must be strictly increasing without duplicates"
        )
    participants = sections["participants"]
    if participants["mode"] != PARTICIPANT_MODE:
        raise DRFPipelineError(f"participants.mode must be '{PARTICIPANT_MODE}'")
    _positive_int(
        participants["regional_min_notices"],
        "participants.regional_min_notices",
    )
    min_count = _positive_int(participants["min_count"], "participants.min_count")
    max_count = _positive_int(participants["max_count"], "participants.max_count")
    if min_count > max_count:
        raise DRFPipelineError(
            "participants.min_count must not exceed participants.max_count"
        )

    simulation = sections["simulation"]
    search_samples = _positive_int(
        simulation["search_samples"], "simulation.search_samples"
    )
    final_samples = _positive_int(
        simulation["final_samples"], "simulation.final_samples"
    )
    if final_samples < search_samples:
        raise DRFPipelineError(
            "simulation.final_samples must be at least simulation.search_samples"
        )
    _non_negative_int(simulation["seed"], "simulation.seed")

    tuning = sections["tuning"]
    if tuning["method"] != TUNING_METHOD:
        raise DRFPipelineError(f"tuning.method must be '{TUNING_METHOD}'")
    _positive_int(tuning["trials"], "tuning.trials")
    folds = _positive_int(tuning["folds"], "tuning.folds")
    if folds < 2:
        raise DRFPipelineError("tuning.folds must be at least 2")
    initial_fraction = _finite_number(
        tuning["initial_fraction"], "tuning.initial_fraction"
    )
    if not 0 < initial_fraction < 1:
        raise DRFPipelineError("tuning.initial_fraction must be between 0 and 1")
    _validate_nullable_positive_int(
        tuning["decision_validation_limit"],
        "tuning.decision_validation_limit",
    )
    _validate_search_space(tuning["search_space"])

    backtest = sections["backtest"]
    _validate_nullable_positive_int(backtest["test_limit"], "backtest.test_limit")
    _positive_int(
        backtest["bootstrap_resamples"], "backtest.bootstrap_resamples"
    )
    _non_negative_int(backtest["random_state"], "backtest.random_state")
    confidence = _finite_number(backtest["confidence"], "backtest.confidence")
    if not 0 < confidence < 1:
        raise DRFPipelineError("backtest.confidence must be between 0 and 1")

    _non_blank_string(
        sections["output"]["artifact_root"], "output.artifact_root"
    )
    return root
