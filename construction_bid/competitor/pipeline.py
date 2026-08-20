from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Mapping

import numpy as np

from construction_bid.drf.pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    OTHER_CATEGORY,
    RAW_FEATURE_COLUMNS,
    DRFPipelineError,
    DRFPreprocessor,
    ModelRows,
    parse_licenses,
    site_sido,
)
from construction_bid.evaluation.optimize_bid import assess_bid, exclusive_upper_amount


MODEL_TYPES = ("random_forest", "catboost_quantile", "lightgbm_quantile")
CATEGORICAL_MODES = ("onehot", "native")
COMMON_PARAMETER_NAMES = frozenset(
    {"quantile", "safety_margin_bps", "license_min_count"}
)
MODEL_PARAMETER_NAMES = {
    "random_forest": frozenset(
        {
            "n_estimators",
            "min_samples_leaf",
            "max_samples_leaf",
            "max_depth",
            "max_features",
            "max_samples",
        }
    ),
    "catboost_quantile": frozenset(
        {"depth", "learning_rate", "l2_leaf_reg", "random_strength"}
    ),
    "lightgbm_quantile": frozenset(
        {
            "num_leaves",
            "max_depth",
            "learning_rate",
            "min_child_samples",
            "subsample",
            "colsample_bytree",
            "reg_lambda",
        }
    ),
}


def parameter_names(model_type: str) -> frozenset[str]:
    if model_type not in MODEL_TYPES:
        raise DRFPipelineError(f"Unsupported competitor model: {model_type}")
    return COMMON_PARAMETER_NAMES | MODEL_PARAMETER_NAMES[model_type]


def _require_package(module_name: str, model_type: str) -> Any:
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        raise DRFPipelineError(
            f"model.type='{model_type}' requires the '{module_name}' package; "
            "run: python -m pip install -r requirements.txt"
        ) from exc


def _category_text(value: Any) -> str:
    if value is None:
        return OTHER_CATEGORY
    text = str(value).strip()
    return text or OTHER_CATEGORY


@dataclass
class CatBoostNativePreprocessor:
    license_min_count: int = 100
    common_licenses: tuple[str, ...] = ()
    feature_names: tuple[str, ...] = ()
    categorical_feature_indices: tuple[int, ...] = ()
    fitted: bool = False

    def fit(self, rows: ModelRows) -> "CatBoostNativePreprocessor":
        rows.require(RAW_FEATURE_COLUMNS)
        if len(rows) == 0:
            raise DRFPipelineError("Cannot fit the preprocessor on zero rows")
        if self.license_min_count <= 0:
            raise DRFPipelineError("license_min_count must be positive")

        license_counts: Counter[str] = Counter()
        for value in rows.columns["license_list"]:
            license_counts.update(parse_licenses(value))
        self.common_licenses = tuple(
            sorted(
                license_name
                for license_name, count in license_counts.items()
                if count >= self.license_min_count
            )
        )
        names = [f"numeric__{name}" for name in NUMERIC_FEATURES]
        names.extend(f"category__{name}" for name in CATEGORICAL_FEATURES)
        names.extend(f"license__{name}" for name in self.common_licenses)
        names.extend(("license__RARE", "license__MISSING"))
        category_start = len(NUMERIC_FEATURES)
        self.categorical_feature_indices = tuple(
            range(category_start, category_start + len(CATEGORICAL_FEATURES))
        )
        self.feature_names = tuple(names)
        self.fitted = True
        return self

    def transform(self, rows: ModelRows) -> np.ndarray:
        if not self.fitted:
            raise DRFPipelineError("Preprocessor is not fitted")
        rows.require(RAW_FEATURE_COLUMNS)
        row_count = len(rows)
        matrix = np.zeros((row_count, len(self.feature_names)), dtype=object)

        bssamt = np.asarray(rows.columns["bssamt"], dtype=np.float64)
        numeric_values = (
            np.log(bssamt),
            np.asarray(rows.columns["sucsfbidLwltRate"], dtype=np.float64),
            np.asarray(rows.columns["possible_floor_min_ratio"], dtype=np.float64),
            np.asarray(rows.columns["possible_floor_max_ratio"], dtype=np.float64),
            np.asarray(rows.columns["license_limit_count"], dtype=np.float64),
        )
        if np.any(bssamt <= 0) or any(
            not np.isfinite(values).all() for values in numeric_values
        ):
            raise DRFPipelineError("Numeric features must be finite and bssamt positive")
        for index, values in enumerate(numeric_values):
            matrix[:, index] = values

        column = len(NUMERIC_FEATURES)
        for name in CATEGORICAL_FEATURES:
            if name == "site_sido":
                values = [site_sido(value) for value in rows.columns["cnstrtsiteRgnNm"]]
            else:
                values = [_category_text(value) for value in rows.columns[name]]
            matrix[:, column] = values
            column += 1

        common_index = {
            license_name: column + offset
            for offset, license_name in enumerate(self.common_licenses)
        }
        rare_index = column + len(self.common_licenses)
        missing_index = rare_index + 1
        for row_index, raw_value in enumerate(rows.columns["license_list"]):
            licenses = parse_licenses(raw_value)
            if not licenses:
                matrix[row_index, missing_index] = 1.0
                continue
            has_rare = False
            for license_name in licenses:
                feature_index = common_index.get(license_name)
                if feature_index is None:
                    has_rare = True
                else:
                    matrix[row_index, feature_index] = 1.0
            if has_rare:
                matrix[row_index, rare_index] = 1.0
        return matrix

    def fit_transform(self, rows: ModelRows) -> np.ndarray:
        return self.fit(rows).transform(rows)

    def to_dict(self) -> dict[str, Any]:
        if not self.fitted:
            raise DRFPipelineError("Preprocessor is not fitted")
        return {
            "kind": "catboost_native",
            "license_min_count": self.license_min_count,
            "common_licenses": list(self.common_licenses),
            "feature_names": list(self.feature_names),
            "categorical_feature_indices": list(self.categorical_feature_indices),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "CatBoostNativePreprocessor":
        preprocessor = cls(
            license_min_count=int(values["license_min_count"]),
            common_licenses=tuple(values["common_licenses"]),
            feature_names=tuple(values["feature_names"]),
            categorical_feature_indices=tuple(
                int(index) for index in values["categorical_feature_indices"]
            ),
            fitted=True,
        )
        expected_category_indices = tuple(
            range(
                len(NUMERIC_FEATURES),
                len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES),
            )
        )
        if preprocessor.categorical_feature_indices != expected_category_indices:
            raise DRFPipelineError("Saved CatBoost categorical feature order is invalid")
        return preprocessor


def build_competitor_preprocessor(
    model_type: str,
    categorical_mode: str,
    *,
    license_min_count: int,
) -> DRFPreprocessor | CatBoostNativePreprocessor:
    if categorical_mode not in CATEGORICAL_MODES:
        raise DRFPipelineError(f"Unsupported categorical mode: {categorical_mode}")
    if categorical_mode == "native":
        if model_type != "catboost_quantile":
            raise DRFPipelineError("Native categorical mode requires CatBoost")
        return CatBoostNativePreprocessor(license_min_count=license_min_count)
    return DRFPreprocessor(license_min_count=license_min_count)


def load_competitor_preprocessor(
    values: Mapping[str, Any],
) -> DRFPreprocessor | CatBoostNativePreprocessor:
    if values.get("kind") == "catboost_native":
        return CatBoostNativePreprocessor.from_dict(values)
    return DRFPreprocessor.from_dict(values)


def preprocessor_metadata(
    preprocessor: DRFPreprocessor | CatBoostNativePreprocessor,
) -> dict[str, Any]:
    values = preprocessor.to_dict()
    values.setdefault("kind", "onehot")
    return values


@dataclass
class CompetitorModel:
    model_type: str
    estimator: Any
    quantile: float
    feature_count: int | None = None
    fitted_estimators: int | None = None

    @property
    def n_features_in_(self) -> int:
        if self.feature_count is not None:
            return int(self.feature_count)
        value = getattr(self.estimator, "n_features_in_", None)
        if value is None or int(value) <= 0:
            value = getattr(self.estimator, "feature_count_", None)
        if value is None or int(value) <= 0:
            names = getattr(self.estimator, "feature_names_", ())
            value = len(names)
        if value is None or int(value) <= 0:
            raise DRFPipelineError("Saved competitor model has no feature count")
        return int(value)

    @property
    def fitted_estimators_(self) -> int:
        if self.fitted_estimators is None:
            raise DRFPipelineError("Competitor model has not been fitted")
        return int(self.fitted_estimators)

    def fit(
        self,
        features: np.ndarray,
        target: np.ndarray,
        *,
        eval_features: np.ndarray | None = None,
        eval_target: np.ndarray | None = None,
        early_stopping_rounds: int | None = None,
    ) -> "CompetitorModel":
        has_evaluation = eval_features is not None or eval_target is not None
        if has_evaluation and (eval_features is None or eval_target is None):
            raise DRFPipelineError(
                "eval_features and eval_target must be supplied together"
            )
        if early_stopping_rounds is not None and early_stopping_rounds <= 0:
            raise DRFPipelineError("early_stopping_rounds must be positive")
        if early_stopping_rounds is not None and not has_evaluation:
            raise DRFPipelineError("Early stopping requires evaluation data")

        if has_evaluation and self.model_type == "catboost_quantile":
            self.estimator.fit(
                features,
                target,
                eval_set=(eval_features, eval_target),
                early_stopping_rounds=early_stopping_rounds,
                use_best_model=True,
                verbose=False,
            )
            fitted_estimators = int(self.estimator.tree_count_)
        elif has_evaluation and self.model_type == "lightgbm_quantile":
            lightgbm = _require_package("lightgbm", self.model_type)
            callbacks = [lightgbm.log_evaluation(0)]
            if early_stopping_rounds is not None:
                callbacks.append(
                    lightgbm.early_stopping(
                        stopping_rounds=early_stopping_rounds,
                        verbose=False,
                    )
                )
            self.estimator.fit(
                features,
                target,
                eval_set=[(eval_features, eval_target)],
                callbacks=callbacks,
            )
            fitted_estimators = int(
                self.estimator.best_iteration_ or self.estimator.n_estimators_
            )
        else:
            self.estimator.fit(features, target)
            if self.model_type == "random_forest":
                fitted_estimators = len(self.estimator.estimators_)
            elif self.model_type == "catboost_quantile":
                fitted_estimators = int(self.estimator.tree_count_)
            else:
                fitted_estimators = int(self.estimator.n_estimators_)
        self.feature_count = int(np.asarray(features).shape[1])
        self.fitted_estimators = fitted_estimators
        return self

    def predict(self, features: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        features = np.asarray(features)
        if self.model_type != "random_forest":
            return np.asarray(self.estimator.predict(features), dtype=np.float64)

        if batch_size <= 0:
            raise DRFPipelineError("batch_size must be positive")
        predictions = np.empty(len(features), dtype=np.float64)
        for start in range(0, len(features), batch_size):
            end = min(start + batch_size, len(features))
            predictions[start:end] = np.asarray(
                self.estimator.predict(
                    features[start:end],
                    quantiles=self.quantile,
                    weighted_quantile=True,
                    weighted_leaves=True,
                    aggregate_leaves_first=True,
                ),
                dtype=np.float64,
            )
        return predictions


def build_competitor_model(
    model_type: str,
    params: Mapping[str, Any],
    *,
    n_estimators: int,
    random_state: int,
    categorical_feature_indices: tuple[int, ...] = (),
) -> CompetitorModel:
    if model_type not in MODEL_TYPES:
        raise DRFPipelineError(f"Unsupported competitor model: {model_type}")
    if n_estimators <= 0:
        raise DRFPipelineError("n_estimators must be positive")
    quantile = float(params["quantile"])
    if not 0.0 < quantile < 1.0:
        raise DRFPipelineError("quantile must be between 0 and 1")

    if model_type == "random_forest":
        quantile_forest = _require_package("quantile_forest", model_type)
        estimator = quantile_forest.RandomForestQuantileRegressor(
            n_estimators=n_estimators,
            default_quantiles=quantile,
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_samples_leaf=int(params["max_samples_leaf"]),
            max_depth=(
                None if params.get("max_depth") is None else int(params["max_depth"])
            ),
            max_features=float(params["max_features"]),
            max_samples=float(params["max_samples"]),
            bootstrap=True,
            n_jobs=-1,
            random_state=random_state,
        )
    elif model_type == "catboost_quantile":
        catboost = _require_package("catboost", model_type)
        estimator = catboost.CatBoostRegressor(
            loss_function=f"Quantile:alpha={quantile}",
            iterations=n_estimators,
            depth=int(params["depth"]),
            learning_rate=float(params["learning_rate"]),
            l2_leaf_reg=float(params["l2_leaf_reg"]),
            random_strength=float(params["random_strength"]),
            random_seed=random_state,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
            cat_features=list(categorical_feature_indices) or None,
        )
    else:
        lightgbm = _require_package("lightgbm", model_type)
        estimator = lightgbm.LGBMRegressor(
            objective="quantile",
            alpha=quantile,
            n_estimators=n_estimators,
            num_leaves=int(params["num_leaves"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            min_child_samples=int(params["min_child_samples"]),
            subsample=float(params["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(params["colsample_bytree"]),
            reg_lambda=float(params["reg_lambda"]),
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        )
    return CompetitorModel(model_type, estimator, quantile)


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, quantile: float) -> float:
    residual = np.asarray(actual, dtype=np.float64) - np.asarray(
        predicted, dtype=np.float64
    )
    return float(np.mean(np.maximum(quantile * residual, (quantile - 1.0) * residual)))


def backtest_competitor_model(
    model: CompetitorModel,
    features: np.ndarray,
    actual_floors: np.ndarray,
    actual_competitors: np.ndarray,
    basis_amounts: np.ndarray,
    *,
    safety_margin_bps: float,
    batch_size: int = 512,
    include_predictions: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, list[Any]]]:
    features = np.asarray(features)
    floors = np.asarray(actual_floors, dtype=np.float64)
    competitors = np.asarray(actual_competitors, dtype=np.float64)
    amounts = np.asarray(basis_amounts, dtype=np.int64)
    if not (len(features) == len(floors) == len(competitors) == len(amounts)):
        raise DRFPipelineError("Competitor backtest arrays have different row counts")
    if len(features) == 0:
        raise DRFPipelineError("Competitor backtest requires at least one row")
    if not math.isfinite(safety_margin_bps) or safety_margin_bps < 0:
        raise DRFPipelineError("safety_margin_bps must be finite and non-negative")

    predicted_c = model.predict(features, batch_size=batch_size)
    if predicted_c.shape != competitors.shape or not np.isfinite(predicted_c).all():
        raise DRFPipelineError("Competitor predictions are invalid")
    bid_ratios = predicted_c - safety_margin_bps / 10_000.0
    bid_amounts = np.fromiter(
        (
            max(exclusive_upper_amount(float(ratio), int(amount)) - 1, 0)
            for ratio, amount in zip(bid_ratios, amounts, strict=True)
        ),
        dtype=np.int64,
        count=len(bid_ratios),
    )
    actual_bid_ratios = bid_amounts / amounts

    outcomes = [
        assess_bid(int(q), float(f), float(c), int(b))
        for q, f, c, b in zip(
            bid_amounts, floors, competitors, amounts, strict=True
        )
    ]
    counts = Counter(outcomes)
    rows = len(features)
    errors = predicted_c - competitors
    metrics = {
        "rows": rows,
        "interval_hits": counts["interval_hit"],
        "below_floor": counts["below_floor"],
        "above_competitor": counts["above_competitor"],
        "interval_hit_rate": counts["interval_hit"] / rows,
        "below_floor_rate": counts["below_floor"] / rows,
        "above_competitor_rate": counts["above_competitor"] / rows,
        "competitor_mae_bps": float(np.mean(np.abs(errors)) * 10_000.0),
        "competitor_bias_bps": float(np.mean(errors) * 10_000.0),
        "quantile_coverage": float(np.mean(competitors <= predicted_c)),
        "pinball_loss_bps": pinball_loss(
            competitors, predicted_c, model.quantile
        )
        * 10_000.0,
        "mean_predicted_competitor_ratio": float(predicted_c.mean()),
        "mean_recommended_ratio": float(actual_bid_ratios.mean()),
        "mean_floor_margin_bps": float(
            np.mean((actual_bid_ratios - floors) * 10_000.0)
        ),
        "mean_competitor_margin_bps": float(
            np.mean((competitors - actual_bid_ratios) * 10_000.0)
        ),
    }
    if not include_predictions:
        return metrics
    return metrics, {
        "predicted_competitor_ratio": predicted_c.tolist(),
        "recommended_bid_amount": bid_amounts.tolist(),
        "recommended_bid_ratio": actual_bid_ratios.tolist(),
        "outcome": outcomes,
    }
