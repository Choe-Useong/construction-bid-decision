from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import duckdb
import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from construction_bid.bid_mc.reserve_floor import (
    ReserveFloorSpec,
    simulate_reserve_floors,
)
from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import (
    bootstrap_strategy_metrics,
    write_records_parquet,
)
from construction_bid.evaluation.optimize_bid import assess_bid, exclusive_upper_amount


DEFAULT_MODEL_BASE = Path("data") / "derived" / "model_base.parquet"
DEFAULT_QUANTILES = (
    0.005,
    0.01,
    0.02,
    0.05,
    0.10,
    0.20,
    0.35,
    0.50,
    0.65,
    0.80,
    0.90,
    0.95,
    0.98,
    0.99,
)

BASE_NUMERIC_FEATURES = (
    "log_basis_amount",
    "log_estimated_price",
    "estimated_to_basis_ratio",
    "lower_rate",
    "a_value_ratio",
    "floor_range_min",
    "floor_range_max",
    "floor_range_width",
    "license_limit_count",
    "theory_floor_ratio_q10",
    "theory_floor_ratio_q50",
    "theory_floor_ratio_q90",
    "theory_floor_ratio_std",
)
MARKET_NUMERIC_FEATURES = (
    "prior_market_log_count",
    "prior_c_position_q25",
    "prior_c_position_median",
    "prior_c_position_q75",
    "prior_participants_median",
)
CATEGORICAL_FEATURES = (
    "site_region",
    "notice_institution",
    "demand_institution",
    "bid_method",
    "contract_method",
    "award_method_code",
    "planned_price_method",
    "main_construction_type",
    "industry_limit",
    "renotice",
    "regional_joint_contract",
    "joint_contract_method",
)


@dataclass(frozen=True)
class TheoreticalFloorDistribution:
    position_quantiles: np.ndarray
    ratio_summary: np.ndarray
    summary_feature_names: tuple[str, ...]


@dataclass(frozen=True)
class LinearQuantileBundle:
    preprocessor: ColumnTransformer
    models: tuple[QuantileRegressor, ...]
    quantiles: tuple[float, ...]
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class OptimizationResult:
    positions: np.ndarray
    probabilities: np.ndarray
    order_violation_rates: np.ndarray


def parse_quantiles(value: str) -> tuple[float, ...]:
    try:
        quantiles = tuple(sorted({float(item.strip()) for item in value.split(",")}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "quantiles must be comma-separated numbers"
        ) from exc
    if len(quantiles) < 3 or any(not 0.0 < item < 1.0 for item in quantiles):
        raise argparse.ArgumentTypeError(
            "quantiles must contain at least three values strictly between 0 and 1"
        )
    return quantiles


def parse_alpha_grid(value: str) -> tuple[float, ...]:
    try:
        values = tuple(sorted({float(item.strip()) for item in value.split(",")}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "alpha grid must be comma-separated numbers"
        ) from exc
    if not values or any(item < 0.0 or not math.isfinite(item) for item in values):
        raise argparse.ArgumentTypeError(
            "alpha grid must contain finite non-negative values"
        )
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit a linear C-distribution baseline and choose q by maximizing "
            "the theoretical CDF_F(q) - predicted CDF_C(q)."
        )
    )
    parser.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument(
        "--required-license", default="철근ㆍ콘크리트공사업/4994"
    )
    parser.add_argument("--site-region-prefix", default="강원")
    parser.add_argument(
        "--all-training-regions",
        action="store_true",
        help="Remove the training-pool site-region filter.",
    )
    parser.add_argument(
        "--evaluation-region-prefix",
        help="Restrict validation and test rows while retaining the wider training pool.",
    )
    parser.add_argument(
        "--max-estimated-price-exclusive", type=int, default=400_000_000
    )
    parser.add_argument("--reserve-range-tolerance-pct", type=float, default=0.02)
    parser.add_argument("--train-end-exclusive", default="2026-01-01")
    parser.add_argument("--validation-end-exclusive", default="2026-04-01")
    parser.add_argument("--quantiles", type=parse_quantiles, default=DEFAULT_QUANTILES)
    parser.add_argument("--alpha", type=float, default=0.001)
    parser.add_argument(
        "--alpha-grid",
        type=parse_alpha_grid,
        help=(
            "Screen regularization values on validation pinball loss at the "
            "0.1, 0.5 and 0.9 quantiles before fitting the full distribution."
        ),
    )
    parser.add_argument("--category-min-frequency", type=int, default=10)
    parser.add_argument("--theory-samples", type=int, default=4_096)
    parser.add_argument("--grid-step", type=float, default=0.001)
    parser.add_argument(
        "--market-stats", choices=("none", "rolling"), default="none"
    )
    parser.add_argument("--market-history-days", type=int, default=365)
    parser.add_argument("--market-history-min-count", type=int, default=30)
    parser.add_argument("--baseline-position", type=float, default=0.319)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    try:
        train_end = np.datetime64(args.train_end_exclusive)
        validation_end = np.datetime64(args.validation_end_exclusive)
    except ValueError as exc:
        raise DRFPipelineError("split dates must be valid ISO dates") from exc
    if train_end >= validation_end:
        raise DRFPipelineError("train end must be before validation end")
    if args.max_estimated_price_exclusive is not None:
        if args.max_estimated_price_exclusive <= 0:
            raise DRFPipelineError("maximum estimated price must be positive")
    if not 0.0 <= args.reserve_range_tolerance_pct <= 0.1:
        raise DRFPipelineError("reserve range tolerance must be between 0 and 0.1")
    if args.alpha < 0.0 or not math.isfinite(args.alpha):
        raise DRFPipelineError("alpha must be finite and non-negative")
    if args.category_min_frequency <= 0:
        raise DRFPipelineError("category minimum frequency must be positive")
    if args.theory_samples < 128:
        raise DRFPipelineError("theory samples must be at least 128")
    if not 0.0 < args.grid_step <= 0.02:
        raise DRFPipelineError("grid step must be in (0, 0.02]")
    if args.market_history_days <= 0 or args.market_history_min_count <= 0:
        raise DRFPipelineError("market history settings must be positive")
    if not 0.0 <= args.baseline_position <= 1.0:
        raise DRFPipelineError("baseline position must be between zero and one")
    if args.bootstrap_resamples <= 0:
        raise DRFPipelineError("bootstrap resamples must be positive")


def _default_artifact_dir(market_stats: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path("artifacts")
        / "runs"
        / f"linear_cdf_baseline_{market_stats}"
        / timestamp
    )


def _category(values: Iterable[Any]) -> np.ndarray:
    return np.asarray(
        [
            "__MISSING__"
            if value is None or not str(value).strip()
            else str(value).strip()
            for value in values
        ],
        dtype=object,
    )


def load_rows(args: argparse.Namespace) -> dict[str, np.ndarray]:
    path = args.model_base.resolve()
    if not path.is_file():
        raise DRFPipelineError(f"model base not found: {path}")
    conditions = [
        "is_competitor_model_eligible",
        "is_standard_bid_scope",
        "reserve_total_count = 15",
        "reserve_drawn_count = 4",
        "abs(least(rsrvtnPrceRngBgnRate, rsrvtnPrceRngEndRate) + 3.0) <= ?",
        "abs(greatest(rsrvtnPrceRngBgnRate, rsrvtnPrceRngEndRate) - 3.0) <= ?",
    ]
    parameters: list[Any] = [
        str(path),
        float(args.reserve_range_tolerance_pct),
        float(args.reserve_range_tolerance_pct),
    ]
    if args.required_license:
        conditions.append(
            "list_contains(string_split(coalesce(license_list, ''), ' | '), ?)"
        )
        parameters.append(args.required_license.strip())
    if args.site_region_prefix:
        conditions.append("starts_with(coalesce(cnstrtsiteRgnNm, ''), ?)")
        parameters.append(args.site_region_prefix.strip())
    if args.max_estimated_price_exclusive is not None:
        conditions.append("presmptPrce < ?")
        parameters.append(int(args.max_estimated_price_exclusive))

    query = f"""
        SELECT
            bidNtceNo::VARCHAR AS notice_no,
            bidNtceOrd::VARCHAR AS notice_order,
            bidClsfcNo::VARCHAR AS classification_no,
            rbidNo::VARCHAR AS rebid_no,
            rlOpengDt AS opening_date,
            bssamt::BIGINT AS basis_amount,
            presmptPrce::DOUBLE AS estimated_price,
            sucsfbidLwltRate::DOUBLE AS lower_rate,
            coalesce(a_value_total, 0)::BIGINT AS a_value_total,
            coalesce(a_value_ratio, 0)::DOUBLE AS a_value_ratio,
            possible_floor_min_ratio::DOUBLE AS floor_range_min,
            possible_floor_max_ratio::DOUBLE AS floor_range_max,
            coalesce(license_limit_count, 0)::DOUBLE AS license_limit_count,
            cnstrtsiteRgnNm::VARCHAR AS site_region,
            ntceInsttCd::VARCHAR AS notice_institution,
            dminsttCd::VARCHAR AS demand_institution,
            bidMethdNm::VARCHAR AS bid_method,
            cntrctCnclsMthdNm::VARCHAR AS contract_method,
            sucsfbidMthdCd::VARCHAR AS award_method_code,
            prearngPrceDcsnMthdNm::VARCHAR AS planned_price_method,
            mainCnsttyNm::VARCHAR AS main_construction_type,
            indstrytyLmtYn::VARCHAR AS industry_limit,
            reNtceYn::VARCHAR AS renotice,
            rgnDutyJntcontrctYn::VARCHAR AS regional_joint_contract,
            cmmnSpldmdMethdNm::VARCHAR AS joint_contract_method,
            post_prtcptCnum::DOUBLE AS participants,
            target_actual_floor_ratio::DOUBLE AS actual_floor_ratio,
            target_valid_bid_ratio::DOUBLE AS actual_competitor_ratio
        FROM read_parquet(?)
        WHERE {' AND '.join(conditions)}
        ORDER BY rlOpengDt, bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo
    """
    connection = duckdb.connect()
    try:
        result = connection.execute(query, parameters).fetchnumpy()
    except duckdb.Error as exc:
        raise DRFPipelineError(f"could not read model base: {exc}") from exc
    finally:
        connection.close()
    rows = {name: np.asarray(values) for name, values in result.items()}
    if not rows or len(rows["opening_date"]) == 0:
        raise DRFPipelineError("scope produced zero rows")
    return rows


def _selected_rate_ticks(*, samples: int, seed: int) -> np.ndarray:
    template = ReserveFloorSpec(
        basis_amount=100_000_000,
        a_value_total=0,
        lower_rate_pct=100,
    )
    draws = simulate_reserve_floors(template, samples=samples, seed=seed)
    return np.asarray(
        [
            [int(rate * 1_000) for rate in draw.selected_candidate_rates_pct]
            for draw in draws
        ],
        dtype=np.int64,
    )


def theoretical_floor_distribution(
    rows: dict[str, np.ndarray],
    quantiles: Sequence[float],
    *,
    samples: int,
    seed: int,
) -> TheoreticalFloorDistribution:
    levels = np.asarray(quantiles, dtype=np.float64)
    if levels.ndim != 1 or len(levels) < 3:
        raise ValueError("at least three quantiles are required")
    if np.any(levels <= 0.0) or np.any(levels >= 1.0):
        raise ValueError("quantiles must be strictly between zero and one")
    ticks = _selected_rate_ticks(samples=samples, seed=seed)
    basis = np.asarray(rows["basis_amount"], dtype=np.int64)
    a_values = np.asarray(rows["a_value_total"], dtype=np.int64)
    lower_rates = np.asarray(rows["lower_rate"], dtype=np.float64)
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    width = maximum - minimum
    if (
        np.any(basis <= 0)
        or np.any(a_values < 0)
        or np.any(a_values > basis)
        or np.any(lower_rates <= 0.0)
        or np.any(width <= 0.0)
    ):
        raise DRFPipelineError("invalid floor-distribution input values")

    floor_quantiles = np.empty((len(basis), len(levels)), dtype=np.float64)
    ratio_summary = np.empty((len(basis), 4), dtype=np.float64)
    amount_denominator = 100_000 * 100
    for index in range(len(basis)):
        scaled = basis[index] * (100_000 + ticks)
        candidate_amounts = (
            (scaled + amount_denominator - 1) // amount_denominator
        ) * 100
        planned_amounts = candidate_amounts.sum(axis=1) // 4
        floor_ratios = (
            a_values[index]
            + (planned_amounts - a_values[index]) * lower_rates[index] / 100.0
        ) / basis[index]
        positions = (floor_ratios - minimum[index]) / width[index]
        floor_quantiles[index] = np.quantile(positions, levels)
        q10, q50, q90 = np.quantile(floor_ratios, (0.10, 0.50, 0.90))
        ratio_summary[index] = (q10, q50, q90, float(np.std(floor_ratios)))
    return TheoreticalFloorDistribution(
        position_quantiles=floor_quantiles,
        ratio_summary=ratio_summary,
        summary_feature_names=(
            "theory_floor_ratio_q10",
            "theory_floor_ratio_q50",
            "theory_floor_ratio_q90",
            "theory_floor_ratio_std",
        ),
    )


def strict_rolling_market_features(
    opening_dates: np.ndarray,
    c_positions: np.ndarray,
    participants: np.ndarray,
    *,
    history_days: int,
    min_count: int,
) -> np.ndarray:
    dates = np.asarray(opening_dates, dtype="datetime64[us]")
    competitors = np.asarray(c_positions, dtype=np.float64)
    counts = np.asarray(participants, dtype=np.float64)
    if len(dates) != len(competitors) or len(dates) != len(counts):
        raise ValueError("rolling market arrays have different lengths")
    if len(dates) and np.any(dates[1:] < dates[:-1]):
        raise ValueError("rolling market rows must be chronological")
    output = np.full((len(dates), len(MARKET_NUMERIC_FEATURES)), np.nan)
    window = np.timedelta64(history_days, "D")
    left = 0
    start = 0
    while start < len(dates):
        end = start + 1
        while end < len(dates) and dates[end] == dates[start]:
            end += 1
        cutoff = dates[start] - window
        while left < start and dates[left] < cutoff:
            left += 1
        history = competitors[left:start]
        if len(history) >= min_count:
            output[start:end, 0] = math.log1p(len(history))
            output[start:end, 1:4] = np.quantile(history, (0.25, 0.50, 0.75))
            finite_counts = counts[left:start][np.isfinite(counts[left:start])]
            if len(finite_counts):
                output[start:end, 4] = np.median(finite_counts)
        start = end
    return output


def build_feature_matrix(
    rows: dict[str, np.ndarray],
    theoretical: TheoreticalFloorDistribution,
    *,
    market_stats: str,
    market_history_days: int = 365,
    market_history_min_count: int = 30,
) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...], tuple[int, ...]]:
    basis = np.asarray(rows["basis_amount"], dtype=np.float64)
    estimated = np.asarray(rows["estimated_price"], dtype=np.float64)
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    numeric_columns = [
        np.log(basis),
        np.log(estimated),
        estimated / basis,
        np.asarray(rows["lower_rate"], dtype=np.float64),
        np.asarray(rows["a_value_ratio"], dtype=np.float64),
        minimum,
        maximum,
        maximum - minimum,
        np.asarray(rows["license_limit_count"], dtype=np.float64),
    ]
    numeric_columns.extend(
        theoretical.ratio_summary[:, index]
        for index in range(theoretical.ratio_summary.shape[1])
    )
    numeric_names = list(BASE_NUMERIC_FEATURES)
    if market_stats == "rolling":
        c_positions = (
            np.asarray(rows["actual_competitor_ratio"], dtype=np.float64) - minimum
        ) / (maximum - minimum)
        rolling = strict_rolling_market_features(
            rows["opening_date"],
            c_positions,
            np.asarray(rows["participants"], dtype=np.float64),
            history_days=market_history_days,
            min_count=market_history_min_count,
        )
        numeric_columns.extend(
            rolling[:, index] for index in range(rolling.shape[1])
        )
        numeric_names.extend(MARKET_NUMERIC_FEATURES)
    numeric_matrix = np.column_stack(numeric_columns).astype(object)
    categorical = [_category(rows[name]) for name in CATEGORICAL_FEATURES]
    matrix = np.column_stack([numeric_matrix, *categorical])
    numeric_indices = tuple(range(len(numeric_names)))
    categorical_indices = tuple(range(len(numeric_names), matrix.shape[1]))
    return (
        matrix,
        (*numeric_names, *CATEGORICAL_FEATURES),
        numeric_indices,
        categorical_indices,
    )


def fit_linear_quantile_models(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    feature_names: tuple[str, ...],
    numeric_indices: tuple[int, ...],
    categorical_indices: tuple[int, ...],
    quantiles: Sequence[float],
    alpha: float,
    category_min_frequency: int,
) -> LinearQuantileBundle:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=category_min_frequency,
        sparse_output=True,
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(numeric_indices)),
            ("categorical", categorical_pipeline, list(categorical_indices)),
        ],
        sparse_threshold=1.0,
    )
    transformed = preprocessor.fit_transform(features)
    target_values = np.asarray(targets, dtype=np.float64)
    if not np.isfinite(target_values).all():
        raise DRFPipelineError("C-position target contains non-finite values")
    models: list[QuantileRegressor] = []
    for quantile in quantiles:
        print(f"[linear C] fitting quantile {quantile:g}")
        model = QuantileRegressor(
            quantile=float(quantile),
            alpha=float(alpha),
            solver="highs",
        )
        model.fit(transformed, target_values)
        models.append(model)
    return LinearQuantileBundle(
        preprocessor=preprocessor,
        models=tuple(models),
        quantiles=tuple(float(value) for value in quantiles),
        feature_names=feature_names,
    )


def predict_quantiles(
    bundle: LinearQuantileBundle, features: np.ndarray
) -> np.ndarray:
    transformed = bundle.preprocessor.transform(features)
    predictions = np.column_stack(
        [model.predict(transformed) for model in bundle.models]
    )
    if not np.isfinite(predictions).all():
        raise DRFPipelineError("linear C model produced non-finite predictions")
    return monotonize_quantiles(predictions)


def multi_quantile_pinball_loss(
    actual: np.ndarray,
    predicted: np.ndarray,
    quantile_levels: Sequence[float],
) -> float:
    targets = np.asarray(actual, dtype=np.float64)[:, None]
    predictions = np.asarray(predicted, dtype=np.float64)
    levels = np.asarray(quantile_levels, dtype=np.float64)[None, :]
    if predictions.shape != (len(targets), levels.shape[1]):
        raise ValueError("pinball inputs have incompatible shapes")
    residual = targets - predictions
    return float(np.mean(np.maximum(levels * residual, (levels - 1.0) * residual)))


def _alpha_candidate_diagnostics(
    bundle: LinearQuantileBundle,
    features: np.ndarray,
    targets: np.ndarray,
) -> dict[str, Any]:
    predictions = predict_quantiles(bundle, features)
    levels = np.asarray(bundle.quantiles, dtype=np.float64)
    actual = np.asarray(targets, dtype=np.float64)
    median_index = int(np.argmin(np.abs(levels - 0.5)))
    predicted_median = predictions[:, median_index]
    if np.std(predicted_median) > 0.0 and np.std(actual) > 0.0:
        correlation = float(np.corrcoef(actual, predicted_median)[0, 1])
    else:
        correlation = None
    nonzero = [
        int(np.count_nonzero(np.abs(np.asarray(model.coef_)) > 1e-12))
        for model in bundle.models
    ]
    return {
        "pinball_loss": multi_quantile_pinball_loss(
            actual, predictions, bundle.quantiles
        ),
        "coverage": {
            f"q{int(round(level * 100)):02d}": float(
                np.mean(actual <= predictions[:, index])
            )
            for index, level in enumerate(levels)
        },
        "predicted_median_std": float(np.std(predicted_median)),
        "predicted_median_actual_correlation": correlation,
        "nonzero_coefficients": nonzero,
        "nonzero_coefficients_total": int(sum(nonzero)),
    }


def select_alpha(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    validation_features: np.ndarray,
    validation_targets: np.ndarray,
    *,
    feature_names: tuple[str, ...],
    numeric_indices: tuple[int, ...],
    categorical_indices: tuple[int, ...],
    alpha_grid: Sequence[float],
    category_min_frequency: int,
) -> tuple[float, dict[str, Any]]:
    screen_quantiles = (0.10, 0.50, 0.90)
    candidates: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        print(f"[alpha screen] alpha={alpha:g}")
        bundle = fit_linear_quantile_models(
            train_features,
            train_targets,
            feature_names=feature_names,
            numeric_indices=numeric_indices,
            categorical_indices=categorical_indices,
            quantiles=screen_quantiles,
            alpha=float(alpha),
            category_min_frequency=category_min_frequency,
        )
        diagnostics = _alpha_candidate_diagnostics(
            bundle, validation_features, validation_targets
        )
        candidates.append({"alpha": float(alpha), **diagnostics})
    selected = min(
        candidates,
        key=lambda item: (
            item["pinball_loss"],
            abs(item["coverage"]["q50"] - 0.5),
            -item["alpha"],
        ),
    )
    return float(selected["alpha"]), {
        "method": "validation_multi_quantile_pinball",
        "screen_quantiles": list(screen_quantiles),
        "candidates": candidates,
        "selected_alpha": float(selected["alpha"]),
    }


def monotonize_quantiles(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("quantile values must be a finite matrix")
    return np.maximum.accumulate(matrix, axis=1)


def _cdf_from_quantiles(
    grid: np.ndarray, values: np.ndarray, levels: np.ndarray
) -> np.ndarray:
    unique_values = np.unique(values)
    unique_levels = np.asarray(
        [np.max(levels[values == value]) for value in unique_values],
        dtype=np.float64,
    )
    return np.interp(
        grid,
        unique_values,
        unique_levels,
        left=0.0,
        right=1.0,
    )


def optimize_cdf_difference(
    floor_quantiles: np.ndarray,
    competitor_quantiles: np.ndarray,
    quantile_levels: Sequence[float],
    *,
    grid_step: float,
) -> OptimizationResult:
    floors = monotonize_quantiles(floor_quantiles)
    competitors = monotonize_quantiles(competitor_quantiles)
    levels = np.asarray(quantile_levels, dtype=np.float64)
    if floors.shape != competitors.shape:
        raise ValueError("F and C quantile matrices have different shapes")
    if floors.shape[1] != len(levels):
        raise ValueError("quantile matrix width does not match quantile levels")
    grid = np.arange(0.0, 1.0 + grid_step * 0.5, grid_step)
    positions = np.empty(len(floors), dtype=np.float64)
    probabilities = np.empty(len(floors), dtype=np.float64)
    violations = np.empty(len(floors), dtype=np.float64)
    for index in range(len(floors)):
        floor_cdf = _cdf_from_quantiles(grid, floors[index], levels)
        competitor_cdf = _cdf_from_quantiles(grid, competitors[index], levels)
        difference = floor_cdf - competitor_cdf
        success = np.maximum(difference, 0.0)
        best_probability = float(np.max(success))
        best = np.flatnonzero(
            np.isclose(success, best_probability, rtol=0.0, atol=1e-12)
        )
        positions[index] = float(grid[int(best[-1])])
        probabilities[index] = best_probability
        violations[index] = float(np.mean(difference < -1e-12))
    return OptimizationResult(positions, probabilities, violations)


def _decision_metrics(
    positions: np.ndarray,
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
) -> tuple[dict[str, Any], list[str], np.ndarray, np.ndarray]:
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)[indices]
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)[indices]
    basis = np.asarray(rows["basis_amount"], dtype=np.int64)[indices]
    ratios = minimum + np.asarray(positions) * (maximum - minimum)
    amounts = np.asarray(
        [
            max(exclusive_upper_amount(float(ratio), int(amount)) - 1, 0)
            for ratio, amount in zip(ratios, basis, strict=True)
        ],
        dtype=np.int64,
    )
    actual_ratios = amounts / basis
    floors = np.asarray(rows["actual_floor_ratio"], dtype=np.float64)[indices]
    competitors = np.asarray(
        rows["actual_competitor_ratio"], dtype=np.float64
    )[indices]
    outcomes = [
        assess_bid(int(q), float(f), float(c), int(b))
        for q, f, c, b in zip(
            amounts, floors, competitors, basis, strict=True
        )
    ]
    hits = outcomes.count("interval_hit")
    below = outcomes.count("below_floor")
    above = outcomes.count("above_competitor")
    metrics = {
        "rows": len(outcomes),
        "interval_hits": hits,
        "below_floor": below,
        "above_competitor": above,
        "interval_hit_rate": hits / len(outcomes),
        "below_floor_rate": below / len(outcomes),
        "above_competitor_rate": above / len(outcomes),
        "mean_position": float(np.mean(positions)),
        "median_position": float(np.median(positions)),
        "mean_bid_ratio": float(np.mean(actual_ratios)),
    }
    return metrics, outcomes, amounts, actual_ratios


def time_partitions(
    opening_dates: np.ndarray,
    site_regions: np.ndarray,
    *,
    train_end_exclusive: str,
    validation_end_exclusive: str,
    evaluation_region_prefix: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dates = np.asarray(opening_dates, dtype="datetime64[us]")
    regions = _category(site_regions)
    train_end = np.datetime64(train_end_exclusive)
    validation_end = np.datetime64(validation_end_exclusive)
    if evaluation_region_prefix:
        prefix = evaluation_region_prefix.strip()
        evaluation_scope = np.fromiter(
            (str(value).startswith(prefix) for value in regions),
            dtype=bool,
            count=len(regions),
        )
    else:
        evaluation_scope = np.ones(len(dates), dtype=bool)
    train = np.flatnonzero(dates < train_end)
    validation = np.flatnonzero(
        (dates >= train_end) & (dates < validation_end) & evaluation_scope
    )
    final_train = np.flatnonzero(dates < validation_end)
    test = np.flatnonzero((dates >= validation_end) & evaluation_scope)
    return train, validation, final_train, test


def paired_hit_bootstrap(
    model_outcomes: Sequence[str],
    baseline_outcomes: Sequence[str],
    cluster_ids: Sequence[str],
    *,
    resamples: int,
    random_state: int,
) -> dict[str, Any]:
    if not (
        len(model_outcomes) == len(baseline_outcomes) == len(cluster_ids)
    ) or not model_outcomes:
        raise ValueError("paired bootstrap inputs must have equal non-zero lengths")
    clusters: dict[str, list[float]] = {}
    for model, baseline, cluster in zip(
        model_outcomes, baseline_outcomes, cluster_ids, strict=True
    ):
        clusters.setdefault(str(cluster), []).append(
            float(model == "interval_hit") - float(baseline == "interval_hit")
        )
    sums = np.asarray([sum(values) for values in clusters.values()])
    sizes = np.asarray([len(values) for values in clusters.values()])
    rng = np.random.default_rng(random_state)
    differences = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selected = rng.integers(0, len(sums), size=len(sums))
        differences[index] = sums[selected].sum() / sizes[selected].sum()
    return {
        "point_difference": float(sums.sum() / sizes.sum()),
        "ci_lower": float(np.quantile(differences, 0.025)),
        "ci_upper": float(np.quantile(differences, 0.975)),
        "probability_model_better": float(np.mean(differences > 0.0)),
        "resamples": int(resamples),
    }


def _evaluate_partition(
    bundle: LinearQuantileBundle,
    features: np.ndarray,
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
    floor_quantiles: np.ndarray,
    *,
    grid_step: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    predicted_c = predict_quantiles(bundle, features)
    decision = optimize_cdf_difference(
        floor_quantiles,
        predicted_c,
        bundle.quantiles,
        grid_step=grid_step,
    )
    metrics, outcomes, amounts, ratios = _decision_metrics(
        decision.positions, rows, indices
    )
    metrics["mean_estimated_success_probability"] = float(
        np.mean(decision.probabilities)
    )
    metrics["mean_cdf_order_violation_rate"] = float(
        np.mean(decision.order_violation_rates)
    )
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)[indices]
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)[indices]
    width = maximum - minimum
    actual_floor = np.asarray(rows["actual_floor_ratio"], dtype=np.float64)[indices]
    actual_c = np.asarray(rows["actual_competitor_ratio"], dtype=np.float64)[indices]
    records: list[dict[str, Any]] = []
    for local, row_index in enumerate(indices):
        records.append(
            {
                "notice_no": str(rows["notice_no"][row_index]),
                "notice_order": str(rows["notice_order"][row_index]),
                "classification_no": str(rows["classification_no"][row_index]),
                "rebid_no": str(rows["rebid_no"][row_index]),
                "opening_date": str(rows["opening_date"][row_index]),
                "basis_amount": int(rows["basis_amount"][row_index]),
                "recommended_position": float(decision.positions[local]),
                "recommended_bid_amount": int(amounts[local]),
                "recommended_bid_ratio": float(ratios[local]),
                "estimated_success_probability": float(
                    decision.probabilities[local]
                ),
                "cdf_order_violation_rate": float(
                    decision.order_violation_rates[local]
                ),
                "actual_floor_position": float(
                    (actual_floor[local] - minimum[local]) / width[local]
                ),
                "actual_competitor_position": float(
                    (actual_c[local] - minimum[local]) / width[local]
                ),
                "predicted_c_q10": float(
                    np.interp(0.10, bundle.quantiles, predicted_c[local])
                ),
                "predicted_c_q50": float(
                    np.interp(0.50, bundle.quantiles, predicted_c[local])
                ),
                "predicted_c_q90": float(
                    np.interp(0.90, bundle.quantiles, predicted_c[local])
                ),
                "outcome": outcomes[local],
            }
        )
    return metrics, records, outcomes


def _write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    validation = report["validation_metrics"]
    test = report["test_metrics"]
    baseline = report["fixed_position_baseline_metrics"]
    comparison = report["paired_model_minus_baseline"]
    lines = [
        "# Linear CDF Baseline",
        "",
        "The official theoretical F distribution is combined with a linear "
        "multi-quantile prediction of the marginal C distribution.",
        "",
        "## Split",
        "",
        f"- Train: {report['date_split']['train_rows']:,} rows",
        f"- Validation: {report['date_split']['validation_rows']:,} rows",
        f"- Test: {report['date_split']['test_rows']:,} rows",
        "",
        "## Results",
        "",
        f"- Validation hit rate: {validation['interval_hit_rate']:.4%}",
        f"- Test hit rate: {test['interval_hit_rate']:.4%}",
        f"- Test below-floor rate: {test['below_floor_rate']:.4%}",
        f"- Test above-competitor rate: {test['above_competitor_rate']:.4%}",
        f"- Fixed-position baseline hit rate: {baseline['interval_hit_rate']:.4%}",
        f"- Paired difference: {comparison['point_difference']:.4%}",
        f"- Paired 95% CI: {comparison['ci_lower']:.4%} to {comparison['ci_upper']:.4%}",
        "",
        "## Interpretation Limits",
        "",
        "- C is modeled only from completed openings with a valid competitor bid.",
        "- The inspected test period is a development diagnostic, not a fresh final holdout.",
        "- CDF order violations are reported because separate marginal models need not "
        "perfectly preserve F <= C.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_parser().parse_args()
    _validate_args(args)
    if args.all_training_regions:
        args.site_region_prefix = None
    if args.artifact_dir is None:
        args.artifact_dir = _default_artifact_dir(args.market_stats)
    if args.smoke_test:
        args.theory_samples = min(args.theory_samples, 256)
        args.bootstrap_resamples = min(args.bootstrap_resamples, 100)

    rows = load_rows(args)
    dates = np.asarray(rows["opening_date"], dtype="datetime64[us]")
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    c_positions = (
        np.asarray(rows["actual_competitor_ratio"], dtype=np.float64) - minimum
    ) / (maximum - minimum)
    theoretical = theoretical_floor_distribution(
        rows,
        args.quantiles,
        samples=args.theory_samples,
        seed=args.random_state,
    )
    features, feature_names, numeric_indices, categorical_indices = (
        build_feature_matrix(
            rows,
            theoretical,
            market_stats=args.market_stats,
            market_history_days=args.market_history_days,
            market_history_min_count=args.market_history_min_count,
        )
    )

    train, validation, final_train, test = time_partitions(
        dates,
        rows["site_region"],
        train_end_exclusive=args.train_end_exclusive,
        validation_end_exclusive=args.validation_end_exclusive,
        evaluation_region_prefix=args.evaluation_region_prefix,
    )
    if min(len(train), len(validation), len(test)) == 0:
        raise DRFPipelineError(
            "empty date partition: "
            f"train={len(train)}, validation={len(validation)}, test={len(test)}"
        )
    if args.smoke_test:
        train = train[-min(len(train), 400) :]
        validation = validation[: min(len(validation), 100)]
        test = test[: min(len(test), 100)]
        final_train = np.unique(np.concatenate([train, validation]))

    selected_alpha = float(args.alpha)
    alpha_selection: dict[str, Any] | None = None
    if args.alpha_grid:
        selected_alpha, alpha_selection = select_alpha(
            features[train],
            c_positions[train],
            features[validation],
            c_positions[validation],
            feature_names=feature_names,
            numeric_indices=numeric_indices,
            categorical_indices=categorical_indices,
            alpha_grid=args.alpha_grid,
            category_min_frequency=args.category_min_frequency,
        )
        print(f"[alpha screen] selected alpha={selected_alpha:g}")

    validation_bundle = fit_linear_quantile_models(
        features[train],
        c_positions[train],
        feature_names=feature_names,
        numeric_indices=numeric_indices,
        categorical_indices=categorical_indices,
        quantiles=args.quantiles,
        alpha=selected_alpha,
        category_min_frequency=args.category_min_frequency,
    )
    validation_metrics, _, _ = _evaluate_partition(
        validation_bundle,
        features[validation],
        rows,
        validation,
        theoretical.position_quantiles[validation],
        grid_step=args.grid_step,
    )

    final_bundle = fit_linear_quantile_models(
        features[final_train],
        c_positions[final_train],
        feature_names=feature_names,
        numeric_indices=numeric_indices,
        categorical_indices=categorical_indices,
        quantiles=args.quantiles,
        alpha=selected_alpha,
        category_min_frequency=args.category_min_frequency,
    )
    test_metrics, records, outcomes = _evaluate_partition(
        final_bundle,
        features[test],
        rows,
        test,
        theoretical.position_quantiles[test],
        grid_step=args.grid_step,
    )
    baseline_positions = np.full(len(test), args.baseline_position)
    baseline_metrics, baseline_outcomes, _, _ = _decision_metrics(
        baseline_positions, rows, test
    )
    cluster_ids = [record["notice_no"] for record in records]
    bootstrap = bootstrap_strategy_metrics(
        outcomes,
        cluster_ids,
        resamples=args.bootstrap_resamples,
        random_state=args.random_state,
    )
    paired = paired_hit_bootstrap(
        outcomes,
        baseline_outcomes,
        cluster_ids,
        resamples=args.bootstrap_resamples,
        random_state=args.random_state,
    )

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "preprocessor": final_bundle.preprocessor,
            "models": final_bundle.models,
            "quantiles": final_bundle.quantiles,
            "feature_names": final_bundle.feature_names,
        },
        args.artifact_dir / "linear_c_quantile_model.joblib",
    )
    write_records_parquet(args.artifact_dir / "test_predictions.parquet", records)
    save_json(args.artifact_dir / "bootstrap_metrics.json", bootstrap)
    report = {
        "schema_version": 1,
        "experiment": "theoretical_f_minus_linear_c_cdf",
        "scope": {
            "required_license": args.required_license,
            "training_site_region_prefix": args.site_region_prefix,
            "evaluation_region_prefix": args.evaluation_region_prefix,
            "max_estimated_price_exclusive": args.max_estimated_price_exclusive,
            "reserve_range_tolerance_pct": args.reserve_range_tolerance_pct,
        },
        "date_split": {
            "train_end_exclusive": args.train_end_exclusive,
            "validation_end_exclusive": args.validation_end_exclusive,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "final_train_rows": len(final_train),
            "test_rows": len(test),
        },
        "model": {
            "type": "sklearn_linear_multi_quantile",
            "alpha": selected_alpha,
            "requested_alpha": args.alpha,
            "alpha_selection": alpha_selection,
            "quantiles": list(args.quantiles),
            "category_min_frequency": args.category_min_frequency,
            "market_stats": args.market_stats,
        },
        "market_history": {
            "enabled": args.market_stats == "rolling",
            "days": args.market_history_days,
            "minimum_rows": args.market_history_min_count,
            "strictly_prior_openings": True,
        },
        "decision": {
            "objective": "max_q max(CDF_F(q) - CDF_C(q), 0)",
            "grid_step": args.grid_step,
            "tie_break": "higher_q",
        },
        "theoretical_floor": {
            "rule": "local_pm3_8down_7up_v1",
            "samples": args.theory_samples,
            "common_random_seed": args.random_state,
        },
        "feature_names": list(feature_names),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "fixed_position_baseline": args.baseline_position,
        "fixed_position_baseline_metrics": baseline_metrics,
        "bootstrap": bootstrap,
        "paired_model_minus_baseline": paired,
        "versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "interpretation_limits": {
            "conditional_on_completed_openings": True,
            "fresh_untouched_test": False,
            "individual_company_features": False,
            "actual_participant_count_feature": False,
            "actual_realized_floor_feature": False,
        },
    }
    save_json(args.artifact_dir / "report.json", report)
    _write_markdown_report(args.artifact_dir / "report.md", report)
    print(json.dumps(report["date_split"], ensure_ascii=False))
    print(
        f"Validation hit={validation_metrics['interval_hit_rate']:.4%}; "
        f"test hit={test_metrics['interval_hit_rate']:.4%}, "
        f"below={test_metrics['below_floor_rate']:.4%}, "
        f"above={test_metrics['above_competitor_rate']:.4%}"
    )
    print(
        f"Fixed position {args.baseline_position:.3f}: "
        f"{baseline_metrics['interval_hit_rate']:.4%}"
    )
    print(f"Artifacts: {args.artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
