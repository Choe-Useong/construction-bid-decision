from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import duckdb
import numpy as np
from catboost import CatBoostRegressor, Pool

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import (
    bootstrap_strategy_metrics,
    write_records_parquet,
)
from construction_bid.evaluation.optimize_bid import assess_bid, exclusive_upper_amount


DEFAULT_MODEL_BASE = Path("data") / "derived" / "model_base.parquet"
DEFAULT_ARTIFACT_DIR = Path("artifacts") / "c_distribution_validation_20260814"
DEFAULT_QUANTILES = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50,
                     0.60, 0.70, 0.80, 0.90, 0.95, 0.98)

NUMERIC_FEATURES = (
    "log_basis_amount",
    "log_estimated_price",
    "lower_rate",
    "floor_range_min",
    "floor_range_max",
    "floor_range_width",
    "a_value_ratio",
    "license_limit_count",
    "notice_to_close_hours",
    "bid_window_hours",
    "market_history_log_count",
    "market_c_position_q10",
    "market_c_position_q25",
    "market_c_position_median",
    "market_c_position_q75",
    "market_c_position_q90",
    "market_gap_bps_q25",
    "market_gap_bps_median",
    "market_gap_bps_q75",
    "market_participants_median",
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
    "renotice",
    "regional_joint_contract",
    "joint_contract_method",
)


def parse_quantiles(value: str) -> tuple[float, ...]:
    try:
        quantiles = tuple(sorted({float(item.strip()) for item in value.split(",")}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("quantiles must be comma-separated numbers") from exc
    if len(quantiles) < 3 or any(not 0.0 < item < 1.0 for item in quantiles):
        raise argparse.ArgumentTypeError(
            "quantiles must contain at least three distinct values between 0 and 1"
        )
    return quantiles


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a no-current-bidders C distribution model and choose q by "
            "maximizing estimated P(F <= q < C)."
        )
    )
    parser.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--required-license", default="철근ㆍ콘크리트공사업/4994")
    parser.add_argument("--site-region-prefix", default="강원")
    parser.add_argument("--max-estimated-price-exclusive", type=int, default=400_000_000)
    parser.add_argument("--train-end-exclusive", default="2026-01-01")
    parser.add_argument("--validation-end-exclusive", default="2026-04-01")
    parser.add_argument("--history-days", type=int, default=365)
    parser.add_argument("--history-min-count", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=700)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--l2-leaf-reg", type=float, default=5.0)
    parser.add_argument("--random-strength", type=float, default=1.0)
    parser.add_argument("--bagging-temperature", type=float, default=1.0)
    parser.add_argument("--border-count", type=int, default=128)
    parser.add_argument("--rsm", type=float, default=1.0)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--quantiles", type=parse_quantiles, default=DEFAULT_QUANTILES)
    parser.add_argument("--grid-step", type=float, default=0.001)
    parser.add_argument("--c-cdf-penalty", type=float, default=1.0)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--tuning-trials", type=int, default=50)
    parser.add_argument("--tuning-folds", type=int, default=4)
    parser.add_argument("--tuning-iterations", type=int, default=1_200)
    parser.add_argument("--study-name", default="c_distribution_tuning_v1")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    train_end = np.datetime64(args.train_end_exclusive)
    validation_end = np.datetime64(args.validation_end_exclusive)
    if train_end >= validation_end:
        raise DRFPipelineError("train end must be before validation end")
    for name in (
        "history_days",
        "history_min_count",
        "iterations",
        "depth",
        "border_count",
        "tuning_trials",
        "tuning_folds",
        "tuning_iterations",
    ):
        if getattr(args, name) <= 0:
            raise DRFPipelineError(f"{name} must be positive")
    if not 0.0 < args.learning_rate < 1.0:
        raise DRFPipelineError("learning_rate must be between 0 and 1")
    if not 0.0 < args.grid_step <= 0.05:
        raise DRFPipelineError("grid_step must be in (0, 0.05]")
    if args.c_cdf_penalty <= 0.0:
        raise DRFPipelineError("c_cdf_penalty must be positive")
    if not 0.0 < args.rsm <= 1.0:
        raise DRFPipelineError("rsm must be in (0, 1]")
    if args.bootstrap_resamples <= 0:
        raise DRFPipelineError("bootstrap_resamples must be positive")


def _category(values: Iterable[Any]) -> np.ndarray:
    return np.asarray(
        [
            "__MISSING__" if value is None or not str(value).strip() else str(value).strip()
            for value in values
        ],
        dtype=object,
    )


def load_rows(args: argparse.Namespace) -> dict[str, np.ndarray]:
    path = args.model_base.resolve()
    if not path.is_file():
        raise DRFPipelineError(f"model base not found: {path}")
    conditions = ["is_competitor_model_eligible", "is_standard_bid_scope"]
    parameters: list[Any] = [str(path)]
    if args.required_license:
        conditions.append(
            "list_contains(string_split(coalesce(license_list, ''), ' | '), ?)"
        )
        parameters.append(args.required_license.strip())
    if args.site_region_prefix:
        conditions.append("starts_with(coalesce(cnstrtsiteRgnNm, ''), ?)")
        parameters.append(args.site_region_prefix.strip())
    if args.max_estimated_price_exclusive:
        conditions.append("presmptPrce < ?")
        parameters.append(int(args.max_estimated_price_exclusive))

    query = f"""
        SELECT
            bidNtceNo::VARCHAR AS notice_no,
            bidNtceOrd::VARCHAR AS notice_order,
            rlOpengDt AS opening_date,
            bssamt::DOUBLE AS basis_amount,
            presmptPrce::DOUBLE AS estimated_price,
            sucsfbidLwltRate::DOUBLE AS lower_rate,
            possible_floor_min_ratio::DOUBLE AS floor_range_min,
            possible_floor_max_ratio::DOUBLE AS floor_range_max,
            a_value_ratio::DOUBLE AS a_value_ratio,
            license_limit_count::DOUBLE AS license_limit_count,
            greatest(coalesce(notice_to_close_hours, 0), 0)::DOUBLE AS notice_to_close_hours,
            greatest(coalesce(bid_window_hours, 0), 0)::DOUBLE AS bid_window_hours,
            cnstrtsiteRgnNm::VARCHAR AS site_region,
            ntceInsttCd::VARCHAR AS notice_institution,
            dminsttCd::VARCHAR AS demand_institution,
            bidMethdNm::VARCHAR AS bid_method,
            cntrctCnclsMthdNm::VARCHAR AS contract_method,
            sucsfbidMthdCd::VARCHAR AS award_method_code,
            prearngPrceDcsnMthdNm::VARCHAR AS planned_price_method,
            mainCnsttyNm::VARCHAR AS main_construction_type,
            reNtceYn::VARCHAR AS renotice,
            rgnDutyJntcontrctYn::VARCHAR AS regional_joint_contract,
            cmmnSpldmdMethdNm::VARCHAR AS joint_contract_method,
            post_prtcptCnum::DOUBLE AS participants,
            target_actual_floor_ratio::DOUBLE AS actual_floor_ratio,
            target_valid_bid_ratio::DOUBLE AS actual_competitor_ratio
        FROM read_parquet(?)
        WHERE {' AND '.join(conditions)}
        ORDER BY rlOpengDt, bidNtceNo, bidNtceOrd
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


@dataclass(frozen=True)
class MarketHistory:
    values: np.ndarray
    feature_names: tuple[str, ...]
    floor_quantiles: np.ndarray


def strict_rolling_market_features(
    opening_dates: np.ndarray,
    floor_positions: np.ndarray,
    competitor_positions: np.ndarray,
    gap_bps: np.ndarray,
    participants: np.ndarray,
    *,
    history_days: int,
    min_count: int,
    quantile_levels: np.ndarray,
) -> MarketHistory:
    """Summarize only observations with opening times strictly before each row."""
    dates = np.asarray(opening_dates, dtype="datetime64[us]")
    floors = np.asarray(floor_positions, dtype=np.float64)
    positions = np.asarray(competitor_positions, dtype=np.float64)
    gaps = np.asarray(gap_bps, dtype=np.float64)
    participant_values = np.asarray(participants, dtype=np.float64)
    count = len(dates)
    if not (
        len(floors) == len(positions) == len(gaps) == len(participant_values) == count
    ):
        raise ValueError("market history input lengths differ")
    if count and np.any(dates[1:] < dates[:-1]):
        raise ValueError("market history rows must be chronological")

    names = (
        "market_history_log_count",
        "market_c_position_q10",
        "market_c_position_q25",
        "market_c_position_median",
        "market_c_position_q75",
        "market_c_position_q90",
        "market_gap_bps_q25",
        "market_gap_bps_median",
        "market_gap_bps_q75",
        "market_participants_median",
    )
    output = np.full((count, len(names)), np.nan, dtype=np.float64)
    floor_output = np.full(
        (count, len(quantile_levels)), np.nan, dtype=np.float64
    )
    left = 0
    start = 0
    window = np.timedelta64(history_days, "D")
    while start < count:
        end = start + 1
        while end < count and dates[end] == dates[start]:
            end += 1
        cutoff = dates[start] - window
        while left < start and dates[left] < cutoff:
            left += 1
        history_positions = positions[left:start]
        if len(history_positions) >= min_count:
            floor_output[start:end] = np.quantile(
                floors[left:start], quantile_levels
            )
            output[start:end, 0] = math.log1p(len(history_positions))
            output[start:end, 1:6] = np.quantile(
                history_positions, [0.10, 0.25, 0.50, 0.75, 0.90]
            )
            output[start:end, 6:9] = np.quantile(gaps[left:start], [0.25, 0.50, 0.75])
            finite_participants = participant_values[left:start]
            finite_participants = finite_participants[np.isfinite(finite_participants)]
            if len(finite_participants):
                output[start:end, 9] = np.median(finite_participants)
        start = end
    return MarketHistory(output, names, floor_output)


def build_feature_matrix(
    rows: dict[str, np.ndarray], history: MarketHistory
) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...]]:
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    numeric = [
        np.log(np.asarray(rows["basis_amount"], dtype=np.float64)),
        np.log(np.asarray(rows["estimated_price"], dtype=np.float64)),
        np.asarray(rows["lower_rate"], dtype=np.float64),
        minimum,
        maximum,
        maximum - minimum,
        np.asarray(rows["a_value_ratio"], dtype=np.float64),
        np.asarray(rows["license_limit_count"], dtype=np.float64),
        np.log1p(np.asarray(rows["notice_to_close_hours"], dtype=np.float64)),
        np.log1p(np.asarray(rows["bid_window_hours"], dtype=np.float64)),
    ]
    numeric.extend(history.values[:, index] for index in range(history.values.shape[1]))
    numeric_matrix = np.column_stack(numeric).astype(object)
    categorical = [_category(rows[name]) for name in CATEGORICAL_FEATURES]
    matrix = np.column_stack([numeric_matrix, *categorical])
    categorical_indices = tuple(range(len(NUMERIC_FEATURES), matrix.shape[1]))
    return matrix, (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES), categorical_indices


def _fill_history_missing(
    train_features: np.ndarray,
    *other_features: np.ndarray,
) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(values, dtype=object).copy() for values in (train_features, *other_features))
    numeric_count = len(NUMERIC_FEATURES)
    for column in range(numeric_count):
        train_column = np.asarray(arrays[0][:, column], dtype=np.float64)
        finite = train_column[np.isfinite(train_column)]
        if not len(finite):
            raise DRFPipelineError(f"numeric feature {NUMERIC_FEATURES[column]} has no finite training values")
        median = float(np.median(finite))
        for array in arrays:
            values = np.asarray(array[:, column], dtype=np.float64)
            values[~np.isfinite(values)] = median
            array[:, column] = values
    return arrays


def monotone_quantiles(predictions: np.ndarray) -> np.ndarray:
    values = np.asarray(predictions, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("quantile predictions must be a finite matrix")
    return np.maximum.accumulate(values, axis=1)


def cdf_from_quantiles(
    candidate_positions: np.ndarray,
    predicted_quantiles: np.ndarray,
    quantile_levels: np.ndarray,
) -> np.ndarray:
    candidates = np.asarray(candidate_positions, dtype=np.float64)
    predictions = monotone_quantiles(predicted_quantiles)
    levels = np.asarray(quantile_levels, dtype=np.float64)
    if predictions.shape != (len(candidates), len(levels)):
        raise ValueError("candidate and quantile prediction shapes differ")
    output = np.empty_like(candidates)
    for index, value in enumerate(candidates):
        output[index] = np.interp(
            value,
            predictions[index],
            levels,
            left=float(levels[0]),
            right=float(levels[-1]),
        )
    return output


def optimize_positions(
    floor_quantiles: np.ndarray,
    c_quantiles: np.ndarray,
    quantile_levels: np.ndarray,
    *,
    grid_step: float,
    c_cdf_penalty: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    floors = monotone_quantiles(floor_quantiles)
    competitors = monotone_quantiles(c_quantiles)
    levels = np.asarray(quantile_levels, dtype=np.float64)
    rows = floors.shape[0]
    positions = np.empty(rows, dtype=np.float64)
    probabilities = np.empty(rows, dtype=np.float64)
    for row in range(rows):
        low = min(float(floors[row, 0]), float(competitors[row, 0]), 0.0)
        high = max(float(floors[row, -1]), float(competitors[row, -1]), 1.0)
        grid = np.arange(low, high + grid_step * 0.5, grid_step)
        floor_cdf = np.interp(
            grid, floors[row], levels, left=levels[0], right=levels[-1]
        )
        c_cdf = np.interp(
            grid, competitors[row], levels, left=levels[0], right=levels[-1]
        )
        success = np.maximum(floor_cdf - c_cdf_penalty * c_cdf, 0.0)
        best_probability = float(np.max(success))
        best = np.flatnonzero(np.isclose(success, best_probability, rtol=0.0, atol=1e-12))
        # Equal estimated success probabilities favor the higher bid.
        winner = int(best[-1])
        positions[row] = float(grid[winner])
        probabilities[row] = best_probability
    return positions, probabilities


def _fit_model(
    features: np.ndarray,
    targets: np.ndarray,
    categorical_indices: tuple[int, ...],
    quantiles: tuple[float, ...],
    args: argparse.Namespace,
    *,
    eval_features: np.ndarray | None = None,
    eval_targets: np.ndarray | None = None,
    iterations: int | None = None,
    model_params: dict[str, Any] | None = None,
) -> CatBoostRegressor:
    loss = "MultiQuantile:alpha=" + ",".join(f"{value:g}" for value in quantiles)
    settings: dict[str, Any] = {
        "depth": args.depth,
        "learning_rate": args.learning_rate,
        "l2_leaf_reg": args.l2_leaf_reg,
        "random_strength": args.random_strength,
        "bagging_temperature": args.bagging_temperature,
        "border_count": args.border_count,
        "rsm": args.rsm,
    }
    settings.update(model_params or {})
    model = CatBoostRegressor(
        loss_function=loss,
        iterations=iterations or args.iterations,
        **settings,
        random_seed=args.random_state,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
        cat_features=list(categorical_indices),
    )
    options: dict[str, Any] = {}
    if eval_features is not None and eval_targets is not None:
        options = {
            "eval_set": Pool(eval_features, eval_targets, cat_features=list(categorical_indices)),
            "early_stopping_rounds": args.early_stopping_rounds,
            "use_best_model": True,
        }
    model.fit(
        Pool(features, targets, cat_features=list(categorical_indices)),
        **options,
    )
    return model


def _decision_metrics(
    positions: np.ndarray,
    minimum: np.ndarray,
    maximum: np.ndarray,
    basis_amount: np.ndarray,
    actual_floor: np.ndarray,
    actual_competitor: np.ndarray,
) -> tuple[dict[str, Any], list[str], np.ndarray, np.ndarray]:
    ratios = minimum + np.asarray(positions) * (maximum - minimum)
    amounts = np.asarray(
        [
            max(exclusive_upper_amount(float(ratio), int(amount)) - 1, 0)
            for ratio, amount in zip(ratios, basis_amount, strict=True)
        ],
        dtype=np.int64,
    )
    actual_ratios = amounts / basis_amount
    outcomes = [
        assess_bid(int(q), float(f), float(c), int(b))
        for q, f, c, b in zip(amounts, actual_floor, actual_competitor, basis_amount, strict=True)
    ]
    metrics = {
        "rows": len(outcomes),
        "interval_hits": outcomes.count("interval_hit"),
        "below_floor": outcomes.count("below_floor"),
        "above_competitor": outcomes.count("above_competitor"),
        "interval_hit_rate": outcomes.count("interval_hit") / len(outcomes),
        "below_floor_rate": outcomes.count("below_floor") / len(outcomes),
        "above_competitor_rate": outcomes.count("above_competitor") / len(outcomes),
        "mean_position": float(np.mean(positions)),
        "mean_bid_ratio": float(np.mean(actual_ratios)),
    }
    return metrics, outcomes, amounts, actual_ratios


def _evaluate(
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
    floor_predictions: np.ndarray,
    c_predictions: np.ndarray,
    quantiles: tuple[float, ...],
    args: argparse.Namespace,
    *,
    c_cdf_penalty: float = 1.0,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    levels = np.asarray(quantiles, dtype=np.float64)
    positions, probabilities = optimize_positions(
        floor_predictions,
        c_predictions,
        levels,
        grid_step=args.grid_step,
        c_cdf_penalty=c_cdf_penalty,
    )
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)[indices]
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)[indices]
    basis = np.asarray(rows["basis_amount"], dtype=np.int64)[indices]
    floors = np.asarray(rows["actual_floor_ratio"], dtype=np.float64)[indices]
    competitors = np.asarray(rows["actual_competitor_ratio"], dtype=np.float64)[indices]
    metrics, outcomes, amounts, ratios = _decision_metrics(
        positions, minimum, maximum, basis, floors, competitors
    )
    actual_c_positions = (competitors - minimum) / (maximum - minimum)
    ordered_c_predictions = monotone_quantiles(c_predictions)
    median_index = int(np.argmin(np.abs(levels - 0.5)))
    c_median = ordered_c_predictions[:, median_index]
    predicted_c_ratio = minimum + c_median * (maximum - minimum)
    c_error_bps = (predicted_c_ratio - competitors) * 10_000.0
    quantile_coverage = np.mean(
        actual_c_positions[:, None] <= ordered_c_predictions, axis=0
    )
    metrics.update(
        {
            "c_position_median_mae_bps_of_range": float(
                np.mean(np.abs(c_median - actual_c_positions)) * 10_000.0
            ),
            "c_median_mae_bps": float(np.mean(np.abs(c_error_bps))),
            "c_median_bias_bps": float(np.mean(c_error_bps)),
            "c_quantile_mean_absolute_calibration_error": float(
                np.mean(np.abs(quantile_coverage - levels))
            ),
            "c_quantile_coverage": {
                f"{level:g}": float(coverage)
                for level, coverage in zip(levels, quantile_coverage, strict=True)
            },
            "mean_estimated_success_probability": float(np.mean(probabilities)),
            "c_cdf_penalty": float(c_cdf_penalty),
        }
    )
    records = []
    for local, index in enumerate(indices):
        records.append(
            {
                "notice_no": str(rows["notice_no"][index]),
                "notice_order": str(rows["notice_order"][index]),
                "opening_date": str(rows["opening_date"][index]),
                "basis_amount": int(basis[local]),
                "actual_floor_ratio": float(floors[local]),
                "actual_competitor_ratio": float(competitors[local]),
                "selected_position": float(positions[local]),
                "estimated_success_probability": float(probabilities[local]),
                "recommended_bid_amount": int(amounts[local]),
                "recommended_bid_ratio": float(ratios[local]),
                "predicted_c_median_position": float(c_median[local]),
                "predicted_c_median_ratio": float(predicted_c_ratio[local]),
                "outcome": outcomes[local],
            }
        )
    return metrics, records, outcomes


def multi_quantile_pinball_loss(
    actual: np.ndarray,
    predicted: np.ndarray,
    quantile_levels: np.ndarray,
) -> float:
    targets = np.asarray(actual, dtype=np.float64)[:, None]
    predictions = monotone_quantiles(predicted)
    levels = np.asarray(quantile_levels, dtype=np.float64)[None, :]
    if predictions.shape != (len(targets), levels.shape[1]):
        raise ValueError("pinball target and prediction shapes differ")
    residual = targets - predictions
    return float(np.mean(np.maximum(levels * residual, (levels - 1.0) * residual)))


def expanding_time_folds(
    opening_dates: np.ndarray,
    eligible_indices: np.ndarray,
    *,
    folds: int,
    initial_fraction: float = 0.5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    dates = np.asarray(opening_dates, dtype="datetime64[us]")
    indices = np.asarray(eligible_indices, dtype=np.int64)
    if folds < 2:
        raise ValueError("tuning folds must be at least two")
    if not 0.0 < initial_fraction < 1.0:
        raise ValueError("initial fraction must be between zero and one")
    if len(indices) == 0 or np.any(indices[1:] <= indices[:-1]):
        raise ValueError("eligible indices must be non-empty and increasing")
    scope_dates = dates[indices]
    if np.any(scope_dates[1:] < scope_dates[:-1]):
        raise ValueError("eligible rows must be chronological")
    unique_dates = np.unique(scope_dates)
    initial = max(int(len(unique_dates) * initial_fraction), 1)
    if len(unique_dates) - initial < folds:
        raise ValueError("not enough distinct dates for expanding time folds")
    edges = np.linspace(initial, len(unique_dates), folds + 1, dtype=int)
    result: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(folds):
        validation_start = unique_dates[edges[fold]]
        train = indices[scope_dates < validation_start]
        if edges[fold + 1] < len(unique_dates):
            validation_end = unique_dates[edges[fold + 1]]
            validation = indices[
                (scope_dates >= validation_start) & (scope_dates < validation_end)
            ]
        else:
            validation = indices[scope_dates >= validation_start]
        if len(train) == 0 or len(validation) == 0:
            raise ValueError("expanding time fold produced an empty partition")
        result.append((train, validation))
    return result


@dataclass(frozen=True)
class TuningResult:
    model_params: dict[str, Any]
    c_cdf_penalty: float
    report: dict[str, Any]


def tune_c_distribution(
    rows: dict[str, np.ndarray],
    dates: np.ndarray,
    features: np.ndarray,
    categorical_indices: tuple[int, ...],
    floor_positions: np.ndarray,
    c_positions: np.ndarray,
    floor_history_quantiles: np.ndarray,
    tuning_indices: np.ndarray,
    quantiles: tuple[float, ...],
    args: argparse.Namespace,
) -> TuningResult:
    try:
        import optuna
    except ModuleNotFoundError as exc:
        raise DRFPipelineError(
            "--tune requires Optuna; run: python -m pip install -r requirements.txt"
        ) from exc

    levels = np.asarray(quantiles, dtype=np.float64)
    folds = expanding_time_folds(
        dates, tuning_indices, folds=args.tuning_folds
    )
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    database_path = (args.artifact_dir / "optuna.db").resolve().as_posix()
    storage = f"sqlite:///{database_path}"
    sampler = optuna.samplers.TPESampler(
        seed=args.random_state,
    )
    study = optuna.create_study(
        study_name=args.study_name,
        direction="maximize",
        sampler=sampler,
        storage=storage,
        load_if_exists=True,
    )

    def objective(trial: Any) -> float:
        model_params = {
            "depth": trial.suggest_int("depth", 3, 8),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.005, 0.15, log=True
            ),
            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg", 0.5, 50.0, log=True
            ),
            "random_strength": trial.suggest_float(
                "random_strength", 0.001, 5.0, log=True
            ),
            "bagging_temperature": trial.suggest_float(
                "bagging_temperature", 0.0, 5.0
            ),
            "border_count": trial.suggest_categorical(
                "border_count", [32, 64, 128, 254]
            ),
            "rsm": trial.suggest_float("rsm", 0.5, 1.0),
        }
        c_cdf_penalty = trial.suggest_float(
            "c_cdf_penalty", 0.8, 3.0, log=True
        )
        fold_reports: list[dict[str, Any]] = []
        total_hits = 0
        total_rows = 0
        weighted_pinball = 0.0
        weighted_calibration = 0.0
        iteration_counts: list[int] = []
        for fold_index, (fold_train, fold_validation) in enumerate(folds):
            fold_train_x, fold_validation_x = _fill_history_missing(
                features[fold_train], features[fold_validation]
            )
            model = _fit_model(
                fold_train_x,
                c_positions[fold_train],
                categorical_indices,
                quantiles,
                args,
                eval_features=fold_validation_x,
                eval_targets=c_positions[fold_validation],
                iterations=args.tuning_iterations,
                model_params=model_params,
            )
            predictions = monotone_quantiles(
                np.asarray(model.predict(fold_validation_x), dtype=np.float64)
            )
            floor_predictions = floor_history_quantiles[fold_validation].copy()
            missing_floor = ~np.isfinite(floor_predictions).all(axis=1)
            floor_predictions[missing_floor] = np.quantile(
                floor_positions[fold_train], levels
            )
            positions, _ = optimize_positions(
                floor_predictions,
                predictions,
                levels,
                grid_step=args.grid_step,
                c_cdf_penalty=c_cdf_penalty,
            )
            metrics, _, _, _ = _decision_metrics(
                positions,
                np.asarray(rows["floor_range_min"], dtype=np.float64)[fold_validation],
                np.asarray(rows["floor_range_max"], dtype=np.float64)[fold_validation],
                np.asarray(rows["basis_amount"], dtype=np.int64)[fold_validation],
                np.asarray(rows["actual_floor_ratio"], dtype=np.float64)[fold_validation],
                np.asarray(rows["actual_competitor_ratio"], dtype=np.float64)[fold_validation],
            )
            pinball = multi_quantile_pinball_loss(
                c_positions[fold_validation], predictions, levels
            )
            coverage = np.mean(
                c_positions[fold_validation, None] <= predictions, axis=0
            )
            calibration = float(np.mean(np.abs(coverage - levels)))
            rows_in_fold = len(fold_validation)
            total_hits += int(metrics["interval_hits"])
            total_rows += rows_in_fold
            weighted_pinball += pinball * rows_in_fold
            weighted_calibration += calibration * rows_in_fold
            iteration_counts.append(max(int(model.tree_count_), 1))
            fold_reports.append(
                {
                    "fold": fold_index + 1,
                    "train_rows": len(fold_train),
                    "validation_rows": rows_in_fold,
                    "interval_hits": int(metrics["interval_hits"]),
                    "interval_hit_rate": float(metrics["interval_hit_rate"]),
                    "pinball_loss": pinball,
                    "calibration_error": calibration,
                    "selected_iterations": iteration_counts[-1],
                }
            )
        hit_rate = total_hits / total_rows
        pinball = weighted_pinball / total_rows
        calibration = weighted_calibration / total_rows
        fold_hit_std = float(
            np.std([item["interval_hit_rate"] for item in fold_reports])
        )
        # Interval hits dominate; smooth distribution diagnostics break close ties.
        score = hit_rate - 0.001 * pinball - 0.0001 * calibration - 0.0001 * fold_hit_std
        trial.set_user_attr("interval_hits", total_hits)
        trial.set_user_attr("rows", total_rows)
        trial.set_user_attr("interval_hit_rate", hit_rate)
        trial.set_user_attr("pinball_loss", pinball)
        trial.set_user_attr("calibration_error", calibration)
        trial.set_user_attr("fold_hit_std", fold_hit_std)
        trial.set_user_attr("median_selected_iterations", int(np.median(iteration_counts)))
        trial.set_user_attr("folds", fold_reports)
        return score

    complete_trials = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    remaining = max(args.tuning_trials - len(complete_trials), 0)
    if remaining:
        study.optimize(objective, n_trials=remaining, show_progress_bar=True)
    else:
        print(
            f"Optuna study already has {len(complete_trials)} completed trials; "
            "increase --tuning-trials to continue."
        )
    best = study.best_trial
    model_params = {
        name: value
        for name, value in best.params.items()
        if name != "c_cdf_penalty"
    }
    report = {
        "study_name": args.study_name,
        "storage": str((args.artifact_dir / "optuna.db").resolve()),
        "target_completed_trials": args.tuning_trials,
        "completed_trials": sum(
            trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
        ),
        "folds": args.tuning_folds,
        "tuning_iterations": args.tuning_iterations,
        "test_period_excluded": True,
        "best_trial_number": best.number,
        "best_score": float(best.value),
        "best_params": dict(best.params),
        "best_metrics": dict(best.user_attrs),
    }
    save_json(args.artifact_dir / "tuning_report.json", report)
    return TuningResult(
        model_params=model_params,
        c_cdf_penalty=float(best.params["c_cdf_penalty"]),
        report=report,
    )


def paired_hit_bootstrap(
    model_outcomes: list[str],
    baseline_outcomes: list[str],
    cluster_ids: list[str],
    *,
    resamples: int,
    random_state: int,
) -> dict[str, Any]:
    if not (len(model_outcomes) == len(baseline_outcomes) == len(cluster_ids)):
        raise ValueError("paired bootstrap input lengths differ")
    cluster_values: dict[str, list[float]] = {}
    for model, baseline, cluster in zip(
        model_outcomes, baseline_outcomes, cluster_ids, strict=True
    ):
        cluster_values.setdefault(cluster, []).append(
            float(model == "interval_hit") - float(baseline == "interval_hit")
        )
    sums = np.asarray([sum(values) for values in cluster_values.values()])
    sizes = np.asarray([len(values) for values in cluster_values.values()])
    rng = np.random.default_rng(random_state)
    differences = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sampled = rng.integers(0, len(sums), size=len(sums))
        differences[index] = sums[sampled].sum() / sizes[sampled].sum()
    return {
        "point_difference": float(sums.sum() / sizes.sum()),
        "ci_lower": float(np.quantile(differences, 0.025)),
        "ci_upper": float(np.quantile(differences, 0.975)),
        "probability_model_better": float(np.mean(differences > 0.0)),
        "resamples": resamples,
    }


def main() -> int:
    args = build_parser().parse_args()
    _validate_args(args)
    if args.smoke_test:
        args.iterations = min(args.iterations, 10)
        args.bootstrap_resamples = min(args.bootstrap_resamples, 100)
        args.tuning_trials = min(args.tuning_trials, 1)
        args.tuning_folds = 2
        args.tuning_iterations = min(args.tuning_iterations, 10)
    rows = load_rows(args)
    dates = np.asarray(rows["opening_date"], dtype="datetime64[us]")
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    width = maximum - minimum
    floor_positions = (np.asarray(rows["actual_floor_ratio"], dtype=np.float64) - minimum) / width
    c_positions = (np.asarray(rows["actual_competitor_ratio"], dtype=np.float64) - minimum) / width
    gaps = (
        np.asarray(rows["actual_competitor_ratio"], dtype=np.float64)
        - np.asarray(rows["actual_floor_ratio"], dtype=np.float64)
    ) * 10_000.0
    quantiles = tuple(args.quantiles)
    quantile_levels = np.asarray(quantiles, dtype=np.float64)
    history = strict_rolling_market_features(
        dates,
        floor_positions,
        c_positions,
        gaps,
        np.asarray(rows["participants"], dtype=np.float64),
        history_days=args.history_days,
        min_count=args.history_min_count,
        quantile_levels=quantile_levels,
    )
    features, feature_names, categorical_indices = build_feature_matrix(rows, history)
    train_end = np.datetime64(args.train_end_exclusive)
    validation_end = np.datetime64(args.validation_end_exclusive)
    train = np.flatnonzero(dates < train_end)
    validation = np.flatnonzero((dates >= train_end) & (dates < validation_end))
    test = np.flatnonzero(dates >= validation_end)
    if min(len(train), len(validation), len(test)) == 0:
        raise DRFPipelineError(
            f"empty date partition: train={len(train)}, validation={len(validation)}, test={len(test)}"
        )
    if args.smoke_test:
        train = train[-min(len(train), 300):]
        validation = validation[:min(len(validation), 100)]
        test = test[:min(len(test), 100)]
    train_x, validation_x, test_x = _fill_history_missing(
        features[train], features[validation], features[test]
    )
    model_params: dict[str, Any] | None = None
    c_cdf_penalty = float(args.c_cdf_penalty)
    tuning_report: dict[str, Any] | None = None
    if args.tune:
        tuning_result = tune_c_distribution(
            rows,
            dates,
            features,
            categorical_indices,
            floor_positions,
            c_positions,
            history.floor_quantiles,
            np.concatenate([train, validation]),
            quantiles,
            args,
        )
        model_params = tuning_result.model_params
        c_cdf_penalty = tuning_result.c_cdf_penalty
        tuning_report = tuning_result.report
    c_validation_model = _fit_model(
        train_x,
        c_positions[train],
        categorical_indices,
        quantiles,
        args,
        eval_features=validation_x,
        eval_targets=c_positions[validation],
        iterations=args.tuning_iterations if args.tune else None,
        model_params=model_params,
    )
    selected_iterations = max(int(c_validation_model.tree_count_), 1)
    training_floor_quantiles = np.quantile(floor_positions[train], quantile_levels)
    floor_validation_predictions = history.floor_quantiles[validation].copy()
    missing_validation_floor = ~np.isfinite(floor_validation_predictions).all(axis=1)
    floor_validation_predictions[missing_validation_floor] = training_floor_quantiles
    validation_metrics, _, _ = _evaluate(
        rows,
        validation,
        floor_validation_predictions,
        np.asarray(c_validation_model.predict(validation_x), dtype=np.float64),
        quantiles,
        args,
        c_cdf_penalty=c_cdf_penalty,
    )

    train_validation = np.concatenate([train, validation])
    final_train_x, final_test_x = _fill_history_missing(
        features[train_validation], features[test]
    )
    c_model = _fit_model(
        final_train_x,
        c_positions[train_validation],
        categorical_indices,
        quantiles,
        args,
        iterations=selected_iterations,
        model_params=model_params,
    )
    final_floor_quantiles = np.quantile(
        floor_positions[train_validation], quantile_levels
    )
    floor_test_predictions = history.floor_quantiles[test].copy()
    missing_test_floor = ~np.isfinite(floor_test_predictions).all(axis=1)
    floor_test_predictions[missing_test_floor] = final_floor_quantiles
    test_metrics, records, outcomes = _evaluate(
        rows,
        test,
        floor_test_predictions,
        np.asarray(c_model.predict(final_test_x), dtype=np.float64),
        quantiles,
        args,
        c_cdf_penalty=c_cdf_penalty,
    )
    bootstrap = bootstrap_strategy_metrics(
        outcomes,
        [record["notice_no"] for record in records],
        resamples=args.bootstrap_resamples,
        random_state=args.random_state,
        confidence_level=0.95,
    )
    baseline_metrics, baseline_outcomes, _, _ = _decision_metrics(
        np.full(len(test), 0.319, dtype=np.float64),
        minimum[test],
        maximum[test],
        np.asarray(rows["basis_amount"], dtype=np.int64)[test],
        np.asarray(rows["actual_floor_ratio"], dtype=np.float64)[test],
        np.asarray(rows["actual_competitor_ratio"], dtype=np.float64)[test],
    )
    cluster_ids = [record["notice_no"] for record in records]
    baseline_bootstrap = bootstrap_strategy_metrics(
        baseline_outcomes,
        cluster_ids,
        resamples=args.bootstrap_resamples,
        random_state=args.random_state,
        confidence_level=0.95,
    )
    paired_comparison = paired_hit_bootstrap(
        outcomes,
        baseline_outcomes,
        cluster_ids,
        resamples=args.bootstrap_resamples,
        random_state=args.random_state,
    )
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    c_model.save_model(args.artifact_dir / "c_quantile_model.cbm")
    write_records_parquet(args.artifact_dir / "test_predictions.parquet", records)
    save_json(args.artifact_dir / "bootstrap_metrics.json", bootstrap)
    report = {
        "schema_version": 1,
        "experiment": "no_current_bidders_multi_quantile_c_distribution",
        "scope": {
            "required_license": args.required_license,
            "site_region_prefix": args.site_region_prefix,
            "max_estimated_price_exclusive": args.max_estimated_price_exclusive,
        },
        "date_split": {
            "train_end_exclusive": args.train_end_exclusive,
            "validation_end_exclusive": args.validation_end_exclusive,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
        },
        "no_current_bidder_information": True,
        "feature_names": list(feature_names),
        "market_history": {
            "days": args.history_days,
            "minimum_rows": args.history_min_count,
            "strictly_prior_openings": True,
        },
        "quantiles": list(quantiles),
        "selected_iterations": selected_iterations,
        "selected_model_params": model_params or {
            "depth": args.depth,
            "learning_rate": args.learning_rate,
            "l2_leaf_reg": args.l2_leaf_reg,
            "random_strength": args.random_strength,
            "bagging_temperature": args.bagging_temperature,
            "border_count": args.border_count,
            "rsm": args.rsm,
        },
        "selected_c_cdf_penalty": c_cdf_penalty,
        "tuning": tuning_report,
        "ml_model_count": 1,
        "floor_distribution": "strict rolling empirical distribution",
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "fixed_position_0319_metrics": baseline_metrics,
        "bootstrap": bootstrap,
        "fixed_position_0319_bootstrap": baseline_bootstrap,
        "paired_model_minus_fixed_position_0319": paired_comparison,
    }
    save_json(args.artifact_dir / "report.json", report)
    print(json.dumps(report["date_split"], ensure_ascii=False))
    print(
        f"Validation hit={validation_metrics['interval_hit_rate']:.4%}; "
        f"test hit={test_metrics['interval_hit_rate']:.4%}, "
        f"below={test_metrics['below_floor_rate']:.4%}, "
        f"above={test_metrics['above_competitor_rate']:.4%}"
    )
    interval = bootstrap["intervals"]["interval_hit_rate"]
    print(
        f"Test bootstrap 95% CI: {interval['ci_lower']:.4%} .. {interval['ci_upper']:.4%}"
    )
    print(f"Artifacts: {args.artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
