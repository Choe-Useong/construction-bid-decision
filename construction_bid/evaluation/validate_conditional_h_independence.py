from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
from catboost import CatBoostClassifier, Pool
from scipy.stats import kstest

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import write_records_parquet
from construction_bid.experiments.run_pooled_bid_cdf_baseline import (
    DEFAULT_CONFIG,
    FLOOR_MISS_REASON,
    SmoothCdf,
    _scope_query,
    fit_smooth_cdf,
    load_config,
)


NOTICE_NUMERIC_FEATURES = (
    "log_basis_amount",
    "log_estimated_price",
    "estimated_to_basis_ratio",
    "lower_rate",
    "a_value_ratio",
    "floor_range_min",
    "floor_range_max",
    "floor_range_width",
    "license_limit_count",
)
NOTICE_CATEGORICAL_FEATURES = (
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
HISTORY_FEATURES = (
    "history_log_participations",
    "history_valid_rate",
    "history_log_exact_count",
    "history_exact_mean",
    "history_exact_std",
    "history_last_exact",
    "history_recent10_exact_mean",
)


@dataclass
class CompanyState:
    participations: int = 0
    valid_count: int = 0
    exact_total: float = 0.0
    exact_total_squared: float = 0.0
    exact_sorted: list[float] = field(default_factory=list)
    recent_exact: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    last_exact: float = math.nan

    def snapshot(self) -> tuple[float, ...]:
        if self.valid_count:
            mean = self.exact_total / self.valid_count
            variance = max(
                self.exact_total_squared / self.valid_count - mean * mean,
                0.0,
            )
            recent_mean = float(sum(self.recent_exact) / len(self.recent_exact))
        else:
            mean = math.nan
            variance = math.nan
            recent_mean = math.nan
        return (
            math.log1p(self.participations),
            self.valid_count / self.participations if self.participations else math.nan,
            math.log1p(self.valid_count),
            mean,
            math.sqrt(variance) if math.isfinite(variance) else math.nan,
            self.last_exact,
            recent_mean,
        )

    def update(self, exact_position: float) -> None:
        self.participations += 1
        if not math.isfinite(exact_position):
            return
        self.valid_count += 1
        self.exact_total += exact_position
        self.exact_total_squared += exact_position * exact_position
        bisect.insort(self.exact_sorted, exact_position)
        self.recent_exact.append(exact_position)
        self.last_exact = exact_position


@dataclass(frozen=True)
class NoticeSlices:
    starts: np.ndarray
    stops: np.ndarray
    first_rows: np.ndarray


@dataclass(frozen=True)
class ConditionalModel:
    name: str
    model: CatBoostClassifier
    base_features: np.ndarray
    categorical_indices: tuple[int, ...]
    feature_names: tuple[str, ...]
    iterations: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare pooled H with notice-conditional and bidder-history H, "
            "then test within-notice conditional independence out of time."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument(
        "--reuse-model-dir",
        type=Path,
        help="Reuse notice_h.cbm and company_h.cbm instead of fitting again.",
    )
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--threshold-samples", type=int, default=2)
    parser.add_argument("--split-repetitions", type=int, default=100)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _default_artifact_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("artifacts") / "runs" / "conditional_h_independence" / timestamp


def _category(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            "__MISSING__"
            if value is None or not str(value).strip()
            else str(value).strip()
            for value in values
        ],
        dtype=object,
    )


def load_events(config: Mapping[str, Any]) -> dict[str, np.ndarray]:
    path = Path(config["data"]["bidder_events"]).resolve()
    if not path.is_file():
        raise DRFPipelineError(f"bidder events not found: {path}")
    conditions, parameters = _scope_query(config)
    query = f"""
        SELECT
            bidNtceNo::VARCHAR AS notice_no,
            bidNtceOrd::VARCHAR AS notice_order,
            bidClsfcNo::VARCHAR AS classification_no,
            rbidNo::VARCHAR AS rebid_no,
            rlOpengDt AS opening_date,
            company_id::VARCHAR AS company_id,
            bssamt::DOUBLE AS basis_amount,
            presmptPrce::DOUBLE AS estimated_price,
            sucsfbidLwltRate::DOUBLE AS lower_rate,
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
            reNtceYn::VARCHAR AS renotice,
            rgnDutyJntcontrctYn::VARCHAR AS regional_joint_contract,
            cmmnSpldmdMethdNm::VARCHAR AS joint_contract_method,
            target_actual_floor_ratio::DOUBLE AS actual_floor_ratio,
            target_valid_bid_ratio::DOUBLE AS actual_competitor_ratio,
            post_prtcptCnum::INTEGER AS reported_participants,
            is_valid_bid::BOOLEAN AS is_exact,
            CASE WHEN is_valid_bid
                THEN bid_floor_range_position::DOUBLE END AS exact_position,
            CASE WHEN NOT is_valid_bid AND invalid_reason = ?
                THEN (
                    target_actual_floor_ratio - possible_floor_min_ratio
                ) / (
                    possible_floor_max_ratio - possible_floor_min_ratio
                )
            END AS censor_limit
        FROM read_parquet(?)
        WHERE {conditions}
          AND (
              is_valid_bid
              OR (NOT is_valid_bid AND invalid_reason = ?)
          )
        ORDER BY rlOpengDt, bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo, company_id
    """
    query_parameters = [FLOOR_MISS_REASON, str(path), *parameters, FLOOR_MISS_REASON]
    connection = duckdb.connect()
    try:
        result = connection.execute(query, query_parameters).fetchnumpy()
    finally:
        connection.close()
    rows = {
        name: np.asarray(values.filled(np.nan))
        if np.ma.isMaskedArray(values)
        else np.asarray(values)
        for name, values in result.items()
    }
    if not rows or not len(rows["opening_date"]):
        raise DRFPipelineError("conditional-H scope produced zero bidder rows")
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    width = maximum - minimum
    rows["actual_floor_position"] = (
        np.asarray(rows["actual_floor_ratio"], dtype=np.float64) - minimum
    ) / width
    rows["actual_competitor_position"] = (
        np.asarray(rows["actual_competitor_ratio"], dtype=np.float64) - minimum
    ) / width
    return rows


def notice_slices(rows: Mapping[str, np.ndarray]) -> NoticeSlices:
    count = len(rows["opening_date"])
    keys = np.fromiter(
        (
            "\x1f".join(
                str(rows[name][index])
                for name in (
                    "notice_no",
                    "notice_order",
                    "classification_no",
                    "rebid_no",
                )
            )
            for index in range(count)
        ),
        dtype=object,
        count=count,
    )
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    stops = np.r_[starts[1:], count]
    return NoticeSlices(starts=starts, stops=stops, first_rows=starts.copy())


def strict_company_history_features(
    opening_dates: np.ndarray,
    company_ids: np.ndarray,
    exact_positions: np.ndarray,
) -> np.ndarray:
    dates = np.asarray(opening_dates, dtype="datetime64[us]")
    companies = np.asarray(company_ids, dtype=object)
    exact = np.asarray(exact_positions, dtype=np.float64)
    if not (len(dates) == len(companies) == len(exact)):
        raise ValueError("company history inputs have different lengths")
    if len(dates) and np.any(dates[1:] < dates[:-1]):
        raise ValueError("company history rows must be chronological")
    output = np.empty((len(dates), len(HISTORY_FEATURES)), dtype=np.float64)
    states: dict[str, CompanyState] = {}
    start = 0
    while start < len(dates):
        stop = start + 1
        while stop < len(dates) and dates[stop] == dates[start]:
            stop += 1
        for index in range(start, stop):
            state = states.get(str(companies[index]))
            output[index] = (
                (0.0,) + (math.nan,) * (len(HISTORY_FEATURES) - 1)
                if state is None
                else state.snapshot()
            )
        for index in range(start, stop):
            states.setdefault(str(companies[index]), CompanyState()).update(
                float(exact[index])
            )
        start = stop
    return output


def build_base_features(
    rows: Mapping[str, np.ndarray],
    history: np.ndarray,
    *,
    include_company: bool,
) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...]]:
    basis = np.asarray(rows["basis_amount"], dtype=np.float64)
    estimated = np.asarray(rows["estimated_price"], dtype=np.float64)
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    numeric = [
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
    names = list(NOTICE_NUMERIC_FEATURES)
    if include_company:
        numeric.extend(history[:, index] for index in range(history.shape[1]))
        names.extend(HISTORY_FEATURES)
    categorical_names = list(NOTICE_CATEGORICAL_FEATURES)
    categorical = [_category(np.asarray(rows[name])) for name in categorical_names]
    if include_company:
        categorical_names.append("company_id")
        categorical.append(_category(np.asarray(rows["company_id"])))
    matrix = np.empty((len(basis), len(numeric) + len(categorical)), dtype=object)
    for column, values in enumerate(numeric):
        matrix[:, column] = values
    for offset, values in enumerate(categorical):
        matrix[:, len(numeric) + offset] = values
    names.extend(categorical_names)
    categorical_indices = tuple(range(len(numeric), matrix.shape[1]))
    return matrix, tuple(names), categorical_indices


def threshold_examples(
    base_features: np.ndarray,
    floor_positions: np.ndarray,
    exact_positions: np.ndarray,
    indices: np.ndarray,
    *,
    samples: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(indices, dtype=np.int64)
    floors = np.clip(
        np.asarray(floor_positions, dtype=np.float64)[selected], 0.0, 1.0
    )
    exact = np.asarray(exact_positions, dtype=np.float64)[selected]
    rng = np.random.default_rng(random_state)
    uniforms = rng.random((len(selected), samples))
    # The actual floor is the censoring boundary and the most important CDF
    # query for the count model. Always train that boundary explicitly, then
    # use the remaining samples to learn the upper-tail CDF shape.
    uniforms[:, 0] = 0.0
    thresholds = floors[:, None] + (1.0 - floors[:, None]) * uniforms
    labels = np.where(
        np.isfinite(exact[:, None]),
        exact[:, None] <= thresholds,
        True,
    ).astype(np.int8)
    repeated = np.repeat(base_features[selected], samples, axis=0)
    output = np.empty((len(repeated), repeated.shape[1] + 1), dtype=object)
    output[:, 0] = thresholds.reshape(-1)
    output[:, 1:] = repeated
    return output, labels.reshape(-1)


def _classifier(
    *,
    iterations: int,
    depth: int,
    learning_rate: float,
    random_state: int,
    verbose: int | bool,
) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        loss_function="Logloss",
        eval_metric="Logloss",
        monotone_constraints={0: 1},
        random_seed=random_state,
        allow_writing_files=False,
        verbose=verbose,
        thread_count=-1,
    )


def fit_conditional_model(
    name: str,
    base_features: np.ndarray,
    feature_names: tuple[str, ...],
    categorical_indices: tuple[int, ...],
    floor_positions: np.ndarray,
    exact_positions: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    final_indices: np.ndarray,
    args: argparse.Namespace,
) -> ConditionalModel:
    samples = max(2, args.threshold_samples)
    train_x, train_y = threshold_examples(
        base_features,
        floor_positions,
        exact_positions,
        train_indices,
        samples=samples,
        random_state=args.random_state,
    )
    validation_x, validation_y = threshold_examples(
        base_features,
        floor_positions,
        exact_positions,
        validation_indices,
        samples=max(2, args.threshold_samples),
        random_state=args.random_state + 1,
    )
    shifted_categorical = [index + 1 for index in categorical_indices]
    iterations = min(args.iterations, 40) if args.smoke_test else args.iterations
    model = _classifier(
        iterations=iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        random_state=args.random_state,
        verbose=False if args.smoke_test else 100,
    )
    model.fit(
        Pool(train_x, train_y, cat_features=shifted_categorical),
        eval_set=Pool(
            validation_x,
            validation_y,
            cat_features=shifted_categorical,
        ),
        early_stopping_rounds=args.early_stopping_rounds,
        use_best_model=True,
    )
    best_iterations = max(int(model.get_best_iteration()) + 1, 1)
    final_x, final_y = threshold_examples(
        base_features,
        floor_positions,
        exact_positions,
        final_indices,
        samples=samples,
        random_state=args.random_state + 2,
    )
    final_model = _classifier(
        iterations=best_iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        random_state=args.random_state,
        verbose=False if args.smoke_test else 100,
    )
    final_model.fit(
        Pool(final_x, final_y, cat_features=shifted_categorical)
    )
    return ConditionalModel(
        name=name,
        model=final_model,
        base_features=base_features,
        categorical_indices=categorical_indices,
        feature_names=("threshold_position",) + feature_names,
        iterations=best_iterations,
    )


def predict_conditional_cdf(
    model: ConditionalModel,
    row_indices: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    selected = np.asarray(row_indices, dtype=np.int64)
    values = np.clip(np.asarray(thresholds, dtype=np.float64), 0.0, 1.0)
    if values.shape != (len(selected),):
        raise ValueError("conditional CDF thresholds do not align with rows")
    matrix = np.empty((len(selected), model.base_features.shape[1] + 1), dtype=object)
    matrix[:, 0] = values
    matrix[:, 1:] = model.base_features[selected]
    pool = Pool(
        matrix,
        cat_features=[index + 1 for index in model.categorical_indices],
    )
    return np.clip(model.model.predict_proba(pool)[:, 1], 1e-9, 1 - 1e-9)


def _global_cdf_predictions(cdf: SmoothCdf, thresholds: np.ndarray) -> np.ndarray:
    return np.clip(cdf.evaluate(thresholds), 1e-9, 1 - 1e-9)


def conditional_count_moments(probabilities: np.ndarray) -> tuple[float, float, float]:
    values = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1 - 1e-12)
    no_clear = float(np.prod(1.0 - values))
    completion = max(1.0 - no_clear, 1e-12)
    mean_raw = float(np.sum(values))
    variance_raw = float(np.sum(values * (1.0 - values)))
    second_raw = variance_raw + mean_raw * mean_raw
    mean = mean_raw / completion
    variance = max(second_raw / completion - mean * mean, 1e-12)
    return mean, variance, completion


def zero_truncated_poisson_binomial_logpmf(
    probabilities: np.ndarray,
    observed_count: int,
) -> float:
    values = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1 - 1e-12)
    if not 1 <= observed_count <= len(values):
        return -math.inf
    coefficients = np.zeros(observed_count + 1, dtype=np.float64)
    coefficients[0] = 1.0
    for probability in values:
        coefficients[1:] = (
            coefficients[1:] * (1.0 - probability)
            + coefficients[:-1] * probability
        )
        coefficients[0] *= 1.0 - probability
    completion = max(1.0 - float(np.prod(1.0 - values)), 1e-300)
    return math.log(max(float(coefficients[observed_count]), 1e-300)) - math.log(
        completion
    )


def minimum_c_pit(
    floor_cdfs: np.ndarray,
    competitor_cdfs: np.ndarray,
) -> float:
    lower = np.clip(np.asarray(floor_cdfs, dtype=np.float64), 1e-12, 1 - 1e-12)
    upper = np.clip(
        np.maximum(np.asarray(competitor_cdfs, dtype=np.float64), lower),
        lower,
        1 - 1e-12,
    )
    log_no_clear = float(np.sum(np.log(lower)))
    log_above_competitor = float(np.sum(np.log(lower + 1.0 - upper)))
    no_clear = math.exp(log_no_clear) if log_no_clear > -745 else 0.0
    above = (
        math.exp(log_above_competitor) if log_above_competitor > -745 else 0.0
    )
    completion = max(1.0 - no_clear, 1e-12)
    survival = np.clip((above - no_clear) / completion, 0.0, 1.0)
    return float(1.0 - survival)


def _paired_bootstrap(
    differences: np.ndarray,
    *,
    resamples: int,
    random_state: int,
) -> dict[str, Any]:
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(random_state)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selected = rng.integers(0, len(values), size=len(values))
        draws[index] = float(np.mean(values[selected]))
    return {
        "mean_difference": float(np.mean(values)),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
        "probability_improvement": float(np.mean(draws > 0.0)),
        "resamples": int(resamples),
    }


def _split_group_correlation(
    row_indices_by_notice: Sequence[np.ndarray],
    company_ids: np.ndarray,
    is_exact: np.ndarray,
    clear_probabilities: np.ndarray,
    *,
    repetitions: int,
    resamples: int,
    random_state: int,
) -> dict[str, Any]:
    correlations: list[float] = []
    first_a: np.ndarray | None = None
    first_b: np.ndarray | None = None
    for repetition in range(repetitions):
        residual_a: list[float] = []
        residual_b: list[float] = []
        for indices in row_indices_by_notice:
            if len(indices) < 26:
                continue
            side = np.fromiter(
                (
                    hashlib.blake2b(
                        f"{repetition}|{company_ids[index]}".encode(),
                        digest_size=1,
                    ).digest()[0]
                    & 1
                    for index in indices
                ),
                dtype=bool,
                count=len(indices),
            )
            if int(side.sum()) < 5 or int((~side).sum()) < 5:
                continue
            probability = clear_probabilities[indices]
            _, _, completion = conditional_count_moments(probability)
            for selected_side, output in (
                (side, residual_a),
                (~side, residual_b),
            ):
                selected_probability = probability[selected_side]
                raw_mean = float(np.sum(selected_probability))
                raw_variance = float(
                    np.sum(selected_probability * (1.0 - selected_probability))
                )
                conditional_mean = raw_mean / completion
                conditional_second = (
                    raw_variance + raw_mean * raw_mean
                ) / completion
                conditional_variance = max(
                    conditional_second - conditional_mean * conditional_mean,
                    1e-12,
                )
                observed = int(np.count_nonzero(is_exact[indices][selected_side]))
                output.append(
                    (observed - conditional_mean) / math.sqrt(conditional_variance)
                )
        a = np.asarray(residual_a, dtype=np.float64)
        b = np.asarray(residual_b, dtype=np.float64)
        correlations.append(float(np.corrcoef(a, b)[0, 1]))
        if repetition == 0:
            first_a, first_b = a, b
    if first_a is None or first_b is None:
        raise DRFPipelineError("no notices were eligible for split residual testing")
    rng = np.random.default_rng(random_state)
    bootstrap = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selected = rng.integers(0, len(first_a), size=len(first_a))
        bootstrap[index] = float(
            np.corrcoef(first_a[selected], first_b[selected])[0, 1]
        )
    return {
        "eligible_notices": int(len(first_a)),
        "first_split_correlation": float(np.corrcoef(first_a, first_b)[0, 1]),
        "first_split_ci_lower": float(np.quantile(bootstrap, 0.025)),
        "first_split_ci_upper": float(np.quantile(bootstrap, 0.975)),
        "repetition_median": float(np.median(correlations)),
        "repetition_q05": float(np.quantile(correlations, 0.05)),
        "repetition_q95": float(np.quantile(correlations, 0.95)),
        "repetitions": int(repetitions),
    }


def evaluate_models(
    rows: Mapping[str, np.ndarray],
    slices: NoticeSlices,
    test_notices: np.ndarray,
    global_cdf: SmoothCdf,
    conditional_models: Sequence[ConditionalModel],
    *,
    repetitions: int,
    resamples: int,
    random_state: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    event_count = len(rows["opening_date"])
    floor_positions = np.asarray(rows["actual_floor_position"], dtype=np.float64)
    competitor_positions = np.asarray(
        rows["actual_competitor_position"], dtype=np.float64
    )
    exact_positions = np.asarray(rows["exact_position"], dtype=np.float64)
    is_exact = np.isfinite(exact_positions)
    company_ids = np.asarray(rows["company_id"], dtype=object)
    test_event_indices = np.concatenate(
        [
            np.arange(slices.starts[index], slices.stops[index], dtype=np.int64)
            for index in test_notices
        ]
    )
    test_event_mask = np.zeros(event_count, dtype=bool)
    test_event_mask[test_event_indices] = True
    rng = np.random.default_rng(random_state + 900)
    test_thresholds = floor_positions[test_event_indices] + (
        1.0 - floor_positions[test_event_indices]
    ) * rng.random(len(test_event_indices))
    test_labels = np.where(
        is_exact[test_event_indices],
        exact_positions[test_event_indices] <= test_thresholds,
        True,
    ).astype(np.int8)

    cdf_at_floor: dict[str, np.ndarray] = {
        "global_h": _global_cdf_predictions(global_cdf, floor_positions)
    }
    cdf_at_competitor: dict[str, np.ndarray] = {
        "global_h": _global_cdf_predictions(global_cdf, competitor_positions)
    }
    threshold_predictions: dict[str, np.ndarray] = {
        "global_h": _global_cdf_predictions(global_cdf, test_thresholds)
    }
    for model in conditional_models:
        cdf_at_floor[model.name] = predict_conditional_cdf(
            model,
            np.arange(event_count, dtype=np.int64),
            floor_positions,
        )
        cdf_at_competitor[model.name] = predict_conditional_cdf(
            model,
            np.arange(event_count, dtype=np.int64),
            competitor_positions,
        )
        threshold_predictions[model.name] = predict_conditional_cdf(
            model,
            test_event_indices,
            test_thresholds,
        )

    model_names = tuple(cdf_at_floor)
    notice_rows: list[dict[str, Any]] = []
    notice_logloss = {name: [] for name in model_names}
    boundary_logloss = {name: [] for name in model_names}
    boundary_brier = {name: [] for name in model_names}
    test_notice_event_indices: list[np.ndarray] = []
    for notice_index in test_notices:
        indices = np.arange(
            slices.starts[notice_index], slices.stops[notice_index], dtype=np.int64
        )
        test_notice_event_indices.append(indices)
        first = int(slices.first_rows[notice_index])
        record: dict[str, Any] = {
            "notice_no": str(rows["notice_no"][first]),
            "notice_order": str(rows["notice_order"][first]),
            "classification_no": str(rows["classification_no"][first]),
            "rebid_no": str(rows["rebid_no"][first]),
            "opening_date": str(rows["opening_date"][first]),
            "modeled_participants": int(len(indices)),
            "reported_participants": int(rows["reported_participants"][first]),
            "valid_count": int(np.count_nonzero(is_exact[indices])),
            "actual_floor_position": float(floor_positions[first]),
            "actual_competitor_position": float(competitor_positions[first]),
        }
        for name in model_names:
            clear_probability = 1.0 - cdf_at_floor[name][indices]
            mean, variance, completion = conditional_count_moments(
                clear_probability
            )
            observed = int(np.count_nonzero(is_exact[indices]))
            record[f"{name}_expected_valid_count"] = mean
            record[f"{name}_count_pearson"] = (observed - mean) / math.sqrt(
                variance
            )
            record[f"{name}_completion_probability"] = completion
            record[f"{name}_count_loglik"] = zero_truncated_poisson_binomial_logpmf(
                clear_probability, observed
            )
            record[f"{name}_minimum_c_pit"] = minimum_c_pit(
                cdf_at_floor[name][indices],
                cdf_at_competitor[name][indices],
            )
        notice_rows.append(record)

    local_notice = np.empty(len(test_event_indices), dtype=np.int64)
    cursor = 0
    for local, indices in enumerate(test_notice_event_indices):
        local_notice[cursor : cursor + len(indices)] = local
        cursor += len(indices)
    for name in model_names:
        predicted = np.clip(threshold_predictions[name], 1e-9, 1 - 1e-9)
        losses = -(
            test_labels * np.log(predicted)
            + (1 - test_labels) * np.log(1.0 - predicted)
        )
        per_notice = np.asarray(
            [
                float(np.mean(losses[local_notice == index]))
                for index in range(len(test_notices))
            ]
        )
        notice_logloss[name] = per_notice
        boundary_prediction = np.clip(
            cdf_at_floor[name][test_event_indices], 1e-9, 1 - 1e-9
        )
        boundary_label = (~is_exact[test_event_indices]).astype(np.float64)
        boundary_losses = -(
            boundary_label * np.log(boundary_prediction)
            + (1.0 - boundary_label) * np.log(1.0 - boundary_prediction)
        )
        boundary_squared_error = (boundary_prediction - boundary_label) ** 2
        boundary_logloss[name] = np.asarray(
            [
                float(np.mean(boundary_losses[local_notice == index]))
                for index in range(len(test_notices))
            ]
        )
        boundary_brier[name] = np.asarray(
            [
                float(np.mean(boundary_squared_error[local_notice == index]))
                for index in range(len(test_notices))
            ]
        )

    metrics: dict[str, Any] = {}
    for name in model_names:
        pits = np.asarray(
            [row[f"{name}_minimum_c_pit"] for row in notice_rows],
            dtype=np.float64,
        )
        pearson = np.asarray(
            [row[f"{name}_count_pearson"] for row in notice_rows],
            dtype=np.float64,
        )
        count_loglik = np.asarray(
            [row[f"{name}_count_loglik"] for row in notice_rows],
            dtype=np.float64,
        )
        ks = kstest(pits, "uniform")
        metrics[name] = {
            "notice_equal_threshold_logloss": float(
                np.mean(notice_logloss[name])
            ),
            "notice_equal_floor_boundary_logloss": float(
                np.mean(boundary_logloss[name])
            ),
            "notice_equal_floor_boundary_brier": float(
                np.mean(boundary_brier[name])
            ),
            "count_loglik_mean": float(np.mean(count_loglik)),
            "count_pearson_dispersion": float(np.mean(pearson**2)),
            "minimum_c_pit_mean": float(np.mean(pits)),
            "minimum_c_pit_quantiles": {
                key: float(value)
                for key, value in zip(
                    ("q10", "q25", "q50", "q75", "q90"),
                    np.quantile(pits, (0.10, 0.25, 0.50, 0.75, 0.90)),
                    strict=True,
                )
            },
            "minimum_c_ks_statistic": float(ks.statistic),
            "minimum_c_ks_pvalue": float(ks.pvalue),
            "split_residual_correlation": _split_group_correlation(
                test_notice_event_indices,
                company_ids,
                is_exact,
                1.0 - cdf_at_floor[name],
                repetitions=repetitions,
                resamples=resamples,
                random_state=random_state,
            ),
        }
    metrics["paired_notice_logloss_improvements"] = {
        "notice_h_minus_global_h": _paired_bootstrap(
            notice_logloss["global_h"] - notice_logloss["notice_h"],
            resamples=resamples,
            random_state=random_state,
        ),
        "company_h_minus_notice_h": _paired_bootstrap(
            notice_logloss["notice_h"] - notice_logloss["company_h"],
            resamples=resamples,
            random_state=random_state + 1,
        ),
    }
    metrics["paired_floor_boundary_logloss_improvements"] = {
        "notice_h_minus_global_h": _paired_bootstrap(
            boundary_logloss["global_h"] - boundary_logloss["notice_h"],
            resamples=resamples,
            random_state=random_state + 2,
        ),
        "company_h_minus_notice_h": _paired_bootstrap(
            boundary_logloss["notice_h"] - boundary_logloss["company_h"],
            resamples=resamples,
            random_state=random_state + 3,
        ),
    }
    return metrics, notice_rows


def main() -> int:
    args = build_parser().parse_args()
    if args.iterations <= 0 or args.depth <= 0 or args.learning_rate <= 0:
        raise DRFPipelineError("CatBoost parameters must be positive")
    if args.threshold_samples <= 0 or args.split_repetitions <= 0:
        raise DRFPipelineError("sampling parameters must be positive")
    config = load_config(args.config)
    artifact_dir = args.artifact_dir or _default_artifact_dir()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    rows = load_events(config)
    slices = notice_slices(rows)
    dates = np.asarray(rows["opening_date"], dtype="datetime64[us]")
    notice_dates = dates[slices.first_rows]
    train_end = np.datetime64(config["data"]["train_end_exclusive"])
    validation_end = np.datetime64(config["data"]["validation_end_exclusive"])
    train_events = np.flatnonzero(dates < train_end)
    validation_events = np.flatnonzero(
        (dates >= train_end) & (dates < validation_end)
    )
    final_events = np.flatnonzero(dates < validation_end)
    test_notices = np.flatnonzero(notice_dates >= validation_end)
    if args.smoke_test:
        train_events = train_events[-min(len(train_events), 20_000) :]
        validation_events = validation_events[: min(len(validation_events), 5_000)]
        final_events = final_events[-min(len(final_events), 25_000) :]
        test_notices = test_notices[: min(len(test_notices), 30)]
    if min(len(train_events), len(validation_events), len(test_notices)) == 0:
        raise DRFPipelineError("conditional-H time partition is empty")

    exact = np.asarray(rows["exact_position"], dtype=np.float64)
    censor = np.asarray(rows["censor_limit"], dtype=np.float64)
    floor = np.asarray(rows["actual_floor_position"], dtype=np.float64)
    history = strict_company_history_features(
        dates,
        np.asarray(rows["company_id"], dtype=object),
        exact,
    )
    notice_features, notice_names, notice_categorical = build_base_features(
        rows, history, include_company=False
    )
    company_features, company_names, company_categorical = build_base_features(
        rows, history, include_company=True
    )
    if args.reuse_model_dir is None:
        print("[notice_h] fitting conditional CDF")
        notice_model = fit_conditional_model(
            "notice_h",
            notice_features,
            notice_names,
            notice_categorical,
            floor,
            exact,
            train_events,
            validation_events,
            final_events,
            args,
        )
        print("[company_h] fitting conditional CDF")
        company_model = fit_conditional_model(
            "company_h",
            company_features,
            company_names,
            company_categorical,
            floor,
            exact,
            train_events,
            validation_events,
            final_events,
            args,
        )
    else:
        model_dir = args.reuse_model_dir.resolve()
        loaded: dict[str, CatBoostClassifier] = {}
        for name in ("notice_h", "company_h"):
            path = model_dir / f"{name}.cbm"
            if not path.is_file():
                raise DRFPipelineError(f"reusable CatBoost model not found: {path}")
            model = CatBoostClassifier()
            model.load_model(str(path))
            loaded[name] = model
        notice_model = ConditionalModel(
            name="notice_h",
            model=loaded["notice_h"],
            base_features=notice_features,
            categorical_indices=notice_categorical,
            feature_names=("threshold_position",) + notice_names,
            iterations=int(loaded["notice_h"].tree_count_),
        )
        company_model = ConditionalModel(
            name="company_h",
            model=loaded["company_h"],
            base_features=company_features,
            categorical_indices=company_categorical,
            feature_names=("threshold_position",) + company_names,
            iterations=int(loaded["company_h"].tree_count_),
        )
        print(f"Reused conditional-H models: {model_dir}")
    global_cdf = fit_smooth_cdf(exact[final_events], censor[final_events])
    repetitions = min(args.split_repetitions, 10) if args.smoke_test else args.split_repetitions
    resamples = min(args.bootstrap_resamples, 200) if args.smoke_test else args.bootstrap_resamples
    metrics, notice_records = evaluate_models(
        rows,
        slices,
        test_notices,
        global_cdf,
        (notice_model, company_model),
        repetitions=repetitions,
        resamples=resamples,
        random_state=args.random_state,
    )
    notice_model.model.save_model(str(artifact_dir / "notice_h.cbm"))
    company_model.model.save_model(str(artifact_dir / "company_h.cbm"))
    write_records_parquet(artifact_dir / "notice_diagnostics.parquet", notice_records)
    report = {
        "schema_version": 1,
        "experiment": "conditional_h_independence_validation",
        "smoke_test": bool(args.smoke_test),
        "reused_models_from": (
            None
            if args.reuse_model_dir is None
            else str(args.reuse_model_dir.resolve())
        ),
        "scope": dict(config["scope"]),
        "date_split": {
            "train_end_exclusive": config["data"]["train_end_exclusive"],
            "validation_end_exclusive": config["data"]["validation_end_exclusive"],
            "train_bidder_rows": int(len(train_events)),
            "validation_bidder_rows": int(len(validation_events)),
            "final_train_bidder_rows": int(len(final_events)),
            "test_notices": int(len(test_notices)),
            "test_bidder_rows": int(
                sum(
                    slices.stops[index] - slices.starts[index]
                    for index in test_notices
                )
            ),
        },
        "models": {
            "global_h": {
                "method": global_cdf.method,
                "bandwidth": global_cdf.bandwidth,
            },
            "notice_h": {
                "iterations": notice_model.iterations,
                "features": list(notice_model.feature_names),
            },
            "company_h": {
                "iterations": company_model.iterations,
                "features": list(company_model.feature_names),
                "company_history_is_strictly_prior": True,
            },
        },
        "metrics": metrics,
        "interpretation_limits": {
            "actual_floor_used_only_as_historical_censor_or_evaluation_threshold": True,
            "actual_floor_is_not_a_notice_feature": True,
            "actual_participant_count_is_not_a_model_feature": True,
            "evaluation_is_conditional_on_completed_openings": True,
            "split_residual_test_cannot_distinguish_direct_dependence_from_remaining_omitted_notice_factors": True,
        },
    }
    save_json(artifact_dir / "report.json", report)
    save_json(artifact_dir / "resolved_config.json", config)
    print(json.dumps(report["date_split"], ensure_ascii=False))
    for name in ("global_h", "notice_h", "company_h"):
        result = metrics[name]
        split = result["split_residual_correlation"]
        print(
            f"{name}: logloss={result['notice_equal_threshold_logloss']:.6f}, "
            f"count_dispersion={result['count_pearson_dispersion']:.3f}, "
            f"C_KS_p={result['minimum_c_ks_pvalue']:.4g}, "
            f"split_corr={split['first_split_correlation']:.3f} "
            f"[{split['first_split_ci_lower']:.3f}, {split['first_split_ci_upper']:.3f}]"
        )
    print(f"Artifacts: {artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
