from __future__ import annotations

import argparse
import bisect
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from catboost import CatBoostRegressor, Pool
from scipy.stats import spearmanr

from construction_bid.drf.pipeline import save_json
from construction_bid.evaluation.backtest_statistics import (
    bootstrap_strategy_metrics,
    write_records_parquet,
)


DEFAULT_EVENTS = Path("data") / "derived" / "bidder_events.parquet"
DEFAULT_ARTIFACT_DIR = (
    Path("artifacts") / "bidder_history_validation_20260814"
)

BASE_NUMERIC_FEATURES = (
    "log_basis_amount",
    "log_estimated_price",
    "lower_rate",
    "floor_range_min",
    "floor_range_max",
    "floor_range_width",
    "a_value_ratio",
    "license_limit_count",
)
BASE_CATEGORICAL_FEATURES = (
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
    "history_log_count",
    "history_mean_position",
    "history_std_position",
    "history_median_position",
    "history_last_position",
    "history_recent10_mean_position",
)


@dataclass
class BidderState:
    count: int = 0
    total: float = 0.0
    total_squared: float = 0.0
    sorted_values: list[float] = field(default_factory=list)
    recent: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    last: float = math.nan

    def snapshot(self) -> tuple[float, ...]:
        if self.count == 0:
            return (0.0, math.nan, math.nan, math.nan, math.nan, math.nan)
        mean = self.total / self.count
        variance = max(self.total_squared / self.count - mean * mean, 0.0)
        middle = self.count // 2
        if self.count % 2:
            median = self.sorted_values[middle]
        else:
            median = (
                self.sorted_values[middle - 1] + self.sorted_values[middle]
            ) / 2.0
        return (
            math.log1p(self.count),
            mean,
            math.sqrt(variance),
            median,
            self.last,
            float(sum(self.recent) / len(self.recent)),
        )

    def update(self, value: float) -> None:
        self.count += 1
        self.total += value
        self.total_squared += value * value
        bisect.insort(self.sorted_values, value)
        self.recent.append(value)
        self.last = value


def strict_history_features(
    opening_dates: np.ndarray,
    company_ids: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    """Return bidder statistics using only strictly earlier opening times."""
    count = len(targets)
    if len(opening_dates) != count or len(company_ids) != count:
        raise ValueError("history input lengths differ")
    if count and np.any(opening_dates[1:] < opening_dates[:-1]):
        raise ValueError("history rows must be sorted by opening date")
    output = np.empty((count, len(HISTORY_FEATURES)), dtype=np.float64)
    states: dict[str, BidderState] = {}
    start = 0
    while start < count:
        end = start + 1
        while end < count and opening_dates[end] == opening_dates[start]:
            end += 1
        for index in range(start, end):
            state = states.get(str(company_ids[index]))
            output[index] = (
                (0.0, math.nan, math.nan, math.nan, math.nan, math.nan)
                if state is None
                else state.snapshot()
            )
        for index in range(start, end):
            company = str(company_ids[index])
            states.setdefault(company, BidderState()).update(float(targets[index]))
        start = end
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Test whether prior bidder behavior improves individual bid and "
            "notice-level minimum valid competitor prediction."
        )
    )
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--train-end-exclusive", default="2026-01-01")
    parser.add_argument("--validation-end-exclusive", default="2026-04-01")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--early-stopping-rounds", type=int, default=60)
    parser.add_argument("--random-state", type=int, default=42)
    return parser


def load_valid_events(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    query = """
        SELECT
            bidNtceNo::VARCHAR AS notice_no,
            bidNtceOrd::VARCHAR AS notice_order,
            bidClsfcNo::VARCHAR AS classification_no,
            rbidNo::VARCHAR AS rebid_no,
            rlOpengDt AS opening_date,
            company_id::VARCHAR AS company_id,
            bid_amount::BIGINT AS bid_amount,
            bid_ratio::DOUBLE AS bid_ratio,
            bid_floor_range_position::DOUBLE AS target_position,
            bssamt::DOUBLE AS basis_amount,
            presmptPrce::DOUBLE AS estimated_price,
            sucsfbidLwltRate::DOUBLE AS lower_rate,
            possible_floor_min_ratio::DOUBLE AS floor_range_min,
            possible_floor_max_ratio::DOUBLE AS floor_range_max,
            a_value_ratio::DOUBLE AS a_value_ratio,
            license_limit_count::DOUBLE AS license_limit_count,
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
            target_valid_bid_ratio::DOUBLE AS actual_competitor_ratio
        FROM read_parquet(?)
        WHERE is_valid_bid
          AND bid_floor_range_position IS NOT NULL
          AND isfinite(bid_floor_range_position)
        ORDER BY rlOpengDt, bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo, company_id
    """
    connection = duckdb.connect()
    try:
        return {
            name: np.asarray(values)
            for name, values in connection.execute(query, [str(path)]).fetchnumpy().items()
        }
    finally:
        connection.close()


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


def build_feature_matrix(
    rows: dict[str, np.ndarray],
    history: np.ndarray,
    *,
    include_bidder_history: bool,
) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...]]:
    basis = np.asarray(rows["basis_amount"], dtype=np.float64)
    estimated = np.asarray(rows["estimated_price"], dtype=np.float64)
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    numeric = [
        np.log(basis),
        np.log(estimated),
        np.asarray(rows["lower_rate"], dtype=np.float64),
        minimum,
        maximum,
        maximum - minimum,
        np.asarray(rows["a_value_ratio"], dtype=np.float64),
        np.asarray(rows["license_limit_count"], dtype=np.float64),
    ]
    names = list(BASE_NUMERIC_FEATURES)
    if include_bidder_history:
        numeric.extend(history[:, index] for index in range(history.shape[1]))
        names.extend(HISTORY_FEATURES)

    categorical_names = list(BASE_CATEGORICAL_FEATURES)
    categorical = [_category(rows[name]) for name in categorical_names]
    if include_bidder_history:
        categorical_names.append("company_id")
        categorical.append(_category(rows["company_id"]))

    matrix = np.empty((len(basis), len(numeric) + len(categorical)), dtype=object)
    for column, values in enumerate(numeric):
        matrix[:, column] = values
    for offset, values in enumerate(categorical):
        matrix[:, len(numeric) + offset] = values
    names.extend(categorical_names)
    categorical_indices = tuple(range(len(numeric), matrix.shape[1]))
    return matrix, tuple(names), categorical_indices


def _fit_model(
    train_features: np.ndarray,
    train_target: np.ndarray,
    validation_features: np.ndarray,
    validation_target: np.ndarray,
    categorical_indices: tuple[int, ...],
    args: argparse.Namespace,
) -> tuple[CatBoostRegressor, int]:
    model = CatBoostRegressor(
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        loss_function="MAE",
        eval_metric="MAE",
        random_seed=args.random_state,
        allow_writing_files=False,
        verbose=100,
    )
    model.fit(
        Pool(train_features, train_target, cat_features=list(categorical_indices)),
        eval_set=Pool(
            validation_features,
            validation_target,
            cat_features=list(categorical_indices),
        ),
        early_stopping_rounds=args.early_stopping_rounds,
        use_best_model=True,
    )
    best_iteration = max(int(model.get_best_iteration()) + 1, 1)
    return model, best_iteration


def _fit_final_model(
    features: np.ndarray,
    target: np.ndarray,
    categorical_indices: tuple[int, ...],
    iterations: int,
    args: argparse.Namespace,
) -> CatBoostRegressor:
    model = CatBoostRegressor(
        iterations=iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        loss_function="MAE",
        eval_metric="MAE",
        random_seed=args.random_state,
        allow_writing_files=False,
        verbose=100,
    )
    return model.fit(
        Pool(features, target, cat_features=list(categorical_indices))
    )


def individual_metrics(
    actual_position: np.ndarray,
    predicted_position: np.ndarray,
    widths: np.ndarray,
) -> dict[str, float | None]:
    position_error = predicted_position - actual_position
    ratio_error_bps = position_error * widths * 10000.0
    correlation = spearmanr(actual_position, predicted_position).statistic
    return {
        "position_mae": float(np.mean(np.abs(position_error))),
        "ratio_mae_bps": float(np.mean(np.abs(ratio_error_bps))),
        "ratio_rmse_bps": float(np.sqrt(np.mean(ratio_error_bps**2))),
        "spearman": None if not np.isfinite(correlation) else float(correlation),
    }


def notice_predictions(
    rows: dict[str, np.ndarray],
    indices: np.ndarray,
    predicted_positions: np.ndarray,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[int]] = {}
    for local_index, row_index in enumerate(indices):
        key = (
            str(rows["notice_no"][row_index]),
            str(rows["notice_order"][row_index]),
            str(rows["classification_no"][row_index]),
            str(rows["rebid_no"][row_index]),
        )
        groups.setdefault(key, []).append(local_index)
    records: list[dict[str, Any]] = []
    for key, local_indices in groups.items():
        local = np.asarray(local_indices, dtype=np.int64)
        first = int(indices[local[0]])
        minimum = float(rows["floor_range_min"][first])
        width = float(rows["floor_range_max"][first] - minimum)
        actual_positions = np.asarray(rows["target_position"])[indices[local]]
        predicted = predicted_positions[local]
        actual_lowest = int(np.argmin(actual_positions))
        predicted_order = np.argsort(predicted, kind="stable")
        records.append(
            {
                "notice_key": "|".join(key),
                "notice_no": key[0],
                "opening_date": str(rows["opening_date"][first]),
                "bidder_rows": int(len(local)),
                "floor_ratio": float(rows["actual_floor_ratio"][first]),
                "actual_c_ratio": float(np.min(rows["bid_ratio"][indices[local]])),
                "predicted_c_ratio": float(minimum + np.min(predicted) * width),
                "actual_lowest_company": str(
                    rows["company_id"][indices[local[actual_lowest]]]
                ),
                "predicted_lowest_company": str(
                    rows["company_id"][indices[local[predicted_order[0]]]]
                ),
                "actual_lowest_in_predicted_top5": bool(
                    actual_lowest in predicted_order[:5]
                ),
            }
        )
    return records


def notice_metrics(
    validation_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> dict[str, Any]:
    validation_actual = np.asarray(
        [record["actual_c_ratio"] for record in validation_records], dtype=float
    )
    validation_predicted = np.asarray(
        [record["predicted_c_ratio"] for record in validation_records], dtype=float
    )
    calibration = float(np.median(validation_actual - validation_predicted))
    actual = np.asarray(
        [record["actual_c_ratio"] for record in test_records], dtype=float
    )
    predicted = np.asarray(
        [record["predicted_c_ratio"] for record in test_records], dtype=float
    )
    calibrated = predicted + calibration
    raw_error = (predicted - actual) * 10000.0
    calibrated_error = (calibrated - actual) * 10000.0
    correlation = spearmanr(actual, calibrated).statistic
    return {
        "notices": len(test_records),
        "validation_calibration_bps": calibration * 10000.0,
        "raw_c_mae_bps": float(np.mean(np.abs(raw_error))),
        "calibrated_c_mae_bps": float(np.mean(np.abs(calibrated_error))),
        "calibrated_c_rmse_bps": float(
            np.sqrt(np.mean(calibrated_error**2))
        ),
        "calibrated_c_spearman": (
            None if not np.isfinite(correlation) else float(correlation)
        ),
        "lowest_bidder_top1_accuracy": float(
            np.mean(
                [
                    record["actual_lowest_company"]
                    == record["predicted_lowest_company"]
                    for record in test_records
                ]
            )
        ),
        "lowest_bidder_top5_recall": float(
            np.mean(
                [
                    record["actual_lowest_in_predicted_top5"]
                    for record in test_records
                ]
            )
        ),
    }


def tune_adjustment_bps(records: list[dict[str, Any]]) -> float:
    floor = np.asarray([record["floor_ratio"] for record in records], dtype=float)
    actual_c = np.asarray(
        [record["actual_c_ratio"] for record in records], dtype=float
    )
    predicted_c = np.asarray(
        [record["predicted_c_ratio"] for record in records], dtype=float
    )
    best_adjustment = 0.0
    best_hits = -1
    for adjustment in np.arange(-300.0, 100.0001, 0.25):
        bid = predicted_c + adjustment / 10000.0
        hits = int(np.sum((bid >= floor) & (bid < actual_c)))
        if hits > best_hits or (hits == best_hits and adjustment > best_adjustment):
            best_hits = hits
            best_adjustment = float(adjustment)
    return best_adjustment


def decision_metrics(
    records: list[dict[str, Any]],
    adjustment_bps: float,
) -> dict[str, Any]:
    floor = np.asarray([record["floor_ratio"] for record in records], dtype=float)
    actual_c = np.asarray(
        [record["actual_c_ratio"] for record in records], dtype=float
    )
    predicted_c = np.asarray(
        [record["predicted_c_ratio"] for record in records], dtype=float
    )
    bid = predicted_c + adjustment_bps / 10000.0
    below = bid < floor
    above = bid >= actual_c
    outcomes = np.full(len(records), "interval_hit", dtype=object)
    outcomes[below] = "below_floor"
    outcomes[above] = "above_competitor"
    bootstrap = bootstrap_strategy_metrics(
        outcomes.tolist(),
        [record["notice_no"] for record in records],
        resamples=10_000,
        random_state=42,
    )
    interval = bootstrap["intervals"]["interval_hit_rate"]
    return {
        "adjustment_selected_on_validation_bps": adjustment_bps,
        "notices": len(records),
        "hits": int(np.sum(outcomes == "interval_hit")),
        "hit_rate": float(np.mean(outcomes == "interval_hit")),
        "below_floor_rate": float(np.mean(below)),
        "above_competitor_rate": float(np.mean(above)),
        "hit_ci_lower": float(interval["ci_lower"]),
        "hit_ci_upper": float(interval["ci_upper"]),
    }


def main() -> int:
    args = build_parser().parse_args()
    rows = load_valid_events(args.events)
    targets = np.asarray(rows["target_position"], dtype=np.float64)
    dates = np.asarray(rows["opening_date"])
    history = strict_history_features(dates, rows["company_id"], targets)
    train_end = np.datetime64(args.train_end_exclusive)
    validation_end = np.datetime64(args.validation_end_exclusive)
    train = np.flatnonzero(dates < train_end)
    validation = np.flatnonzero((dates >= train_end) & (dates < validation_end))
    test = np.flatnonzero(dates >= validation_end)
    if min(len(train), len(validation), len(test)) == 0:
        raise RuntimeError("one or more date partitions are empty")
    print(
        f"Valid bidder rows: train={len(train):,}, validation={len(validation):,}, "
        f"test={len(test):,}"
    )

    base_features, base_names, base_categorical = build_feature_matrix(
        rows, history, include_bidder_history=False
    )
    bidder_features, bidder_names, bidder_categorical = build_feature_matrix(
        rows, history, include_bidder_history=True
    )
    print(
        f"Features: notice-only={len(base_names)}, "
        f"notice+bidder-history={len(bidder_names)}"
    )

    base_model, base_iterations = _fit_model(
        base_features[train],
        targets[train],
        base_features[validation],
        targets[validation],
        base_categorical,
        args,
    )
    bidder_model, bidder_iterations = _fit_model(
        bidder_features[train],
        targets[train],
        bidder_features[validation],
        targets[validation],
        bidder_categorical,
        args,
    )
    train_validation = np.concatenate((train, validation))
    base_final = _fit_final_model(
        base_features[train_validation],
        targets[train_validation],
        base_categorical,
        base_iterations,
        args,
    )
    bidder_final = _fit_final_model(
        bidder_features[train_validation],
        targets[train_validation],
        bidder_categorical,
        bidder_iterations,
        args,
    )

    global_validation = np.full(len(validation), np.median(targets[train]))
    global_test = np.full(len(test), np.median(targets[train_validation]))
    history_validation = np.where(
        np.isfinite(history[validation, 3]),
        history[validation, 3],
        np.median(targets[train]),
    )
    history_test = np.where(
        np.isfinite(history[test, 3]),
        history[test, 3],
        np.median(targets[train_validation]),
    )
    validation_predictions = {
        "global_median": global_validation,
        "bidder_history_median": history_validation,
        "notice_catboost": np.asarray(
            base_model.predict(base_features[validation]), dtype=float
        ),
        "bidder_history_catboost": np.asarray(
            bidder_model.predict(bidder_features[validation]), dtype=float
        ),
    }
    test_predictions = {
        "global_median": global_test,
        "bidder_history_median": history_test,
        "notice_catboost": np.asarray(
            base_final.predict(base_features[test]), dtype=float
        ),
        "bidder_history_catboost": np.asarray(
            bidder_final.predict(bidder_features[test]), dtype=float
        ),
    }

    widths = np.asarray(
        rows["floor_range_max"] - rows["floor_range_min"], dtype=float
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "question": "does prior bidder behavior improve future bidder-position prediction",
        "assumption": "actual valid participant set is known (oracle upper-bound test)",
        "events": str(args.events.resolve()),
        "date_split": {
            "train_end_exclusive": args.train_end_exclusive,
            "validation_end_exclusive": args.validation_end_exclusive,
        },
        "rows": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "features": {
            "notice_only": list(base_names),
            "bidder_history": list(bidder_names),
        },
        "selected_iterations": {
            "notice_catboost": base_iterations,
            "bidder_history_catboost": bidder_iterations,
        },
        "strategies": {},
    }
    prediction_records: list[dict[str, Any]] = []
    for name, predicted_test in test_predictions.items():
        validation_records = notice_predictions(
            rows, validation, validation_predictions[name]
        )
        test_records = notice_predictions(rows, test, predicted_test)
        adjustment = tune_adjustment_bps(validation_records)
        metrics = {
            "individual": individual_metrics(
                targets[test], predicted_test, widths[test]
            ),
            "notice_c": notice_metrics(validation_records, test_records),
            "decision": decision_metrics(test_records, adjustment),
        }
        report["strategies"][name] = metrics
        print(
            f"{name}: individual MAE="
            f"{metrics['individual']['ratio_mae_bps']:.3f} bp; "
            f"C MAE={metrics['notice_c']['calibrated_c_mae_bps']:.3f} bp; "
            f"hit={metrics['decision']['hits']}/{metrics['decision']['notices']} "
            f"({metrics['decision']['hit_rate']:.3%})"
        )
        for record in test_records:
            prediction_records.append({"strategy": name, **record})

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.artifact_dir / "report.json", report)
    write_records_parquet(
        args.artifact_dir / "notice_predictions.parquet", prediction_records
    )
    print(f"Saved: {args.artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
