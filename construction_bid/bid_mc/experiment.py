from __future__ import annotations

import glob as glob_module
import hashlib
import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import duckdb
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

from construction_bid.bid_mc.reserve_floor import ReserveFloorSpec, simulate_reserve_floors
from construction_bid.drf.pipeline import DRFPipelineError
from construction_bid.evaluation.backtest_statistics import bootstrap_strategy_metrics
from construction_bid.evaluation.optimize_bid import assess_bid


MISSING_CATEGORY = "__MISSING__"
PARTICIPANT_PRICE_BANDS = (
    (50_000_000.0, "lt_50m"),
    (100_000_000.0, "50m_to_100m"),
    (200_000_000.0, "100m_to_200m"),
    (400_000_000.0, "200m_to_400m"),
)

NUMERIC_FEATURES = (
    "log_basis_amount",
    "log_estimated_price",
    "lower_rate",
    "floor_range_min",
    "floor_range_max",
    "floor_range_width",
    "a_value_ratio",
    "license_limit_count",
    "floor_range_position",
    "log_participant_count",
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
    "a_value_applied",
    "renotice",
    "regional_joint_contract",
    "joint_contract_method",
)

NOTICE_KEY_COLUMNS = (
    "notice_no",
    "notice_order",
    "classification_no",
    "rebid_no",
)


@dataclass(frozen=True)
class NoticeTable:
    row_indices: np.ndarray
    keys: np.ndarray
    opening_dates: np.ndarray
    participant_counts: np.ndarray

    def __len__(self) -> int:
        return len(self.row_indices)


@dataclass(frozen=True)
class ParticipantHistory:
    """Unconditional opening-level participant observations."""

    notice_keys: np.ndarray
    opening_dates: np.ndarray
    participant_counts: np.ndarray
    site_regions: np.ndarray
    estimated_prices: np.ndarray
    award_method_codes: np.ndarray
    statuses: np.ndarray

    def __post_init__(self) -> None:
        keys = np.asarray(self.notice_keys, dtype=object).reshape(-1)
        dates = np.asarray(self.opening_dates, dtype="datetime64[us]").reshape(-1)
        raw_counts = np.asarray(self.participant_counts, dtype=np.float64).reshape(-1)
        regions = _category(np.asarray(self.site_regions, dtype=object).reshape(-1))
        prices = np.asarray(self.estimated_prices, dtype=np.float64).reshape(-1)
        awards = _category(
            np.asarray(self.award_method_codes, dtype=object).reshape(-1)
        )
        statuses = _category(np.asarray(self.statuses, dtype=object).reshape(-1))
        lengths = {
            len(keys),
            len(dates),
            len(raw_counts),
            len(regions),
            len(prices),
            len(awards),
            len(statuses),
        }
        if len(lengths) != 1:
            raise ValueError("participant history arrays must have equal length")
        if np.isnat(dates).any():
            raise ValueError("participant history dates must not be missing")
        if (
            not np.isfinite(raw_counts).all()
            or np.any(raw_counts < 0.0)
            or not np.equal(raw_counts, np.floor(raw_counts)).all()
        ):
            raise ValueError("participant history counts must be non-negative integers")
        if np.isinf(prices).any():
            raise ValueError("participant history prices must be finite or missing")
        object.__setattr__(self, "notice_keys", keys)
        object.__setattr__(self, "opening_dates", dates)
        object.__setattr__(self, "participant_counts", raw_counts.astype(np.int64))
        object.__setattr__(self, "site_regions", regions)
        object.__setattr__(self, "estimated_prices", prices)
        object.__setattr__(self, "award_method_codes", awards)
        object.__setattr__(self, "statuses", statuses)

    def __len__(self) -> int:
        return len(self.opening_dates)


@dataclass
class BidModels:
    clearance: CatBoostClassifier
    gap: CatBoostRegressor
    clearance_iterations: int
    gap_iterations: int


@dataclass(frozen=True)
class DecisionResult:
    bid_amount: int
    bid_ratio: float
    estimated_success_probability: float
    simulated_floor_mean_ratio: float
    simulated_participant_mean: float
    simulated_conditional_valid_probability_mean: float
    simulated_unconditional_clear_probability_mean: float
    simulated_completion_probability_mean: float
    simulated_completion_weighted_floor_position_mean: float
    simulated_completion_weighted_participant_mean: float
    conditional_probability_below_inversion_bound_rate: float
    scenarios: int


@dataclass(frozen=True)
class TuningResult:
    model_params: dict[str, Any]
    effective_count_power: float
    clearance_iterations: int
    gap_iterations: int
    report: dict[str, Any]


def _category(values: Iterable[Any]) -> np.ndarray:
    return np.asarray(
        [
            MISSING_CATEGORY
            if value is None or not str(value).strip()
            else str(value).strip()
            for value in values
        ],
        dtype=object,
    )


def _opening_master_files(path_or_glob: str | Path) -> list[str]:
    raw = str(path_or_glob).strip()
    if not raw:
        raise DRFPipelineError("opening-master path must not be blank")
    candidate = Path(raw).expanduser()
    if candidate.is_dir():
        matches = list(candidate.rglob("opening_master.csv"))
    elif candidate.is_file():
        matches = [candidate]
    else:
        pattern = candidate if candidate.is_absolute() else Path.cwd() / candidate
        matches = [Path(value) for value in glob_module.glob(str(pattern), recursive=True)]
    files = sorted({str(path.resolve()) for path in matches if path.is_file()})
    if not files:
        raise DRFPipelineError(f"opening-master input matched no files: {path_or_glob}")
    return files


def load_participant_history(
    path_or_glob: str | Path,
    *,
    required_license: str | None,
    site_region_prefix: str | None,
    max_estimated_price_exclusive: int | None,
    reserve_range_tolerance_pct: float,
) -> ParticipantHistory:
    """Load scoped participant counts without conditioning on opening status.

    The source is one or more ``opening_master.csv`` files. Completed,
    re-bid, failed and other statuses are retained; the sampler applies its
    temporal cutoff and minimum participant count later.
    """

    files = _opening_master_files(path_or_glob)
    tolerance = float(reserve_range_tolerance_pct)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("reserve_range_tolerance_pct must be finite and non-negative")
    participant_expression = (
        "try_cast(replace(opening_prtcptCnum, ',', '') AS BIGINT)"
    )
    price_expression = "try_cast(replace(notice_presmptPrce, ',', '') AS DOUBLE)"
    start_expression = "try_cast(basis_rsrvtnPrceRngBgnRate AS DOUBLE)"
    end_expression = "try_cast(basis_rsrvtnPrceRngEndRate AS DOUBLE)"
    conditions = [
        "coalesce(trim(has_period_notice), '') = 'Y'",
        "try_cast(opening_opengDt AS TIMESTAMP) IS NOT NULL",
        f"{participant_expression} >= 0",
        f"{price_expression} > 0",
        "trim(notice_prearngPrceDcsnMthdNm) = '복수예가'",
        "try_cast(notice_totPrdprcNum AS INTEGER) = 15",
        "try_cast(notice_drwtPrdprcNum AS INTEGER) = 4",
        f"abs(least({start_expression}, {end_expression}) + 3.0) <= ?",
        f"abs(greatest({start_expression}, {end_expression}) - 3.0) <= ?",
    ]
    parameters: list[Any] = [files, tolerance, tolerance]
    if required_license:
        conditions.append(
            "list_contains(string_split(coalesce(license_names, ''), ' | '), ?)"
        )
        parameters.append(required_license.strip())
    if site_region_prefix:
        conditions.append(
            "starts_with(coalesce(notice_cnstrtsiteRgnNm, ''), ?)"
        )
        parameters.append(site_region_prefix.strip())
    if max_estimated_price_exclusive is not None:
        conditions.append(f"{price_expression} < ?")
        parameters.append(int(max_estimated_price_exclusive))

    query = f"""
        SELECT
            trim(bidNtceNo)::VARCHAR AS notice_no,
            trim(bidNtceOrd)::VARCHAR AS notice_order,
            trim(bidClsfcNo)::VARCHAR AS classification_no,
            trim(rbidNo)::VARCHAR AS rebid_no,
            try_cast(opening_opengDt AS TIMESTAMP) AS opening_date,
            {participant_expression} AS participant_count,
            notice_cnstrtsiteRgnNm::VARCHAR AS site_region,
            {price_expression} AS estimated_price,
            notice_sucsfbidMthdCd::VARCHAR AS award_method_code,
            opening_progrsDivCdNm::VARCHAR AS opening_status
        FROM read_csv_auto(
            ?, header = true, all_varchar = true, union_by_name = true
        )
        WHERE {' AND '.join(conditions)}
        ORDER BY opening_date, notice_no, notice_order, classification_no, rebid_no
    """
    connection = duckdb.connect()
    try:
        result = connection.execute(query, parameters).fetchnumpy()
    except duckdb.Error as exc:
        raise DRFPipelineError(f"could not read participant history: {exc}") from exc
    finally:
        connection.close()
    if not result or len(result["opening_date"]) == 0:
        raise DRFPipelineError("participant-history scope produced zero rows")
    key_columns = [
        np.asarray(result[name], dtype=object)
        for name in ("notice_no", "notice_order", "classification_no", "rebid_no")
    ]
    keys = np.asarray(
        [
            "|".join("" if value is None else str(value) for value in row)
            for row in zip(*key_columns, strict=True)
        ],
        dtype=object,
    )
    if len(np.unique(keys)) != len(keys):
        raise DRFPipelineError("participant history contains duplicate opening keys")
    return ParticipantHistory(
        notice_keys=keys,
        opening_dates=np.asarray(result["opening_date"], dtype="datetime64[us]"),
        participant_counts=np.asarray(result["participant_count"], dtype=np.int64),
        site_regions=np.asarray(result["site_region"], dtype=object),
        estimated_prices=np.asarray(result["estimated_price"], dtype=np.float64),
        award_method_codes=np.asarray(result["award_method_code"], dtype=object),
        statuses=np.asarray(result["opening_status"], dtype=object),
    )


def _stable_seed(base_seed: int, key: str) -> int:
    digest = hashlib.blake2b(
        f"{base_seed}:{key}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little") & 0x7FFF_FFFF


def _notice_key(columns: Mapping[str, np.ndarray]) -> np.ndarray:
    values = [np.asarray(columns[name], dtype=object) for name in NOTICE_KEY_COLUMNS]
    return np.asarray(
        [
            "|".join("" if value is None else str(value) for value in row)
            for row in zip(*values, strict=True)
        ],
        dtype=object,
    )


def build_notice_table(rows: Mapping[str, np.ndarray]) -> NoticeTable:
    keys = _notice_key(rows)
    if len(keys) == 0:
        raise DRFPipelineError("bidder event scope produced zero rows")
    starts = np.flatnonzero(
        np.concatenate((np.asarray([True]), keys[1:] != keys[:-1]))
    )
    participant_counts = np.asarray(rows["participants"], dtype=np.float64)[starts]
    if not np.isfinite(participant_counts).all() or np.any(participant_counts < 1):
        raise DRFPipelineError("notice participant counts must be positive")
    return NoticeTable(
        row_indices=starts.astype(np.int64),
        keys=keys[starts],
        opening_dates=np.asarray(rows["opening_date"], dtype="datetime64[us]")[starts],
        participant_counts=np.rint(participant_counts).astype(np.int64),
    )


def load_bidder_events(
    path: Path,
    *,
    required_license: str | None,
    site_region_prefix: str | None,
    max_estimated_price_exclusive: int | None,
    reserve_range_tolerance_pct: float,
) -> dict[str, np.ndarray]:
    path = Path(path).resolve()
    if not path.is_file():
        raise DRFPipelineError(f"bidder events not found: {path}")

    conditions = [
        "bssamt > 0",
        "sucsfbidLwltRate > 0",
        "possible_floor_max_ratio > possible_floor_min_ratio",
        "target_actual_floor_ratio IS NOT NULL",
        "target_valid_bid_ratio IS NOT NULL",
        "reserve_total_count = 15",
        "reserve_drawn_count = 4",
    ]
    parameters: list[Any] = [str(path)]
    if required_license:
        conditions.append(
            "list_contains(string_split(coalesce(license_list, ''), ' | '), ?)"
        )
        parameters.append(required_license.strip())
    if site_region_prefix:
        conditions.append("starts_with(coalesce(cnstrtsiteRgnNm, ''), ?)")
        parameters.append(site_region_prefix.strip())
    if max_estimated_price_exclusive is not None:
        conditions.append("presmptPrce < ?")
        parameters.append(int(max_estimated_price_exclusive))

    query = f"""
        SELECT
            bidNtceNo::VARCHAR AS notice_no,
            bidNtceOrd::VARCHAR AS notice_order,
            bidClsfcNo::VARCHAR AS classification_no,
            rbidNo::VARCHAR AS rebid_no,
            rlOpengDt AS opening_date,
            company_id::VARCHAR AS company_id,
            is_valid_bid::BOOLEAN AS is_valid_bid,
            invalid_reason::VARCHAR AS invalid_reason,
            bid_amount::DOUBLE AS bid_amount,
            bid_ratio::DOUBLE AS bid_ratio,
            bssamt::DOUBLE AS basis_amount,
            presmptPrce::DOUBLE AS estimated_price,
            sucsfbidLwltRate::DOUBLE AS lower_rate,
            coalesce(a_value_total, 0)::DOUBLE AS a_value_total,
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
            reserve_total_count::INTEGER AS reserve_total_count,
            reserve_drawn_count::INTEGER AS reserve_drawn_count,
            mainCnsttyNm::VARCHAR AS main_construction_type,
            bidPrceCalclAYn::VARCHAR AS a_value_applied,
            reNtceYn::VARCHAR AS renotice,
            rgnDutyJntcontrctYn::VARCHAR AS regional_joint_contract,
            cmmnSpldmdMethdNm::VARCHAR AS joint_contract_method,
            target_planned_price::DOUBLE AS actual_planned_amount,
            target_actual_floor_ratio::DOUBLE AS actual_floor_ratio,
            target_valid_bid_ratio::DOUBLE AS actual_competitor_ratio,
            post_prtcptCnum::DOUBLE AS participants
        FROM read_parquet(?)
        WHERE {' AND '.join(conditions)}
        ORDER BY rlOpengDt, bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo, company_id
    """
    connection = duckdb.connect()
    try:
        result = connection.execute(query, parameters).fetchnumpy()
    except duckdb.Error as exc:
        raise DRFPipelineError(f"could not read bidder events: {exc}") from exc
    finally:
        connection.close()

    rows = {name: np.asarray(values) for name, values in result.items()}
    if not rows or len(rows["opening_date"]) == 0:
        raise DRFPipelineError("bidder event scope produced zero rows")

    lower_fraction = np.asarray(rows["lower_rate"], dtype=np.float64) / 100.0
    a_ratio = np.asarray(rows["a_value_ratio"], dtype=np.float64)
    floor_min = np.asarray(rows["floor_range_min"], dtype=np.float64)
    floor_max = np.asarray(rows["floor_range_max"], dtype=np.float64)
    planned_min = (floor_min - a_ratio * (1.0 - lower_fraction)) / lower_fraction
    planned_max = (floor_max - a_ratio * (1.0 - lower_fraction)) / lower_fraction
    start_pct = (planned_min - 1.0) * 100.0
    end_pct = (planned_max - 1.0) * 100.0
    standard_pm3 = (
        np.isfinite(start_pct)
        & np.isfinite(end_pct)
        & (np.abs(start_pct + 3.0) <= reserve_range_tolerance_pct)
        & (np.abs(end_pct - 3.0) <= reserve_range_tolerance_pct)
    )
    planned_method = _category(rows["planned_price_method"])
    standard_pm3 &= planned_method == "복수예가"
    if not np.any(standard_pm3):
        raise DRFPipelineError(
            "scope contains no supported ±3% 복수예가 rows; the v1 rule refuses other regimes"
        )
    rows = {name: np.asarray(values)[standard_pm3] for name, values in rows.items()}

    notice_table = build_notice_table(rows)
    event_counts = np.diff(
        np.append(notice_table.row_indices, len(rows["opening_date"]))
    )
    if np.any(event_counts != notice_table.participant_counts):
        mismatch = int(np.sum(event_counts != notice_table.participant_counts))
        raise DRFPipelineError(
            f"bidder report rows disagree with participant counts for {mismatch:,} notices"
        )
    return rows


def floor_positions(rows: Mapping[str, np.ndarray]) -> np.ndarray:
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)
    actual = np.asarray(rows["actual_floor_ratio"], dtype=np.float64)
    return (actual - minimum) / (maximum - minimum)


def build_feature_matrix(
    rows: Mapping[str, np.ndarray],
    row_indices: np.ndarray,
    scenario_floor_positions: np.ndarray,
    scenario_participants: np.ndarray,
) -> tuple[np.ndarray, tuple[int, ...]]:
    indices = np.asarray(row_indices, dtype=np.int64)
    floor_position = np.asarray(scenario_floor_positions, dtype=np.float64)
    participants = np.asarray(scenario_participants, dtype=np.float64)
    if len(indices) != len(floor_position) or len(indices) != len(participants):
        raise ValueError("feature input lengths differ")
    if np.any(participants < 1) or not np.isfinite(participants).all():
        raise ValueError("scenario participant counts must be positive")

    basis = np.asarray(rows["basis_amount"], dtype=np.float64)[indices]
    estimated = np.asarray(rows["estimated_price"], dtype=np.float64)[indices]
    minimum = np.asarray(rows["floor_range_min"], dtype=np.float64)[indices]
    maximum = np.asarray(rows["floor_range_max"], dtype=np.float64)[indices]
    numeric = np.column_stack(
        (
            np.log(np.maximum(basis, 1.0)),
            np.log(np.maximum(estimated, 1.0)),
            np.asarray(rows["lower_rate"], dtype=np.float64)[indices],
            minimum,
            maximum,
            maximum - minimum,
            np.asarray(rows["a_value_ratio"], dtype=np.float64)[indices],
            np.asarray(rows["license_limit_count"], dtype=np.float64)[indices],
            floor_position,
            np.log1p(participants),
        )
    ).astype(object)
    categorical = [
        _category(np.asarray(rows[name], dtype=object)[indices])
        for name in CATEGORICAL_FEATURES
    ]
    matrix = np.column_stack((numeric, *categorical))
    categorical_indices = tuple(range(len(NUMERIC_FEATURES), matrix.shape[1]))
    return matrix, categorical_indices


def _event_feature_matrix(
    rows: Mapping[str, np.ndarray], indices: np.ndarray
) -> tuple[np.ndarray, tuple[int, ...]]:
    positions = floor_positions(rows)[indices]
    participants = np.asarray(rows["participants"], dtype=np.float64)[indices]
    return build_feature_matrix(rows, indices, positions, participants)


def fit_bid_models(
    rows: Mapping[str, np.ndarray],
    train_indices: np.ndarray,
    *,
    quantiles: Sequence[float],
    model_params: Mapping[str, Any],
    clearance_iterations: int,
    gap_iterations: int,
    random_state: int,
) -> BidModels:
    from construction_bid.bid_mc.pipeline import build_bidder_training_masks

    train_indices = np.asarray(train_indices, dtype=np.int64)
    train_x, categorical_indices = _event_feature_matrix(rows, train_indices)
    train_masks = build_bidder_training_masks(
        np.asarray(rows["is_valid_bid"])[train_indices],
        np.asarray(rows["invalid_reason"], dtype=object)[train_indices],
        include_other_invalid_as_negative=True,
    )
    if not np.all(train_masks.classifier_mask):
        raise DRFPipelineError("loader admitted an unsupported invalid bidder row")
    train_y_clear = np.asarray(rows["is_valid_bid"], dtype=np.int8)[train_indices]
    if len(np.unique(train_y_clear)) != 2:
        raise DRFPipelineError("clearance training requires both valid and floor-miss rows")
    actual_floor = np.asarray(rows["actual_floor_ratio"], dtype=np.float64)
    bid_ratio = np.asarray(rows["bid_ratio"], dtype=np.float64)
    train_gap_bps = np.maximum(
        (
            bid_ratio[train_indices][train_masks.gap_mask]
            - actual_floor[train_indices][train_masks.gap_mask]
        )
        * 10_000.0,
        0.0,
    )
    if not np.isfinite(train_gap_bps).all() or len(train_gap_bps) == 0:
        raise DRFPipelineError("valid bidder gap targets are missing")

    common: dict[str, Any] = {
        "depth": int(model_params["depth"]),
        "learning_rate": float(model_params["learning_rate"]),
        "l2_leaf_reg": float(model_params["l2_leaf_reg"]),
        "random_strength": float(model_params["random_strength"]),
        "bagging_temperature": float(model_params["bagging_temperature"]),
        "border_count": int(model_params["border_count"]),
        "thread_count": -1,
        "verbose": False,
        "allow_writing_files": False,
        "cat_features": list(categorical_indices),
    }
    clearance = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        iterations=int(clearance_iterations),
        random_seed=int(random_state),
        **common,
    )
    gap_loss = "MultiQuantile:alpha=" + ",".join(
        f"{float(level):g}" for level in quantiles
    )
    gap = CatBoostRegressor(
        loss_function=gap_loss,
        eval_metric=gap_loss,
        iterations=int(gap_iterations),
        random_seed=int(random_state) + 1,
        **common,
    )

    clearance.fit(
        Pool(train_x, train_y_clear, cat_features=list(categorical_indices))
    )
    gap.fit(
        Pool(
            train_x[train_masks.gap_mask],
            train_gap_bps,
            cat_features=list(categorical_indices),
        )
    )
    return BidModels(
        clearance=clearance,
        gap=gap,
        clearance_iterations=int(clearance_iterations),
        gap_iterations=int(gap_iterations),
    )


def event_indices_for_notices(
    notices: NoticeTable,
    notice_indices: np.ndarray,
    event_count: int,
) -> np.ndarray:
    selected = np.asarray(notice_indices, dtype=np.int64)
    if len(selected) == 0:
        return np.empty(0, dtype=np.int64)
    if np.any(selected < 0) or np.any(selected >= len(notices)):
        raise ValueError("notice index is outside the notice table")
    ends = np.append(notices.row_indices[1:], event_count)
    return np.concatenate(
        [
            np.arange(notices.row_indices[index], ends[index], dtype=np.int64)
            for index in selected
        ]
    )


def expanding_notice_folds(
    notices: NoticeTable,
    eligible_indices: np.ndarray,
    *,
    folds: int,
    initial_fraction: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    indices = np.asarray(eligible_indices, dtype=np.int64)
    if folds < 2:
        raise ValueError("folds must be at least two")
    if not 0.0 < initial_fraction < 1.0:
        raise ValueError("initial_fraction must lie in (0, 1)")
    if len(indices) == 0 or np.any(indices[1:] <= indices[:-1]):
        raise ValueError("eligible notice indices must be non-empty and increasing")
    dates = notices.opening_dates[indices]
    if np.any(dates[1:] < dates[:-1]):
        raise ValueError("eligible notices must be chronological")
    unique_dates = np.unique(dates)
    initial_dates = max(int(len(unique_dates) * initial_fraction), 1)
    if len(unique_dates) - initial_dates < folds:
        raise ValueError("not enough distinct dates for expanding folds")
    edges = np.linspace(initial_dates, len(unique_dates), folds + 1, dtype=int)
    result: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(folds):
        validation_start = unique_dates[edges[fold]]
        train = indices[dates < validation_start]
        if edges[fold + 1] < len(unique_dates):
            validation_end = unique_dates[edges[fold + 1]]
            validation = indices[
                (dates >= validation_start) & (dates < validation_end)
            ]
        else:
            validation = indices[dates >= validation_start]
        if len(train) == 0 or len(validation) == 0:
            raise ValueError("expanding fold produced an empty partition")
        result.append((train, validation))
    return result


def _region_group(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    return text.split()[0] if text else MISSING_CATEGORY


def _full_region(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    return text or MISSING_CATEGORY


def _participant_price_band(value: Any) -> str:
    """Return fixed estimated-price bands: <50m, 50-100m, 100-200m, 200-400m, >=400m."""

    try:
        price = float(value)
    except (TypeError, ValueError):
        return MISSING_CATEGORY
    if not math.isfinite(price) or price <= 0.0:
        return MISSING_CATEGORY
    for upper, name in PARTICIPANT_PRICE_BANDS:
        if price < upper:
            return name
    return "ge_400m"


def _qualified_pools(
    keys: Sequence[Any], counts: np.ndarray, minimum_size: int
) -> dict[Any, np.ndarray]:
    buckets: dict[Any, list[int]] = {}
    for key, count in zip(keys, counts, strict=True):
        buckets.setdefault(key, []).append(int(count))
    return {
        key: np.asarray(values, dtype=np.int64)
        for key, values in buckets.items()
        if len(values) >= minimum_size
    }


class HistoricalParticipantSampler:
    """Hierarchical participant-count sampler built only from prior openings."""

    def __init__(
        self,
        rows: Mapping[str, np.ndarray],
        notices: NoticeTable,
        training_notice_indices: np.ndarray,
        *,
        regional_min_notices: int,
        minimum: int,
        maximum: int,
    ) -> None:
        indices = np.asarray(training_notice_indices, dtype=np.int64)
        if len(indices) == 0 or np.any(indices < 0) or np.any(indices >= len(notices)):
            raise DRFPipelineError("participant sampler requires prior notices")
        raw_counts = notices.participant_counts[indices]
        eligible = raw_counts >= int(minimum)
        row_indices = notices.row_indices[indices[eligible]]
        self._initialize(
            counts=np.minimum(raw_counts[eligible], int(maximum)),
            regions=np.asarray(rows["site_region"], dtype=object)[row_indices],
            estimated_prices=np.asarray(rows["estimated_price"], dtype=np.float64)[
                row_indices
            ],
            award_method_codes=np.asarray(rows["award_method_code"], dtype=object)[
                row_indices
            ],
            regional_min_notices=regional_min_notices,
            minimum=minimum,
            maximum=maximum,
            source="completed_bidder_events",
            cutoff_exclusive=None,
        )

    @classmethod
    def from_history(
        cls,
        history: ParticipantHistory,
        cutoff_exclusive: Any,
        *,
        regional_min_notices: int,
        minimum: int,
        maximum: int,
    ) -> "HistoricalParticipantSampler":
        """Build pools from N>=minimum rows strictly before ``cutoff_exclusive``."""

        if not isinstance(history, ParticipantHistory):
            raise TypeError("history must be a ParticipantHistory")
        cutoff = np.datetime64(cutoff_exclusive, "us")
        if np.isnat(cutoff):
            raise ValueError("cutoff_exclusive must be a valid date or timestamp")
        eligible = (
            (history.opening_dates < cutoff)
            & (history.participant_counts >= int(minimum))
        )
        instance = cls.__new__(cls)
        instance._initialize(
            counts=np.minimum(history.participant_counts[eligible], int(maximum)),
            regions=history.site_regions[eligible],
            estimated_prices=history.estimated_prices[eligible],
            award_method_codes=history.award_method_codes[eligible],
            regional_min_notices=regional_min_notices,
            minimum=minimum,
            maximum=maximum,
            source="opening_master_unconditional",
            cutoff_exclusive=str(cutoff),
        )
        return instance

    def _initialize(
        self,
        *,
        counts: np.ndarray,
        regions: np.ndarray,
        estimated_prices: np.ndarray,
        award_method_codes: np.ndarray,
        regional_min_notices: int,
        minimum: int,
        maximum: int,
        source: str,
        cutoff_exclusive: str | None,
    ) -> None:
        if int(regional_min_notices) <= 0:
            raise ValueError("regional_min_notices must be positive")
        if int(minimum) <= 0 or int(maximum) < int(minimum):
            raise ValueError("participant count bounds are invalid")
        counts = np.asarray(counts, dtype=np.int64).reshape(-1)
        regions = np.asarray(regions, dtype=object).reshape(-1)
        estimated_prices = np.asarray(estimated_prices, dtype=np.float64).reshape(-1)
        award_method_codes = np.asarray(award_method_codes, dtype=object).reshape(-1)
        if not (
            len(counts)
            == len(regions)
            == len(estimated_prices)
            == len(award_method_codes)
        ):
            raise ValueError("participant pool inputs must have equal length")
        if len(counts) == 0:
            raise DRFPipelineError("participant sampler requires qualifying prior openings")
        self.global_counts = counts
        self.regional_min_notices = int(regional_min_notices)
        self.minimum = int(minimum)
        self.maximum = int(maximum)
        self.source = str(source)
        self.cutoff_exclusive = cutoff_exclusive
        normalized_regions = [_full_region(value) for value in regions]
        price_bands = [_participant_price_band(value) for value in estimated_prices]
        awards = [
            MISSING_CATEGORY if value is None or not str(value).strip() else str(value).strip()
            for value in award_method_codes
        ]
        threshold = self.regional_min_notices
        self.region_price_award_counts = _qualified_pools(
            list(zip(normalized_regions, price_bands, awards, strict=True)),
            counts,
            threshold,
        )
        self.region_price_counts = _qualified_pools(
            list(zip(normalized_regions, price_bands, strict=True)), counts, threshold
        )
        self.region_counts = _qualified_pools(normalized_regions, counts, threshold)
        self.price_counts = _qualified_pools(price_bands, counts, threshold)
        self.legacy_region_counts: dict[str, np.ndarray] = {}

    def sample(
        self,
        region: Any,
        *,
        estimated_price: Any,
        award_method_code: Any,
        size: int,
        random_state: int | np.random.Generator,
    ) -> np.ndarray:
        if int(size) <= 0:
            raise ValueError("sample size must be positive")
        rng = (
            random_state
            if isinstance(random_state, np.random.Generator)
            else np.random.default_rng(random_state)
        )
        normalized_region = _full_region(region)
        price_band = _participant_price_band(estimated_price)
        award = (
            MISSING_CATEGORY
            if award_method_code is None or not str(award_method_code).strip()
            else str(award_method_code).strip()
        )
        pool = self.region_price_award_counts.get(
            (normalized_region, price_band, award)
        )
        if pool is None:
            pool = self.region_price_counts.get((normalized_region, price_band))
        if pool is None:
            pool = self.region_counts.get(normalized_region)
        if pool is None:
            pool = self.price_counts.get(price_band)
        if pool is None:
            pool = self.legacy_region_counts.get(_region_group(region))
        if pool is None:
            pool = self.global_counts
        return np.asarray(rng.choice(pool, size=size, replace=True), dtype=np.int64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "mode": "historical_anonymous",
            "source": self.source,
            "cutoff_exclusive": self.cutoff_exclusive,
            "regional_min_notices": self.regional_min_notices,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "global_counts": self.global_counts.tolist(),
            "region_price_award_counts": [
                {
                    "site_region": key[0],
                    "price_band": key[1],
                    "award_method_code": key[2],
                    "counts": values.tolist(),
                }
                for key, values in sorted(self.region_price_award_counts.items())
            ],
            "region_price_counts": [
                {
                    "site_region": key[0],
                    "price_band": key[1],
                    "counts": values.tolist(),
                }
                for key, values in sorted(self.region_price_counts.items())
            ],
            "region_counts": {
                name: values.tolist()
                for name, values in sorted(self.region_counts.items())
            },
            "price_counts": {
                name: values.tolist()
                for name, values in sorted(self.price_counts.items())
            },
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "HistoricalParticipantSampler":
        schema_version = values.get("schema_version")
        if schema_version not in (1, 2):
            raise DRFPipelineError("unsupported participant-pool artifact schema")
        instance = cls.__new__(cls)
        instance.regional_min_notices = int(values["regional_min_notices"])
        instance.global_counts = np.asarray(values["global_counts"], dtype=np.int64)
        if len(instance.global_counts) == 0:
            raise DRFPipelineError("participant-pool artifact is empty")
        if schema_version == 1:
            instance.minimum = int(np.min(instance.global_counts))
            instance.maximum = int(np.max(instance.global_counts))
            instance.source = "legacy_completed_bidder_events"
            instance.cutoff_exclusive = None
            instance.region_price_award_counts = {}
            instance.region_price_counts = {}
            instance.region_counts = {}
            instance.price_counts = {}
            instance.legacy_region_counts = {
                str(name): np.asarray(counts, dtype=np.int64)
                for name, counts in values["regional_counts"].items()
            }
            return instance
        instance.minimum = int(values["minimum"])
        instance.maximum = int(values["maximum"])
        instance.source = str(values["source"])
        raw_cutoff = values.get("cutoff_exclusive")
        instance.cutoff_exclusive = None if raw_cutoff is None else str(raw_cutoff)
        instance.region_price_award_counts = {
            (
                str(row["site_region"]),
                str(row["price_band"]),
                str(row["award_method_code"]),
            ): np.asarray(row["counts"], dtype=np.int64)
            for row in values["region_price_award_counts"]
        }
        instance.region_price_counts = {
            (str(row["site_region"]), str(row["price_band"])): np.asarray(
                row["counts"], dtype=np.int64
            )
            for row in values["region_price_counts"]
        }
        instance.region_counts = {
            str(name): np.asarray(counts, dtype=np.int64)
            for name, counts in values["region_counts"].items()
        }
        instance.price_counts = {
            str(name): np.asarray(counts, dtype=np.int64)
            for name, counts in values["price_counts"].items()
        }
        instance.legacy_region_counts = {}
        return instance


def _predict_gap_quantiles(model: CatBoostRegressor, features: np.ndarray) -> np.ndarray:
    predictions = np.asarray(model.predict(features), dtype=np.float64)
    if predictions.ndim == 1:
        predictions = predictions[:, None]
    return np.maximum(predictions, 0.0)


def recommend_notice(
    rows: Mapping[str, np.ndarray],
    row_index: int,
    models: BidModels,
    participant_sampler: HistoricalParticipantSampler,
    *,
    quantiles: Sequence[float],
    samples: int,
    seed: int,
    rule_version: str,
    effective_count_power: float,
) -> DecisionResult:
    from construction_bid.bid_mc.pipeline import (
        recover_unconditional_clear_probability,
        sample_minimum_valid_gap_given_clear,
        select_max_coverage_bid,
    )

    basis = int(round(float(np.asarray(rows["basis_amount"])[row_index])))
    a_value = int(round(float(np.asarray(rows["a_value_total"])[row_index])))
    lower_rate = float(np.asarray(rows["lower_rate"])[row_index])
    key = "|".join(
        str(np.asarray(rows[name], dtype=object)[row_index])
        for name in NOTICE_KEY_COLUMNS
    )
    notice_seed = _stable_seed(seed, key)
    reserve_samples = simulate_reserve_floors(
        ReserveFloorSpec(
            basis_amount=basis,
            a_value_total=a_value,
            lower_rate_pct=lower_rate,
            rule_version=rule_version,
        ),
        samples=int(samples),
        seed=notice_seed,
    )
    floor_amounts = np.asarray(
        [float(item.floor_raw_amount) for item in reserve_samples], dtype=np.float64
    )
    floor_ratios = floor_amounts / basis
    planned_amounts = np.asarray(
        [item.planned_amount for item in reserve_samples], dtype=np.float64
    )
    minimum = float(np.asarray(rows["floor_range_min"])[row_index])
    maximum = float(np.asarray(rows["floor_range_max"])[row_index])
    positions = (floor_ratios - minimum) / (maximum - minimum)
    rng = np.random.default_rng(notice_seed + 1)
    participants = participant_sampler.sample(
        np.asarray(rows["site_region"], dtype=object)[row_index],
        estimated_price=np.asarray(rows["estimated_price"], dtype=np.float64)[
            row_index
        ],
        award_method_code=np.asarray(rows["award_method_code"], dtype=object)[
            row_index
        ],
        size=int(samples),
        random_state=rng,
    )
    effective_participants = np.maximum(
        np.rint(np.power(participants, float(effective_count_power))).astype(np.int64),
        2,
    )
    scenario_rows = np.full(int(samples), int(row_index), dtype=np.int64)
    features, _ = build_feature_matrix(
        rows, scenario_rows, positions, participants
    )
    conditional_valid_probability = np.clip(
        np.asarray(models.clearance.predict_proba(features), dtype=np.float64)[:, 1],
        1e-6,
        1.0 - 1e-6,
    )
    inversion_lower_bound = 1.0 / effective_participants
    below_inversion_bound = (
        conditional_valid_probability < inversion_lower_bound
    )
    clear_probability = np.clip(
        recover_unconditional_clear_probability(
            conditional_valid_probability,
            effective_participants,
        ),
        1e-9,
        1.0 - 1e-9,
    )
    gap_quantiles = _predict_gap_quantiles(models.gap, features)
    minimum_gap = sample_minimum_valid_gap_given_clear(
        clear_probability,
        effective_participants,
        np.asarray(quantiles, dtype=np.float64),
        gap_quantiles,
        sample_count=1,
        random_state=rng,
    )
    competitor_amounts = (
        floor_amounts + basis * minimum_gap.gaps[:, 0] / 10_000.0
    )
    result = select_max_coverage_bid(
        floor_amounts,
        competitor_amounts,
        planned_amounts,
        scenario_weights=minimum_gap.completion_probability,
    )
    if result.bid_amount is None:
        raise DRFPipelineError(f"no valid simulated bid interval for notice {key}")
    return DecisionResult(
        bid_amount=int(result.bid_amount),
        bid_ratio=float(result.bid_amount / basis),
        estimated_success_probability=float(result.coverage_probability),
        simulated_floor_mean_ratio=float(np.mean(floor_ratios)),
        simulated_participant_mean=float(np.mean(participants)),
        simulated_conditional_valid_probability_mean=float(
            np.mean(conditional_valid_probability)
        ),
        simulated_unconditional_clear_probability_mean=float(
            np.mean(clear_probability)
        ),
        simulated_completion_probability_mean=float(
            np.mean(minimum_gap.completion_probability)
        ),
        simulated_completion_weighted_floor_position_mean=float(
            np.average(
                positions, weights=minimum_gap.completion_probability
            )
        ),
        simulated_completion_weighted_participant_mean=float(
            np.average(
                participants, weights=minimum_gap.completion_probability
            )
        ),
        conditional_probability_below_inversion_bound_rate=float(
            np.mean(below_inversion_bound)
        ),
        scenarios=int(samples),
    )


def model_diagnostics(
    rows: Mapping[str, np.ndarray],
    indices: np.ndarray,
    models: BidModels,
    quantiles: Sequence[float],
) -> dict[str, float | int | dict[str, float]]:
    from construction_bid.bid_mc.pipeline import (
        build_bidder_training_masks,
        monotonize_quantile_predictions,
    )

    indices = np.asarray(indices, dtype=np.int64)
    features, _ = _event_feature_matrix(rows, indices)
    masks = build_bidder_training_masks(
        np.asarray(rows["is_valid_bid"])[indices],
        np.asarray(rows["invalid_reason"], dtype=object)[indices],
        include_other_invalid_as_negative=True,
    )
    actual_clear = np.asarray(rows["is_valid_bid"], dtype=np.float64)[indices]
    predicted_clear = np.clip(
        np.asarray(models.clearance.predict_proba(features), dtype=np.float64)[:, 1],
        1e-9,
        1.0 - 1e-9,
    )
    logloss = -float(
        np.mean(
            actual_clear * np.log(predicted_clear)
            + (1.0 - actual_clear) * np.log1p(-predicted_clear)
        )
    )
    brier = float(np.mean((predicted_clear - actual_clear) ** 2))

    levels = np.asarray(quantiles, dtype=np.float64)
    gap_predictions = monotonize_quantile_predictions(
        _predict_gap_quantiles(models.gap, features[masks.gap_mask])
    )
    actual_floor = np.asarray(rows["actual_floor_ratio"], dtype=np.float64)[indices]
    bid_ratio = np.asarray(rows["bid_ratio"], dtype=np.float64)[indices]
    actual_gap = np.maximum(
        (bid_ratio[masks.gap_mask] - actual_floor[masks.gap_mask]) * 10_000.0,
        0.0,
    )
    residual = actual_gap[:, None] - gap_predictions
    pinball = float(
        np.mean(
            np.maximum(
                levels[None, :] * residual,
                (levels[None, :] - 1.0) * residual,
            )
        )
    )
    coverage = np.mean(actual_gap[:, None] <= gap_predictions, axis=0)
    return {
        "rows": int(len(indices)),
        "valid_rows": int(np.count_nonzero(masks.gap_mask)),
        "clearance_logloss": logloss,
        "clearance_brier": brier,
        "gap_multi_pinball_bps": pinball,
        "gap_quantile_mean_absolute_calibration_error": float(
            np.mean(np.abs(coverage - levels))
        ),
        "gap_quantile_coverage": {
            f"{level:g}": float(value)
            for level, value in zip(levels, coverage, strict=True)
        },
    }


def _basis_price_floor_amount(rows: Mapping[str, np.ndarray], row_index: int) -> int:
    basis = int(round(float(np.asarray(rows["basis_amount"])[row_index])))
    a_value = int(round(float(np.asarray(rows["a_value_total"])[row_index])))
    lower_rate = Decimal(str(float(np.asarray(rows["lower_rate"])[row_index])))
    raw = Decimal(a_value) + (
        (Decimal(basis) - Decimal(a_value)) * lower_rate / Decimal(100)
    )
    return int(raw.to_integral_value(rounding=ROUND_CEILING))


def _outcome_metrics(outcomes: Sequence[str]) -> dict[str, float | int]:
    if not outcomes:
        raise DRFPipelineError("decision evaluation produced zero rows")
    count = len(outcomes)
    hits = outcomes.count("interval_hit")
    below = outcomes.count("below_floor")
    above = outcomes.count("above_competitor")
    return {
        "rows": count,
        "interval_hits": hits,
        "below_floor": below,
        "above_competitor": above,
        "interval_hit_rate": hits / count,
        "below_floor_rate": below / count,
        "above_competitor_rate": above / count,
    }


def evaluate_decisions(
    rows: Mapping[str, np.ndarray],
    notices: NoticeTable,
    notice_indices: np.ndarray,
    models: BidModels,
    participant_sampler: HistoricalParticipantSampler,
    *,
    quantiles: Sequence[float],
    samples: int,
    seed: int,
    rule_version: str,
    effective_count_power: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], list[str]]:
    records: list[dict[str, Any]] = []
    outcomes: list[str] = []
    baseline_outcomes: list[str] = []
    actual_floor_positions = floor_positions(rows)
    for notice_index in np.asarray(notice_indices, dtype=np.int64):
        row_index = int(notices.row_indices[notice_index])
        basis = int(round(float(np.asarray(rows["basis_amount"])[row_index])))
        actual_floor = float(np.asarray(rows["actual_floor_ratio"])[row_index])
        actual_competitor = float(
            np.asarray(rows["actual_competitor_ratio"])[row_index]
        )
        decision = recommend_notice(
            rows,
            row_index,
            models,
            participant_sampler,
            quantiles=quantiles,
            samples=samples,
            seed=seed,
            rule_version=rule_version,
            effective_count_power=effective_count_power,
        )
        outcome = assess_bid(
            decision.bid_amount, actual_floor, actual_competitor, basis
        )
        baseline_amount = _basis_price_floor_amount(rows, row_index)
        baseline_outcome = assess_bid(
            baseline_amount, actual_floor, actual_competitor, basis
        )
        outcomes.append(outcome)
        baseline_outcomes.append(baseline_outcome)
        records.append(
            {
                "notice_key": str(notices.keys[notice_index]),
                "notice_no": str(np.asarray(rows["notice_no"])[row_index]),
                "notice_order": str(np.asarray(rows["notice_order"])[row_index]),
                "classification_no": str(
                    np.asarray(rows["classification_no"])[row_index]
                ),
                "rebid_no": str(np.asarray(rows["rebid_no"])[row_index]),
                "opening_date": str(np.asarray(rows["opening_date"])[row_index]),
                "basis_amount": basis,
                "actual_planned_amount": int(
                    round(float(np.asarray(rows["actual_planned_amount"])[row_index]))
                ),
                "actual_floor_ratio": actual_floor,
                "actual_floor_position": float(actual_floor_positions[row_index]),
                "actual_competitor_ratio": actual_competitor,
                "actual_participants_diagnostic_only": int(
                    notices.participant_counts[notice_index]
                ),
                "recommended_bid_amount": decision.bid_amount,
                "recommended_bid_ratio": decision.bid_ratio,
                "estimated_success_probability": (
                    decision.estimated_success_probability
                ),
                "simulated_floor_mean_ratio": decision.simulated_floor_mean_ratio,
                "simulated_participant_mean": decision.simulated_participant_mean,
                "simulated_conditional_valid_probability_mean": (
                    decision.simulated_conditional_valid_probability_mean
                ),
                "simulated_unconditional_clear_probability_mean": (
                    decision.simulated_unconditional_clear_probability_mean
                ),
                "simulated_completion_probability_mean": (
                    decision.simulated_completion_probability_mean
                ),
                "simulated_completion_weighted_floor_position_mean": (
                    decision.simulated_completion_weighted_floor_position_mean
                ),
                "simulated_completion_weighted_participant_mean": (
                    decision.simulated_completion_weighted_participant_mean
                ),
                "conditional_probability_below_inversion_bound_rate": (
                    decision.conditional_probability_below_inversion_bound_rate
                ),
                "outcome": outcome,
                "basis_price_floor_bid_amount": baseline_amount,
                "basis_price_floor_outcome": baseline_outcome,
            }
        )
    metrics: dict[str, Any] = {
        "strategy": _outcome_metrics(outcomes),
        "basis_price_floor_baseline": _outcome_metrics(baseline_outcomes),
        "participant_mode": "historical_anonymous",
        "conditional_on_completed_openings": True,
        "conditioned_on_at_least_one_valid_competitor": True,
        "unconditional_no_clear_probability_estimated": True,
        "simulation_samples_per_notice": int(samples),
        "effective_count_power": float(effective_count_power),
        "completion_weighting_diagnostics": {
            "actual_participant_mean": float(
                np.mean(
                    [
                        record["actual_participants_diagnostic_only"]
                        for record in records
                    ]
                )
            ),
            "simulated_weighted_participant_mean": float(
                np.mean(
                    [
                        record[
                            "simulated_completion_weighted_participant_mean"
                        ]
                        for record in records
                    ]
                )
            ),
            "actual_floor_position_mean": float(
                np.mean([record["actual_floor_position"] for record in records])
            ),
            "simulated_weighted_floor_position_mean": float(
                np.mean(
                    [
                        record[
                            "simulated_completion_weighted_floor_position_mean"
                        ]
                        for record in records
                    ]
                )
            ),
            "conditional_probability_below_inversion_bound_rate_mean": float(
                np.mean(
                    [
                        record[
                            "conditional_probability_below_inversion_bound_rate"
                        ]
                        for record in records
                    ]
                )
            ),
        },
    }
    return metrics, records, outcomes, baseline_outcomes


def _limited_notices(indices: np.ndarray, limit: int | None) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if limit is None or len(indices) <= limit:
        return indices
    positions = np.linspace(0, len(indices) - 1, int(limit), dtype=np.int64)
    return indices[positions]


def _suggest(trial: Any, name: str, spec: Mapping[str, Any]) -> Any:
    kind = spec["type"]
    if kind == "categorical":
        return trial.suggest_categorical(name, list(spec["choices"]))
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
        step=(None if "step" not in spec else float(spec["step"])),
        log=bool(spec.get("log", False)),
    )


def tune_bid_models(
    rows: Mapping[str, np.ndarray],
    notices: NoticeTable,
    config: Mapping[str, Any],
    study_dir: Path,
    *,
    participant_history: ParticipantHistory,
    trial_override: int | None = None,
    smoke_test: bool = False,
) -> TuningResult:
    try:
        import optuna
    except ModuleNotFoundError as exc:
        raise DRFPipelineError(
            "bid MC tuning requires Optuna; install requirements.txt"
        ) from exc

    data_config = config["data"]
    model_config = config["model"]
    participant_config = config["participants"]
    simulation_config = config["simulation"]
    tuning_config = config["tuning"]
    scope_config = config["scope"]
    train_end = np.datetime64(data_config["train_end_exclusive"], "us")
    tuning_notices = np.flatnonzero(notices.opening_dates < train_end)
    fold_count = 2 if smoke_test else int(tuning_config["folds"])
    folds = expanding_notice_folds(
        notices,
        tuning_notices,
        folds=fold_count,
        initial_fraction=float(tuning_config["initial_fraction"]),
    )
    quantiles = tuple(float(value) for value in model_config["quantiles"])
    search_samples = min(int(simulation_config["search_samples"]), 24) if smoke_test else int(
        simulation_config["search_samples"]
    )
    decision_limit = 8 if smoke_test else tuning_config["decision_validation_limit"]
    study_dir.mkdir(parents=True, exist_ok=True)
    database_path = (study_dir / "optuna.db").resolve().as_posix()
    study = optuna.create_study(
        study_name=f"{config['scope']['name']}_bid_mc_v2",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=int(model_config["random_state"])),
        storage=f"sqlite:///{database_path}",
        load_if_exists=True,
    )

    def objective(trial: Any) -> float:
        parameters = {
            name: _suggest(trial, name, tuning_config["search_space"][name])
            for name in (
                "depth",
                "learning_rate",
                "l2_leaf_reg",
                "random_strength",
                "bagging_temperature",
                "border_count",
            )
        }
        effective_count_power = float(
            _suggest(
                trial,
                "effective_count_power",
                tuning_config["search_space"]["effective_count_power"],
            )
        )
        suggested_iterations = int(
            _suggest(
                trial,
                "iterations",
                tuning_config["search_space"]["iterations"],
            )
        )
        trial_iterations = min(suggested_iterations, 24) if smoke_test else suggested_iterations
        fold_reports: list[dict[str, Any]] = []
        hits = 0
        evaluated = 0
        clearance_iterations: list[int] = []
        gap_iterations: list[int] = []
        for fold_index, (train_notices, validation_notices) in enumerate(folds):
            if smoke_test:
                train_notices = train_notices[-min(40, len(train_notices)) :]
                validation_notices = validation_notices[: min(12, len(validation_notices))]
            train_events = event_indices_for_notices(
                notices, train_notices, len(rows["opening_date"])
            )
            validation_events = event_indices_for_notices(
                notices, validation_notices, len(rows["opening_date"])
            )
            models = fit_bid_models(
                rows,
                train_events,
                quantiles=quantiles,
                model_params=parameters,
                clearance_iterations=trial_iterations,
                gap_iterations=trial_iterations,
                random_state=int(model_config["random_state"]) + fold_index * 17,
            )
            diagnostics = model_diagnostics(
                rows, validation_events, models, quantiles
            )
            participant_cutoff = np.min(
                notices.opening_dates[validation_notices]
            )
            sampler = HistoricalParticipantSampler.from_history(
                participant_history,
                participant_cutoff,
                regional_min_notices=int(
                    participant_config["regional_min_notices"]
                ),
                minimum=int(participant_config["min_count"]),
                maximum=int(participant_config["max_count"]),
            )
            evaluated_notices = _limited_notices(
                validation_notices,
                None if decision_limit is None else int(decision_limit),
            )
            decision_metrics, _, _, _ = evaluate_decisions(
                rows,
                notices,
                evaluated_notices,
                models,
                sampler,
                quantiles=quantiles,
                samples=search_samples,
                seed=int(simulation_config["seed"]) + fold_index * 101,
                rule_version=scope_config["reserve_rule"],
                effective_count_power=effective_count_power,
            )
            strategy = decision_metrics["strategy"]
            hits += int(strategy["interval_hits"])
            evaluated += int(strategy["rows"])
            clearance_iterations.append(models.clearance_iterations)
            gap_iterations.append(models.gap_iterations)
            fold_reports.append(
                {
                    "fold": fold_index,
                    "train_notices": int(len(train_notices)),
                    "validation_notices": int(len(evaluated_notices)),
                    "participant_history_cutoff_exclusive": str(
                        participant_cutoff
                    ),
                    "participant_history_rows": int(len(sampler.global_counts)),
                    "strategy": strategy,
                    "diagnostics": diagnostics,
                    "clearance_iterations": models.clearance_iterations,
                    "gap_iterations": models.gap_iterations,
                }
            )
            trial.report(hits / evaluated, fold_index)
            if trial.should_prune():
                raise optuna.TrialPruned()

        hit_rate = hits / evaluated
        mean_logloss = float(
            np.mean(
                [report["diagnostics"]["clearance_logloss"] for report in fold_reports]
            )
        )
        mean_pinball = float(
            np.mean(
                [
                    report["diagnostics"]["gap_multi_pinball_bps"]
                    for report in fold_reports
                ]
            )
        )
        calibration_quality = 1.0 / (
            1.0 + mean_logloss + mean_pinball / 100.0
        )
        # The bonus is less than one quarter of a single hit-rate step, so
        # calibration can break a hit-count tie but can never replace a hit.
        objective_value = hit_rate + 0.25 * calibration_quality / evaluated
        trial.set_user_attr("pooled_interval_hit_rate", hit_rate)
        trial.set_user_attr("mean_clearance_logloss", mean_logloss)
        trial.set_user_attr("mean_gap_pinball_bps", mean_pinball)
        trial.set_user_attr("calibration_tie_break_quality", calibration_quality)
        trial.set_user_attr("clearance_iterations", clearance_iterations)
        trial.set_user_attr("gap_iterations", gap_iterations)
        trial.set_user_attr("fold_reports", fold_reports)
        return float(objective_value)

    requested_trials = (
        int(trial_override)
        if trial_override is not None
        else (1 if smoke_test else int(tuning_config["trials"]))
    )
    study.optimize(objective, n_trials=requested_trials, gc_after_trial=True)
    best = study.best_trial
    model_params = {
        name: best.params[name]
        for name in (
            "depth",
            "learning_rate",
            "l2_leaf_reg",
            "random_strength",
            "bagging_temperature",
            "border_count",
        )
    }
    clearance_counts = best.user_attrs["clearance_iterations"]
    gap_counts = best.user_attrs["gap_iterations"]
    report = {
        "schema_version": 2,
        "study_name": study.study_name,
        "storage": f"sqlite:///{database_path}",
        "requested_trials_this_run": requested_trials,
        "completed_trials_total": len(
            [trial for trial in study.trials if trial.value is not None]
        ),
        "best_trial_number": int(best.number),
        "best_objective": float(best.value),
        "best_params": dict(best.params),
        "best_user_attrs": dict(best.user_attrs),
        "validation_method": "expanding_time",
        "early_stopping_on_scored_fold": False,
        "primary_metric": "conditional_completed_interval_hit_rate",
        "objective_order": (
            "interval hit count first; bounded calibration tie-break second"
        ),
        "participant_mode": "historical_anonymous",
        "conditional_on_completed_openings": True,
        "conditioned_on_at_least_one_valid_competitor": True,
        "unconditional_no_clear_probability_estimated": True,
    }
    return TuningResult(
        model_params=model_params,
        effective_count_power=float(best.params["effective_count_power"]),
        clearance_iterations=max(1, int(round(float(np.median(clearance_counts))))),
        gap_iterations=max(1, int(round(float(np.median(gap_counts))))),
        report=report,
    )


def bootstrap_decisions(
    records: Sequence[Mapping[str, Any]],
    *,
    resamples: int,
    random_state: int,
    confidence_level: float,
) -> dict[str, Any]:
    cluster_ids = [str(record["notice_no"]) for record in records]
    strategy = bootstrap_strategy_metrics(
        [str(record["outcome"]) for record in records],
        cluster_ids,
        resamples=resamples,
        random_state=random_state,
        confidence_level=confidence_level,
    )
    baseline = bootstrap_strategy_metrics(
        [str(record["basis_price_floor_outcome"]) for record in records],
        cluster_ids,
        resamples=resamples,
        random_state=random_state + 1,
        confidence_level=confidence_level,
    )
    return {
        "strategy": strategy,
        "basis_price_floor_baseline": baseline,
    }
