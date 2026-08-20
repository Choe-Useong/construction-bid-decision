from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import duckdb
import numpy as np


DEFAULT_MODEL_BASE = Path("data") / "derived" / "model_base.parquet"
DEFAULT_ARTIFACT_DIR = Path("artifacts") / "drf"
TRAIN_END = "2026-04-01"
VALIDATION_END = "2026-06-01"
LICENSE_SEPARATOR = " | "
OTHER_CATEGORY = "__OTHER__"

TARGET_COLUMNS = (
    "target_actual_floor_ratio",
    "target_valid_bid_ratio",
)
RAW_RATIO = "raw_ratio"
FLOOR_RANGE_POSITION = "floor_range_position"
TARGET_COORDINATES = (RAW_RATIO, FLOOR_RANGE_POSITION)

NUMERIC_FEATURES = (
    "log_bssamt",
    "sucsfbidLwltRate",
    "possible_floor_min_ratio",
    "possible_floor_max_ratio",
    "license_limit_count",
)

CATEGORICAL_FEATURES = (
    "cntrctCnclsMthdNm",
    "sucsfbidMthdCd",
    "site_sido",
    "reNtceYn",
    "rgnDutyJntcontrctYn",
    "cmmnSpldmdMethdNm",
)

RAW_FEATURE_COLUMNS = (
    "bssamt",
    "sucsfbidLwltRate",
    "possible_floor_min_ratio",
    "possible_floor_max_ratio",
    "license_limit_count",
    "cntrctCnclsMthdNm",
    "sucsfbidMthdCd",
    "cnstrtsiteRgnNm",
    "license_list",
    "reNtceYn",
    "rgnDutyJntcontrctYn",
    "cmmnSpldmdMethdNm",
)

MODEL_BASE_COLUMNS = (
    "bidNtceNo",
    "bidNtceOrd",
    "rlOpengDt",
    *RAW_FEATURE_COLUMNS,
    *TARGET_COLUMNS,
)


class DRFPipelineError(RuntimeError):
    pass


@dataclass
class ModelRows:
    columns: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        lengths = {len(values) for values in self.columns.values()}
        if len(lengths) > 1:
            raise DRFPipelineError(f"Column lengths disagree: {sorted(lengths)}")

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return len(next(iter(self.columns.values())))

    def require(self, names: Iterable[str]) -> None:
        missing = [name for name in names if name not in self.columns]
        if missing:
            raise DRFPipelineError("Missing columns: " + ", ".join(missing))

    def subset(self, selector: np.ndarray | Sequence[int]) -> "ModelRows":
        return ModelRows(
            {name: np.asarray(values)[selector] for name, values in self.columns.items()}
        )

    def targets(self, target_coordinate: str = RAW_RATIO) -> np.ndarray:
        if target_coordinate not in TARGET_COORDINATES:
            raise DRFPipelineError(
                f"Unsupported target coordinate: {target_coordinate}"
            )
        self.require(TARGET_COLUMNS)
        targets = np.column_stack(
            [np.asarray(self.columns[name], dtype=np.float64) for name in TARGET_COLUMNS]
        )
        if not np.isfinite(targets).all():
            raise DRFPipelineError("Targets contain non-finite values")
        if np.any(targets[:, 1] <= targets[:, 0]):
            raise DRFPipelineError("Each competitor target C must be greater than floor F")
        if target_coordinate == FLOOR_RANGE_POSITION:
            self.require(
                ("possible_floor_min_ratio", "possible_floor_max_ratio")
            )
            minimum = np.asarray(
                self.columns["possible_floor_min_ratio"], dtype=np.float64
            )
            maximum = np.asarray(
                self.columns["possible_floor_max_ratio"], dtype=np.float64
            )
            width = maximum - minimum
            if (
                not np.isfinite(minimum).all()
                or not np.isfinite(maximum).all()
                or np.any(width <= 0)
            ):
                raise DRFPipelineError("Possible floor ranges must be finite and positive")
            targets = (targets - minimum[:, None]) / width[:, None]
        return np.ascontiguousarray(targets, dtype=np.float64)


@dataclass(frozen=True)
class DataSplits:
    train: ModelRows
    validation: ModelRows
    test: ModelRows


def load_model_rows(
    model_base: Path = DEFAULT_MODEL_BASE,
    *,
    eligible_only: bool = True,
    standard_scope_only: bool = True,
    required_license: str | None = None,
    max_estimated_price: int | None = None,
) -> ModelRows:
    model_base = Path(model_base)
    if not model_base.is_file():
        raise DRFPipelineError(f"Model base not found: {model_base}")

    quoted_columns = ", ".join(f'"{name}"' for name in MODEL_BASE_COLUMNS)
    conditions: list[str] = []
    if eligible_only:
        conditions.append("is_competitor_model_eligible")
    if standard_scope_only:
        conditions.append("is_standard_bid_scope")
    parameters: list[Any] = [str(model_base)]
    if required_license is not None:
        required_license = required_license.strip()
        if not required_license:
            raise DRFPipelineError("required_license must not be blank")
        conditions.append(
            "list_contains(string_split(coalesce(license_list, ''), ' | '), ?)"
        )
        parameters.append(required_license)
    if max_estimated_price is not None:
        if max_estimated_price <= 0:
            raise DRFPipelineError("max_estimated_price must be positive")
        conditions.append("presmptPrce < ?")
        parameters.append(int(max_estimated_price))
    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    query = f"""
        SELECT {quoted_columns}
        FROM read_parquet(?)
        {where}
        ORDER BY rlOpengDt, bidNtceNo, bidNtceOrd
    """
    connection = duckdb.connect()
    try:
        result = connection.execute(query, parameters).fetchnumpy()
    except duckdb.Error as exc:
        raise DRFPipelineError(f"Could not read model base: {exc}") from exc
    finally:
        connection.close()
    return ModelRows({name: np.asarray(values) for name, values in result.items()})


def rows_from_records(records: Sequence[Mapping[str, Any]]) -> ModelRows:
    if not records:
        raise DRFPipelineError("At least one input record is required")
    names: set[str] = set()
    for record in records:
        names.update(record)
    columns = {
        name: np.asarray([record.get(name) for record in records], dtype=object)
        for name in sorted(names)
    }
    return ModelRows(columns)


def split_model_rows(
    rows: ModelRows,
    *,
    train_end: str = TRAIN_END,
    validation_end: str = VALIDATION_END,
) -> DataSplits:
    rows.require(("rlOpengDt",))
    dates = np.asarray(rows.columns["rlOpengDt"], dtype="datetime64[us]")
    train_boundary = np.datetime64(train_end)
    validation_boundary = np.datetime64(validation_end)
    if train_boundary >= validation_boundary:
        raise DRFPipelineError("train_end must be before validation_end")
    if np.isnat(dates).any():
        raise DRFPipelineError("rlOpengDt contains missing dates")

    train_mask = dates < train_boundary
    validation_mask = (dates >= train_boundary) & (dates < validation_boundary)
    test_mask = dates >= validation_boundary
    splits = DataSplits(
        train=rows.subset(train_mask),
        validation=rows.subset(validation_mask),
        test=rows.subset(test_mask),
    )
    if min(len(splits.train), len(splits.validation), len(splits.test)) == 0:
        raise DRFPipelineError(
            "Date split produced an empty partition: "
            f"train={len(splits.train)}, validation={len(splits.validation)}, "
            f"test={len(splits.test)}"
        )
    return splits


def combine_rows(*parts: ModelRows) -> ModelRows:
    if not parts:
        raise DRFPipelineError("At least one row set is required")
    names = set(parts[0].columns)
    if any(set(part.columns) != names for part in parts[1:]):
        raise DRFPipelineError("Cannot combine row sets with different columns")
    return ModelRows(
        {
            name: np.concatenate([np.asarray(part.columns[name]) for part in parts])
            for name in parts[0].columns
        }
    )


def sample_rows(rows: ModelRows, limit: int | None, random_state: int) -> ModelRows:
    if limit is None or limit >= len(rows):
        return rows
    if limit <= 0:
        raise DRFPipelineError("Row limit must be positive")
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(len(rows), size=limit, replace=False))
    return rows.subset(indices)


def _normalise_category(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


_SIDO_PREFIXES = (
    (("서울",), "seoul"),
    (("부산",), "busan"),
    (("대구",), "daegu"),
    (("인천",), "incheon"),
    (("광주",), "gwangju"),
    (("대전",), "daejeon"),
    (("울산",), "ulsan"),
    (("세종",), "sejong"),
    (("경기",), "gyeonggi"),
    (("강원",), "gangwon"),
    (("충청북", "충북"), "chungbuk"),
    (("충청남", "충남"), "chungnam"),
    (("전라북", "전북"), "jeonbuk"),
    (("전라남", "전남"), "jeonnam"),
    (("경상북", "경북"), "gyeongbuk"),
    (("경상남", "경남"), "gyeongnam"),
    (("제주",), "jeju"),
)


def site_sido(value: Any) -> str:
    text = _normalise_category(value)
    if text is None:
        return OTHER_CATEGORY
    for prefixes, label in _SIDO_PREFIXES:
        if text.startswith(prefixes):
            return label
    return OTHER_CATEGORY


def parse_licenses(value: Any) -> tuple[str, ...]:
    text = _normalise_category(value)
    if text is None:
        return ()
    return tuple(
        dict.fromkeys(
            item.strip() for item in text.split(LICENSE_SEPARATOR) if item.strip()
        )
    )


@dataclass
class DRFPreprocessor:
    license_min_count: int = 100
    category_levels: dict[str, tuple[str, ...]] = field(default_factory=dict)
    common_licenses: tuple[str, ...] = ()
    feature_names: tuple[str, ...] = ()
    fitted: bool = False

    def fit(self, rows: ModelRows) -> "DRFPreprocessor":
        rows.require(RAW_FEATURE_COLUMNS)
        if len(rows) == 0:
            raise DRFPipelineError("Cannot fit the preprocessor on zero rows")
        if self.license_min_count <= 0:
            raise DRFPipelineError("license_min_count must be positive")

        levels: dict[str, tuple[str, ...]] = {}
        for name in CATEGORICAL_FEATURES:
            values = self._category_values(rows, name)
            levels[name] = tuple(
                sorted({value for value in values if value != OTHER_CATEGORY})
            )

        license_counts: Counter[str] = Counter()
        for value in rows.columns["license_list"]:
            license_counts.update(parse_licenses(value))
        common = tuple(
            sorted(
                license
                for license, count in license_counts.items()
                if count >= self.license_min_count
            )
        )

        names = [f"numeric__{name}" for name in NUMERIC_FEATURES]
        for category_name in CATEGORICAL_FEATURES:
            names.extend(
                f"category__{category_name}={level}"
                for level in (*levels[category_name], OTHER_CATEGORY)
            )
        names.extend(f"license__{license}" for license in common)
        names.extend(("license__RARE", "license__MISSING"))

        self.category_levels = levels
        self.common_licenses = common
        self.feature_names = tuple(names)
        self.fitted = True
        return self

    def transform(self, rows: ModelRows) -> np.ndarray:
        if not self.fitted:
            raise DRFPipelineError("Preprocessor is not fitted")
        rows.require(RAW_FEATURE_COLUMNS)
        n_rows = len(rows)
        matrix = np.zeros((n_rows, len(self.feature_names)), dtype=np.float64)
        column_index = 0

        bssamt = np.asarray(rows.columns["bssamt"], dtype=np.float64)
        if np.any(bssamt <= 0) or not np.isfinite(bssamt).all():
            raise DRFPipelineError("bssamt must contain positive finite values")
        numeric_values = (
            np.log(bssamt),
            np.asarray(rows.columns["sucsfbidLwltRate"], dtype=np.float64),
            np.asarray(rows.columns["possible_floor_min_ratio"], dtype=np.float64),
            np.asarray(rows.columns["possible_floor_max_ratio"], dtype=np.float64),
            np.asarray(rows.columns["license_limit_count"], dtype=np.float64),
        )
        for values in numeric_values:
            matrix[:, column_index] = values
            column_index += 1

        for name in CATEGORICAL_FEATURES:
            values = self._category_values(rows, name)
            levels = self.category_levels[name]
            known = set(levels)
            for level in levels:
                matrix[:, column_index] = values == level
                column_index += 1
            matrix[:, column_index] = np.fromiter(
                (value not in known for value in values),
                dtype=np.float64,
                count=n_rows,
            )
            column_index += 1

        common_index = {
            license: column_index + offset
            for offset, license in enumerate(self.common_licenses)
        }
        rare_index = column_index + len(self.common_licenses)
        missing_index = rare_index + 1
        for row_index, raw_value in enumerate(rows.columns["license_list"]):
            licenses = parse_licenses(raw_value)
            if not licenses:
                matrix[row_index, missing_index] = 1.0
                continue
            has_rare = False
            for license in licenses:
                feature_index = common_index.get(license)
                if feature_index is None:
                    has_rare = True
                else:
                    matrix[row_index, feature_index] = 1.0
            if has_rare:
                matrix[row_index, rare_index] = 1.0

        if column_index + len(self.common_licenses) + 2 != len(self.feature_names):
            raise DRFPipelineError("Internal feature count mismatch")
        if not np.isfinite(matrix).all():
            raise DRFPipelineError("Prepared feature matrix contains non-finite values")
        return np.ascontiguousarray(matrix, dtype=np.float64)

    def fit_transform(self, rows: ModelRows) -> np.ndarray:
        return self.fit(rows).transform(rows)

    def _category_values(self, rows: ModelRows, name: str) -> np.ndarray:
        if name == "site_sido":
            source = rows.columns["cnstrtsiteRgnNm"]
            return np.asarray([site_sido(value) for value in source], dtype=object)
        source = rows.columns[name]
        return np.asarray(
            [_normalise_category(value) or OTHER_CATEGORY for value in source],
            dtype=object,
        )

    def to_dict(self) -> dict[str, Any]:
        if not self.fitted:
            raise DRFPipelineError("Preprocessor is not fitted")
        return {
            "license_min_count": self.license_min_count,
            "category_levels": {
                name: list(levels) for name, levels in self.category_levels.items()
            },
            "common_licenses": list(self.common_licenses),
            "feature_names": list(self.feature_names),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "DRFPreprocessor":
        preprocessor = cls(
            license_min_count=int(values["license_min_count"]),
            category_levels={
                name: tuple(levels)
                for name, levels in values["category_levels"].items()
            },
            common_licenses=tuple(values["common_licenses"]),
            feature_names=tuple(values["feature_names"]),
            fitted=True,
        )
        expected_names = [f"numeric__{name}" for name in NUMERIC_FEATURES]
        for name in CATEGORICAL_FEATURES:
            if name not in preprocessor.category_levels:
                raise DRFPipelineError(f"Missing saved category levels for {name}")
            expected_names.extend(
                f"category__{name}={level}"
                for level in (*preprocessor.category_levels[name], OTHER_CATEGORY)
            )
        expected_names.extend(
            f"license__{license}" for license in preprocessor.common_licenses
        )
        expected_names.extend(("license__RARE", "license__MISSING"))
        if tuple(expected_names) != preprocessor.feature_names:
            raise DRFPipelineError("Saved preprocessing feature order is inconsistent")
        return preprocessor


def model_base_fingerprint(path: Path) -> dict[str, Any]:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "sha256": digest.hexdigest(),
    }


def save_json(path: Path, values: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(values, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def load_artifact(artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> tuple[Any, dict[str, Any]]:
    artifact_dir = Path(artifact_dir)
    model_path = artifact_dir / "model.pkl"
    metadata_path = artifact_dir / "metadata.json"
    if not model_path.is_file() or not metadata_path.is_file():
        raise DRFPipelineError(f"DRF artifact is incomplete: {artifact_dir}")
    with model_path.open("rb") as handle:
        model = pickle.load(handle)
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return model, metadata


def save_model(path: Path, model: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)


def validate_model_base_fingerprint(
    path: Path,
    expected: Mapping[str, Any],
) -> None:
    actual = model_base_fingerprint(path)
    if actual["sha256"] != expected.get("sha256"):
        raise DRFPipelineError(
            "model_base.parquet differs from the file used for training"
        )


def matrix_size_mib(matrix: np.ndarray) -> float:
    return math.ceil(matrix.nbytes / 1024 / 1024 * 100) / 100
