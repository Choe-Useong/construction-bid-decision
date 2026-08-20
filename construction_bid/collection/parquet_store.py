from __future__ import annotations

import csv
import gzip
import json
import os
import shutil
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from construction_bid.collection.inspect_api_values import CORE_SOURCES, Source, collect_source


SCHEMA_VERSION = 1
SOURCE_NAMES = tuple(source.name for source in CORE_SOURCES)


class ParquetStoreError(RuntimeError):
    pass


def source_path(root: Path, source_name: str, range_name: str) -> Path:
    return root / source_name / f"{range_name}.parquet"


def metadata_path(root: Path, range_name: str) -> Path:
    return root / "_meta" / f"{range_name}.json"


def _json_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def _fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for name in row:
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import duckdb
    except ImportError as exc:
        raise ParquetStoreError(
            "Parquet 저장에 duckdb가 필요합니다. "
            "python -m pip install -r requirements.txt 를 실행하세요."
        ) from exc

    fields = _fieldnames(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    csv_stream = path.with_name(f".{path.name}.{os.getpid()}.csv.tmp")
    try:
        stream_fields = fields if rows else ["_empty"]
        with csv_stream.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=stream_fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {field: _json_value(row.get(field)) for field in fields}
                )

        input_sql = csv_stream.resolve().as_posix().replace("'", "''")
        output_sql = temporary.resolve().as_posix().replace("'", "''")
        selection = "*" if rows else "_empty"
        connection = duckdb.connect()
        try:
            connection.execute(
                f"COPY (SELECT {selection} FROM read_csv("
                f"'{input_sql}', header=true, all_varchar=true, "
                f"sample_size=-1, parallel=false)) "
                f"TO '{output_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
        finally:
            connection.close()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
        csv_stream.unlink(missing_ok=True)


def parquet_row_count(path: Path) -> int:
    try:
        import duckdb
    except ImportError as exc:
        raise ParquetStoreError("Parquet 확인에 duckdb가 필요합니다.") from exc
    escaped = path.resolve().as_posix().replace("'", "''")
    connection = duckdb.connect()
    try:
        return int(
            connection.execute(
                f"SELECT count(*) FROM read_parquet('{escaped}')"
            ).fetchone()[0]
        )
    finally:
        connection.close()


def write_metadata(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_metadata(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ParquetStoreError(f"Parquet 메타데이터를 읽을 수 없습니다: {path}") from exc
    if not isinstance(value, dict):
        raise ParquetStoreError(f"Parquet 메타데이터 형식이 잘못되었습니다: {path}")
    return value


def parquet_source_complete(
    root: Path,
    range_name: str,
    start_date: date,
    end_date: date,
    source_name: str,
) -> bool:
    path = source_path(root, source_name, range_name)
    meta_path = metadata_path(root, range_name)
    if not path.exists() or not meta_path.exists():
        return False
    try:
        summary = read_metadata(meta_path)
        totals = summary.get("source_totals", {})
        return bool(
            summary.get("storage_schema_version") == SCHEMA_VERSION
            and summary.get("start_date") == start_date.isoformat()
            and summary.get("end_date") == end_date.isoformat()
            and source_name in totals
            and path.stat().st_size == int(totals[source_name]["bytes"])
        )
    except (KeyError, TypeError, ValueError, ParquetStoreError, OSError):
        return False


def parquet_complete(
    root: Path,
    range_name: str,
    start_date: date,
    end_date: date,
) -> bool:
    return all(
        parquet_source_complete(root, range_name, start_date, end_date, name)
        for name in SOURCE_NAMES
    )


def _summary(
    *,
    range_name: str,
    start_date: date,
    end_date: date,
    source_totals: dict[str, dict[str, int]],
    origin: str,
) -> dict[str, Any]:
    return {
        "storage_schema_version": SCHEMA_VERSION,
        "range": range_name,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "origin": origin,
        "compression": "zstd",
        "sources": [name for name in SOURCE_NAMES if name in source_totals],
        "source_totals": source_totals,
    }


def _existing_source_totals(
    root: Path,
    range_name: str,
    start_date: date,
    end_date: date,
) -> dict[str, dict[str, int]]:
    path = metadata_path(root, range_name)
    if not path.exists():
        return {}
    try:
        summary = read_metadata(path)
    except ParquetStoreError:
        return {}
    if not (
        summary.get("storage_schema_version") == SCHEMA_VERSION
        and summary.get("start_date") == start_date.isoformat()
        and summary.get("end_date") == end_date.isoformat()
    ):
        return {}
    totals = summary.get("source_totals")
    if not isinstance(totals, dict):
        return {}
    return {
        name: dict(values)
        for name, values in totals.items()
        if name in SOURCE_NAMES and isinstance(values, dict)
    }


def collect_parquet_range(
    *,
    api_key: str,
    range_name: str,
    start_date: date,
    end_date: date,
    workers: int,
    page_size: int,
    parquet_root: Path,
    cache_dir: Path,
    refresh: bool = False,
    before_request: Callable[[str], None] | None = None,
    after_response: Callable[[str, Mapping[str, str]], None] | None = None,
    sources: tuple[Source, ...] = CORE_SOURCES,
) -> dict[str, Any]:
    source_totals = _existing_source_totals(
        parquet_root, range_name, start_date, end_date
    )
    for source in sources:
        if not refresh and parquet_source_complete(
            parquet_root,
            range_name,
            start_date,
            end_date,
            source.name,
        ):
            print(f"[{source.name}] existing Parquet is complete; skipping")
            continue
        rows, api_total = collect_source(
            source=source,
            api_key=api_key,
            start_date=start_date,
            end_date=end_date,
            page_size=page_size,
            workers=workers,
            cache_dir=cache_dir,
            refresh=refresh,
            before_request=before_request,
            after_response=after_response,
        )
        path = source_path(parquet_root, source.name, range_name)
        write_parquet(path, rows)
        source_totals[source.name] = {
            "api_rows": api_total,
            "rows": len(rows),
            "bytes": path.stat().st_size,
        }
        result = _summary(
            range_name=range_name,
            start_date=start_date,
            end_date=end_date,
            source_totals=source_totals,
            origin="api_raw_json",
        )
        write_metadata(metadata_path(parquet_root, range_name), result)

    result = _summary(
        range_name=range_name,
        start_date=start_date,
        end_date=end_date,
        source_totals=source_totals,
        origin="api_raw_json",
    )
    write_metadata(metadata_path(parquet_root, range_name), result)
    return result


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise ParquetStoreError(f"기존 CSV가 없습니다: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return [dict(row) for row in csv.DictReader(file)]


def migrate_profile_range(
    *,
    range_name: str,
    start_date: date,
    end_date: date,
    profile_dir: Path,
    parquet_root: Path,
) -> dict[str, Any]:
    run_summary_path = profile_dir / "run_summary.json"
    if not run_summary_path.exists():
        raise ParquetStoreError(f"완료된 기존 월이 아닙니다: {profile_dir}")
    try:
        legacy_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ParquetStoreError(
            f"기존 수집 요약을 읽을 수 없습니다: {run_summary_path}"
        ) from exc
    legacy_totals = legacy_summary.get("source_totals", {})

    source_totals: dict[str, dict[str, int]] = {}
    for source_name in SOURCE_NAMES:
        rows = _read_csv(profile_dir / f"{source_name}.csv")
        path = source_path(parquet_root, source_name, range_name)
        write_parquet(path, rows)
        source_totals[source_name] = {
            "api_rows": int(
                legacy_totals.get(source_name, {}).get("api_rows", len(rows))
            ),
            "rows": len(rows),
            "bytes": path.stat().st_size,
        }

    result = _summary(
        range_name=range_name,
        start_date=start_date,
        end_date=end_date,
        source_totals=source_totals,
        origin="legacy_profile_csv",
    )
    write_metadata(metadata_path(parquet_root, range_name), result)
    return result


def compress_json_cache(cache_dir: Path) -> tuple[int, int]:
    compressed = 0
    bytes_saved = 0
    for source_dir in cache_dir.iterdir() if cache_dir.exists() else ():
        if not source_dir.is_dir():
            continue
        for source in source_dir.glob("page_*.json"):
            target = source.with_suffix(source.suffix + ".gz")
            temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
            original_size = source.stat().st_size
            try:
                with source.open("rb") as input_file, gzip.open(
                    temporary, "wb", compresslevel=6
                ) as output_file:
                    shutil.copyfileobj(input_file, output_file)
                with gzip.open(temporary, "rt", encoding="utf-8") as check_file:
                    json.load(check_file)
                os.replace(temporary, target)
                source.unlink()
            finally:
                temporary.unlink(missing_ok=True)
            compressed += 1
            bytes_saved += max(0, original_size - target.stat().st_size)
    return compressed, bytes_saved


def build_duckdb_catalog(
    parquet_root: Path = Path("data") / "parquet",
    database_path: Path = Path("data") / "bids.duckdb",
) -> None:
    try:
        import duckdb
    except ImportError as exc:
        raise ParquetStoreError(
            "DuckDB 조회에 duckdb가 필요합니다. "
            "python -m pip install -r requirements.txt 를 실행하세요."
        ) from exc

    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(database_path))
    try:
        for source_name in SOURCE_NAMES:
            if not any((parquet_root / source_name).glob("*.parquet")):
                continue
            pattern = (parquet_root / source_name / "*.parquet").resolve().as_posix()
            escaped = pattern.replace("'", "''")
            connection.execute(
                f'CREATE OR REPLACE VIEW "{source_name}" AS '
                f"SELECT * FROM read_parquet('{escaped}', union_by_name=true)"
            )
    finally:
        connection.close()
