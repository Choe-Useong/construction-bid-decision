from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

from construction_bid.collection.parquet_store import (
    ParquetStoreError,
    SOURCE_NAMES,
    build_duckdb_catalog,
    compress_json_cache,
    migrate_profile_range,
    parquet_complete,
)


RANGE_PATTERN = re.compile(r"^(\d{8})_(\d{8})$")


def parse_range(name: str):
    match = RANGE_PATTERN.fullmatch(name)
    if not match:
        raise ParquetStoreError(f"월 폴더 이름을 해석할 수 없습니다: {name}")
    return tuple(datetime.strptime(value, "%Y%m%d").date() for value in match.groups())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="기존 월별 CSV를 Parquet으로 검증 변환합니다. 기존 파일은 삭제하지 않습니다."
    )
    parser.add_argument("--range", dest="range_name", help="특정 월만 변환")
    parser.add_argument(
        "--compress-raw",
        action="store_true",
        help="Parquet 검증이 끝난 월의 원본 JSON을 gzip으로 압축합니다.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    profile_root = Path("data") / "profile"
    parquet_root = Path("data") / "parquet"
    all_directories = sorted(path for path in profile_root.iterdir() if path.is_dir())
    directories = [
        path
        for path in all_directories
        if (path / "run_summary.json").exists()
        and all((path / f"{source}.csv").exists() for source in SOURCE_NAMES)
    ]
    if args.range_name:
        directories = [path for path in directories if path.name == args.range_name]
    if not directories:
        raise ParquetStoreError("변환할 완료 월을 찾지 못했습니다.")

    converted = 0
    skipped = 0
    compressed_files = 0
    saved_bytes = 0
    for profile_dir in directories:
        start_date, end_date = parse_range(profile_dir.name)
        if parquet_complete(
            parquet_root, profile_dir.name, start_date, end_date
        ):
            skipped += 1
        else:
            summary = migrate_profile_range(
                range_name=profile_dir.name,
                start_date=start_date,
                end_date=end_date,
                profile_dir=profile_dir,
                parquet_root=parquet_root,
            )
            rows = sum(value["rows"] for value in summary["source_totals"].values())
            print(f"[{profile_dir.name}] Parquet 변환 완료: {rows:,}행")
            converted += 1

        if args.compress_raw and parquet_complete(
            parquet_root, profile_dir.name, start_date, end_date
        ):
            cache_dir = (
                Path("data")
                / "raw"
                / "api"
                / profile_dir.name
                / "page_size_999"
            )
            file_count, month_saved = compress_json_cache(cache_dir)
            compressed_files += file_count
            saved_bytes += month_saved

    build_duckdb_catalog(parquet_root)
    print(f"변환 완료: {converted}개월 / 기존 Parquet: {skipped}개월")
    if args.compress_raw:
        print(
            f"원본 압축: {compressed_files:,}개 / "
            f"절약 용량: {saved_bytes / 1024**3:.2f} GiB"
        )
    print(f"DuckDB: {(Path('data') / 'bids.duckdb').resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ParquetStoreError, OSError) as exc:
        raise SystemExit(f"변환 실패: {exc}") from exc
