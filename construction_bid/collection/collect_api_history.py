from __future__ import annotations

import argparse
import json
import os
import time
from calendar import monthrange
from datetime import date, datetime, timedelta
from pathlib import Path
from threading import Lock, get_ident
from typing import Any, Mapping

from construction_bid.collection.inspect_api_values import (
    AWARD_BASE_URL,
    CORE_SOURCES,
    NOTICE_BASE_URL,
    ApiError,
    load_api_key,
)
from construction_bid.collection.parquet_store import (
    ParquetStoreError,
    build_duckdb_catalog,
    collect_parquet_range,
    compress_json_cache,
    metadata_path,
    parquet_complete,
    parquet_source_complete,
    read_metadata,
)


DEFAULT_START = date(2019, 1, 1)
DEFAULT_PAGE_SIZE = 999
CORE_SOURCE_NAMES = tuple(source.name for source in CORE_SOURCES)
PARQUET_ROOT = Path("data") / "parquet"


class HistoryError(RuntimeError):
    pass


class QuotaPaused(RuntimeError):
    pass


def parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("날짜는 YYYY-MM-DD 형식이어야 합니다.") from exc


def previous_month_end(today: date | None = None) -> date:
    current = today or date.today()
    return current.replace(day=1) - timedelta(days=1)


def month_start(value: date) -> date:
    return value.replace(day=1)


def month_end(value: date) -> date:
    return value.replace(day=monthrange(value.year, value.month)[1])


def next_month(value: date) -> date:
    return (month_end(value) + timedelta(days=1)).replace(day=1)


def month_ranges(start: date, end: date) -> list[tuple[date, date]]:
    if start > end:
        raise HistoryError("시작일이 종료일보다 늦습니다.")
    ranges: list[tuple[date, date]] = []
    cursor = month_start(start)
    while cursor <= end:
        ranges.append((max(start, cursor), min(end, month_end(cursor))))
        cursor = next_month(cursor)
    return ranges


def range_name(start: date, end: date) -> str:
    return f"{start:%Y%m%d}_{end:%Y%m%d}"


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HistoryError(f"상태 파일을 읽을 수 없습니다: {path}") from exc
    if not isinstance(value, dict):
        raise HistoryError(f"상태 파일 형식이 잘못되었습니다: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{get_ident()}.tmp"
    )
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    try:
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def service_name(base_url: str) -> str:
    if base_url == NOTICE_BASE_URL:
        return "bid_notice"
    if base_url == AWARD_BASE_URL:
        return "award"
    return base_url.rstrip("/").rsplit("/", 1)[-1]


class PersistentDailyBudget:
    def __init__(
        self,
        path: Path,
        max_calls_per_service: int,
        minimum_remaining: int,
    ) -> None:
        self.path = path
        self.max_calls_per_service = max_calls_per_service
        self.minimum_remaining = minimum_remaining
        self.lock = Lock()
        self.state = self._load_today()

    def _load_today(self) -> dict[str, Any]:
        today = date.today().isoformat()
        if self.path.exists():
            try:
                state = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(state, dict) and state.get("date") == today:
                    state.setdefault("services", {})
                    return state
            except (OSError, json.JSONDecodeError):
                pass
        return {"date": today, "services": {}}

    def _record(self, base_url: str) -> dict[str, Any]:
        services = self.state.setdefault("services", {})
        return services.setdefault(
            service_name(base_url),
            {"requests_recorded": 0, "server_remaining": None},
        )

    def before_request(self, base_url: str) -> None:
        with self.lock:
            record = self._record(base_url)
            calls = int(record.get("requests_recorded") or 0)
            remaining = record.get("server_remaining")
            if calls >= self.max_calls_per_service:
                raise QuotaPaused(
                    f"{service_name(base_url)} 오늘 기록 호출이 "
                    f"{calls:,}회라 설정 한도에 도달했습니다."
                )
            if remaining is not None and int(remaining) <= self.minimum_remaining:
                raise QuotaPaused(
                    f"{service_name(base_url)} 서버 잔여 호출량이 "
                    f"{int(remaining):,}회라 안전 잔량을 남기고 멈춥니다."
                )
            record["requests_recorded"] = calls + 1
            write_json(self.path, self.state)

    def after_response(self, base_url: str, headers: Mapping[str, str]) -> None:
        lowered = {clean_key.lower(): value for clean_key, value in headers.items()}
        raw_remaining = lowered.get("x-ratelimit-remaining")
        if raw_remaining is None:
            return
        try:
            remaining = int(raw_remaining)
        except (TypeError, ValueError):
            return
        with self.lock:
            record = self._record(base_url)
            previous = record.get("server_remaining")
            record["server_remaining"] = (
                remaining if previous is None else min(int(previous), remaining)
            )
            write_json(self.path, self.state)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.state))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="나라장터 API 데이터를 월별로 수집하고 중단 지점부터 재개합니다."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_range_arguments(
        target: argparse.ArgumentParser,
        default_start: date,
        default_end: date,
    ) -> None:
        target.add_argument("--start-date", type=parse_date, default=default_start)
        target.add_argument("--end-date", type=parse_date, default=default_end)

    def add_collection_arguments(target: argparse.ArgumentParser) -> None:
        target.add_argument(
            "--order",
            choices=("newest", "oldest"),
            default="newest",
            help="기본값은 최근 월부터 과거로 수집합니다.",
        )
        target.add_argument("--workers", type=int, default=4)
        target.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
        target.add_argument(
            "--max-calls-per-service",
            type=int,
            default=900,
            help="API 서비스별 하루 자체 제한입니다. 기본 900회입니다.",
        )
        target.add_argument(
            "--minimum-remaining",
            type=int,
            default=50,
            help="서버가 알려준 잔여량을 이만큼 남기고 멈춥니다.",
        )
        target.add_argument(
            "--max-months",
            type=int,
            default=0,
            help="한 번에 새로 완료할 월 수입니다. 0이면 호출 예산까지 계속합니다.",
        )
        target.add_argument("--refresh", action="store_true")
        target.add_argument("--dry-run", action="store_true")

    backfill = subparsers.add_parser("backfill", help="누락된 월을 수집하고 가공합니다.")
    add_range_arguments(backfill, DEFAULT_START, previous_month_end())
    add_collection_arguments(backfill)

    yesterday = date.today() - timedelta(days=1)
    update = subparsers.add_parser(
        "update",
        help="이번 달 진행분을 어제까지 별도 범위로 수집합니다.",
    )
    add_range_arguments(update, yesterday.replace(day=1), yesterday)
    add_collection_arguments(update)
    update.set_defaults(order="oldest", max_months=1)

    status = subparsers.add_parser("status", help="완료·누락 월과 누적 건수를 확인합니다.")
    add_range_arguments(status, DEFAULT_START, previous_month_end())
    return parser


def validate_backfill_args(args: argparse.Namespace) -> None:
    if args.start_date > args.end_date:
        raise HistoryError("시작일이 종료일보다 늦습니다.")
    if not 1 <= args.workers <= 8:
        raise HistoryError("workers는 1부터 8 사이여야 합니다.")
    if not 1 <= args.page_size <= 999:
        raise HistoryError("page-size는 1부터 999 사이여야 합니다.")
    if args.max_calls_per_service < 1:
        raise HistoryError("max-calls-per-service는 1 이상이어야 합니다.")
    if args.minimum_remaining < 0:
        raise HistoryError("minimum-remaining은 0 이상이어야 합니다.")
    if args.max_months < 0:
        raise HistoryError("max-months는 0 이상이어야 합니다.")


def range_status(start: date, end: date) -> dict[str, Any]:
    name = range_name(start, end)
    completed_sources = [
        source_name
        for source_name in CORE_SOURCE_NAMES
        if parquet_source_complete(PARQUET_ROOT, name, start, end, source_name)
    ]
    storage_ok = len(completed_sources) == len(CORE_SOURCE_NAMES)
    entry: dict[str, Any] = {
        "range": name,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "storage_complete": storage_ok,
        "completed_sources": completed_sources,
        "missing_sources": [
            source_name
            for source_name in CORE_SOURCE_NAMES
            if source_name not in completed_sources
        ],
    }
    meta_path = metadata_path(PARQUET_ROOT, name)
    if meta_path.exists():
        totals = read_metadata(meta_path).get("source_totals", {})
        entry["source_totals"] = {
            source_name: totals[source_name]
            for source_name in completed_sources
            if source_name in totals
        }
    return entry


def build_manifest(ranges: list[tuple[date, date]], budget: dict[str, Any] | None = None) -> dict[str, Any]:
    entries = [range_status(start, end) for start, end in ranges]
    source_totals: dict[str, int] = {}
    source_complete_months: dict[str, int] = {}
    for entry in entries:
        for source, values in entry.get("source_totals", {}).items():
            if source not in CORE_SOURCE_NAMES:
                continue
            source_totals[source] = source_totals.get(source, 0) + int(
                values.get("rows", 0)
            )
            source_complete_months[source] = (
                source_complete_months.get(source, 0) + 1
            )
    manifest = {
        "manifest_schema_version": 2,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "requested_months": len(entries),
        "storage": "monthly_parquet",
        "storage_complete_months": sum(entry["storage_complete"] for entry in entries),
        "source_rows_total": source_totals,
        "source_complete_months": source_complete_months,
        "months": entries,
    }
    if budget is not None:
        manifest["daily_budget"] = budget
    write_json(Path("data") / "state" / "history_manifest.json", manifest)
    return manifest


def print_status(manifest: dict[str, Any]) -> None:
    requested = int(manifest["requested_months"])
    complete = int(manifest["storage_complete_months"])
    print(f"대상 월: {requested}개월")
    print(f"Parquet 적재 완료: {complete}개월 / 미완료: {requested - complete}개월")
    totals = manifest.get("source_rows_total", {})
    if totals:
        print("소스별 적재 현황:")
        complete_months = manifest.get("source_complete_months", {})
        for source in CORE_SOURCE_NAMES:
            if source in totals:
                print(
                    f"  {source}: {int(totals[source]):,}행 / "
                    f"{int(complete_months.get(source, 0))}개월"
                )
    incomplete = [
        entry["range"]
        for entry in manifest["months"]
        if not entry["storage_complete"]
    ]
    if incomplete:
        preview = ", ".join(incomplete[:12])
        suffix = f" 외 {len(incomplete) - 12}개월" if len(incomplete) > 12 else ""
        print(f"미완료 월: {preview}{suffix}")


def run_backfill(args: argparse.Namespace) -> int:
    validate_backfill_args(args)
    ranges = month_ranges(args.start_date, args.end_date)
    if args.order == "newest":
        ranges.reverse()

    if args.dry_run:
        print(f"수집 대상: {len(ranges)}개월")
        for start, end in ranges:
            state = range_status(start, end)
            label = (
                "완료"
                if state["storage_complete"]
                else "부분 완료"
                if state["completed_sources"]
                else "대기"
            )
            print(f"{range_name(start, end)}  {label}")
        return 0

    api_key = load_api_key(Path(".env"))
    budget = PersistentDailyBudget(
        Path("data") / "state" / "api_daily_budget.json",
        args.max_calls_per_service,
        args.minimum_remaining,
    )
    completed_this_run = 0
    paused_reasons: dict[str, str] = {}
    service_names = {service_name(source.base_url) for source in CORE_SOURCES}

    for start, end in ranges:
        name = range_name(start, end)
        cache_dir = (
            Path("data")
            / "raw"
            / "api"
            / name
            / f"page_size_{args.page_size}"
        )

        if parquet_complete(PARQUET_ROOT, name, start, end) and not args.refresh:
            print(f"[{name}] 완료되어 건너뜁니다.")
            continue
        if args.max_months and completed_this_run >= args.max_months:
            print(f"이번 실행의 월 제한 {args.max_months}개에 도달했습니다.")
            break

        print(f"[{name}] 시작")
        collected_sources: list[str] = []
        for source in CORE_SOURCES:
            if not args.refresh and parquet_source_complete(
                PARQUET_ROOT, name, start, end, source.name
            ):
                continue

            current_service = service_name(source.base_url)
            if current_service in paused_reasons:
                continue

            try:
                collect_parquet_range(
                    api_key=api_key,
                    range_name=name,
                    start_date=start,
                    end_date=end,
                    workers=args.workers,
                    page_size=args.page_size,
                    parquet_root=PARQUET_ROOT,
                    cache_dir=cache_dir,
                    refresh=args.refresh,
                    before_request=budget.before_request,
                    after_response=budget.after_response,
                    sources=(source,),
                )
                collected_sources.append(source.name)
            except QuotaPaused as exc:
                paused_reasons[current_service] = str(exc)
                print(
                    f"[{name}] {current_service} 호출 한도 도달; "
                    "다른 API 서비스 수집은 계속합니다."
                )

        compressed_files, saved_bytes = compress_json_cache(cache_dir)
        month_complete = parquet_complete(PARQUET_ROOT, name, start, end)
        if month_complete:
            completed_this_run += 1
            totals = read_metadata(metadata_path(PARQUET_ROOT, name)).get(
                "source_totals", {}
            )
            print(
                f"[{name}] 완료: 공고 {int(totals['notices']['rows']):,}행, "
                f"개찰 {int(totals['opening_results']['rows']):,}행, "
                f"예정가격 상세 {int(totals['reserve_prices']['rows']):,}행, "
                f"원본 압축 {compressed_files:,}개 "
                f"({saved_bytes / 1024**2:.1f} MiB 절약)"
            )
        else:
            completed = [
                source.name
                for source in CORE_SOURCES
                if parquet_source_complete(
                    PARQUET_ROOT, name, start, end, source.name
                )
            ]
            missing = [
                source.name for source in CORE_SOURCES if source.name not in completed
            ]
            print(
                f"[{name}] 부분 완료: {', '.join(completed) or '없음'}; "
                f"대기: {', '.join(missing) or '없음'}"
            )

        if collected_sources:
            build_duckdb_catalog(PARQUET_ROOT)
        build_manifest(month_ranges(args.start_date, args.end_date), budget.snapshot())

        if service_names.issubset(paused_reasons):
            print("모든 API 서비스가 오늘 호출 한도에 도달했습니다.")
            break

    manifest = build_manifest(
        month_ranges(args.start_date, args.end_date), budget.snapshot()
    )
    print_status(manifest)
    if paused_reasons:
        for current_service, reason in paused_reasons.items():
            print(f"{current_service} 일시정지: {reason}")
        print("내일 같은 명령을 실행하면 저장된 페이지 다음부터 계속됩니다.")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        ranges = month_ranges(args.start_date, args.end_date)
        if args.command == "status":
            print_status(build_manifest(ranges))
            return 0
        return run_backfill(args)
    except (HistoryError, ApiError, ParquetStoreError, OSError) as exc:
        parser.exit(1, f"실행 실패: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
