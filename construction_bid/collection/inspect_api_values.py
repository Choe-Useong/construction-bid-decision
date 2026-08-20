from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from http.client import RemoteDisconnected
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode
from urllib.request import Request, urlopen


NOTICE_BASE_URL = "https://apis.data.go.kr/1230000/ad/BidPublicInfoService"
AWARD_BASE_URL = "https://apis.data.go.kr/1230000/as/ScsbidInfoService"


@dataclass(frozen=True)
class Source:
    name: str
    base_url: str
    operation: str
    category_fields: tuple[str, ...]
    row_filter: Callable[[dict[str, Any]], bool]


SOURCES = (
    Source(
        name="notices",
        base_url=NOTICE_BASE_URL,
        operation="getBidPblancListInfoCnstwk",
        category_fields=(
            "mainCnsttyNm",
            "sucsfbidMthdFamily",
            "sucsfbidMthdCd",
            "sucsfbidMthdNm",
            "cntrctCnclsMthdNm",
            "bidMethdNm",
            "prearngPrceDcsnMthdNm",
            "sucsfbidLwltRate",
            "indstrytyLmtYn",
            "rgnLmtBidLocplcJdgmBssNm",
            "ciblAplYn",
            "rgnDutyJntcontrctYn",
            "rsrvtnPrceReMkngMthdNm",
        ),
        row_filter=lambda row: True,
    ),
    Source(
        name="license_limits",
        base_url=NOTICE_BASE_URL,
        operation="getBidPblancListInfoLicenseLimit",
        category_fields=(
            "lcnsLmtNm",
            "permsnIndstrytyList",
            "indstrytyMfrcFldList",
        ),
        row_filter=lambda row: clean_value(row.get("bsnsDivNm")) == "공사",
    ),
    Source(
        name="basis_amounts",
        base_url=NOTICE_BASE_URL,
        operation="getBidPblancListInfoCnstwkBsisAmount",
        category_fields=(
            "rsrvtnPrceRngBgnRate",
            "rsrvtnPrceRngEndRate",
            "bidPrceCalclAYn",
            "qltyMngcstAObjYn",
            "smkpAmtYn",
        ),
        row_filter=lambda row: True,
    ),
    Source(
        name="a_values",
        base_url=NOTICE_BASE_URL,
        operation="getBidPblancListBidPrceCalclAInfo",
        category_fields=(
            "prearngPrceDcsnMthdNm",
            "qltyMngcstAObjYn",
            "smkpAmtYn",
        ),
        row_filter=lambda row: True,
    ),
    Source(
        name="opening_results",
        base_url=AWARD_BASE_URL,
        operation="getOpengResultListInfoCnstwk",
        category_fields=(
            "progrsDivCdNm",
            "rsrvtnPrceFileExistnceYn",
        ),
        row_filter=lambda row: True,
    ),
    Source(
        name="reserve_prices",
        base_url=AWARD_BASE_URL,
        operation="getOpengResultListInfoCnstwkPreparPcDetail",
        category_fields=(
            "totRsrvtnPrceNum",
            "drwtYn",
        ),
        row_filter=lambda row: True,
    ),
)

# Preserve the complete reserve-price response in raw storage.  The compact
# one-row-per-opening planned-price table is derived later from ``plnprc``.
CORE_SOURCES = SOURCES


class ApiError(RuntimeError):
    pass


def parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("날짜는 YYYY-MM-DD 형식이어야 합니다.") from exc


def previous_month() -> tuple[date, date]:
    first_this_month = date.today().replace(day=1)
    end = first_this_month - timedelta(days=1)
    return end.replace(day=1), end


def build_parser() -> argparse.ArgumentParser:
    default_start, default_end = previous_month()
    parser = argparse.ArgumentParser(
        description="나라장터 공사 API의 실제 범주값과 결측률을 점검합니다."
    )
    parser.add_argument("--start-date", type=parse_date, default=default_start)
    parser.add_argument("--end-date", type=parse_date, default=default_end)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--page-size", type=int, default=999)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="생략하면 data/profile/시작일_종료일에 저장합니다.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="저장된 API 페이지 캐시를 사용하지 않고 다시 요청합니다.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.start_date > args.end_date:
        raise ApiError("시작일은 종료일보다 늦을 수 없습니다.")
    if (args.end_date - args.start_date).days > 366:
        raise ApiError("한 번의 점검 기간은 최대 1년입니다.")
    if not 1 <= args.workers <= 8:
        raise ApiError("workers는 1부터 8 사이여야 합니다.")
    if not 1 <= args.page_size <= 999:
        raise ApiError("page-size는 1부터 999 사이여야 합니다.")


def load_api_key(env_path: Path) -> str:
    if not env_path.exists():
        raise ApiError(f"API 키 파일이 없습니다: {env_path}")

    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != "DATA_GO_KR_API_KEY":
            continue
        key = value.strip().strip('"').strip("'")
        if key:
            return unquote(key)
    raise ApiError(".env의 DATA_GO_KR_API_KEY가 비어 있습니다.")


def clean_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\u00a0", " ").strip()


def api_items(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    response = payload.get("response", {})
    header = response.get("header", {})
    result_code = clean_value(header.get("resultCode"))
    if result_code != "00":
        message = clean_value(header.get("resultMsg"))
        raise ApiError(f"API 응답 오류 {result_code}: {message}")

    body = response.get("body", {})
    raw_items = body.get("items") or []
    if isinstance(raw_items, dict) and "item" in raw_items:
        raw_items = raw_items["item"]
    if isinstance(raw_items, dict):
        raw_items = [raw_items]
    if not isinstance(raw_items, list):
        raise ApiError("API items 형식을 해석할 수 없습니다.")

    items = [item for item in raw_items if isinstance(item, dict)]
    return items, int(body.get("totalCount") or 0)


def request_payload(
    base_url: str,
    operation: str,
    api_key: str,
    start_date: date,
    end_date: date,
    page_no: int,
    page_size: int,
    before_request: Callable[[str], None] | None = None,
    after_response: Callable[[str, Mapping[str, str]], None] | None = None,
) -> dict[str, Any]:
    query = urlencode(
        {
            "serviceKey": api_key,
            "pageNo": page_no,
            "numOfRows": page_size,
            "type": "json",
            "inqryDiv": 1,
            "inqryBgnDt": start_date.strftime("%Y%m%d0000"),
            "inqryEndDt": end_date.strftime("%Y%m%d2359"),
        }
    )
    request = Request(
        f"{base_url}/{operation}?{query}",
        headers={"User-Agent": "construction-bid-decision/1.0"},
    )

    last_error: Exception | None = None
    for attempt in range(1, 6):
        try:
            if before_request:
                before_request(base_url)
            with urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8-sig"))
                if after_response:
                    after_response(base_url, dict(response.headers.items()))
            api_items(payload)
            return payload
        except (
            HTTPError,
            URLError,
            TimeoutError,
            ConnectionError,
            RemoteDisconnected,
            json.JSONDecodeError,
            ApiError,
        ) as exc:
            last_error = exc
            if attempt == 5:
                break
            time.sleep(min(2**attempt, 20) + random.random())
    raise ApiError(f"{operation} 페이지 {page_no} 요청 실패") from last_error


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def read_or_fetch_page(
    source: Source,
    api_key: str,
    start_date: date,
    end_date: date,
    page_no: int,
    page_size: int,
    cache_dir: Path,
    refresh: bool,
    before_request: Callable[[str], None] | None = None,
    after_response: Callable[[str, Mapping[str, str]], None] | None = None,
) -> dict[str, Any]:
    path = cache_dir / source.operation / f"page_{page_no:05d}.json"
    compressed_path = path.with_suffix(path.suffix + ".gz")
    if not refresh:
        try:
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
            elif compressed_path.exists():
                with gzip.open(compressed_path, "rt", encoding="utf-8") as file:
                    payload = json.load(file)
            else:
                payload = None
            if payload is not None:
                api_items(payload)
                return payload
        except (OSError, json.JSONDecodeError, ApiError):
            pass

    payload = request_payload(
        source.base_url,
        source.operation,
        api_key,
        start_date,
        end_date,
        page_no,
        page_size,
        before_request,
        after_response,
    )
    write_json(path, payload)
    return payload


def collect_source(
    source: Source,
    api_key: str,
    start_date: date,
    end_date: date,
    page_size: int,
    workers: int,
    cache_dir: Path,
    refresh: bool,
    before_request: Callable[[str], None] | None = None,
    after_response: Callable[[str, Mapping[str, str]], None] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    first_payload = read_or_fetch_page(
        source,
        api_key,
        start_date,
        end_date,
        1,
        page_size,
        cache_dir,
        refresh,
        before_request,
        after_response,
    )
    first_items, total_count = api_items(first_payload)
    page_count = max(1, math.ceil(total_count / page_size))
    pages: dict[int, list[dict[str, Any]]] = {1: first_items}
    print(f"[{source.name}] 전체 {total_count:,}행, {page_count}페이지")

    def fetch(page_no: int) -> tuple[int, list[dict[str, Any]]]:
        payload = read_or_fetch_page(
            source,
            api_key,
            start_date,
            end_date,
            page_no,
            page_size,
            cache_dir,
            refresh,
            before_request,
            after_response,
        )
        items, _ = api_items(payload)
        return page_no, items

    completed = 1
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fetch, page_no) for page_no in range(2, page_count + 1)]
        for future in as_completed(futures):
            page_no, items = future.result()
            pages[page_no] = items
            completed += 1
            if completed == page_count or completed % 5 == 0:
                print(f"[{source.name}] {completed}/{page_count}페이지")

    all_rows = [row for page_no in sorted(pages) for row in pages[page_no]]
    if len(all_rows) != total_count:
        raise ApiError(
            f"{source.name} 행 수 불일치: API={total_count}, 수집={len(all_rows)}"
        )
    return [row for row in all_rows if source.row_filter(row)], total_count


def fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for name in row:
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fieldnames(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=names, extrasaction="ignore")
        if names:
            writer.writeheader()
            writer.writerows(rows)


def profile_value(row: dict[str, Any], field: str) -> str:
    if field == "sucsfbidMthdFamily":
        value = clean_value(row.get("sucsfbidMthdNm"))
        return value.split("-", 1)[0]
    return clean_value(row.get(field))


def build_profiles(
    collected: dict[str, list[dict[str, Any]]],
    sources: tuple[Source, ...] = SOURCES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    categories: list[dict[str, Any]] = []

    for source in sources:
        rows = collected[source.name]
        summary_fields = fieldnames(rows)
        for field in source.category_fields:
            if field not in summary_fields:
                summary_fields.append(field)

        for field in summary_fields:
            values = [profile_value(row, field) for row in rows]
            counts = Counter(values)
            non_empty = len(values) - counts.get("", 0)
            distinct = len([value for value in counts if value])
            summaries.append(
                {
                    "source": source.name,
                    "field": field,
                    "total_rows": len(values),
                    "non_empty_rows": non_empty,
                    "missing_rows": len(values) - non_empty,
                    "distinct_non_empty_values": distinct,
                }
            )
        for field in source.category_fields:
            values = [profile_value(row, field) for row in rows]
            counts = Counter(values)
            for value, count in sorted(
                counts.items(), key=lambda item: (-item[1], item[0])
            ):
                categories.append(
                    {
                        "source": source.name,
                        "field": field,
                        "value": value,
                        "count": count,
                        "share": round(count / len(values), 6) if values else 0,
                    }
                )
    return summaries, categories


def notice_key(row: dict[str, Any]) -> tuple[str, str] | None:
    number = clean_value(row.get("bidNtceNo"))
    order = clean_value(row.get("bidNtceOrd"))
    if not number:
        return None
    return number, order


def build_join_summary(
    collected: dict[str, list[dict[str, Any]]],
    sources: tuple[Source, ...] = SOURCES,
) -> list[dict[str, Any]]:
    target_keys = {
        key for row in collected["notices"] if (key := notice_key(row)) is not None
    }
    summaries: list[dict[str, Any]] = []
    for source in sources:
        rows = collected[source.name]
        keys = {key for row in rows if (key := notice_key(row)) is not None}
        matched = keys & target_keys
        summaries.append(
            {
                "source": source.name,
                "total_rows": len(rows),
                "unique_notice_keys": len(keys),
                "matched_period_notice_keys": len(matched),
                "period_notice_coverage": round(
                    len(matched) / len(target_keys), 6
                )
                if target_keys
                else 0,
                "notice_keys_outside_period": len(keys - target_keys),
            }
        )
    return summaries


def collect_profile_range(
    *,
    api_key: str,
    start_date: date,
    end_date: date,
    workers: int,
    page_size: int,
    output_dir: Path,
    cache_dir: Path,
    refresh: bool = False,
    before_request: Callable[[str], None] | None = None,
    after_response: Callable[[str, Mapping[str, str]], None] | None = None,
    sources: tuple[Source, ...] = SOURCES,
) -> dict[str, Any]:
    collected: dict[str, list[dict[str, Any]]] = {}
    source_totals: dict[str, dict[str, int]] = {}
    for source in sources:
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
        collected[source.name] = rows
        source_totals[source.name] = {
            "api_rows": api_total,
            "profile_rows": len(rows),
        }
        write_csv(output_dir / f"{source.name}.csv", rows)

    summaries, categories = build_profiles(collected, sources)
    join_summaries = build_join_summary(collected, sources)
    write_csv(output_dir / "field_summary.csv", summaries)
    write_csv(output_dir / "category_values.csv", categories)
    write_csv(output_dir / "join_summary.csv", join_summaries)
    result = {
        "collection_schema_version": 2,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "sources": [source.name for source in sources],
        "source_totals": source_totals,
    }
    write_json(output_dir / "run_summary.json", result)
    return result


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        validate_args(args)
        api_key = load_api_key(Path(".env"))
        range_name = f"{args.start_date:%Y%m%d}_{args.end_date:%Y%m%d}"
        output_dir = args.output_dir or Path("data") / "profile" / range_name
        cache_dir = (
            Path("data")
            / "raw"
            / "api"
            / range_name
            / f"page_size_{args.page_size}"
        )

        collect_profile_range(
            api_key=api_key,
            start_date=args.start_date,
            end_date=args.end_date,
            workers=args.workers,
            page_size=args.page_size,
            output_dir=output_dir,
            cache_dir=cache_dir,
            refresh=args.refresh,
        )
    except (ApiError, OSError) as exc:
        parser.exit(1, f"점검 실패: {exc}\n")

    print(f"점검 완료: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
