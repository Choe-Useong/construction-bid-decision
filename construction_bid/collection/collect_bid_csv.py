from __future__ import annotations

import argparse
import csv
import io
import os
import random
import re
import sys
import time
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from playwright.sync_api import (
    Browser,
    Frame,
    Page,
    Playwright,
    TimeoutError as PlaywrightTimeoutError,
    sync_playwright,
)


REPORT_URL = (
    "https://data.g2b.go.kr/link/AISC001_01/"
    "?reptNm=UI-ADOFAA-011R"
)
REPORT_NAME = "입찰공고 기업별 투찰 및 계약내역"
REPORT_ID_LABEL = "보고서ID"
REPORT_HEADER_START = ("조달방식", "업무구분")
REPORT_REQUIRED_COLUMNS = {
    "입찰공고번호",
    "입찰공고차수",
    "업체사업자등록번호",
    "투찰금액",
    "투찰율",
}
NoticeKey = tuple[str, str, str]


class CollectionError(RuntimeError):
    pass


class AccessLimitedError(CollectionError):
    pass


@dataclass
class AccessMonitor:
    status: int | None = None
    url: str | None = None

    def observe(self, response: Any) -> None:
        if (
            response.status in {403, 429}
            and str(response.url).startswith("https://data.g2b.go.kr/")
        ):
            self.status = int(response.status)
            self.url = str(response.url)

    def raise_if_limited(self) -> None:
        if self.status is not None:
            raise AccessLimitedError(
                f"조달데이터허브가 HTTP {self.status}로 접근을 제한했습니다. "
                f"이번 실행을 중단합니다: {self.url}"
            )


@dataclass
class RequestPacer:
    minimum_seconds: float
    maximum_seconds: float
    has_completed_request: bool = False

    def wait_before_next(self) -> None:
        if not self.has_completed_request or self.maximum_seconds <= 0:
            return
        delay = random.uniform(self.minimum_seconds, self.maximum_seconds)
        print(f"다음 보고서 요청 전 {delay:.1f}초 대기합니다.")
        time.sleep(delay)

    def completed(self) -> None:
        self.has_completed_request = True


@dataclass(frozen=True)
class RangeJob:
    start_date: date
    end_date: date
    output: Path


@dataclass(frozen=True)
class CollectionSummary:
    output: Path
    row_count: int
    column_count: int
    source_row_count: int
    scoped_output: Path | None = None
    target_notice_count: int | None = None
    missing_notice_count: int | None = None


def parse_date(value: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("날짜는 YYYY-MM-DD 형식이어야 합니다.") from exc


def build_parser() -> argparse.ArgumentParser:
    yesterday = date.today() - timedelta(days=1)
    parser = argparse.ArgumentParser(
        description=(
            "조달데이터허브의 공사 업체별 투찰 보고서를 전체 CSV로 수집합니다. "
            "월별 분할 수집과 API 대상 공고 교집합을 지원합니다."
        )
    )
    parser.add_argument("--start-date", type=parse_date, default=yesterday)
    parser.add_argument("--end-date", type=parse_date, default=yesterday)
    parser.add_argument(
        "--monthly",
        action="store_true",
        help="조회기간을 달력 월 경계로 나누어 파일별로 수집합니다.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="단일 기간 출력 경로입니다. 월별 수집에서는 사용할 수 없습니다.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "raw",
        help="기본 원본 CSV 저장 폴더입니다.",
    )
    parser.add_argument(
        "--output-tag",
        help="필터가 다른 수집을 구분할 폴더명입니다. 생략하면 필터에서 만듭니다.",
    )
    parser.add_argument(
        "--winner-only",
        action="store_true",
        help="전체 업체가 아니라 낙찰자로 선택된 업체만 수집합니다.",
    )
    parser.add_argument("--bid-notice-no", help="특정 입찰공고번호만 조회합니다.")
    parser.add_argument("--license-code", help="면허업종 코드입니다. 예: 4994")
    parser.add_argument("--license-name", help="면허업종명입니다.")
    parser.add_argument(
        "--region-prefix",
        action="append",
        default=[],
        help=(
            "제한지역명 접두어입니다. 여러 번 지정할 수 있습니다. "
            "예: 강원특별자치도"
        ),
    )
    parser.add_argument(
        "--region-code",
        action="append",
        default=[],
        help="제한지역 행정코드입니다. 여러 번 지정할 수 있습니다.",
    )
    parser.add_argument(
        "--scope-parquet",
        type=Path,
        help="이 Parquet의 공고키와 일치하는 행을 별도 scoped CSV로 만듭니다.",
    )
    parser.add_argument(
        "--scope-output-dir",
        type=Path,
        default=Path("data") / "processed" / "bid_companies",
        help="API 교집합 CSV 저장 폴더입니다.",
    )
    parser.add_argument(
        "--site-region-prefix",
        help="API 공사현장 지역 접두어입니다. scope-parquet에만 적용합니다.",
    )
    parser.add_argument(
        "--presmpt-price-below",
        type=int,
        help="이 금액 미만의 API 추정가격 공고만 대상으로 삼습니다.",
    )
    parser.add_argument(
        "--eligible-only",
        action="store_true",
        help="API의 is_competitor_model_eligible=true 공고만 대상으로 삼습니다.",
    )
    parser.add_argument(
        "--backfill-missing",
        action="store_true",
        help="지역 제한 일괄 보고서에서 빠진 API 대상 공고를 공고번호별로 보충합니다.",
    )
    parser.add_argument(
        "--max-months",
        type=int,
        default=6,
        help=(
            "한 실행에서 새로 내려받을 최대 월 수입니다. 기본값은 6이며, "
            "0이면 제한하지 않습니다."
        ),
    )
    parser.add_argument(
        "--max-backfills",
        type=int,
        default=20,
        help=(
            "한 실행에서 개별 보충할 최대 공고 수입니다. 기본값은 20이며, "
            "0이면 제한하지 않습니다."
        ),
    )
    parser.add_argument(
        "--delay-min-seconds",
        type=float,
        default=5.0,
        help="연속 보고서 요청 사이 최소 대기시간입니다. 기본값은 5초입니다.",
    )
    parser.add_argument(
        "--delay-max-seconds",
        type=float,
        default=15.0,
        help="연속 보고서 요청 사이 최대 대기시간입니다. 기본값은 15초입니다.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="이미 완성된 출력 파일도 다시 수집합니다.",
    )
    parser.add_argument(
        "--headful",
        action="store_true",
        help="디버깅을 위해 Edge 창을 표시합니다.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=300,
        help="보고서 생성 또는 다운로드를 기다릴 최대 시간입니다.",
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.start_date > args.end_date:
        raise CollectionError("시작일은 종료일보다 늦을 수 없습니다.")
    if not args.monthly and (args.end_date - args.start_date).days > 365:
        raise CollectionError(
            "단일 조회의 최대 기간은 12개월입니다. 긴 기간은 --monthly를 사용하세요."
        )
    if args.monthly and args.output:
        raise CollectionError("--monthly와 --output은 함께 사용할 수 없습니다.")
    if args.monthly and args.bid_notice_no:
        raise CollectionError("특정 공고 조회에는 --monthly를 사용하지 마세요.")
    if bool(args.license_code) != bool(args.license_name):
        raise CollectionError("--license-code와 --license-name은 함께 지정해야 합니다.")
    if args.timeout_seconds < 30:
        raise CollectionError("timeout-seconds는 30 이상이어야 합니다.")
    if args.max_months < 0:
        raise CollectionError("max-months는 0 이상이어야 합니다.")
    if args.max_backfills < 0:
        raise CollectionError("max-backfills는 0 이상이어야 합니다.")
    if args.delay_min_seconds < 0 or args.delay_max_seconds < 0:
        raise CollectionError("요청 대기시간은 0 이상이어야 합니다.")
    if args.delay_min_seconds > args.delay_max_seconds:
        raise CollectionError(
            "delay-min-seconds는 delay-max-seconds보다 클 수 없습니다."
        )
    if args.presmpt_price_below is not None and args.presmpt_price_below <= 0:
        raise CollectionError("presmpt-price-below는 0보다 커야 합니다.")
    scope_options = (
        args.site_region_prefix,
        args.presmpt_price_below,
        args.eligible_only,
        args.backfill_missing,
    )
    if any(scope_options) and not args.scope_parquet:
        raise CollectionError(
            "API 범위 옵션에는 --scope-parquet가 필요합니다."
        )
    if args.scope_parquet and not args.scope_parquet.exists():
        raise CollectionError(f"scope Parquet이 없습니다: {args.scope_parquet}")


def month_ranges(start: date, end: date) -> list[tuple[date, date]]:
    ranges: list[tuple[date, date]] = []
    cursor = start.replace(day=1)
    while cursor <= end:
        last = cursor.replace(day=monthrange(cursor.year, cursor.month)[1])
        ranges.append((max(start, cursor), min(end, last)))
        cursor = last + timedelta(days=1)
    return ranges


def safe_tag(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", value.strip())
    return cleaned.strip("_")


def filter_tag(args: argparse.Namespace) -> str | None:
    if args.output_tag:
        tag = safe_tag(args.output_tag)
        if not tag:
            raise CollectionError("output-tag에 파일명으로 쓸 수 있는 문자가 없습니다.")
        return tag
    parts: list[str] = []
    if args.license_code:
        parts.append(f"license{safe_tag(args.license_code)}")
    if args.region_prefix:
        parts.append("region-" + "-".join(safe_tag(x) for x in args.region_prefix))
    if args.region_code:
        parts.append("region-" + "-".join(safe_tag(x) for x in args.region_code))
    return "_".join(parts) or None


def default_output_path(
    start_date: date,
    end_date: date,
    winner_only: bool,
    bid_notice_no: str | None,
    output_dir: Path = Path("data") / "raw",
    tag: str | None = None,
) -> Path:
    mode = "winners" if winner_only else "all"
    notice_suffix = f"_{bid_notice_no}" if bid_notice_no else ""
    filename = (
        f"bid_companies_{mode}_{start_date:%Y%m%d}_{end_date:%Y%m%d}"
        f"{notice_suffix}.csv"
    )
    root = output_dir / "bid_companies" / tag if tag else output_dir
    return root / filename


def build_jobs(args: argparse.Namespace) -> list[RangeJob]:
    ranges = (
        month_ranges(args.start_date, args.end_date)
        if args.monthly
        else [(args.start_date, args.end_date)]
    )
    tag = filter_tag(args)
    jobs: list[RangeJob] = []
    for start_date, end_date in ranges:
        output = args.output or default_output_path(
            start_date,
            end_date,
            args.winner_only,
            args.bid_notice_no,
            args.output_dir,
            tag,
        )
        jobs.append(RangeJob(start_date, end_date, output))
    return jobs


def wait_for_report_list(
    page: Page,
    timeout_ms: int,
    access_monitor: AccessMonitor | None = None,
) -> None:
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            page.goto(REPORT_URL, wait_until="domcontentloaded", timeout=timeout_ms)
            if access_monitor:
                access_monitor.raise_if_limited()
            page.wait_for_function(
                "needle => document.body.innerText.includes(needle)",
                arg=REPORT_ID_LABEL,
                timeout=timeout_ms,
            )
            return
        except PlaywrightTimeoutError as exc:
            if access_monitor:
                access_monitor.raise_if_limited()
            last_error = exc
            print(f"보고서 목록 재시도 {attempt}/3", file=sys.stderr)
    raise CollectionError("보고서 목록을 불러오지 못했습니다.") from last_error


def open_report_form(
    page: Page,
    timeout_ms: int,
    access_monitor: AccessMonitor | None = None,
) -> Page:
    report_link = page.get_by_text(REPORT_NAME, exact=True).first
    if report_link.count() == 0:
        raise CollectionError("기업별 투찰 보고서 링크를 찾지 못했습니다.")
    try:
        with page.context.expect_page(timeout=timeout_ms) as popup_info:
            report_link.click(timeout=timeout_ms)
        popup = popup_info.value
        popup.wait_for_load_state("domcontentloaded", timeout=timeout_ms)
        if access_monitor:
            access_monitor.raise_if_limited()
        popup.locator("#mf_popupCnts_btnS0001").wait_for(
            state="visible", timeout=timeout_ms
        )
        popup.wait_for_function(
            "() => window.$p?.getComponentById('wq_uuid_161_ibxStrDay')",
            timeout=timeout_ms,
        )
        return popup
    except PlaywrightTimeoutError as exc:
        if access_monitor:
            access_monitor.raise_if_limited()
        raise CollectionError("보고서 조회조건 팝업을 열지 못했습니다.") from exc


def set_popup_grid_row_checked(
    popup: Page,
    row_index: int,
    timeout_ms: int,
) -> None:
    checkbox_id = (
        "G_comPopup_wframe_popupCnts_grdList___checkbox_CHK_"
        f"{row_index}"
    )
    try:
        popup.wait_for_function(
            "id => document.getElementById(id) !== null",
            arg=checkbox_id,
            timeout=min(timeout_ms, 10_000),
        )
    except PlaywrightTimeoutError as exc:
        raise CollectionError(
            f"팝업 목록 {row_index + 1}번째 체크박스를 찾지 못했습니다."
        ) from exc
    popup.evaluate(
        """
        ({id, rowIndex}) => {
          const grid = window.$p.getComponentById(
            'comPopup_wframe_popupCnts_grdList'
          );
          if (!grid.getCellChecked(rowIndex, 0)) {
            document.getElementById(id).click();
          }
        }
        """,
        {"id": checkbox_id, "rowIndex": row_index},
    )
    try:
        popup.wait_for_function(
            """
            rowIndex => {
              const grid = window.$p.getComponentById(
                'comPopup_wframe_popupCnts_grdList'
              );
              return grid && grid.getCellChecked(rowIndex, 0) === true;
            }
            """,
            arg=row_index,
            timeout=min(timeout_ms, 10_000),
        )
    except PlaywrightTimeoutError as exc:
        raise CollectionError(
            f"팝업 목록 {row_index + 1}번째 행을 선택하지 못했습니다."
        ) from exc


def select_license_filter(
    popup: Page,
    code: str,
    name: str,
    timeout_ms: int,
) -> None:
    popup.locator("#mf_popupCnts_comp14_1").click(timeout=timeout_ms)
    popup.locator("#comPopup_wframe_popupCnts_srchDataParam2").wait_for(
        state="visible", timeout=timeout_ms
    )
    matches: list[dict[str, Any]] = []
    for attempt in range(1, 4):
        popup.evaluate(
            """
            name => {
              window.$p.getComponentById(
                'comPopup_wframe_popupCnts_srchDataParam2'
              ).setValue(name);
              window.$p.getComponentById(
                'comPopup_wframe_popupCnts_btnS0001'
              ).trigger('onclick');
            }
            """,
            name,
        )
        try:
            popup.wait_for_function(
                """
                ({code, name}) => {
                  const grid = window.$p.getComponentById(
                    'comPopup_wframe_popupCnts_grdList'
                  );
                  if (!grid) return false;
                  for (let index = 0; index < grid.getRowCount(); index++) {
                    const values = grid.getRowData(index).map(
                      value => String(value).trim()
                    );
                    if (values.includes(code) && values.includes(name)) {
                      return true;
                    }
                  }
                  return false;
                }
                """,
                arg={"code": code, "name": name},
                timeout=min(timeout_ms, 10_000),
            )
        except PlaywrightTimeoutError:
            if attempt < 3:
                print(
                    f"면허업종 검색 재시도 {attempt}/3: {code} / {name}",
                    file=sys.stderr,
                )
                continue
        else:
            break
    rows = popup.evaluate(
        """
        () => {
          const grid = window.$p.getComponentById(
            'comPopup_wframe_popupCnts_grdList'
          );
          return Array.from(
            {length: grid.getRowCount()},
            (_, index) => ({index, row: grid.getRowData(index)})
          );
        }
        """
    )
    matches = [
        item
        for item in rows
        if code in {str(value).strip() for value in item["row"]}
        and name in {str(value).strip() for value in item["row"]}
    ]
    if len(matches) != 1:
        raise CollectionError(
            f"면허업종을 하나로 찾지 못했습니다: {code} / {name} "
            f"(검색결과 {len(matches)}건)"
        )
    index = int(matches[0]["index"])
    set_popup_grid_row_checked(popup, index, timeout_ms)
    popup.locator("#comPopup_wframe_popupCnts_btnClose").click(timeout=timeout_ms)
    try:
        popup.wait_for_function(
            """
            code => String(
              window.$p.getComponentById('mf_popupCnts_comp14_3').getValue()
            ).split('|').includes(code)
            """,
            arg=code,
            timeout=timeout_ms,
        )
    except PlaywrightTimeoutError as exc:
        raise CollectionError(
            f"면허업종 선택값이 화면에 반영되지 않았습니다: {code}"
        ) from exc
    selected = popup.evaluate(
        "window.$p.getComponentById('mf_popupCnts_comp14_3').getValue()"
    )
    if code not in str(selected).split("|"):
        raise CollectionError(f"면허업종 선택값을 확인할 수 없습니다: {selected}")


def select_region_filters(
    popup: Page,
    prefixes: list[str],
    explicit_codes: list[str],
    timeout_ms: int,
) -> list[tuple[str, str]]:
    if not prefixes and not explicit_codes:
        return []
    popup.locator("#mf_popupCnts_comp16_1").click(timeout=timeout_ms)
    popup.locator("#comPopup_wframe_popupCnts_sbxRecordCountPerPage").wait_for(
        state="visible", timeout=timeout_ms
    )
    popup.evaluate(
        """
        () => {
          const count = window.$p.getComponentById(
            'comPopup_wframe_popupCnts_sbxRecordCountPerPage'
          );
          count.setValue('100');
          window.$p.getComponentById(
            'comPopup_wframe_popupCnts_btnRecordCountPerPage'
          ).trigger('onclick');
        }
        """
    )
    try:
        popup.wait_for_function(
            """
            () => {
              const grid = window.$p.getComponentById(
                'comPopup_wframe_popupCnts_grdList'
              );
              return grid && grid.getRowCount() > 0;
            }
            """,
            timeout=min(timeout_ms, 10_000),
        )
        popup.wait_for_function(
            """
            () => document.querySelectorAll(
              "[id^='comPopup_wframe_popupCnts_pgList_page_']"
            ).length > 0
            """,
            timeout=min(timeout_ms, 10_000),
        )
    except PlaywrightTimeoutError as exc:
        raise CollectionError("제한지역 목록을 불러오지 못했습니다.") from exc
    page_ids = popup.locator(
        "[id^='comPopup_wframe_popupCnts_pgList_page_']"
    ).evaluate_all("elements => elements.map(element => element.id)")
    if not page_ids:
        page_ids = ["comPopup_wframe_popupCnts_pgList_page_1"]

    wanted_codes = {str(code).strip() for code in explicit_codes}
    selected: dict[str, str] = {}
    previous_first_row: list[Any] | None = None
    for page_number, page_id in enumerate(page_ids, 1):
        page_link = popup.locator(f"#{page_id}")
        if page_link.count():
            page_link.click(timeout=timeout_ms)
            if previous_first_row is not None:
                try:
                    popup.wait_for_function(
                        """
                        previous => {
                          const grid = window.$p.getComponentById(
                            'comPopup_wframe_popupCnts_grdList'
                          );
                          return grid && grid.getRowCount() > 0 &&
                            JSON.stringify(grid.getRowData(0)) !==
                              JSON.stringify(previous);
                        }
                        """,
                        arg=previous_first_row,
                        timeout=min(timeout_ms, 10_000),
                    )
                except PlaywrightTimeoutError as exc:
                    raise CollectionError(
                        f"제한지역 목록 {page_number}페이지가 갱신되지 않았습니다."
                    ) from exc
            else:
                popup.wait_for_function(
                    """
                    () => {
                      const grid = window.$p.getComponentById(
                        'comPopup_wframe_popupCnts_grdList'
                      );
                      return grid && grid.getRowCount() > 0;
                    }
                    """,
                    timeout=min(timeout_ms, 10_000),
                )
        rows = popup.evaluate(
            """
            () => {
              const grid = window.$p.getComponentById(
                'comPopup_wframe_popupCnts_grdList'
              );
              return Array.from(
                {length: grid.getRowCount()},
                (_, index) => ({index, row: grid.getRowData(index)})
              );
            }
            """
        )
        previous_first_row = rows[0]["row"] if rows else None
        for item in rows:
            values = [str(value).strip() for value in item["row"]]
            code = next(
                (value for value in values if re.fullmatch(r"\d{5}", value)),
                "",
            )
            name = next(
                (
                    value
                    for value in values
                    if value and not value.isdigit() and value != code
                ),
                "",
            )
            prefix_match = any(name.startswith(prefix) for prefix in prefixes)
            if not code or not (prefix_match or code in wanted_codes):
                continue
            index = int(item["index"])
            set_popup_grid_row_checked(popup, index, timeout_ms)
            selected[code] = name

    missing_codes = wanted_codes - set(selected)
    if missing_codes:
        raise CollectionError(
            "제한지역 코드를 찾지 못했습니다: " + ", ".join(sorted(missing_codes))
        )
    for prefix in prefixes:
        if not any(name.startswith(prefix) for name in selected.values()):
            raise CollectionError(f"제한지역 접두어를 찾지 못했습니다: {prefix}")
    popup.locator("#comPopup_wframe_popupCnts_btnClose").click(timeout=timeout_ms)
    expected_codes = sorted(selected)
    try:
        popup.wait_for_function(
            """
            expected => {
              const actual = String(
                window.$p.getComponentById('mf_popupCnts_comp16_3').getValue()
              ).split('|').filter(Boolean).sort();
              return JSON.stringify(actual) === JSON.stringify(expected);
            }
            """,
            arg=expected_codes,
            timeout=timeout_ms,
        )
    except PlaywrightTimeoutError as exc:
        raise CollectionError(
            "제한지역 선택값이 화면에 반영되지 않았습니다: "
            + ", ".join(expected_codes)
        ) from exc
    selected_value = str(
        popup.evaluate(
            "window.$p.getComponentById('mf_popupCnts_comp16_3').getValue()"
        )
    )
    selected_codes = {value for value in selected_value.split("|") if value}
    if selected_codes != set(selected):
        raise CollectionError(
            "제한지역 선택값이 화면과 다릅니다: "
            f"기대={sorted(selected)}, 화면={sorted(selected_codes)}"
        )
    return sorted(selected.items())


def set_report_conditions(
    popup: Page,
    start_date: date,
    end_date: date,
    winner_only: bool,
    bid_notice_no: str | None,
    timeout_ms: int,
    license_code: str | None = None,
    license_name: str | None = None,
    region_prefixes: list[str] | None = None,
    region_codes: list[str] | None = None,
) -> list[tuple[str, str]]:
    popup.evaluate(
        """
        ({startDate, endDate}) => {
          window.$p.getComponentById('wq_uuid_161_ibxStrDay').setValue(startDate);
          window.$p.getComponentById('wq_uuid_161_ibxEndDay').setValue(endDate);
        }
        """,
        {
            "startDate": start_date.strftime("%Y%m%d"),
            "endDate": end_date.strftime("%Y%m%d"),
        },
    )
    radio_id = (
        "#mf_popupCnts_comp5_input_0"
        if winner_only
        else "#mf_popupCnts_comp5_input_1"
    )
    popup.locator(radio_id).check(timeout=timeout_ms)
    popup.locator("#mf_popupCnts_comp7").click(timeout=timeout_ms)
    popup.locator("#mf_popupCnts_comp7_itemTable_4_checkbox").check(
        timeout=timeout_ms
    )
    popup.locator("#mf_popupCnts_comp7").press("Escape")
    if bid_notice_no:
        popup.locator("#mf_popupCnts_comp8").fill(
            bid_notice_no, timeout=timeout_ms
        )
    if license_code and license_name:
        select_license_filter(
            popup, license_code, license_name, timeout_ms
        )
    return select_region_filters(
        popup,
        region_prefixes or [],
        region_codes or [],
        timeout_ms,
    )


def find_result_frame(popup: Page) -> Frame | None:
    for frame in popup.frames:
        if frame.name == "mstrFrame" and "mstrWeb" in frame.url:
            return frame
    return None


def wait_for_result(
    popup: Page,
    timeout_seconds: int,
    access_monitor: AccessMonitor | None = None,
) -> str:
    deadline = time.monotonic() + timeout_seconds
    last_text = ""
    while time.monotonic() < deadline:
        if access_monitor:
            access_monitor.raise_if_limited()
        frame = find_result_frame(popup)
        if frame is not None:
            try:
                last_text = frame.locator("body").inner_text(timeout=10_000)
            except PlaywrightTimeoutError:
                last_text = ""
            if "데이터 행:" in last_text:
                return last_text
            if "조회조건에 해당하는 데이터가 없습니다" in last_text:
                return last_text
        popup_text = popup.locator("body").inner_text(timeout=10_000)
        limited_markers = (
            "비정상적인 접근",
            "접근이 제한",
            "요청이 너무 많",
            "CAPTCHA",
        )
        if any(marker in popup_text for marker in limited_markers):
            raise AccessLimitedError(
                "조달데이터허브 접근제한 화면을 감지해 이번 실행을 중단합니다."
            )
        if "안내 메시지" in popup_text:
            message = popup_text.split("안내 메시지", 1)[-1].strip()
            raise CollectionError(f"조달데이터허브 검증 오류: {message}")
        popup.wait_for_timeout(2_000)
    detail = last_text[-500:].strip()
    raise CollectionError(
        f"{timeout_seconds}초 안에 보고서가 생성되지 않았습니다. {detail}"
    )


def parse_report_total(report_text: str) -> int:
    if "조회조건에 해당하는 데이터가 없습니다" in report_text:
        return 0
    match = re.search(
        r"데이터\s*행:\s*[0-9,]+\s*-\s*[0-9,]+\s*/\s*([0-9,]+)",
        report_text,
    )
    if match is None:
        raise CollectionError("보고서에서 전체 데이터 행 수를 찾지 못했습니다.")
    return int(match.group(1).replace(",", ""))


def decode_export(raw: bytes) -> str:
    encodings = (
        ("utf-16", raw.startswith((b"\xff\xfe", b"\xfe\xff"))),
        ("utf-8-sig", True),
        ("cp949", True),
    )
    for encoding, enabled in encodings:
        if not enabled:
            continue
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise CollectionError("내보낸 CSV의 문자 인코딩을 해석하지 못했습니다.")


def parse_exported_csv(raw: bytes) -> tuple[list[str], list[list[str]]]:
    text = decode_export(raw)
    parsed = list(csv.reader(io.StringIO(text), delimiter="\t"))
    header_index = next(
        (
            index
            for index, row in enumerate(parsed)
            if tuple(cell.strip() for cell in row[:2]) == REPORT_HEADER_START
            and REPORT_REQUIRED_COLUMNS.issubset(
                {cell.replace("\xa0", " ").strip() for cell in row}
            )
        ),
        None,
    )
    if header_index is None:
        raise CollectionError("내보낸 CSV에서 컬럼 헤더를 찾지 못했습니다.")
    header = [cell.replace("\xa0", " ").strip() for cell in parsed[header_index]]
    rows: list[list[str]] = []
    malformed: list[tuple[int, int]] = []
    for line_number, source_row in enumerate(
        parsed[header_index + 1 :], header_index + 2
    ):
        if not source_row or not any(cell.strip() for cell in source_row):
            continue
        row = [cell.replace("\xa0", " ").strip() for cell in source_row]
        if row == header:
            continue
        if len(row) == len(header):
            rows.append(row)
        else:
            malformed.append((line_number, len(row)))
    if malformed:
        raise CollectionError(
            "내보낸 CSV에 컬럼 수가 다른 행이 있습니다: "
            f"첫 행={malformed[0][0]}, 컬럼={malformed[0][1]}, 기대={len(header)}"
        )
    return header, rows


def export_full_report(
    popup: Page,
    report_text: str,
    timeout_seconds: int,
    access_monitor: AccessMonitor | None = None,
) -> tuple[list[str], list[list[str]]]:
    expected_rows = parse_report_total(report_text)
    if expected_rows == 0:
        return [], []
    timeout_ms = timeout_seconds * 1_000
    try:
        with popup.context.expect_page(timeout=min(timeout_ms, 30_000)) as page_info:
            popup.locator("#mf_popupCnts_btnCsvDown").click(
                force=True, timeout=min(timeout_ms, 30_000)
            )
        export_page = page_info.value
        export_page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)
        if access_monitor:
            access_monitor.raise_if_limited()
        submit = export_page.locator('input[id="3131"]')
        submit.wait_for(state="visible", timeout=min(timeout_ms, 30_000))
        export_page.locator("#exportSection").select_option("1")
        export_page.locator("#exportFormatGrids_csvIServer").check()
        with export_page.expect_download(timeout=timeout_ms) as download_info:
            submit.click(timeout=min(timeout_ms, 30_000))
        download = download_info.value
        if access_monitor:
            access_monitor.raise_if_limited()
        failure = download.failure()
        if failure:
            raise CollectionError(f"전체 CSV 다운로드 실패: {failure}")
        raw = Path(download.path()).read_bytes()
        export_page.close()
    except PlaywrightTimeoutError as exc:
        raise CollectionError("전체 CSV 내보내기가 제한시간 안에 끝나지 않았습니다.") from exc
    header, rows = parse_exported_csv(raw)
    if len(rows) != expected_rows:
        raise CollectionError(
            "전체 CSV 행 수가 보고서와 다릅니다: "
            f"보고서={expected_rows:,}, CSV={len(rows):,}"
        )
    return header, rows


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            if header:
                writer.writerow(header)
            writer.writerows(rows)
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


def read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        rows = [row for row in reader if row]
    if header and not REPORT_REQUIRED_COLUMNS.issubset(set(header)):
        raise CollectionError(f"기존 CSV의 필수 컬럼이 부족합니다: {path}")
    return header, rows


def launch_browser(playwright: Playwright, headful: bool) -> Browser:
    try:
        return playwright.chromium.launch(channel="msedge", headless=not headful)
    except Exception as exc:
        raise CollectionError("Microsoft Edge를 실행하지 못했습니다.") from exc


def collect_report(
    page: Page,
    args: argparse.Namespace,
    start_date: date,
    end_date: date,
    bid_notice_no: str | None,
    include_region_filter: bool,
    access_monitor: AccessMonitor | None = None,
    pacer: RequestPacer | None = None,
) -> tuple[list[str], list[list[str]], list[tuple[str, str]]]:
    timeout_ms = min(args.timeout_seconds * 1_000, 90_000)
    if pacer:
        pacer.wait_before_next()
    if access_monitor:
        access_monitor.raise_if_limited()
    popup = open_report_form(page, timeout_ms, access_monitor)
    try:
        selected_regions = set_report_conditions(
            popup=popup,
            start_date=start_date,
            end_date=end_date,
            winner_only=args.winner_only,
            bid_notice_no=bid_notice_no,
            timeout_ms=min(timeout_ms, 30_000),
            license_code=args.license_code,
            license_name=args.license_name,
            region_prefixes=args.region_prefix if include_region_filter else [],
            region_codes=args.region_code if include_region_filter else [],
        )
        popup.locator("#mf_popupCnts_btnS0001").click(
            timeout=min(timeout_ms, 30_000)
        )
        report_text = wait_for_result(
            popup, args.timeout_seconds, access_monitor
        )
        header, rows = export_full_report(
            popup, report_text, args.timeout_seconds, access_monitor
        )
        if pacer:
            pacer.completed()
        return header, rows, selected_regions
    finally:
        popup.close()


def escaped_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def load_scope_keys(
    args: argparse.Namespace,
    start_date: date,
    end_date: date,
) -> set[NoticeKey]:
    if args.scope_parquet is None:
        return set()
    try:
        import duckdb
    except ImportError as exc:
        raise CollectionError("scope Parquet 처리에는 duckdb가 필요합니다.") from exc

    connection = duckdb.connect()
    try:
        path = escaped_path(args.scope_parquet)
        description = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{path}')"
        ).fetchall()
        columns = {str(row[0]) for row in description}
        required = {"bidNtceNo", "bidNtceOrd", "bidClsfcNo"}
        missing = required - columns
        if missing:
            raise CollectionError(
                "scope Parquet의 공고키 컬럼이 부족합니다: "
                + ", ".join(sorted(missing))
            )

        conditions: list[str] = []
        parameters: list[Any] = []
        if "bidNtceDt" in columns:
            conditions.append("try_cast(bidNtceDt AS TIMESTAMP) >= ?")
            parameters.append(datetime.combine(start_date, datetime.min.time()))
            conditions.append("try_cast(bidNtceDt AS TIMESTAMP) < ?")
            parameters.append(
                datetime.combine(end_date + timedelta(days=1), datetime.min.time())
            )
        if args.license_code:
            if "license_list" not in columns:
                raise CollectionError(
                    "scope Parquet에 license_list 컬럼이 없습니다."
                )
            conditions.append(
                "strpos(coalesce(cast(license_list AS VARCHAR), ''), ?) > 0"
            )
            parameters.append(args.license_code)
        if args.site_region_prefix:
            if "cnstrtsiteRgnNm" not in columns:
                raise CollectionError(
                    "scope Parquet에 cnstrtsiteRgnNm 컬럼이 없습니다."
                )
            conditions.append(
                "starts_with(coalesce(cast(cnstrtsiteRgnNm AS VARCHAR), ''), ?)"
            )
            parameters.append(args.site_region_prefix)
        if args.presmpt_price_below is not None:
            if "presmptPrce" not in columns:
                raise CollectionError(
                    "scope Parquet에 presmptPrce 컬럼이 없습니다."
                )
            conditions.append("try_cast(presmptPrce AS DOUBLE) < ?")
            parameters.append(args.presmpt_price_below)
        if args.eligible_only:
            if "is_competitor_model_eligible" not in columns:
                raise CollectionError(
                    "scope Parquet에 is_competitor_model_eligible 컬럼이 없습니다."
                )
            conditions.append(
                "coalesce(try_cast(is_competitor_model_eligible AS BOOLEAN), false)"
            )
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        result = connection.execute(
            "SELECT DISTINCT cast(bidNtceNo AS VARCHAR), "
            "cast(bidNtceOrd AS VARCHAR), "
            "cast(bidClsfcNo AS VARCHAR) "
            f"FROM read_parquet('{path}'){where}",
            parameters,
        ).fetchall()
    finally:
        connection.close()
    return {
        (str(number).strip(), str(order).strip(), str(classification).strip())
        for number, order, classification in result
    }


def report_key_indexes(header: list[str]) -> tuple[int, int, int]:
    try:
        return (
            header.index("입찰공고번호"),
            header.index("입찰공고차수"),
            header.index("입찰분류번호"),
        )
    except ValueError as exc:
        raise CollectionError(
            "CSV에서 공고번호/차수/분류번호 컬럼을 찾지 못했습니다."
        ) from exc


def filter_rows_by_keys(
    header: list[str],
    rows: list[list[str]],
    keys: set[NoticeKey],
) -> tuple[list[list[str]], set[NoticeKey]]:
    if not header:
        return [], set()
    number_index, order_index, classification_index = report_key_indexes(header)
    matched_rows: list[list[str]] = []
    matched_keys: set[NoticeKey] = set()
    for row in rows:
        key = (
            row[number_index].strip(),
            row[order_index].strip(),
            row[classification_index].strip(),
        )
        if key in keys:
            matched_rows.append(row)
            matched_keys.add(key)
    return matched_rows, matched_keys


def deduplicate_rows(rows: list[list[str]]) -> list[list[str]]:
    result: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for row in rows:
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def scoped_output_path(args: argparse.Namespace, job: RangeJob) -> Path:
    tag = filter_tag(args)
    root = args.scope_output_dir / tag if tag else args.scope_output_dir
    return root / f"{job.output.stem}_scoped.csv"


def exact_notice_cache_path(
    args: argparse.Namespace,
    start_date: date,
    end_date: date,
    notice_number: str,
) -> Path:
    return default_output_path(
        start_date,
        end_date,
        args.winner_only,
        notice_number,
        args.output_dir / "bid_companies" / "by_notice",
    )


def backfill_missing_notices(
    page: Page,
    args: argparse.Namespace,
    job: RangeJob,
    header: list[str],
    missing_keys: set[NoticeKey],
    access_monitor: AccessMonitor,
    pacer: RequestPacer,
    backfill_counter: list[int],
) -> tuple[list[list[str]], set[NoticeKey]]:
    added_rows: list[list[str]] = []
    matched: set[NoticeKey] = set()
    notices = sorted({number for number, _, _ in missing_keys})
    for index, notice_number in enumerate(notices, 1):
        cache = exact_notice_cache_path(
            args, job.start_date, job.end_date, notice_number
        )
        if cache.exists() and not args.overwrite:
            exact_header, exact_rows = read_csv(cache)
        else:
            if (
                args.max_backfills
                and backfill_counter[0] >= args.max_backfills
            ):
                print(
                    f"  개별 보충 상한 {args.max_backfills}건에 도달해 "
                    "남은 공고는 다음 실행으로 넘깁니다."
                )
                break
            backfill_counter[0] += 1
            print(f"  [누락 보충 {index}/{len(notices)}] {notice_number}")
            exact_header, exact_rows, _ = collect_report(
                page,
                args,
                job.start_date,
                job.end_date,
                notice_number,
                include_region_filter=False,
                access_monitor=access_monitor,
                pacer=pacer,
            )
            write_csv(cache, exact_header, exact_rows)
        if not exact_header:
            continue
        if exact_header != header:
            raise CollectionError(
                f"누락 공고 CSV의 컬럼이 월 파일과 다릅니다: {notice_number}"
            )
        current_rows, current_keys = filter_rows_by_keys(
            exact_header, exact_rows, missing_keys
        )
        added_rows.extend(current_rows)
        matched.update(current_keys)
    return added_rows, matched


def collect(args: argparse.Namespace) -> list[CollectionSummary]:
    jobs = build_jobs(args)
    summaries: list[CollectionSummary] = []
    new_months = 0
    backfill_counter = [0]
    pacer = RequestPacer(
        minimum_seconds=args.delay_min_seconds,
        maximum_seconds=args.delay_max_seconds,
    )
    with sync_playwright() as playwright:
        browser = launch_browser(playwright, args.headful)
        try:
            context = browser.new_context(locale="ko-KR", accept_downloads=True)
            access_monitor = AccessMonitor()
            context.on("response", access_monitor.observe)
            page = context.new_page()
            wait_for_report_list(
                page,
                min(args.timeout_seconds * 1_000, 90_000),
                access_monitor,
            )
            for job_index, job in enumerate(jobs, 1):
                label = f"{job.start_date:%Y%m%d}_{job.end_date:%Y%m%d}"
                if job.output.exists() and not args.overwrite:
                    print(f"[{label}] 완료 파일이 있어 건너뜁니다: {job.output}")
                    header, rows = read_csv(job.output)
                    selected_regions: list[tuple[str, str]] = []
                else:
                    if (
                        args.monthly
                        and args.max_months
                        and new_months >= args.max_months
                    ):
                        print(
                            f"신규 월 수집 상한 {args.max_months}개월에 도달했습니다. "
                            "같은 명령으로 다음 월부터 이어집니다."
                        )
                        break
                    print(f"[{label}] 전체 CSV 수집 시작 ({job_index}/{len(jobs)})")
                    header, rows, selected_regions = collect_report(
                        page,
                        args,
                        job.start_date,
                        job.end_date,
                        args.bid_notice_no,
                        include_region_filter=True,
                        access_monitor=access_monitor,
                        pacer=pacer,
                    )
                    new_months += 1
                    write_csv(job.output, header, rows)
                    if selected_regions:
                        print(
                            f"[{label}] 제한지역 {len(selected_regions)}개 선택: "
                            + ", ".join(code for code, _ in selected_regions)
                        )
                    print(f"[{label}] 원본 {len(rows):,}행 저장: {job.output}")

                scoped_path: Path | None = None
                target_count: int | None = None
                missing_count: int | None = None
                output_rows = rows
                if args.scope_parquet:
                    target_keys = load_scope_keys(
                        args, job.start_date, job.end_date
                    )
                    target_count = len(target_keys)
                    output_rows, matched_keys = filter_rows_by_keys(
                        header, rows, target_keys
                    )
                    missing_keys = target_keys - matched_keys
                    if args.backfill_missing and missing_keys:
                        added_rows, added_keys = backfill_missing_notices(
                            page,
                            args,
                            job,
                            header,
                            missing_keys,
                            access_monitor,
                            pacer,
                            backfill_counter,
                        )
                        output_rows = deduplicate_rows(output_rows + added_rows)
                        matched_keys.update(added_keys)
                        missing_keys = target_keys - matched_keys
                    missing_count = len(missing_keys)
                    scoped_path = scoped_output_path(args, job)
                    write_csv(scoped_path, header, output_rows)
                    print(
                        f"[{label}] API 대상 {target_count:,}공고 중 "
                        f"{len(matched_keys):,}공고, {len(output_rows):,}행 저장; "
                        f"미수집 {missing_count:,}공고: {scoped_path}"
                    )
                summaries.append(
                    CollectionSummary(
                        output=job.output.resolve(),
                        row_count=len(output_rows),
                        column_count=len(header),
                        source_row_count=len(rows),
                        scoped_output=scoped_path.resolve() if scoped_path else None,
                        target_notice_count=target_count,
                        missing_notice_count=missing_count,
                    )
                )
        finally:
            browser.close()
    return summaries


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        validate_args(args)
        summaries = collect(args)
    except (CollectionError, OSError) as exc:
        print(f"수집 실패: {exc}", file=sys.stderr)
        return 1
    print(f"수집 완료: {len(summaries)}개 기간")
    print(f"원본 총 행: {sum(item.source_row_count for item in summaries):,}")
    if args.scope_parquet:
        print(f"API 교집합 총 행: {sum(item.row_count for item in summaries):,}")
        print(
            "남은 미수집 공고: "
            f"{sum(item.missing_notice_count or 0 for item in summaries):,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
