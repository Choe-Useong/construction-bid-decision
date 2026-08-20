from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable


NOTICE_KEY_FIELDS = ("bidNtceNo", "bidNtceOrd")
OPENING_KEY_FIELDS = (*NOTICE_KEY_FIELDS, "bidClsfcNo", "rbidNo")
EXACT_REPORT_PATTERN = re.compile(
    r"^bid_companies_all_\d{8}_\d{8}_(.+)\.csv$"
)


class DatasetError(RuntimeError):
    pass


def previous_month_range() -> str:
    first_this_month = date.today().replace(day=1)
    end = first_this_month - timedelta(days=1)
    return f"{end.replace(day=1):%Y%m%d}_{end:%Y%m%d}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="수집한 나라장터 API CSV를 결합하고 투찰 보고서 큐를 만듭니다."
    )
    parser.add_argument(
        "--range",
        dest="range_name",
        default=previous_month_range(),
        help="입력 데이터 기간 이름입니다. 기본 형식은 YYYYMMDD_YYYYMMDD입니다.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="생략하면 data/profile/<range>를 사용합니다.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="생략하면 data/processed/<range>를 사용합니다.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("data") / "raw",
        help="이미 수집한 업체별 투찰 CSV가 있는 폴더입니다.",
    )
    parser.add_argument(
        "--include-reserve-prices",
        action="store_true",
        help="기본 핵심 데이터셋에서 제외된 15개 예비가격을 개찰 마스터에 포함합니다.",
    )
    return parser


def clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\u00a0", " ").strip()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise DatasetError(f"입력 파일이 없습니다: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return [dict(row) for row in csv.DictReader(file)]


def ordered_fieldnames(rows: Iterable[dict[str, Any]]) -> list[str]:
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
    fields = ordered_fieldnames(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def key_of(row: dict[str, Any], fields: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(clean(row.get(field)) for field in fields)


def unique_index(
    rows: list[dict[str, str]],
    fields: tuple[str, ...],
    source_name: str,
) -> dict[tuple[str, ...], dict[str, str]]:
    index: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        key = key_of(row, fields)
        if not key[0]:
            raise DatasetError(f"{source_name}에 공고번호가 없는 행이 있습니다.")
        if key in index:
            raise DatasetError(f"{source_name}에 중복 키가 있습니다: {key}")
        index[key] = row
    return index


def prefixed_values(
    row: dict[str, Any] | None,
    prefix: str,
    excluded: set[str],
) -> dict[str, str]:
    if row is None:
        return {}
    return {
        f"{prefix}{field}": clean(value)
        for field, value in row.items()
        if field not in excluded
    }


def aggregate_text(rows: list[dict[str, str]], field: str) -> str:
    values = sorted({clean(row.get(field)) for row in rows if clean(row.get(field))})
    return " | ".join(values)


def build_notice_master(
    notices: list[dict[str, str]],
    licenses: list[dict[str, str]],
    basis_amounts: list[dict[str, str]],
    a_values: list[dict[str, str]],
) -> list[dict[str, Any]]:
    notice_index = unique_index(notices, NOTICE_KEY_FIELDS, "notices")
    basis_index = unique_index(basis_amounts, NOTICE_KEY_FIELDS, "basis_amounts")
    a_index = unique_index(a_values, NOTICE_KEY_FIELDS, "a_values")
    licenses_by_key: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in licenses:
        licenses_by_key[key_of(row, NOTICE_KEY_FIELDS)].append(row)

    result: list[dict[str, Any]] = []
    excluded = set(NOTICE_KEY_FIELDS)
    for key, notice in notice_index.items():
        basis = basis_index.get(key)
        a_value = a_index.get(key)
        license_rows = licenses_by_key.get(key, [])
        merged: dict[str, Any] = dict(zip(NOTICE_KEY_FIELDS, key))
        merged.update(prefixed_values(notice, "notice_", excluded))
        merged["has_basis_amount"] = "Y" if basis else "N"
        merged.update(prefixed_values(basis, "basis_", excluded))
        merged["has_a_values"] = "Y" if a_value else "N"
        merged.update(prefixed_values(a_value, "a_", excluded))
        merged["license_limit_count"] = len(license_rows)
        merged["license_names"] = aggregate_text(license_rows, "lcnsLmtNm")
        merged["permitted_industries"] = aggregate_text(
            license_rows, "permsnIndstrytyList"
        )
        merged["industry_main_fields"] = aggregate_text(
            license_rows, "indstrytyMfrcFldList"
        )
        result.append(merged)
    return result


def reserve_sort_key(row: dict[str, str]) -> tuple[int, str]:
    serial = clean(row.get("compnoRsrvtnPrceSno"))
    try:
        return int(serial), serial
    except ValueError:
        return 999, serial


def first_value(rows: list[dict[str, str]], field: str) -> str:
    return next((clean(row.get(field)) for row in rows if clean(row.get(field))), "")


def reserve_values(rows: list[dict[str, str]]) -> tuple[str, str]:
    ordered = sorted(rows, key=reserve_sort_key)
    all_prices = [clean(row.get("bsisPlnprc")) for row in ordered]
    drawn_prices = [
        clean(row.get("bsisPlnprc"))
        for row in ordered
        if clean(row.get("drwtYn")) == "Y"
    ]
    return (
        json.dumps(all_prices, ensure_ascii=False),
        json.dumps(drawn_prices, ensure_ascii=False),
    )


def build_opening_master(
    notice_master: list[dict[str, Any]],
    opening_results: list[dict[str, str]],
    reserve_prices: list[dict[str, str]],
    include_reserve_details: bool = True,
) -> list[dict[str, Any]]:
    notice_index = unique_index(notice_master, NOTICE_KEY_FIELDS, "notice_master")
    unique_index(opening_results, OPENING_KEY_FIELDS, "opening_results")
    reserves_by_key: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    if include_reserve_details:
        for row in reserve_prices:
            reserves_by_key[key_of(row, OPENING_KEY_FIELDS)].append(row)

    result: list[dict[str, Any]] = []
    excluded = set(OPENING_KEY_FIELDS)
    for opening in opening_results:
        opening_key = key_of(opening, OPENING_KEY_FIELDS)
        notice_key = opening_key[:2]
        notice = notice_index.get(notice_key)
        reserves = reserves_by_key.get(opening_key, [])

        merged: dict[str, Any] = dict(zip(OPENING_KEY_FIELDS, opening_key))
        merged.update(prefixed_values(opening, "opening_", excluded))
        merged["has_period_notice"] = "Y" if notice else "N"
        if notice:
            merged.update(
                {field: value for field, value in notice.items() if field not in NOTICE_KEY_FIELDS}
            )
        if include_reserve_details:
            prices_json, drawn_json = reserve_values(reserves)
            merged["has_reserve_prices"] = "Y" if reserves else "N"
            merged["reserve_row_count"] = len(reserves)
            merged["reserve_drawn_count"] = sum(
                clean(row.get("drwtYn")) == "Y" for row in reserves
            )
            merged["planned_price"] = first_value(reserves, "plnprc")
            merged["reserve_base_amount"] = first_value(reserves, "bssamt")
            merged["reserve_prices_json"] = prices_json
            merged["drawn_reserve_prices_json"] = drawn_json
        result.append(merged)
    return result


def parse_int(value: Any) -> int:
    text = clean(value).replace(",", "")
    try:
        return int(text)
    except ValueError:
        return 0


def report_date(value: Any) -> str:
    digits = re.sub(r"[^0-9]", "", clean(value))
    if len(digits) < 8:
        return ""
    return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"


def collected_report_notices(report_dir: Path) -> set[str]:
    if not report_dir.exists():
        return set()
    collected: set[str] = set()
    for path in report_dir.glob("bid_companies_all_*.csv"):
        match = EXACT_REPORT_PATTERN.match(path.name)
        if match:
            collected.add(match.group(1))
    return collected


def build_report_queue(
    opening_master: list[dict[str, Any]],
    report_dir: Path,
) -> list[dict[str, Any]]:
    eligible = [
        row
        for row in opening_master
        if clean(row.get("opening_progrsDivCdNm")) == "개찰완료"
        and clean(row.get("has_period_notice")) == "Y"
    ]
    by_notice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_notice[clean(row.get("bidNtceNo"))].append(row)

    collected = collected_report_notices(report_dir)
    queue: list[dict[str, Any]] = []
    for number, rows in by_notice.items():
        notice_dates = sorted(
            {
                report_date(row.get("notice_bidNtceDt"))
                for row in rows
                if report_date(row.get("notice_bidNtceDt"))
            }
        )
        participant_counts = [
            parse_int(row.get("opening_prtcptCnum")) for row in rows
        ]
        full_keys = [
            {
                "bidNtceOrd": clean(row.get("bidNtceOrd")),
                "bidClsfcNo": clean(row.get("bidClsfcNo")),
                "rbidNo": clean(row.get("rbidNo")),
            }
            for row in rows
        ]
        queue.append(
            {
                "queue_status": "collected" if number in collected else "pending",
                "bidNtceNo": number,
                "report_start_date": notice_dates[0] if notice_dates else "",
                "report_end_date": notice_dates[-1] if notice_dates else "",
                "opening_record_count": len(rows),
                "participant_count_max": max(participant_counts, default=0),
                "participant_count_sum": sum(participant_counts),
                "reserve_record_count": sum(
                    clean(row.get("has_reserve_prices")) == "Y" for row in rows
                ),
                "has_basis_amount": clean(rows[0].get("has_basis_amount")),
                "has_a_values": clean(rows[0].get("has_a_values")),
                "opening_keys_json": json.dumps(full_keys, ensure_ascii=False),
            }
        )
    return sorted(queue, key=lambda row: (row["report_start_date"], row["bidNtceNo"]))


def build_dataset_range(
    *,
    range_name: str,
    input_dir: Path,
    output_dir: Path,
    report_dir: Path,
    include_reserve_prices: bool = False,
) -> dict[str, Any]:
    notices = read_csv(input_dir / "notices.csv")
    licenses = read_csv(input_dir / "license_limits.csv")
    basis_amounts = read_csv(input_dir / "basis_amounts.csv")
    a_values = read_csv(input_dir / "a_values.csv")
    opening_results = read_csv(input_dir / "opening_results.csv")
    reserve_prices = (
        read_csv(input_dir / "reserve_prices.csv")
        if include_reserve_prices
        else []
    )

    notice_master = build_notice_master(notices, licenses, basis_amounts, a_values)
    opening_master = build_opening_master(
        notice_master,
        opening_results,
        reserve_prices,
        include_reserve_details=include_reserve_prices,
    )
    report_queue = build_report_queue(opening_master, report_dir)

    write_csv(output_dir / "notice_master.csv", notice_master)
    write_csv(output_dir / "opening_master.csv", opening_master)
    write_csv(output_dir / "report_queue.csv", report_queue)
    summary = {
        "dataset_schema_version": 2,
        "range": range_name,
        "reserve_prices_included": include_reserve_prices,
        "notice_master_rows": len(notice_master),
        "opening_master_rows": len(opening_master),
        "opening_rows_with_period_notice": sum(
            row["has_period_notice"] == "Y" for row in opening_master
        ),
        "opening_rows_with_reserve_prices": sum(
            clean(row.get("has_reserve_prices")) == "Y" for row in opening_master
        ),
        "report_queue_rows": len(report_queue),
        "report_queue_pending": sum(
            row["queue_status"] == "pending" for row in report_queue
        ),
        "report_queue_collected": sum(
            row["queue_status"] == "collected" for row in report_queue
        ),
    }
    write_json(output_dir / "build_summary.json", summary)
    return summary


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    input_dir = args.input_dir or Path("data") / "profile" / args.range_name
    output_dir = args.output_dir or Path("data") / "processed" / args.range_name

    try:
        summary = build_dataset_range(
            range_name=args.range_name,
            input_dir=input_dir,
            output_dir=output_dir,
            report_dir=args.report_dir,
            include_reserve_prices=args.include_reserve_prices,
        )
    except (DatasetError, OSError, csv.Error) as exc:
        parser.exit(1, f"생성 실패: {exc}\n")

    print(f"공고 마스터: {summary['notice_master_rows']:,}행")
    print(f"개찰 마스터: {summary['opening_master_rows']:,}행")
    print(f"보고서 수집 큐: {summary['report_queue_rows']:,}행")
    print(f"저장 위치: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
