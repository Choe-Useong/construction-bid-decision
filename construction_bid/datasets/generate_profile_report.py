from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable


DEFAULT_RANGE = "20260701_20260731"
NOTICE_KEY = ("bidNtceNo", "bidNtceOrd")
OPENING_KEY = (*NOTICE_KEY, "bidClsfcNo", "rbidNo")


class ReportError(RuntimeError):
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="수집한 나라장터 API 데이터의 값 분포와 연결률 보고서를 만듭니다."
    )
    parser.add_argument("--range", dest="range_name", default=DEFAULT_RANGE)
    parser.add_argument(
        "--profile-dir",
        type=Path,
        help="생략하면 data/profile/<range>를 사용합니다.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        help="생략하면 data/processed/<range>를 사용합니다.",
    )
    return parser


def clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\u00a0", " ").strip()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise ReportError(f"입력 파일이 없습니다: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return [dict(row) for row in csv.DictReader(file)]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ReportError(f"입력 파일이 없습니다: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def as_float(value: Any) -> float | None:
    text = clean(value).replace(",", "")
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def as_int(value: Any) -> int:
    number = as_float(value)
    return int(number) if number is not None else 0


def pct(part: int, total: int, digits: int = 1) -> str:
    if total == 0:
        return "0%"
    return f"{part / total * 100:.{digits}f}%"


def h(value: Any) -> str:
    return html.escape(clean(value), quote=True)


def won(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.0f}원"


def key_of(row: dict[str, Any], fields: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(clean(row.get(field)) for field in fields)


def unique_keys(rows: Iterable[dict[str, Any]], fields: tuple[str, ...]) -> set[tuple[str, ...]]:
    return {key for row in rows if (key := key_of(row, fields))[0]}


def count_values(
    rows: Iterable[dict[str, Any]],
    field: str,
    transform: Callable[[str], str] | None = None,
) -> Counter[str]:
    values: Counter[str] = Counter()
    for row in rows:
        value = clean(row.get(field))
        if transform:
            value = transform(value)
        values[value or "(비어 있음)"] += 1
    return values


def method_family(value: str) -> str:
    return value.split("-", 1)[0] if value else value


def license_name(value: str) -> str:
    return re.sub(r"/\d+$", "", value)


def quantile(values: list[float], position: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * position
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def bucket_counts(values: Iterable[float], buckets: list[tuple[str, float, float]]) -> list[tuple[str, int]]:
    counts = Counter[str]()
    for value in values:
        for label, lower, upper in buckets:
            if lower <= value < upper:
                counts[label] += 1
                break
    return [(label, counts[label]) for label, _, _ in buckets]


def bar_rows(counts: Iterable[tuple[str, int]], total: int, limit: int | None = None) -> str:
    values = list(counts)
    if limit is not None:
        values = values[:limit]
    maximum = max((count for _, count in values), default=1)
    rows = []
    for label, count in values:
        width = count / maximum * 100 if maximum else 0
        rows.append(
            "<div class='bar-row'>"
            f"<div class='bar-label' title='{h(label)}'>{h(label)}</div>"
            f"<div class='bar-track'><span style='width:{width:.2f}%'></span></div>"
            f"<div class='bar-value'>{count:,}<small>{pct(count, total)}</small></div>"
            "</div>"
        )
    return "".join(rows)


def table(headers: list[str], rows: Iterable[Iterable[Any]], classes: list[str] | None = None) -> str:
    class_names = classes or [""] * len(headers)
    head = "".join(f"<th class='{h(class_names[i])}'>{h(value)}</th>" for i, value in enumerate(headers))
    body = []
    for row in rows:
        cells = list(row)
        body.append(
            "<tr>"
            + "".join(
                f"<td class='{h(class_names[i] if i < len(class_names) else '')}'>{h(value)}</td>"
                for i, value in enumerate(cells)
            )
            + "</tr>"
        )
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def build_report(
    range_name: str,
    profile_dir: Path,
    processed_dir: Path,
) -> tuple[str, dict[str, Any]]:
    notices = read_csv(profile_dir / "notices.csv")
    licenses = read_csv(profile_dir / "license_limits.csv")
    basis = read_csv(profile_dir / "basis_amounts.csv")
    a_values = read_csv(profile_dir / "a_values.csv")
    openings = read_csv(profile_dir / "opening_results.csv")
    reserves = read_csv(profile_dir / "reserve_prices.csv")
    opening_master = read_csv(processed_dir / "opening_master.csv")
    queue = read_csv(processed_dir / "report_queue.csv")
    run_summary = read_json(profile_dir / "run_summary.json")

    notice_keys = unique_keys(notices, NOTICE_KEY)
    source_rows = [
        ("입찰공고", len(notices), len(notice_keys), len(notice_keys), "공고 조건과 추정가격"),
        ("면허·업종 제한", len(licenses), len(unique_keys(licenses, NOTICE_KEY)), len(unique_keys(licenses, NOTICE_KEY) & notice_keys), "참가 가능한 업종"),
        ("기초금액", len(basis), len(unique_keys(basis, NOTICE_KEY)), len(unique_keys(basis, NOTICE_KEY) & notice_keys), "예비가격 생성 기준"),
        ("A값 구성", len(a_values), len(unique_keys(a_values, NOTICE_KEY)), len(unique_keys(a_values, NOTICE_KEY) & notice_keys), "보험료·관리비 항목"),
        ("개찰결과", len(openings), len(unique_keys(openings, NOTICE_KEY)), len(unique_keys(openings, NOTICE_KEY) & notice_keys), "참가업체 수와 상태"),
        ("예비가격 상세", len(reserves), len(unique_keys(reserves, NOTICE_KEY)), len(unique_keys(reserves, NOTICE_KEY) & notice_keys), "후보 15개와 추첨 여부"),
    ]

    method_counts = count_values(notices, "sucsfbidMthdNm", method_family).most_common()
    contract_counts = count_values(notices, "cntrctCnclsMthdNm").most_common()
    price_method_counts = count_values(notices, "prearngPrceDcsnMthdNm").most_common()
    lower_rate_counts = count_values(notices, "sucsfbidLwltRate").most_common()
    license_counts = count_values(licenses, "lcnsLmtNm", license_name).most_common()
    progress_counts = count_values(openings, "progrsDivCdNm").most_common()

    estimate_values = [
        value
        for row in notices
        if (value := as_float(row.get("presmptPrce"))) is not None and value >= 0
    ]
    amount_buckets = [
        ("5천만원 미만", 0, 50_000_000),
        ("5천만~1억원", 50_000_000, 100_000_000),
        ("1억~2억원", 100_000_000, 200_000_000),
        ("2억~4억원", 200_000_000, 400_000_000),
        ("4억~10억원", 400_000_000, 1_000_000_000),
        ("10억~50억원", 1_000_000_000, 5_000_000_000),
        ("50억~100억원", 5_000_000_000, 10_000_000_000),
        ("100억원 이상", 10_000_000_000, math.inf),
    ]
    estimate_buckets = bucket_counts(estimate_values, amount_buckets)

    participant_values = [as_int(row.get("participant_count_max")) for row in queue]
    participant_buckets = bucket_counts(
        participant_values,
        [
            ("0개", 0, 1),
            ("1개", 1, 2),
            ("2~5개", 2, 6),
            ("6~10개", 6, 11),
            ("11~30개", 11, 31),
            ("31~100개", 31, 101),
            ("101~300개", 101, 301),
            ("301개 이상", 301, math.inf),
        ],
    )

    fields = [
        ("공고", "낙찰방법", notices, "sucsfbidMthdNm"),
        ("공고", "예정가격 결정방법", notices, "prearngPrceDcsnMthdNm"),
        ("공고", "낙찰하한율", notices, "sucsfbidLwltRate"),
        ("공고", "추정가격", notices, "presmptPrce"),
        ("공고", "지역", notices, "cnstrtsiteRgnNm"),
        ("기초금액", "기초금액", basis, "bssamt"),
        ("개찰", "참가업체 수", openings, "prtcptCnum"),
        ("개찰", "진행상태", openings, "progrsDivCdNm"),
        ("예비가격", "예정가격", reserves, "plnprc"),
        ("예비가격", "후보가격", reserves, "bsisPlnprc"),
        ("예비가격", "추첨 여부", reserves, "drwtYn"),
    ]
    completeness = []
    for source, label, rows, field in fields:
        present = sum(bool(clean(row.get(field))) for row in rows)
        completeness.append((source, label, f"{present:,}", f"{len(rows) - present:,}", pct(present, len(rows))))

    notice_by_number: dict[str, dict[str, str]] = {}
    for row in notices:
        notice_by_number.setdefault(clean(row.get("bidNtceNo")), row)

    queue_candidates = [(row, notice_by_number.get(clean(row.get("bidNtceNo")), {})) for row in queue]
    reserve_notice_numbers = {
        clean(row.get("bidNtceNo"))
        for row in reserves
        if clean(row.get("bidNtceNo"))
    }
    funnel: list[tuple[str, int, str]] = []

    def add_funnel(label: str, predicate: Callable[[dict[str, str], dict[str, str]], bool], note: str) -> None:
        count = sum(predicate(queue_row, notice) for queue_row, notice in queue_candidates)
        funnel.append((label, count, note))

    add_funnel("개찰완료·7월 공고 연결", lambda q, n: True, "업체별 투찰 보고서의 최대 후보")
    add_funnel("참가업체 2개 이상", lambda q, n: as_int(q.get("participant_count_max")) >= 2, "경쟁 분포를 만들 수 있는 최소 조건")
    add_funnel("전자입찰", lambda q, n: clean(n.get("bidMethdNm")) == "전자입찰", "전자 투찰 중심 후보")
    add_funnel("복수예가", lambda q, n: clean(n.get("prearngPrceDcsnMthdNm")) == "복수예가", "예정가격 분포 모델 후보")
    add_funnel("기초금액 보유", lambda q, n: clean(q.get("has_basis_amount")) == "Y", "가격 비율 계산 가능")
    add_funnel("A값 구성 보유", lambda q, n: clean(q.get("has_a_values")) == "Y", "A값 반영 하한 계산 가능")
    add_funnel(
        "예비가격 상세 보유",
        lambda q, n: clean(q.get("bidNtceNo")) in reserve_notice_numbers,
        "별도 보조 테이블에서 15개 후보·추첨 분석 가능",
    )

    reserve_groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in reserves:
        reserve_groups[key_of(row, OPENING_KEY)].append(row)
    full_reserve_groups = sum(
        len(rows) == 15 and sum(clean(row.get("drwtYn")) == "Y" for row in rows) == 4
        for rows in reserve_groups.values()
    )

    start_date = run_summary.get("start_date", "")
    end_date = run_summary.get("end_date", "")
    report_title = f"{start_date} ~ {end_date} 나라장터 API 데이터 진단"

    source_table = table(
        ["데이터", "행 수", "고유 공고", "7월 공고와 연결", "필요한 곳"],
        [
            (name, f"{rows:,}", f"{keys:,}", f"{matched:,} ({pct(matched, len(notice_keys))})", purpose)
            for name, rows, keys, matched, purpose in source_rows
        ],
        ["", "num", "num", "num", ""],
    )
    completeness_table = table(
        ["데이터", "필드", "값 있음", "비어 있음", "완성률"],
        completeness,
        ["", "", "num", "num", "num"],
    )
    funnel_table = table(
        ["조건", "해당 공고", "전체 후보 대비", "의미"],
        [(label, f"{count:,}", pct(count, len(queue)), note) for label, count, note in funnel],
        ["", "num", "num", ""],
    )

    amount_summary = [
        ("최솟값", won(min(estimate_values) if estimate_values else None)),
        ("중앙값", won(quantile(estimate_values, 0.5))),
        ("75% 지점", won(quantile(estimate_values, 0.75))),
        ("최댓값", won(max(estimate_values) if estimate_values else None)),
    ]
    amount_stats = "".join(
        f"<div><span>{h(label)}</span><strong>{h(value)}</strong></div>" for label, value in amount_summary
    )

    findings = [
        f"7월 공사 공고는 {len(notices):,}건이며, 낙찰방법은 {method_counts[0][0]} {method_counts[0][1]:,}건({pct(method_counts[0][1], len(notices))})이 가장 많습니다.",
        f"복수예가는 {dict(price_method_counts).get('복수예가', 0):,}건({pct(dict(price_method_counts).get('복수예가', 0), len(notices))})입니다.",
        f"개찰완료 후 7월 공고와 연결되어 투찰 보고서 후보가 된 공고는 {len(queue):,}건입니다. 아직 실제 업체별 투찰자료는 이 후보 전체에 대해 수집하지 않았습니다.",
        f"예비가격 상세는 {len(reserve_groups):,}개 개찰 묶음이며, 이 중 15개 후보와 4개 추첨이 모두 확인되는 묶음은 {full_reserve_groups:,}개입니다.",
        "mainCnsttyNm은 공란이 많아 업종 필터의 단독 기준으로 부적합합니다. 면허·업종 제한 테이블과 함께 판단해야 합니다.",
    ]

    css = """
    :root { color-scheme: light; --ink:#17201a; --muted:#637067; --line:#d8ded9; --soft:#f4f6f4; --green:#176944; --green-soft:#e7f1eb; --blue:#285f8f; --amber:#8a5a00; --amber-soft:#fff4d6; --red:#9e3e32; }
    * { box-sizing:border-box; }
    body { margin:0; background:#fff; color:var(--ink); font-family:"Malgun Gothic","Apple SD Gothic Neo",sans-serif; font-size:14px; letter-spacing:0; }
    header { padding:30px clamp(18px,4vw,56px) 24px; border-bottom:1px solid var(--line); }
    h1 { margin:0 0 8px; font-size:26px; line-height:1.3; }
    h2 { margin:0 0 7px; font-size:19px; }
    h3 { margin:0 0 13px; font-size:15px; }
    p { margin:0; color:var(--muted); line-height:1.65; }
    .metrics { display:grid; grid-template-columns:repeat(5,minmax(130px,1fr)); border-bottom:1px solid var(--line); }
    .metric { padding:17px clamp(14px,2vw,26px); border-right:1px solid var(--line); }
    .metric:last-child { border-right:0; }
    .metric span { display:block; color:var(--muted); font-size:12px; }
    .metric strong { display:block; margin-top:5px; font-size:21px; font-variant-numeric:tabular-nums; }
    main { padding:0 0 48px; }
    section { padding:27px clamp(18px,4vw,56px); border-bottom:1px solid var(--line); }
    section:nth-child(even) { background:#fafbfa; }
    .lead { max-width:860px; }
    .findings { margin:18px 0 0; padding:0; list-style:none; max-width:1050px; }
    .findings li { padding:10px 0 10px 22px; border-top:1px solid var(--line); line-height:1.55; position:relative; }
    .findings li::before { content:""; position:absolute; left:2px; top:17px; width:7px; height:7px; background:var(--green); }
    .grid-2 { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:34px; margin-top:20px; }
    .chart { min-width:0; }
    .bar-row { display:grid; grid-template-columns:minmax(120px,1.15fr) minmax(120px,2fr) 100px; gap:12px; align-items:center; min-height:31px; }
    .bar-label { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:#39433c; }
    .bar-track { height:10px; background:#e6eae7; }
    .bar-track span { display:block; height:100%; background:var(--green); }
    .chart.blue .bar-track span { background:var(--blue); }
    .chart.amber .bar-track span { background:var(--amber); }
    .bar-value { text-align:right; font-variant-numeric:tabular-nums; }
    .bar-value small { display:inline-block; width:48px; color:var(--muted); }
    .table-wrap { overflow-x:auto; margin-top:17px; border-top:1px solid var(--line); }
    table { width:100%; border-collapse:collapse; min-width:720px; }
    th,td { padding:10px 12px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
    th { background:var(--soft); color:#3b463e; font-size:12px; }
    td.num,th.num { text-align:right; white-space:nowrap; font-variant-numeric:tabular-nums; }
    .stats { display:grid; grid-template-columns:repeat(4,1fr); margin:17px 0 20px; border:1px solid var(--line); }
    .stats div { padding:13px 15px; border-right:1px solid var(--line); }
    .stats div:last-child { border-right:0; }
    .stats span { display:block; color:var(--muted); font-size:12px; }
    .stats strong { display:block; margin-top:4px; font-size:15px; }
    .note { margin-top:16px; padding:12px 14px; border-left:3px solid var(--amber); background:var(--amber-soft); color:#624700; line-height:1.6; }
    .decision { display:grid; grid-template-columns:180px 1fr; gap:18px; padding:13px 0; border-top:1px solid var(--line); }
    .decision strong { color:var(--green); }
    footer { padding:22px clamp(18px,4vw,56px); color:var(--muted); font-size:12px; }
    @media (max-width:900px) { .metrics { grid-template-columns:repeat(2,1fr); } .metric { border-bottom:1px solid var(--line); } .grid-2 { grid-template-columns:1fr; } .stats { grid-template-columns:repeat(2,1fr); } .stats div:nth-child(2) { border-right:0; } .stats div:nth-child(-n+2) { border-bottom:1px solid var(--line); } .decision { grid-template-columns:1fr; gap:5px; } }
    @media (max-width:560px) { h1 { font-size:22px; } .bar-row { grid-template-columns:minmax(100px,1fr) 88px; } .bar-track { display:none; } .metrics { grid-template-columns:1fr 1fr; } }
    """

    document = f"""<!doctype html>
<html lang="ko">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{h(report_title)}</title><style>{css}</style></head>
<body>
<header><h1>{h(report_title)}</h1><p>API로 실제 수집한 값의 분포와 데이터 연결 상태를 확인하고, 업체별 투찰자료 수집 범위를 결정하기 위한 1차 보고서입니다.</p></header>
<div class="metrics" aria-label="핵심 지표">
  <div class="metric"><span>공사 공고</span><strong>{len(notices):,}건</strong></div>
  <div class="metric"><span>개찰완료</span><strong>{dict(progress_counts).get('개찰완료', 0):,}행</strong></div>
  <div class="metric"><span>투찰자료 최대 후보</span><strong>{len(queue):,}건</strong></div>
  <div class="metric"><span>복수예가 공고</span><strong>{dict(price_method_counts).get('복수예가', 0):,}건</strong></div>
  <div class="metric"><span>예비가격 상세</span><strong>{len(reserves):,}행</strong></div>
</div>
<main>
<section><h2>먼저 볼 결론</h2><p class="lead">7월 한 달의 값만으로 최종 수집 범위를 확정하지 않습니다. 아래 결과는 어떤 조건이 실제로 존재하고, 조건별 대상이 얼마나 되는지 확인하는 기준입니다.</p><ul class="findings">{''.join(f'<li>{h(item)}</li>' for item in findings)}</ul></section>
<section><h2>수집된 데이터와 연결률</h2><p>연결률은 7월 공고 11,286건을 기준으로 같은 공고번호·차수를 찾은 비율입니다. 개찰·예비가격에는 이전 달에 공고된 뒤 7월에 처리된 건도 포함되어 별도로 표시됩니다.</p>{source_table}</section>
<section><h2>공고 조건의 실제 값</h2><p>업체별 투찰자료를 받기 전에 범위를 좁힐 때 사용할 수 있는 값들입니다.</p><div class="grid-2">
  <div class="chart"><h3>낙찰방법</h3>{bar_rows(method_counts, len(notices), 10)}</div>
  <div class="chart blue"><h3>계약방법</h3>{bar_rows(contract_counts, len(notices), 10)}</div>
  <div class="chart amber"><h3>예정가격 결정방법</h3>{bar_rows(price_method_counts, len(notices), 10)}</div>
  <div class="chart"><h3>낙찰하한율</h3>{bar_rows(lower_rate_counts, len(notices), 12)}</div>
</div></section>
<section><h2>추정가격 분포</h2><p>추정가격 값이 있는 {len(estimate_values):,}건을 기준으로 계산했습니다. 이 구간은 수집 필터가 아니라 데이터 규모를 보기 위한 분류입니다.</p><div class="stats">{amount_stats}</div><div class="chart blue">{bar_rows(estimate_buckets, len(estimate_values))}</div></section>
<section><h2>주요 면허·업종</h2><p>공고의 주공종 필드는 비어 있는 경우가 많으므로, 실제 범위 결정에는 면허·업종 제한 데이터를 함께 사용해야 합니다.</p><div class="chart">{bar_rows(license_counts, len(licenses), 20)}</div></section>
<section><h2>개찰과 경쟁 규모</h2><p>개찰 상태는 API 원본 전체, 참가업체 분포는 7월 공고와 연결된 투찰자료 후보 {len(queue):,}건을 기준으로 합니다.</p><div class="grid-2"><div class="chart amber"><h3>개찰 상태</h3>{bar_rows(progress_counts, len(openings), 10)}</div><div class="chart blue"><h3>공고별 참가업체 수</h3>{bar_rows(participant_buckets, len(queue))}</div></div></section>
<section><h2>필수값 완성도</h2><p>값이 비었다고 반드시 오류는 아닙니다. 단일예가·비예가·유찰처럼 해당 값이 원래 생기지 않는 경우도 분리해서 해석해야 합니다.</p>{completeness_table}</section>
<section><h2>투찰자료 수집범위 판단표</h2><p>각 행은 독립 조건입니다. 모두를 동시에 적용한 최종 필터가 아니며, 조건 하나가 현재 후보 {len(queue):,}건 중 몇 건에 해당하는지를 보여줍니다.</p>{funnel_table}<div class="note">현재 업체별 투찰자료는 자동화 확인용 표본만 있습니다. 7,376건을 바로 내려받기 전에 낙찰방법·업종·금액 범위를 확정해야 다운로드 횟수를 줄일 수 있습니다.</div></section>
<section><h2>이번 보고서로 결정할 것</h2>
  <div class="decision"><strong>모델 대상</strong><span>소액수의견적, 적격심사제 등을 하나로 학습할지 낙찰방법별로 분리할지 결정</span></div>
  <div class="decision"><strong>업종 범위</strong><span>주공종이 아닌 면허·업종 제한값을 기준으로 포함 업종 결정</span></div>
  <div class="decision"><strong>금액 범위</strong><span>추정가격 구간별 표본 수와 회사의 실제 참여 범위를 함께 보고 결정</span></div>
  <div class="decision"><strong>추가 검증</strong><span>다른 시기의 2~3개월을 같은 방식으로 비교한 뒤 최종 필터 확정</span></div>
</section>
</main><footer>생성 범위: {h(range_name)} · 원본: data/profile/{h(range_name)} · 생성 모듈: construction_bid.datasets.generate_profile_report</footer>
</body></html>"""

    summary = {
        "range": range_name,
        "notice_rows": len(notices),
        "opening_rows": len(openings),
        "completed_opening_rows": dict(progress_counts).get("개찰완료", 0),
        "report_candidate_notices": len(queue),
        "multiple_estimate_notices": dict(price_method_counts).get("복수예가", 0),
        "reserve_price_rows": len(reserves),
        "reserve_opening_groups": len(reserve_groups),
        "complete_15_and_4_reserve_groups": full_reserve_groups,
        "method_counts": dict(method_counts),
        "price_method_counts": dict(price_method_counts),
        "candidate_condition_counts": {label: count for label, count, _ in funnel},
    }
    return document, summary


def main() -> int:
    args = build_parser().parse_args()
    profile_dir = args.profile_dir or Path("data") / "profile" / args.range_name
    processed_dir = args.processed_dir or Path("data") / "processed" / args.range_name
    try:
        document, summary = build_report(args.range_name, profile_dir, processed_dir)
        processed_dir.mkdir(parents=True, exist_ok=True)
        report_path = processed_dir / "analysis_report.html"
        summary_path = processed_dir / "analysis_report_summary.json"
        report_path.write_text(document, encoding="utf-8")
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except (ReportError, OSError, csv.Error, json.JSONDecodeError) as exc:
        raise SystemExit(f"보고서 생성 실패: {exc}") from exc

    print(f"보고서: {report_path.resolve()}")
    print(f"요약 JSON: {summary_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
