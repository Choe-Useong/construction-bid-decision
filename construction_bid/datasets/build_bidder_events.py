from __future__ import annotations

import argparse
import os
from pathlib import Path

import duckdb


DEFAULT_REPORT_DIR = Path("data") / "raw" / "bid_companies"
DEFAULT_MODEL_BASE = Path("data") / "derived" / "model_base.parquet"
DEFAULT_OUTPUT = Path("data") / "derived" / "bidder_events.parquet"

REPORT_COLUMNS = {
    "notice_no": "입찰공고번호",
    "notice_order": "입찰공고차수",
    "classification_no": "입찰분류번호",
    "company_name": "업체명",
    "company_id": "업체사업자등록번호",
    "bid_date": "투찰일자",
    "bid_amount": "투찰금액",
    "bid_rate": "투찰율",
    "invalid": "부적격여부",
    "invalid_reason": "입찰부적격사유",
    "opening_rank": "개찰순위",
    "selected_winner": "낙찰자선정여부",
    "planned_price": "예정가격",
    "basis_amount": "기초금액",
}


class BidderEventError(RuntimeError):
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Join bidder-level report CSV files to model_base.parquet."
    )
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--model-base", type=Path, default=DEFAULT_MODEL_BASE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--required-license")
    parser.add_argument("--site-region-prefix")
    parser.add_argument("--max-estimated-price-exclusive", type=int)
    parser.add_argument("--standard-only", action="store_true")
    return parser


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def _identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _integer(column: str) -> str:
    return (
        "try_cast(replace(trim(" + _identifier(column) + "), ',', '') AS BIGINT)"
    )


def _double(column: str) -> str:
    return (
        "try_cast(replace(trim(" + _identifier(column) + "), ',', '') AS DOUBLE)"
    )


def _report_glob(report_dir: Path) -> str:
    matches = sorted(report_dir.glob("license*_region-*"))
    roots = matches or [report_dir]
    files = [
        path
        for root in roots
        for path in root.glob("bid_companies_all_*.csv")
        if not path.name.endswith("_scoped.csv")
    ]
    if not files:
        raise BidderEventError(f"No bidder report CSV files found under {report_dir}")
    parents = {path.parent.resolve() for path in files}
    if len(parents) != 1:
        raise BidderEventError(
            "Bidder report files span multiple directories; pass one report directory"
        )
    return _sql_path(next(iter(parents))) + "/bid_companies_all_*.csv"


def build_bidder_events(
    report_dir: Path,
    model_base: Path,
    output: Path,
    *,
    required_license: str | None = None,
    site_region_prefix: str | None = None,
    max_estimated_price_exclusive: int | None = None,
    standard_only: bool = False,
) -> dict[str, int | float | str | None]:
    if not model_base.is_file():
        raise BidderEventError(f"model_base not found: {model_base}")
    if max_estimated_price_exclusive is not None and max_estimated_price_exclusive <= 0:
        raise BidderEventError("max estimated price must be positive")
    csv_glob = _report_glob(report_dir)
    model_path = _sql_path(model_base)

    conditions = ["is_competitor_model_eligible"]
    parameters: list[object] = []
    if standard_only:
        conditions.append("is_standard_bid_scope")
    if required_license:
        conditions.append(
            "list_contains(string_split(coalesce(license_list, ''), ' | '), ?)"
        )
        parameters.append(required_license)
    if site_region_prefix:
        conditions.append(
            "starts_with(coalesce(cast(cnstrtsiteRgnNm AS VARCHAR), ''), ?)"
        )
        parameters.append(site_region_prefix)
    if max_estimated_price_exclusive is not None:
        conditions.append("presmptPrce < ?")
        parameters.append(max_estimated_price_exclusive)

    c = REPORT_COLUMNS
    query = f"""
        WITH report_rows AS (
            SELECT
                trim({_identifier(c['notice_no'])}) AS report_notice_no,
                lpad(trim({_identifier(c['notice_order'])}), 3, '0')
                    AS report_notice_order,
                trim({_identifier(c['classification_no'])})
                    AS report_classification_no,
                trim({_identifier(c['company_id'])}) AS company_id,
                trim({_identifier(c['company_name'])}) AS company_name,
                try_cast(trim({_identifier(c['bid_date'])}) AS TIMESTAMP)
                    AS report_bid_date,
                {_integer(c['bid_amount'])} AS bid_amount,
                {_double(c['bid_rate'])} AS report_bid_rate,
                trim({_identifier(c['invalid'])}) AS invalid_yn,
                trim({_identifier(c['invalid_reason'])}) AS invalid_reason,
                {_integer(c['opening_rank'])} AS opening_rank,
                trim({_identifier(c['selected_winner'])}) AS selected_winner_yn,
                {_integer(c['planned_price'])} AS report_planned_price,
                {_integer(c['basis_amount'])} AS report_basis_amount,
                filename AS source_csv
            FROM read_csv(
                '{csv_glob}',
                header = true,
                all_varchar = true,
                union_by_name = true,
                filename = true
            )
        ),
        scoped_notices AS (
            SELECT *
            FROM read_parquet('{model_path}')
            WHERE {' AND '.join(conditions)}
        ),
        joined AS (
            SELECT
                notice.bidNtceNo,
                notice.bidNtceOrd,
                notice.bidClsfcNo,
                notice.rbidNo,
                notice.bidNtceNm,
                notice.bidNtceDt,
                notice.rlOpengDt,
                report.company_id,
                report.company_name,
                report.report_bid_date,
                report.bid_amount,
                report.report_bid_rate,
                report.invalid_yn,
                report.invalid_reason,
                report.opening_rank,
                report.selected_winner_yn,
                report.report_planned_price,
                report.report_basis_amount,
                report.source_csv,
                notice.bssamt,
                notice.presmptPrce,
                notice.bdgtAmt,
                notice.sucsfbidLwltRate,
                notice.bidPrceCalclAYn,
                notice.a_value_total,
                notice.a_value_ratio,
                notice.possible_floor_min_ratio,
                notice.possible_floor_max_ratio,
                notice.cnstrtsiteRgnNm,
                notice.ntceInsttCd,
                notice.ntceInsttNm,
                notice.dminsttCd,
                notice.dminsttNm,
                notice.bidMethdNm,
                notice.cntrctCnclsMthdNm,
                notice.sucsfbidMthdCd,
                notice.sucsfbidMthdNm,
                notice.prearngPrceDcsnMthdNm,
                notice.reserve_total_count,
                notice.reserve_drawn_count,
                notice.mainCnsttyNm,
                notice.license_list,
                notice.license_limit_count,
                notice.reNtceYn,
                notice.rgnDutyJntcontrctYn,
                notice.cmmnSpldmdMethdNm,
                notice.target_planned_price,
                notice.target_actual_floor_amount,
                notice.target_actual_floor_ratio,
                notice.target_valid_bid_amount,
                notice.target_valid_bid_ratio,
                notice.target_floor_to_bid_gap_ratio,
                notice.post_prtcptCnum
            FROM report_rows AS report
            INNER JOIN scoped_notices AS notice
                ON report.report_notice_no = notice.bidNtceNo
               AND report.report_notice_order = notice.bidNtceOrd
               AND report.report_classification_no = notice.bidClsfcNo
               AND report.report_planned_price = notice.target_planned_price
        )
        SELECT
            *,
            invalid_yn = 'N' AND bid_amount IS NOT NULL AND bid_amount > 0
                AS is_valid_bid,
            CASE WHEN bssamt > 0 AND bid_amount > 0
                THEN bid_amount::DOUBLE / bssamt END AS bid_ratio,
            CASE WHEN target_planned_price > 0 AND bid_amount > 0
                THEN bid_amount::DOUBLE / target_planned_price * 100.0
            END AS calculated_planned_price_rate,
            CASE
                WHEN bssamt > 0
                 AND bid_amount > 0
                 AND possible_floor_max_ratio > possible_floor_min_ratio
                THEN (
                    bid_amount::DOUBLE / bssamt - possible_floor_min_ratio
                ) / (possible_floor_max_ratio - possible_floor_min_ratio)
            END AS bid_floor_range_position,
            CASE WHEN bssamt > 0 AND bid_amount > 0
                THEN (
                    bid_amount::DOUBLE / bssamt - target_actual_floor_ratio
                ) * 10000.0
            END AS bid_above_actual_floor_bps
        FROM joined
    """

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    output_sql = _sql_path(temporary)
    connection = duckdb.connect()
    try:
        connection.execute(
            f"COPY ({query}) TO '{output_sql}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)",
            parameters,
        )
        duplicate_rows = connection.execute(
            """
            SELECT count(*)
            FROM (
                SELECT bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo, company_id
                FROM read_parquet(?)
                GROUP BY ALL
                HAVING count(*) > 1
            )
            """,
            [str(temporary)],
        ).fetchone()[0]
        if duplicate_rows:
            raise BidderEventError(
                f"Joined bidder events contain {int(duplicate_rows):,} duplicate keys"
            )
        summary = connection.execute(
            """
            SELECT
                count(*) AS rows,
                count(*) FILTER (WHERE is_valid_bid) AS valid_rows,
                count(DISTINCT company_id) AS companies,
                count(DISTINCT (bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo))
                    AS notices,
                min(rlOpengDt) AS first_opening,
                max(rlOpengDt) AS last_opening,
                count(*) FILTER (
                    WHERE abs(calculated_planned_price_rate - report_bid_rate) > 0.01
                ) AS rate_mismatches
            FROM read_parquet(?)
            """,
            [str(temporary)],
        ).fetchone()
        c_check = connection.execute(
            """
            WITH notice_values AS (
                SELECT
                    bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo,
                    min(bid_amount) FILTER (WHERE is_valid_bid) AS report_c,
                    any_value(target_valid_bid_amount) AS api_c
                FROM read_parquet(?)
                GROUP BY 1, 2, 3, 4
            )
            SELECT
                count(*) FILTER (WHERE report_c IS NOT NULL),
                count(*) FILTER (WHERE report_c = api_c),
                max(abs(report_c - api_c)) FILTER (WHERE report_c IS NOT NULL)
            FROM notice_values
            """,
            [str(temporary)],
        ).fetchone()
        os.replace(temporary, output)
    finally:
        connection.close()
        temporary.unlink(missing_ok=True)

    return {
        "rows": int(summary[0]),
        "valid_rows": int(summary[1]),
        "companies": int(summary[2]),
        "notices": int(summary[3]),
        "first_opening": str(summary[4]),
        "last_opening": str(summary[5]),
        "rate_mismatches": int(summary[6]),
        "c_notices": int(c_check[0]),
        "c_exact_matches": int(c_check[1]),
        "c_max_absolute_difference": (
            None if c_check[2] is None else int(c_check[2])
        ),
        "output": str(output.resolve()),
    }


def main() -> int:
    args = build_parser().parse_args()
    summary = build_bidder_events(
        args.report_dir,
        args.model_base,
        args.output,
        required_license=args.required_license,
        site_region_prefix=args.site_region_prefix,
        max_estimated_price_exclusive=args.max_estimated_price_exclusive,
        standard_only=args.standard_only,
    )
    print(
        f"Bidder events: {summary['rows']:,} rows; "
        f"valid bids={summary['valid_rows']:,}; companies={summary['companies']:,}; "
        f"notices={summary['notices']:,}"
    )
    print(
        f"C validation: {summary['c_exact_matches']:,}/{summary['c_notices']:,} "
        f"exact; max difference={summary['c_max_absolute_difference']} won"
    )
    print(f"Saved: {summary['output']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
