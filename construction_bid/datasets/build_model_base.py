from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import duckdb


SOURCE_NAMES = (
    "notices",
    "license_limits",
    "basis_amounts",
    "a_values",
    "opening_results",
    "reserve_prices",
)

MODEL_BASE_COLUMNS = (
    "bidNtceNo",
    "bidNtceOrd",
    "bidClsfcNo",
    "rbidNo",
    "bidNtceNm",
    "bidNtceDt",
    "bidBeginDt",
    "bidClseDt",
    "opengDt",
    "rlOpengDt",
    "notice_to_close_hours",
    "bid_window_hours",
    "bssamt",
    "presmptPrce",
    "bdgtAmt",
    "sucsfbidLwltRate",
    "bidPrceCalclAYn",
    "a_value_total",
    "a_value_ratio",
    "basis_adjusted_floor_amount",
    "basis_adjusted_floor_ratio",
    "possible_planned_price_min",
    "possible_planned_price_max",
    "possible_floor_min_ratio",
    "possible_floor_max_ratio",
    "rsrvtnPrceRngBgnRate",
    "rsrvtnPrceRngEndRate",
    "prearngPrceDcsnMthdNm",
    "bidMethdNm",
    "cntrctCnclsMthdNm",
    "sucsfbidMthdCd",
    "sucsfbidMthdNm",
    "cnstrtsiteRgnNm",
    "ntceInsttCd",
    "ntceInsttNm",
    "dminsttCd",
    "dminsttNm",
    "mainCnsttyNm",
    "license_list",
    "license_limit_count",
    "indstrytyLmtYn",
    "reNtceYn",
    "rgnDutyJntcontrctYn",
    "cmmnSpldmdMethdNm",
    "target_planned_price",
    "target_planned_price_ratio",
    "target_actual_floor_amount",
    "target_actual_floor_ratio",
    "target_valid_bid_amount",
    "target_valid_bid_api_rate",
    "target_valid_bid_ratio",
    "target_floor_to_bid_gap_amount",
    "target_floor_to_bid_gap_ratio",
    "post_prtcptCnum",
    "post_progrsDivCdNm",
    "post_opengCorpInfo",
    "post_opengCorpFieldCount",
    "post_awardCandidateName",
    "post_awardCandidateBusinessNo",
    "post_awardCandidateRepresentative",
    "reserve_row_count",
    "reserve_total_count",
    "reserve_drawn_count",
    "quality_plnprc_valid",
    "quality_planned_price_in_range",
    "quality_lower_rate_valid",
    "quality_a_valid",
    "quality_a_sources_match",
    "quality_bssamt_match",
    "quality_target_valid",
    "quality_competition_exists",
    "quality_valid_bid_parsed",
    "quality_valid_bid_rate_matches",
    "quality_valid_bid_above_floor",
    "is_multiple_reserve",
    "is_standard_bid_scope",
    "is_model_eligible",
    "is_competitor_model_eligible",
)


class ModelBaseError(RuntimeError):
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="월별 API Parquet을 개찰 건별 모델 기본 데이터로 결합합니다."
    )
    parser.add_argument(
        "--parquet-root",
        type=Path,
        default=Path("data") / "parquet",
        help="원천 종류별 Parquet 폴더입니다.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data") / "derived" / "model_base.parquet",
        help="생성할 통합 모델 기본 Parquet입니다.",
    )
    return parser


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def source_patterns(parquet_root: Path) -> dict[str, str]:
    patterns: dict[str, str] = {}
    missing: list[str] = []
    for source_name in SOURCE_NAMES:
        source_dir = parquet_root / source_name
        if not any(source_dir.glob("*.parquet")):
            missing.append(source_name)
            continue
        patterns[source_name] = (source_dir / "*.parquet").resolve().as_posix()
    if missing:
        raise ModelBaseError(
            "원천 Parquet이 없는 데이터셋: " + ", ".join(missing)
        )
    return patterns


def model_base_query(patterns: dict[str, str]) -> str:
    source = {name: sql_literal(path) for name, path in patterns.items()}
    return f"""
WITH notices_ranked AS (
    SELECT
        nullif(trim(bidNtceNo), '') AS bidNtceNo,
        nullif(trim(bidNtceOrd), '') AS bidNtceOrd,
        nullif(trim(bidNtceNm), '') AS bidNtceNm,
        try_cast(nullif(trim(bidNtceDt), '') AS TIMESTAMP) AS bidNtceDt,
        try_cast(nullif(trim(bidBeginDt), '') AS TIMESTAMP) AS bidBeginDt,
        try_cast(nullif(trim(bidClseDt), '') AS TIMESTAMP) AS bidClseDt,
        try_cast(nullif(trim(opengDt), '') AS TIMESTAMP) AS opengDt,
        try_cast(nullif(trim(presmptPrce), '') AS BIGINT) AS presmptPrce,
        try_cast(nullif(trim(bdgtAmt), '') AS BIGINT) AS bdgtAmt,
        try_cast(nullif(trim(sucsfbidLwltRate), '') AS DOUBLE)
            AS sucsfbidLwltRate,
        nullif(trim(prearngPrceDcsnMthdNm), '')
            AS prearngPrceDcsnMthdNm,
        nullif(trim(bidMethdNm), '') AS bidMethdNm,
        nullif(trim(cntrctCnclsMthdNm), '') AS cntrctCnclsMthdNm,
        nullif(trim(sucsfbidMthdCd), '') AS sucsfbidMthdCd,
        nullif(trim(sucsfbidMthdNm), '') AS sucsfbidMthdNm,
        nullif(trim(cnstrtsiteRgnNm), '') AS cnstrtsiteRgnNm,
        nullif(trim(ntceInsttCd), '') AS ntceInsttCd,
        nullif(trim(ntceInsttNm), '') AS ntceInsttNm,
        nullif(trim(dminsttCd), '') AS dminsttCd,
        nullif(trim(dminsttNm), '') AS dminsttNm,
        nullif(trim(mainCnsttyNm), '') AS mainCnsttyNm,
        nullif(trim(indstrytyLmtYn), '') AS indstrytyLmtYn,
        nullif(trim(reNtceYn), '') AS reNtceYn,
        nullif(trim(rgnDutyJntcontrctYn), '') AS rgnDutyJntcontrctYn,
        nullif(trim(cmmnSpldmdMethdNm), '') AS cmmnSpldmdMethdNm,
        row_number() OVER (
            PARTITION BY trim(bidNtceNo), trim(bidNtceOrd)
            ORDER BY
                try_cast(nullif(trim(chgDt), '') AS TIMESTAMP) DESC NULLS LAST,
                try_cast(nullif(trim(rgstDt), '') AS TIMESTAMP) DESC NULLS LAST,
                try_cast(nullif(trim(bidNtceDt), '') AS TIMESTAMP) DESC NULLS LAST
        ) AS row_priority
    FROM read_parquet({source['notices']}, union_by_name=true)
),
notices AS (
    SELECT * EXCLUDE (row_priority)
    FROM notices_ranked
    WHERE row_priority = 1
),
licenses_distinct AS (
    SELECT DISTINCT
        nullif(trim(bidNtceNo), '') AS bidNtceNo,
        nullif(trim(bidNtceOrd), '') AS bidNtceOrd,
        nullif(trim(lcnsLmtNm), '') AS license_name
    FROM read_parquet({source['license_limits']}, union_by_name=true)
    WHERE nullif(trim(lcnsLmtNm), '') IS NOT NULL
),
licenses AS (
    SELECT
        bidNtceNo,
        bidNtceOrd,
        string_agg(license_name, ' | ' ORDER BY license_name) AS license_list,
        count(*)::INTEGER AS license_limit_count
    FROM licenses_distinct
    GROUP BY bidNtceNo, bidNtceOrd
),
basis_ranked AS (
    SELECT
        nullif(trim(bidNtceNo), '') AS bidNtceNo,
        nullif(trim(bidNtceOrd), '') AS bidNtceOrd,
        nullif(trim(bidClsfcNo), '') AS bidClsfcNo,
        try_cast(nullif(trim(bssamt), '') AS BIGINT) AS bssamt,
        try_cast(nullif(trim(rsrvtnPrceRngBgnRate), '') AS DOUBLE)
            AS rsrvtnPrceRngBgnRate,
        try_cast(nullif(trim(rsrvtnPrceRngEndRate), '') AS DOUBLE)
            AS rsrvtnPrceRngEndRate,
        nullif(trim(bidPrceCalclAYn), '') AS bidPrceCalclAYn,
        try_cast(nullif(trim(npnInsrprm), '') AS BIGINT) AS b_npnInsrprm,
        try_cast(nullif(trim(mrfnHealthInsrprm), '') AS BIGINT)
            AS b_mrfnHealthInsrprm,
        try_cast(nullif(trim(rtrfundNon), '') AS BIGINT) AS b_rtrfundNon,
        try_cast(nullif(trim(odsnLngtrmrcprInsrprm), '') AS BIGINT)
            AS b_odsnLngtrmrcprInsrprm,
        try_cast(nullif(trim(sftyMngcst), '') AS BIGINT) AS b_sftyMngcst,
        try_cast(nullif(trim(sftyChckMngcst), '') AS BIGINT)
            AS b_sftyChckMngcst,
        try_cast(nullif(trim(qltyMngcst), '') AS BIGINT) AS b_qltyMngcst,
        row_number() OVER (
            PARTITION BY trim(bidNtceNo), trim(bidNtceOrd), trim(bidClsfcNo)
            ORDER BY try_cast(nullif(trim(inptDt), '') AS TIMESTAMP)
                DESC NULLS LAST
        ) AS row_priority
    FROM read_parquet({source['basis_amounts']}, union_by_name=true)
),
basis AS (
    SELECT * EXCLUDE (row_priority)
    FROM basis_ranked
    WHERE row_priority = 1
),
a_values_ranked AS (
    SELECT
        nullif(trim(bidNtceNo), '') AS bidNtceNo,
        nullif(trim(bidNtceOrd), '') AS bidNtceOrd,
        try_cast(nullif(trim(npnInsrprm), '') AS BIGINT) AS a_npnInsrprm,
        try_cast(nullif(trim(mrfnHealthInsrprm), '') AS BIGINT)
            AS a_mrfnHealthInsrprm,
        try_cast(nullif(trim(rtrfundNon), '') AS BIGINT) AS a_rtrfundNon,
        try_cast(nullif(trim(odsnLngtrmrcprInsrprm), '') AS BIGINT)
            AS a_odsnLngtrmrcprInsrprm,
        try_cast(nullif(trim(sftyMngcst), '') AS BIGINT) AS a_sftyMngcst,
        try_cast(nullif(trim(sftyChckMngcst), '') AS BIGINT)
            AS a_sftyChckMngcst,
        try_cast(nullif(trim(qltyMngcst), '') AS BIGINT) AS a_qltyMngcst,
        row_number() OVER (
            PARTITION BY trim(bidNtceNo), trim(bidNtceOrd)
            ORDER BY try_cast(nullif(trim(bidPrceCalclAOpenDt), '') AS TIMESTAMP)
                DESC NULLS LAST
        ) AS row_priority
    FROM read_parquet({source['a_values']}, union_by_name=true)
),
a_values AS (
    SELECT * EXCLUDE (row_priority)
    FROM a_values_ranked
    WHERE row_priority = 1
),
openings_ranked AS (
    SELECT
        nullif(trim(bidNtceNo), '') AS bidNtceNo,
        nullif(trim(bidNtceOrd), '') AS bidNtceOrd,
        nullif(trim(bidClsfcNo), '') AS bidClsfcNo,
        nullif(trim(rbidNo), '') AS rbidNo,
        try_cast(nullif(trim(prtcptCnum), '') AS INTEGER) AS post_prtcptCnum,
        nullif(trim(progrsDivCdNm), '') AS post_progrsDivCdNm,
        nullif(trim(opengCorpInfo), '') AS post_opengCorpInfo,
        row_number() OVER (
            PARTITION BY
                trim(bidNtceNo), trim(bidNtceOrd), trim(bidClsfcNo), trim(rbidNo)
            ORDER BY try_cast(nullif(trim(inptDt), '') AS TIMESTAMP)
                DESC NULLS LAST
        ) AS row_priority
    FROM read_parquet({source['opening_results']}, union_by_name=true)
),
openings_dedup AS (
    SELECT * EXCLUDE (row_priority)
    FROM openings_ranked
    WHERE row_priority = 1
),
openings AS (
    SELECT
        *,
        CASE
            WHEN post_opengCorpInfo IS NULL THEN 0
            ELSE length(post_opengCorpInfo)
               - length(replace(post_opengCorpInfo, '^', '')) + 1
        END::INTEGER AS post_opengCorpFieldCount,
        CASE
            WHEN post_opengCorpInfo IS NOT NULL
            THEN nullif(trim(split_part(post_opengCorpInfo, '^', 1)), '')
        END AS post_awardCandidateName,
        CASE
            WHEN length(post_opengCorpInfo)
               - length(replace(post_opengCorpInfo, '^', '')) + 1 = 5
            THEN nullif(trim(split_part(post_opengCorpInfo, '^', 2)), '')
        END AS post_awardCandidateBusinessNo,
        CASE
            WHEN length(post_opengCorpInfo)
               - length(replace(post_opengCorpInfo, '^', '')) + 1 = 5
            THEN nullif(trim(split_part(post_opengCorpInfo, '^', 3)), '')
        END AS post_awardCandidateRepresentative,
        CASE
            WHEN length(post_opengCorpInfo)
               - length(replace(post_opengCorpInfo, '^', '')) + 1 = 5
            THEN try_cast(nullif(trim(split_part(post_opengCorpInfo, '^', 4)), '') AS BIGINT)
            WHEN length(post_opengCorpInfo)
               - length(replace(post_opengCorpInfo, '^', '')) + 1 = 3
            THEN try_cast(nullif(trim(split_part(post_opengCorpInfo, '^', 2)), '') AS BIGINT)
        END AS parsed_valid_bid_amount,
        CASE
            WHEN length(post_opengCorpInfo)
               - length(replace(post_opengCorpInfo, '^', '')) + 1 = 5
            THEN try_cast(nullif(trim(split_part(post_opengCorpInfo, '^', 5)), '') AS DOUBLE)
            WHEN length(post_opengCorpInfo)
               - length(replace(post_opengCorpInfo, '^', '')) + 1 = 3
            THEN try_cast(nullif(trim(split_part(post_opengCorpInfo, '^', 3)), '') AS DOUBLE)
        END AS parsed_valid_bid_api_rate
    FROM openings_dedup
),
reserves AS (
    SELECT
        nullif(trim(bidNtceNo), '') AS bidNtceNo,
        nullif(trim(bidNtceOrd), '') AS bidNtceOrd,
        nullif(trim(bidClsfcNo), '') AS bidClsfcNo,
        nullif(trim(rbidNo), '') AS rbidNo,
        max(nullif(trim(bidNtceNm), '')) AS reserve_bidNtceNm,
        max(try_cast(nullif(trim(plnprc), '') AS BIGINT))
            AS candidate_planned_price,
        count(DISTINCT try_cast(nullif(trim(plnprc), '') AS BIGINT))
            AS planned_price_distinct_count,
        max(try_cast(nullif(trim(bssamt), '') AS BIGINT)) AS reserve_bssamt,
        count(*)::INTEGER AS reserve_row_count,
        max(try_cast(nullif(trim(totRsrvtnPrceNum), '') AS INTEGER))
            AS reserve_total_count,
        count(*) FILTER (WHERE trim(drwtYn) = 'Y')::INTEGER
            AS reserve_drawn_count,
        max(try_cast(nullif(trim(rlOpengDt), '') AS TIMESTAMP)) AS rlOpengDt
    FROM read_parquet({source['reserve_prices']}, union_by_name=true)
    GROUP BY bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo
),
joined_components AS (
    SELECT
        r.*,
        n.* EXCLUDE (bidNtceNo, bidNtceOrd),
        b.* EXCLUDE (bidNtceNo, bidNtceOrd, bidClsfcNo),
        l.license_list,
        coalesce(l.license_limit_count, 0)::INTEGER AS license_limit_count,
        o.* EXCLUDE (bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo),
        coalesce(b.b_npnInsrprm, a.a_npnInsrprm) AS c_npnInsrprm,
        coalesce(b.b_mrfnHealthInsrprm, a.a_mrfnHealthInsrprm)
            AS c_mrfnHealthInsrprm,
        coalesce(b.b_rtrfundNon, a.a_rtrfundNon) AS c_rtrfundNon,
        coalesce(b.b_odsnLngtrmrcprInsrprm, a.a_odsnLngtrmrcprInsrprm)
            AS c_odsnLngtrmrcprInsrprm,
        coalesce(b.b_sftyMngcst, a.a_sftyMngcst) AS c_sftyMngcst,
        coalesce(b.b_sftyChckMngcst, a.a_sftyChckMngcst)
            AS c_sftyChckMngcst,
        coalesce(b.b_qltyMngcst, a.a_qltyMngcst) AS c_qltyMngcst,
        CASE
            WHEN b.b_npnInsrprm IS NOT NULL
             AND b.b_mrfnHealthInsrprm IS NOT NULL
             AND b.b_rtrfundNon IS NOT NULL
             AND b.b_odsnLngtrmrcprInsrprm IS NOT NULL
             AND b.b_sftyMngcst IS NOT NULL
             AND b.b_sftyChckMngcst IS NOT NULL
             AND b.b_qltyMngcst IS NOT NULL
            THEN b.b_npnInsrprm + b.b_mrfnHealthInsrprm + b.b_rtrfundNon
               + b.b_odsnLngtrmrcprInsrprm + b.b_sftyMngcst
               + b.b_sftyChckMngcst + b.b_qltyMngcst
        END AS basis_a_total,
        CASE
            WHEN a.a_npnInsrprm IS NOT NULL
             AND a.a_mrfnHealthInsrprm IS NOT NULL
             AND a.a_rtrfundNon IS NOT NULL
             AND a.a_odsnLngtrmrcprInsrprm IS NOT NULL
             AND a.a_sftyMngcst IS NOT NULL
             AND a.a_sftyChckMngcst IS NOT NULL
             AND a.a_qltyMngcst IS NOT NULL
            THEN a.a_npnInsrprm + a.a_mrfnHealthInsrprm + a.a_rtrfundNon
               + a.a_odsnLngtrmrcprInsrprm + a.a_sftyMngcst
               + a.a_sftyChckMngcst + a.a_qltyMngcst
        END AS api_a_total
    FROM reserves r
    LEFT JOIN notices n USING (bidNtceNo, bidNtceOrd)
    LEFT JOIN basis b USING (bidNtceNo, bidNtceOrd, bidClsfcNo)
    LEFT JOIN a_values a USING (bidNtceNo, bidNtceOrd)
    LEFT JOIN licenses l USING (bidNtceNo, bidNtceOrd)
    LEFT JOIN openings o USING (bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo)
),
derived AS (
    SELECT
        *,
        CASE
            WHEN bidPrceCalclAYn = 'N' THEN 0::BIGINT
            WHEN bidPrceCalclAYn = 'Y'
             AND c_npnInsrprm IS NOT NULL
             AND c_mrfnHealthInsrprm IS NOT NULL
             AND c_rtrfundNon IS NOT NULL
             AND c_odsnLngtrmrcprInsrprm IS NOT NULL
             AND c_sftyMngcst IS NOT NULL
             AND c_sftyChckMngcst IS NOT NULL
             AND c_qltyMngcst IS NOT NULL
            THEN c_npnInsrprm + c_mrfnHealthInsrprm + c_rtrfundNon
               + c_odsnLngtrmrcprInsrprm + c_sftyMngcst
               + c_sftyChckMngcst + c_qltyMngcst
        END AS a_value_total,
        planned_price_distinct_count = 1
            AND candidate_planned_price > 0 AS quality_plnprc_valid,
        coalesce(
            sucsfbidLwltRate > 0 AND sucsfbidLwltRate <= 100,
            false
        ) AS quality_lower_rate_valid,
        CASE
            WHEN bidPrceCalclAYn = 'N' THEN true
            WHEN bidPrceCalclAYn = 'Y' THEN
                c_npnInsrprm IS NOT NULL
                AND c_mrfnHealthInsrprm IS NOT NULL
                AND c_rtrfundNon IS NOT NULL
                AND c_odsnLngtrmrcprInsrprm IS NOT NULL
                AND c_sftyMngcst IS NOT NULL
                AND c_sftyChckMngcst IS NOT NULL
                AND c_qltyMngcst IS NOT NULL
            ELSE false
        END AS quality_a_valid,
        CASE
            WHEN basis_a_total IS NULL OR api_a_total IS NULL THEN NULL
            ELSE basis_a_total = api_a_total
        END AS quality_a_sources_match,
        CASE
            WHEN bssamt IS NULL OR reserve_bssamt IS NULL THEN NULL
            ELSE bssamt = reserve_bssamt
        END AS quality_bssamt_match,
        coalesce(post_prtcptCnum >= 2, false)
            AS quality_competition_exists,
        coalesce(
            parsed_valid_bid_amount > 0
            AND parsed_valid_bid_api_rate > 0,
            false
        ) AS quality_valid_bid_parsed,
        coalesce(prearngPrceDcsnMthdNm = '복수예가', false)
            AS is_multiple_reserve
    FROM joined_components
),
prebid_derived AS (
    SELECT
        *,
        CASE
            WHEN bssamt > 0
             AND quality_lower_rate_valid
             AND quality_a_valid
            THEN a_value_total
               + (bssamt - a_value_total) * sucsfbidLwltRate / 100.0
        END AS basis_adjusted_floor_amount,
        CASE
            WHEN bssamt > 0
             AND rsrvtnPrceRngBgnRate IS NOT NULL
             AND rsrvtnPrceRngEndRate IS NOT NULL
            THEN bssamt * (
                1 + least(
                    rsrvtnPrceRngBgnRate,
                    rsrvtnPrceRngEndRate
                ) / 100.0
            )
        END AS possible_planned_price_min,
        CASE
            WHEN bssamt > 0
             AND rsrvtnPrceRngBgnRate IS NOT NULL
             AND rsrvtnPrceRngEndRate IS NOT NULL
            THEN bssamt * (
                1 + greatest(
                    rsrvtnPrceRngBgnRate,
                    rsrvtnPrceRngEndRate
                ) / 100.0
            )
        END AS possible_planned_price_max
    FROM derived
),
targets AS (
    SELECT
        *,
        quality_plnprc_valid
        AND coalesce(bssamt > 0, false)
        AND quality_lower_rate_valid
        AND quality_a_valid AS quality_target_valid,
        CASE WHEN quality_plnprc_valid THEN candidate_planned_price END
            AS target_planned_price,
        CASE
            WHEN quality_plnprc_valid AND bssamt > 0
            THEN candidate_planned_price::DOUBLE / bssamt
        END AS target_planned_price_ratio,
        CASE
            WHEN quality_plnprc_valid
             AND bssamt > 0
             AND quality_lower_rate_valid
             AND quality_a_valid
            THEN a_value_total
               + (candidate_planned_price - a_value_total)
               * sucsfbidLwltRate / 100.0
        END AS target_actual_floor_amount,
        CASE
            WHEN quality_valid_bid_parsed THEN parsed_valid_bid_amount
        END AS target_valid_bid_amount,
        CASE
            WHEN quality_valid_bid_parsed THEN parsed_valid_bid_api_rate
        END AS target_valid_bid_api_rate,
        CASE
            WHEN quality_valid_bid_parsed AND bssamt > 0
            THEN parsed_valid_bid_amount::DOUBLE / bssamt
        END AS target_valid_bid_ratio
    FROM prebid_derived
),
validated_targets AS (
    SELECT
        *,
        coalesce(
            quality_plnprc_valid
            AND bssamt > 0
            AND rsrvtnPrceRngBgnRate IS NOT NULL
            AND rsrvtnPrceRngEndRate IS NOT NULL
            AND target_planned_price_ratio
                BETWEEN 1 + least(
                    rsrvtnPrceRngBgnRate,
                    rsrvtnPrceRngEndRate
                ) / 100.0 - 0.000001
                AND 1 + greatest(
                    rsrvtnPrceRngBgnRate,
                    rsrvtnPrceRngEndRate
                ) / 100.0 + 0.000001,
            false
        ) AS quality_planned_price_in_range
    FROM targets
),
completed_targets AS (
    SELECT
        *,
        coalesce(
            quality_valid_bid_parsed
            AND quality_plnprc_valid
            AND abs(
                target_valid_bid_amount::DOUBLE / target_planned_price * 100.0
                - target_valid_bid_api_rate
            ) <= 0.01,
            false
        ) AS quality_valid_bid_rate_matches,
        coalesce(
            quality_valid_bid_parsed
            AND quality_target_valid
            AND target_valid_bid_amount >= target_actual_floor_amount,
            false
        ) AS quality_valid_bid_above_floor,
        CASE
            WHEN quality_valid_bid_parsed AND quality_target_valid
            THEN target_valid_bid_amount - target_actual_floor_amount
        END AS target_floor_to_bid_gap_amount,
        CASE
            WHEN quality_valid_bid_parsed
             AND quality_target_valid
             AND bssamt > 0
            THEN target_valid_bid_ratio
               - target_actual_floor_amount / bssamt
        END AS target_floor_to_bid_gap_ratio
    FROM validated_targets
)
SELECT
    bidNtceNo,
    bidNtceOrd,
    bidClsfcNo,
    rbidNo,
    coalesce(bidNtceNm, reserve_bidNtceNm) AS bidNtceNm,
    bidNtceDt,
    bidBeginDt,
    bidClseDt,
    opengDt,
    rlOpengDt,
    date_diff('hour', bidNtceDt, bidClseDt) AS notice_to_close_hours,
    date_diff('hour', bidBeginDt, bidClseDt) AS bid_window_hours,
    bssamt,
    presmptPrce,
    bdgtAmt,
    sucsfbidLwltRate,
    bidPrceCalclAYn,
    a_value_total,
    CASE WHEN bssamt > 0 THEN a_value_total::DOUBLE / bssamt END
        AS a_value_ratio,
    basis_adjusted_floor_amount,
    CASE
        WHEN bssamt > 0 THEN basis_adjusted_floor_amount / bssamt
    END AS basis_adjusted_floor_ratio,
    possible_planned_price_min,
    possible_planned_price_max,
    CASE
        WHEN bssamt > 0
         AND quality_lower_rate_valid
         AND quality_a_valid
         AND possible_planned_price_min IS NOT NULL
        THEN (
            a_value_total
            + (possible_planned_price_min - a_value_total)
              * sucsfbidLwltRate / 100.0
        ) / bssamt
    END AS possible_floor_min_ratio,
    CASE
        WHEN bssamt > 0
         AND quality_lower_rate_valid
         AND quality_a_valid
         AND possible_planned_price_max IS NOT NULL
        THEN (
            a_value_total
            + (possible_planned_price_max - a_value_total)
              * sucsfbidLwltRate / 100.0
        ) / bssamt
    END AS possible_floor_max_ratio,
    rsrvtnPrceRngBgnRate,
    rsrvtnPrceRngEndRate,
    prearngPrceDcsnMthdNm,
    bidMethdNm,
    cntrctCnclsMthdNm,
    sucsfbidMthdCd,
    sucsfbidMthdNm,
    cnstrtsiteRgnNm,
    ntceInsttCd,
    ntceInsttNm,
    dminsttCd,
    dminsttNm,
    mainCnsttyNm,
    license_list,
    license_limit_count,
    indstrytyLmtYn,
    reNtceYn,
    rgnDutyJntcontrctYn,
    cmmnSpldmdMethdNm,
    target_planned_price,
    target_planned_price_ratio,
    target_actual_floor_amount,
    CASE
        WHEN bssamt > 0 THEN target_actual_floor_amount / bssamt
    END AS target_actual_floor_ratio,
    target_valid_bid_amount,
    target_valid_bid_api_rate,
    target_valid_bid_ratio,
    target_floor_to_bid_gap_amount,
    target_floor_to_bid_gap_ratio,
    post_prtcptCnum,
    post_progrsDivCdNm,
    post_opengCorpInfo,
    post_opengCorpFieldCount,
    post_awardCandidateName,
    post_awardCandidateBusinessNo,
    post_awardCandidateRepresentative,
    reserve_row_count,
    reserve_total_count,
    reserve_drawn_count,
    quality_plnprc_valid,
    quality_planned_price_in_range,
    quality_lower_rate_valid,
    quality_a_valid,
    quality_a_sources_match,
    quality_bssamt_match,
    quality_target_valid,
    quality_competition_exists,
    quality_valid_bid_parsed,
    quality_valid_bid_rate_matches,
    quality_valid_bid_above_floor,
    is_multiple_reserve,
    coalesce(
        is_multiple_reserve
        AND sucsfbidLwltRate BETWEEN 79.0 AND 100.0
        AND (
            (
                sucsfbidMthdCd = '낙030029'
                AND (
                    sucsfbidMthdNm LIKE '%2인 이상 견적 제출%'
                    OR (
                        trim(coalesce(sucsfbidMthdNm, '')) = '공고서참조'
                        AND trim(coalesce(cntrctCnclsMthdNm, '')) = '수의계약'
                        AND trim(coalesce(bidMethdNm, '')) = '전자입찰'
                    )
                )
            )
            OR (
                sucsfbidMthdCd = '낙030001'
                AND sucsfbidMthdNm NOT LIKE '%관리규정외 수기심사%'
            )
        ),
        false
    ) AS is_standard_bid_scope,
    quality_target_valid
        AND quality_planned_price_in_range
        AND is_multiple_reserve AS is_model_eligible,
    quality_target_valid
        AND quality_planned_price_in_range
        AND is_multiple_reserve
        AND quality_competition_exists
        AND quality_valid_bid_parsed
        AND quality_valid_bid_rate_matches
        AND quality_valid_bid_above_floor AS is_competitor_model_eligible
FROM completed_targets
"""


def validate_output(
    connection: duckdb.DuckDBPyConnection,
    output_path: Path,
    expected_rows: int,
) -> dict[str, Any]:
    path = output_path.resolve().as_posix()
    columns = tuple(
        row[0]
        for row in connection.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [path]
        ).fetchall()
    )
    if columns != MODEL_BASE_COLUMNS:
        raise ModelBaseError("생성된 model_base 컬럼 구성이 예상과 다릅니다.")

    summary = connection.execute(
        """
        SELECT
            count(*) AS row_count,
            count(*) FILTER (WHERE is_model_eligible) AS eligible_rows,
            count(*) FILTER (WHERE is_competitor_model_eligible)
                AS competitor_eligible_rows,
            count(*) FILTER (
                WHERE is_competitor_model_eligible
                  AND is_standard_bid_scope
            ) AS standard_competitor_rows,
            count(*) FILTER (WHERE quality_target_valid) AS valid_target_rows,
            count(*) FILTER (WHERE quality_valid_bid_parsed)
                AS valid_bid_target_rows,
            count(*) FILTER (WHERE quality_plnprc_valid) AS valid_plnprc_rows,
            count(*) FILTER (WHERE quality_a_valid) AS valid_a_rows,
            min(rlOpengDt) AS first_opening,
            max(rlOpengDt) AS last_opening
        FROM read_parquet(?)
        """,
        [path],
    ).fetchone()
    row_count = int(summary[0])
    if row_count != expected_rows:
        raise ModelBaseError(
            f"개찰 키 행 수가 다릅니다: 원천={expected_rows:,}, 결과={row_count:,}"
        )

    duplicate_keys = connection.execute(
        """
        SELECT count(*)
        FROM (
            SELECT bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo
            FROM read_parquet(?)
            GROUP BY ALL
            HAVING count(*) > 1
        )
        """,
        [path],
    ).fetchone()[0]
    if duplicate_keys:
        raise ModelBaseError(f"중복 개찰 키가 {int(duplicate_keys):,}개 있습니다.")

    invalid_eligible = connection.execute(
        """
        SELECT count(*)
        FROM read_parquet(?)
        WHERE is_model_eligible
          AND (
              target_planned_price IS NULL
              OR target_actual_floor_amount IS NULL
              OR target_actual_floor_ratio IS NULL
          )
        """,
        [path],
    ).fetchone()[0]
    if invalid_eligible:
        raise ModelBaseError(
            f"정답이 없는 학습 가능 행이 {int(invalid_eligible):,}개 있습니다."
        )

    invalid_competitor_eligible = connection.execute(
        """
        SELECT count(*)
        FROM read_parquet(?)
        WHERE is_competitor_model_eligible
          AND (
              target_valid_bid_amount IS NULL
              OR target_valid_bid_api_rate IS NULL
              OR target_valid_bid_ratio IS NULL
              OR target_floor_to_bid_gap_amount IS NULL
              OR target_floor_to_bid_gap_ratio IS NULL
              OR target_floor_to_bid_gap_amount < 0
          )
        """,
        [path],
    ).fetchone()[0]
    if invalid_competitor_eligible:
        raise ModelBaseError(
            "Invalid competitor target rows marked eligible: "
            f"{int(invalid_competitor_eligible):,}"
        )

    null_required_flags = connection.execute(
        """
        SELECT count(*)
        FROM read_parquet(?)
        WHERE quality_plnprc_valid IS NULL
           OR quality_planned_price_in_range IS NULL
           OR quality_lower_rate_valid IS NULL
           OR quality_a_valid IS NULL
           OR quality_target_valid IS NULL
           OR quality_competition_exists IS NULL
           OR quality_valid_bid_parsed IS NULL
           OR quality_valid_bid_rate_matches IS NULL
           OR quality_valid_bid_above_floor IS NULL
           OR is_multiple_reserve IS NULL
           OR is_standard_bid_scope IS NULL
           OR is_model_eligible IS NULL
           OR is_competitor_model_eligible IS NULL
        """,
        [path],
    ).fetchone()[0]
    if null_required_flags:
        raise ModelBaseError(
            f"필수 품질 플래그가 비어 있는 행이 {int(null_required_flags):,}개 있습니다."
        )

    return {
        "row_count": row_count,
        "eligible_rows": int(summary[1]),
        "competitor_eligible_rows": int(summary[2]),
        "standard_competitor_rows": int(summary[3]),
        "valid_target_rows": int(summary[4]),
        "valid_bid_target_rows": int(summary[5]),
        "valid_plnprc_rows": int(summary[6]),
        "valid_a_rows": int(summary[7]),
        "first_opening": summary[8],
        "last_opening": summary[9],
    }


def replace_with_retry(source: Path, target: Path) -> None:
    for attempt in range(8):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


def build_model_base(parquet_root: Path, output_path: Path) -> dict[str, Any]:
    patterns = source_patterns(parquet_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(
        f".{output_path.stem}.{os.getpid()}.tmp.parquet"
    )
    temporary.unlink(missing_ok=True)
    connection = duckdb.connect()
    try:
        reserve_pattern = patterns["reserve_prices"]
        expected_rows = int(
            connection.execute(
                """
                SELECT count(*)
                FROM (
                    SELECT bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo
                    FROM read_parquet(?, union_by_name=true)
                    GROUP BY ALL
                )
                """,
                [reserve_pattern],
            ).fetchone()[0]
        )
        if expected_rows == 0:
            raise ModelBaseError("예정가격 상세에 개찰 키가 없습니다.")

        query = model_base_query(patterns)
        target = sql_literal(temporary.resolve().as_posix())
        connection.execute(
            f"COPY ({query}) TO {target} "
            "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)"
        )
        summary = validate_output(connection, temporary, expected_rows)
        replace_with_retry(temporary, output_path)
        summary["output_path"] = str(output_path.resolve())
        summary["output_bytes"] = output_path.stat().st_size
        return summary
    finally:
        connection.close()
        temporary.unlink(missing_ok=True)


def main() -> int:
    args = build_parser().parse_args()
    try:
        summary = build_model_base(args.parquet_root, args.output)
    except (ModelBaseError, duckdb.Error, OSError) as exc:
        raise SystemExit(f"model_base 생성 실패: {exc}") from exc

    print(f"전체 개찰 키: {summary['row_count']:,}행")
    print(f"유효 예정가격: {summary['valid_plnprc_rows']:,}행")
    print(f"유효 하한 정답: {summary['valid_target_rows']:,}행")
    print(f"파싱된 유효 투찰 정답: {summary['valid_bid_target_rows']:,}행")
    print(f"초기 모델 대상: {summary['eligible_rows']:,}행")
    print(f"경쟁투찰 모델 대상: {summary['competitor_eligible_rows']:,}행")
    print(f"표준 경쟁입찰 대상: {summary['standard_competitor_rows']:,}행")
    print(
        "실제 개찰 기간: "
        f"{summary['first_opening']} ~ {summary['last_opening']}"
    )
    print(
        f"저장: {summary['output_path']} "
        f"({summary['output_bytes'] / 1024**2:.1f} MiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
