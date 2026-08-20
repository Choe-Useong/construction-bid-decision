from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import duckdb

from construction_bid.collection.parquet_store import write_parquet
from construction_bid.datasets.build_model_base import (
    MODEL_BASE_COLUMNS,
    ModelBaseError,
    build_model_base,
)


NOTICE_DEFAULTS = {
    "bidNtceNm": "테스트 공사",
    "bidNtceDt": "2025-01-01 09:00:00",
    "bidBeginDt": "2025-01-02 09:00:00",
    "bidClseDt": "2025-01-03 09:00:00",
    "opengDt": "2025-01-03 10:00:00",
    "presmptPrce": "900",
    "bdgtAmt": "1000",
    "sucsfbidLwltRate": "80",
    "prearngPrceDcsnMthdNm": "복수예가",
    "bidMethdNm": "전자입찰",
    "cntrctCnclsMthdNm": "제한경쟁",
    "sucsfbidMthdCd": "낙030001",
    "sucsfbidMthdNm": "적격심사제-추정가격이 2억원 미만인 입찰공사",
    "cnstrtsiteRgnNm": "서울특별시",
    "ntceInsttCd": "I1",
    "ntceInsttNm": "공고기관",
    "dminsttCd": "D1",
    "dminsttNm": "수요기관",
    "mainCnsttyNm": "전기공사업",
    "indstrytyLmtYn": "Y",
    "reNtceYn": "N",
    "rgnDutyJntcontrctYn": "N",
    "cmmnSpldmdMethdNm": "(없음)공동수급불허",
    "chgDt": "",
    "rgstDt": "2025-01-01 09:00:00",
}

A_COMPONENTS = {
    "npnInsrprm": "1",
    "mrfnHealthInsrprm": "2",
    "rtrfundNon": "3",
    "odsnLngtrmrcprInsrprm": "4",
    "sftyMngcst": "5",
    "sftyChckMngcst": "6",
    "qltyMngcst": "7",
}


def notice(number: str, **values: str) -> dict[str, str]:
    row = dict(NOTICE_DEFAULTS)
    row.update({"bidNtceNo": number, "bidNtceOrd": "000"})
    row.update(values)
    return row


def basis(number: str, a_yn: str = "Y") -> dict[str, str]:
    row = {
        "bidNtceNo": number,
        "bidNtceOrd": "000",
        "bidClsfcNo": "0",
        "bssamt": "1000",
        "rsrvtnPrceRngBgnRate": "-3",
        "rsrvtnPrceRngEndRate": "+3",
        "bidPrceCalclAYn": a_yn,
        "inptDt": "2025-01-01 10:00:00",
    }
    row.update(A_COMPONENTS if a_yn == "Y" else {key: "0" for key in A_COMPONENTS})
    return row


def a_values(number: str) -> dict[str, str]:
    row = {
        "bidNtceNo": number,
        "bidNtceOrd": "000",
        "bidPrceCalclAOpenDt": "2025-01-01 10:00:00",
    }
    row.update(A_COMPONENTS)
    return row


def reserve_row(
    number: str,
    serial: int,
    planned_price: str,
    drawn: bool,
) -> dict[str, str]:
    return {
        "bidNtceNo": number,
        "bidNtceOrd": "000",
        "bidClsfcNo": "0",
        "rbidNo": "000",
        "bidNtceNm": "테스트 공사",
        "plnprc": planned_price,
        "bssamt": "1000",
        "totRsrvtnPrceNum": "15",
        "compnoRsrvtnPrceSno": str(serial),
        "drwtYn": "Y" if drawn else "N",
        "rlOpengDt": "2025-01-03 10:01:00",
    }


class BuildModelBaseTest(unittest.TestCase):
    def write_sources(self, root: Path) -> None:
        old_notice = notice(
            "N1",
            bidNtceNm="이전 공고명",
            rgstDt="2025-01-01 08:00:00",
        )
        latest_notice = notice(
            "N1",
            bidNtceNm="최신 공고명",
            rgstDt="2025-01-01 09:00:00",
        )
        notices = [
            old_notice,
            latest_notice,
            notice(
                "N2",
                sucsfbidLwltRate="0.1",
                sucsfbidMthdCd="낙030010",
                sucsfbidMthdNm=(
                    "수의시담(2인 이상)-"
                    "2인이상 지정업체의 견적에의한 수의계약"
                ),
            ),
        ]
        licenses = [
            {
                "bidNtceNo": "N1",
                "bidNtceOrd": "000",
                "lcnsLmtNm": "전기공사업/0037",
            },
            {
                "bidNtceNo": "N1",
                "bidNtceOrd": "000",
                "lcnsLmtNm": "정보통신공사업/0036",
            },
        ]
        basis_rows = [basis("N1"), basis("N2", a_yn="N")]
        a_rows = [a_values("N1")]
        openings = [
            {
                "bidNtceNo": "N1",
                "bidNtceOrd": "000",
                "bidClsfcNo": "0",
                "rbidNo": "000",
                "prtcptCnum": "10",
                "progrsDivCdNm": "개찰완료",
                "opengCorpInfo": "업체^900^90",
                "inptDt": "2025-01-03 10:02:00",
            }
        ]
        openings.extend(
            [
                {
                    "bidNtceNo": "N1",
                    "bidNtceOrd": "000",
                    "bidClsfcNo": "0",
                    "rbidNo": "000",
                    "prtcptCnum": "10",
                    "progrsDivCdNm": "complete",
                    "opengCorpInfo": "Vendor^1234567890^Owner^900^88.235",
                    "inptDt": "2025-01-03 10:03:00",
                },
                {
                    "bidNtceNo": "N2",
                    "bidNtceOrd": "000",
                    "bidClsfcNo": "0",
                    "rbidNo": "000",
                    "prtcptCnum": "2",
                    "progrsDivCdNm": "complete",
                    "opengCorpInfo": "Multiple candidates^800^80",
                    "inptDt": "2025-01-03 10:02:00",
                },
            ]
        )
        reserves = [
            reserve_row("N1", serial, "1020", serial <= 4)
            for serial in range(1, 16)
        ]
        reserves.extend(
            [
                reserve_row("N2", 1, "1000", True),
                reserve_row("N2", 2, "1001", False),
            ]
        )
        rows_by_source = {
            "notices": notices,
            "license_limits": licenses,
            "basis_amounts": basis_rows,
            "a_values": a_rows,
            "opening_results": openings,
            "reserve_prices": reserves,
        }
        for source_name, rows in rows_by_source.items():
            write_parquet(root / source_name / "sample.parquet", rows)

    def test_builds_typed_unique_rows_and_targets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "parquet"
            output = Path(directory) / "derived" / "model_base.parquet"
            self.write_sources(root)

            summary = build_model_base(root, output)
            connection = duckdb.connect()
            try:
                columns = tuple(
                    row[0]
                    for row in connection.execute(
                        "DESCRIBE SELECT * FROM read_parquet(?)", [str(output)]
                    ).fetchall()
                )
                rows = connection.execute(
                    """
                    SELECT
                        bidNtceNo,
                        bidNtceNm,
                        a_value_total,
                        target_planned_price,
                        target_actual_floor_amount,
                        target_actual_floor_ratio,
                        license_limit_count,
                        quality_a_sources_match,
                        quality_plnprc_valid,
                        quality_planned_price_in_range,
                        is_model_eligible
                    FROM read_parquet(?)
                    ORDER BY bidNtceNo
                    """,
                    [str(output)],
                ).fetchall()
                derived_rows = connection.execute(
                    """
                    SELECT
                        bidNtceNo,
                        basis_adjusted_floor_amount,
                        basis_adjusted_floor_ratio,
                        possible_planned_price_min,
                        possible_planned_price_max,
                        possible_floor_min_ratio,
                        possible_floor_max_ratio,
                        target_valid_bid_amount,
                        target_valid_bid_api_rate,
                        target_valid_bid_ratio,
                        target_floor_to_bid_gap_amount,
                        target_floor_to_bid_gap_ratio,
                        post_opengCorpFieldCount,
                        post_awardCandidateName,
                        post_awardCandidateBusinessNo,
                        post_awardCandidateRepresentative,
                        quality_valid_bid_parsed,
                        quality_valid_bid_rate_matches,
                        quality_valid_bid_above_floor,
                        quality_competition_exists,
                        is_standard_bid_scope,
                        is_competitor_model_eligible
                    FROM read_parquet(?)
                    ORDER BY bidNtceNo
                    """,
                    [str(output)],
                ).fetchall()
            finally:
                connection.close()

        self.assertEqual(summary["row_count"], 2)
        self.assertEqual(summary["eligible_rows"], 1)
        self.assertEqual(summary["competitor_eligible_rows"], 1)
        self.assertEqual(summary["standard_competitor_rows"], 1)
        self.assertEqual(columns, MODEL_BASE_COLUMNS)
        self.assertEqual(rows[0][0:4], ("N1", "최신 공고명", 28, 1020))
        self.assertAlmostEqual(rows[0][4], 821.6)
        self.assertAlmostEqual(rows[0][5], 0.8216)
        self.assertEqual(rows[0][6:], (2, True, True, True, True))
        self.assertEqual(rows[1][0], "N2")
        self.assertIsNone(rows[1][3])
        self.assertFalse(rows[1][8])
        self.assertFalse(rows[1][9])
        self.assertFalse(rows[1][10])

        n1 = derived_rows[0]
        self.assertEqual(n1[0], "N1")
        self.assertAlmostEqual(n1[1], 805.6)
        self.assertAlmostEqual(n1[2], 0.8056)
        self.assertAlmostEqual(n1[3], 970.0)
        self.assertAlmostEqual(n1[4], 1030.0)
        self.assertAlmostEqual(n1[5], 0.7816)
        self.assertAlmostEqual(n1[6], 0.8296)
        self.assertEqual(n1[7], 900)
        self.assertAlmostEqual(n1[8], 88.235)
        self.assertAlmostEqual(n1[9], 0.9)
        self.assertAlmostEqual(n1[10], 78.4)
        self.assertAlmostEqual(n1[11], 0.0784)
        self.assertEqual(n1[12:16], (5, "Vendor", "1234567890", "Owner"))
        self.assertEqual(n1[16:], (True, True, True, True, True, True))

        n2 = derived_rows[1]
        self.assertEqual(n2[0], "N2")
        self.assertEqual(n2[7], 800)
        self.assertEqual(n2[12:16], (3, "Multiple candidates", None, None))
        self.assertTrue(n2[16])
        self.assertFalse(n2[17])
        self.assertFalse(n2[18])
        self.assertTrue(n2[19])
        self.assertFalse(n2[20])
        self.assertFalse(n2[21])

    def test_single_participant_is_not_competitor_eligible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "parquet"
            output = Path(directory) / "derived" / "model_base.parquet"
            self.write_sources(root)
            write_parquet(
                root / "opening_results" / "single_participant.parquet",
                [
                    {
                        "bidNtceNo": "N1",
                        "bidNtceOrd": "000",
                        "bidClsfcNo": "0",
                        "rbidNo": "000",
                        "prtcptCnum": "1",
                        "progrsDivCdNm": "complete",
                        "opengCorpInfo": "Vendor^1234567890^Owner^900^88.235",
                        "inptDt": "2025-01-03 10:04:00",
                    }
                ],
            )

            build_model_base(root, output)
            connection = duckdb.connect()
            try:
                row = connection.execute(
                    """
                    SELECT
                        is_model_eligible,
                        quality_competition_exists,
                        is_competitor_model_eligible
                    FROM read_parquet(?)
                    WHERE bidNtceNo = 'N1'
                    """,
                    [str(output)],
                ).fetchone()
            finally:
                connection.close()

        self.assertEqual(row, (True, False, False))

    def test_reference_notice_name_is_standard_for_electronic_private_contract(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "parquet"
            output = Path(directory) / "derived" / "model_base.parquet"
            self.write_sources(root)
            write_parquet(
                root / "notices" / "reference_notice_name.parquet",
                [
                    notice(
                        "N1",
                        sucsfbidLwltRate="87.745",
                        bidMethdNm="전자입찰",
                        cntrctCnclsMthdNm="수의계약",
                        sucsfbidMthdCd="낙030029",
                        sucsfbidMthdNm="공고서참조",
                        rgstDt="2025-01-01 10:00:00",
                    )
                ],
            )

            build_model_base(root, output)
            connection = duckdb.connect()
            try:
                is_standard = connection.execute(
                    """
                    SELECT is_standard_bid_scope
                    FROM read_parquet(?)
                    WHERE bidNtceNo = 'N1'
                    """,
                    [str(output)],
                ).fetchone()[0]
            finally:
                connection.close()

        self.assertTrue(is_standard)

    def test_missing_source_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "parquet"
            root.mkdir()
            with self.assertRaises(ModelBaseError):
                build_model_base(root, Path(directory) / "model_base.parquet")


if __name__ == "__main__":
    unittest.main()
