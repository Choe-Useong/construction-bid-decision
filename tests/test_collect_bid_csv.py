from __future__ import annotations

import argparse
import csv
import io
import tempfile
import unittest
from datetime import date
from pathlib import Path

from construction_bid.collection.collect_bid_csv import (
    filter_rows_by_keys,
    load_scope_keys,
    month_ranges,
    parse_exported_csv,
    parse_report_total,
)


HEADER = [
    "조달방식",
    "업무구분",
    "입찰공고번호",
    "입찰공고차수",
    "입찰분류번호",
    "업체사업자등록번호",
    "투찰금액",
    "투찰율",
]


class CollectBidCsvTests(unittest.TestCase):
    def test_report_total_uses_total_after_slash(self) -> None:
        text = "데이터 행: 1 - 50/ 4,295    데이터 열: 2"
        self.assertEqual(parse_report_total(text), 4295)

    def test_parse_utf16_export_skips_prompt_lines(self) -> None:
        stream = io.StringIO()
        writer = csv.writer(stream, delimiter="\t", lineterminator="\r\n")
        writer.writerow(["검색조건 : 프롬프트 1: 공고게시일자(From)"])
        writer.writerow(["20260701"])
        writer.writerow(HEADER)
        writer.writerow(
            [
                "자체조달",
                "공사",
                "R26BK1",
                "000",
                "0",
                "1234567890",
                "100",
                "90.1",
            ]
        )

        header, rows = parse_exported_csv(stream.getvalue().encode("utf-16"))

        self.assertEqual(header, HEADER)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2:5], ["R26BK1", "000", "0"])

    def test_month_ranges_respect_partial_edges(self) -> None:
        self.assertEqual(
            month_ranges(date(2026, 1, 15), date(2026, 3, 3)),
            [
                (date(2026, 1, 15), date(2026, 1, 31)),
                (date(2026, 2, 1), date(2026, 2, 28)),
                (date(2026, 3, 1), date(2026, 3, 3)),
            ],
        )

    def test_filter_rows_matches_notice_and_order(self) -> None:
        rows = [
            ["자체조달", "공사", "N1", "000", "0", "1", "100", "90"],
            ["자체조달", "공사", "N1", "000", "1", "2", "101", "91"],
        ]

        filtered, matched = filter_rows_by_keys(
            HEADER, rows, {("N1", "000", "1")}
        )

        self.assertEqual(filtered, [rows[1]])
        self.assertEqual(matched, {("N1", "000", "1")})

    def test_load_scope_keys_applies_model_filters(self) -> None:
        try:
            import duckdb
        except ImportError:
            self.skipTest("duckdb is not installed")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "scope.parquet"
            connection = duckdb.connect()
            try:
                connection.execute(
                    """
                    COPY (
                      SELECT * FROM (VALUES
                        ('N1', '000', '0', TIMESTAMP '2026-07-01', '4994',
                         '강원특별자치도 홍천군', 399999999, true),
                        ('N2', '000', '0', TIMESTAMP '2026-07-02', '4994',
                         '서울특별시', 100000000, true),
                        ('N3', '000', '0', TIMESTAMP '2026-07-03', '4994',
                         '강원특별자치도 원주시', 400000000, true),
                        ('N4', '000', '0', TIMESTAMP '2026-08-01', '4994',
                         '강원특별자치도 춘천시', 100000000, true)
                      ) t(
                        bidNtceNo, bidNtceOrd, bidClsfcNo, bidNtceDt, license_list,
                        cnstrtsiteRgnNm, presmptPrce,
                        is_competitor_model_eligible
                      )
                    ) TO ? (FORMAT PARQUET)
                    """,
                    [str(path)],
                )
            finally:
                connection.close()
            args = argparse.Namespace(
                scope_parquet=path,
                license_code="4994",
                site_region_prefix="강원",
                presmpt_price_below=400000000,
                eligible_only=True,
            )

            keys = load_scope_keys(args, date(2026, 7, 1), date(2026, 7, 31))

            self.assertEqual(keys, {("N1", "000", "0")})


if __name__ == "__main__":
    unittest.main()
