from __future__ import annotations

import argparse
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

from construction_bid.collection import collect_api_history


class CollectApiHistoryTest(unittest.TestCase):
    def test_notice_quota_does_not_stop_award_sources(self) -> None:
        args = argparse.Namespace(
            start_date=date(2024, 11, 1),
            end_date=date(2024, 11, 30),
            order="newest",
            dry_run=False,
            max_calls_per_service=900,
            minimum_remaining=50,
            max_months=0,
            workers=1,
            page_size=999,
            refresh=False,
        )
        called_sources: list[str] = []

        def collect_one_source(**kwargs):
            source = kwargs["sources"][0]
            called_sources.append(source.name)
            if collect_api_history.service_name(source.base_url) == "bid_notice":
                raise collect_api_history.QuotaPaused("notice quota reached")
            return {"source_totals": {}}

        budget = Mock()
        budget.snapshot.return_value = {"date": "2024-11-30", "services": {}}
        manifest = {
            "requested_months": 1,
            "storage_complete_months": 0,
            "months": [],
        }

        with tempfile.TemporaryDirectory() as directory, patch.object(
            collect_api_history, "PARQUET_ROOT", Path(directory) / "parquet"
        ), patch.object(
            collect_api_history, "load_api_key", return_value="test"
        ), patch.object(
            collect_api_history, "PersistentDailyBudget", return_value=budget
        ), patch.object(
            collect_api_history, "parquet_complete", return_value=False
        ), patch.object(
            collect_api_history, "parquet_source_complete", return_value=False
        ), patch.object(
            collect_api_history,
            "collect_parquet_range",
            side_effect=collect_one_source,
        ), patch.object(
            collect_api_history, "compress_json_cache", return_value=(0, 0)
        ), patch.object(
            collect_api_history, "build_duckdb_catalog"
        ), patch.object(
            collect_api_history, "build_manifest", return_value=manifest
        ), patch.object(
            collect_api_history, "print_status"
        ):
            result = collect_api_history.run_backfill(args)

        self.assertEqual(result, 0)
        self.assertEqual(
            called_sources,
            ["notices", "opening_results", "reserve_prices"],
        )

    def test_award_quota_does_not_stop_notice_sources(self) -> None:
        args = argparse.Namespace(
            start_date=date(2024, 11, 1),
            end_date=date(2024, 11, 30),
            order="newest",
            dry_run=False,
            max_calls_per_service=900,
            minimum_remaining=50,
            max_months=0,
            workers=1,
            page_size=999,
            refresh=False,
        )
        called_sources: list[str] = []

        def collect_one_source(**kwargs):
            source = kwargs["sources"][0]
            called_sources.append(source.name)
            if collect_api_history.service_name(source.base_url) == "award":
                raise collect_api_history.QuotaPaused("award quota reached")
            return {"source_totals": {}}

        budget = Mock()
        budget.snapshot.return_value = {"date": "2024-11-30", "services": {}}
        manifest = {
            "requested_months": 1,
            "storage_complete_months": 0,
            "months": [],
        }

        with tempfile.TemporaryDirectory() as directory, patch.object(
            collect_api_history, "PARQUET_ROOT", Path(directory) / "parquet"
        ), patch.object(
            collect_api_history, "load_api_key", return_value="test"
        ), patch.object(
            collect_api_history, "PersistentDailyBudget", return_value=budget
        ), patch.object(
            collect_api_history, "parquet_complete", return_value=False
        ), patch.object(
            collect_api_history, "parquet_source_complete", return_value=False
        ), patch.object(
            collect_api_history,
            "collect_parquet_range",
            side_effect=collect_one_source,
        ), patch.object(
            collect_api_history, "compress_json_cache", return_value=(0, 0)
        ), patch.object(
            collect_api_history, "build_duckdb_catalog"
        ), patch.object(
            collect_api_history, "build_manifest", return_value=manifest
        ), patch.object(
            collect_api_history, "print_status"
        ):
            result = collect_api_history.run_backfill(args)

        self.assertEqual(result, 0)
        self.assertEqual(
            called_sources,
            [
                "notices",
                "license_limits",
                "basis_amounts",
                "a_values",
                "opening_results",
            ],
        )

if __name__ == "__main__":
    unittest.main()
