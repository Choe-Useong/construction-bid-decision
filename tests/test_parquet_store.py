from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import duckdb

from construction_bid.collection.parquet_store import (
    SOURCE_NAMES,
    compress_json_cache,
    collect_parquet_range,
    metadata_path,
    parquet_complete,
    parquet_source_complete,
    read_metadata,
    source_path,
    write_metadata,
    write_parquet,
)
from construction_bid.collection.inspect_api_values import CORE_SOURCES


class ParquetStoreTest(unittest.TestCase):
    def test_write_parquet_preserves_text_and_rows(self) -> None:
        rows = [
            {"bidNtceNo": "A-1", "text": "comma, newline\nvalue", "empty": None},
            {"bidNtceNo": "A-2", "text": "한글", "empty": ""},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notices.parquet"
            write_parquet(path, rows)

            connection = duckdb.connect()
            try:
                actual = connection.execute(
                    "SELECT bidNtceNo, text, empty FROM read_parquet(?) "
                    "ORDER BY bidNtceNo",
                    [str(path)],
                ).fetchall()
            finally:
                connection.close()

        self.assertEqual(
            actual,
            [("A-1", "comma, newline\nvalue", None), ("A-2", "한글", None)],
        )

    def test_parquet_complete_checks_all_source_files(self) -> None:
        start = date(2024, 11, 1)
        end = date(2024, 11, 30)
        name = "20241101_20241130"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            totals = {}
            for source_name in SOURCE_NAMES:
                path = source_path(root, source_name, name)
                write_parquet(path, [{"bidNtceNo": source_name}])
                totals[source_name] = {
                    "api_rows": 1,
                    "rows": 1,
                    "bytes": path.stat().st_size,
                }
            write_metadata(
                metadata_path(root, name),
                {
                    "storage_schema_version": 1,
                    "start_date": start.isoformat(),
                    "end_date": end.isoformat(),
                    "source_totals": totals,
                },
            )

            self.assertTrue(parquet_complete(root, name, start, end))
            source_path(root, SOURCE_NAMES[0], name).unlink()
            self.assertFalse(parquet_complete(root, name, start, end))

    def test_partial_collection_preserves_completed_source_metadata(self) -> None:
        start = date(2024, 11, 1)
        end = date(2024, 11, 30)
        name = "20241101_20241130"
        first, second = CORE_SOURCES[:2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "parquet"
            cache = Path(directory) / "raw"
            with patch(
                "construction_bid.collection.parquet_store.collect_source",
                return_value=([{"bidNtceNo": "A-1"}], 1),
            ):
                collect_parquet_range(
                    api_key="test",
                    range_name=name,
                    start_date=start,
                    end_date=end,
                    workers=1,
                    page_size=999,
                    parquet_root=root,
                    cache_dir=cache,
                    sources=(first,),
                )
                collect_parquet_range(
                    api_key="test",
                    range_name=name,
                    start_date=start,
                    end_date=end,
                    workers=1,
                    page_size=999,
                    parquet_root=root,
                    cache_dir=cache,
                    sources=(second,),
                )

            totals = read_metadata(metadata_path(root, name))["source_totals"]
            self.assertEqual(set(totals), {first.name, second.name})
            self.assertTrue(
                parquet_source_complete(root, name, start, end, first.name)
            )
            self.assertTrue(
                parquet_source_complete(root, name, start, end, second.name)
            )

    def test_reserve_prices_are_a_required_raw_source(self) -> None:
        self.assertIn("reserve_prices", SOURCE_NAMES)

    def test_compress_json_cache_is_lossless(self) -> None:
        payload = {"response": {"body": {"items": [1, 2, 3]}}}
        with tempfile.TemporaryDirectory() as directory:
            operation = Path(directory) / "operation"
            operation.mkdir()
            source = operation / "page_00001.json"
            source.write_text(json.dumps(payload), encoding="utf-8")

            count, _ = compress_json_cache(Path(directory))
            compressed = source.with_suffix(".json.gz")
            with gzip.open(compressed, "rt", encoding="utf-8") as file:
                restored = json.load(file)

            self.assertEqual(count, 1)
            self.assertFalse(source.exists())
            self.assertEqual(restored, payload)


if __name__ == "__main__":
    unittest.main()
