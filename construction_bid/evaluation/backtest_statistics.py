from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from construction_bid.drf.pipeline import DRFPipelineError


OUTCOMES = ("interval_hit", "below_floor", "above_competitor")
RATE_NAMES = (
    "interval_hit_rate",
    "below_floor_rate",
    "above_competitor_rate",
)


def bootstrap_strategy_metrics(
    outcomes: Sequence[str],
    cluster_ids: Sequence[str],
    *,
    resamples: int = 10_000,
    random_state: int = 42,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    if resamples <= 0:
        raise DRFPipelineError("bootstrap resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise DRFPipelineError("bootstrap confidence level must be between 0 and 1")
    if len(outcomes) == 0 or len(outcomes) != len(cluster_ids):
        raise DRFPipelineError("bootstrap outcomes and clusters must have equal rows")

    cluster_index: dict[str, int] = {}
    cluster_counts: list[list[int]] = []
    cluster_sizes: list[int] = []
    outcome_index = {name: index for index, name in enumerate(OUTCOMES)}
    for raw_cluster, outcome in zip(cluster_ids, outcomes, strict=True):
        cluster = str(raw_cluster).strip()
        if not cluster:
            raise DRFPipelineError("bootstrap cluster IDs must be non-blank")
        if outcome not in outcome_index:
            raise DRFPipelineError(f"Unknown backtest outcome: {outcome}")
        index = cluster_index.get(cluster)
        if index is None:
            index = len(cluster_counts)
            cluster_index[cluster] = index
            cluster_counts.append([0, 0, 0])
            cluster_sizes.append(0)
        cluster_counts[index][outcome_index[outcome]] += 1
        cluster_sizes[index] += 1

    counts = np.asarray(cluster_counts, dtype=np.int64)
    sizes = np.asarray(cluster_sizes, dtype=np.int64)
    cluster_count = counts.shape[0]
    rng = np.random.default_rng(random_state)
    bootstrap_rates = np.empty((resamples, len(OUTCOMES)), dtype=np.float64)
    for index in range(resamples):
        sampled = rng.integers(0, cluster_count, size=cluster_count)
        sampled_rows = int(sizes[sampled].sum())
        bootstrap_rates[index] = counts[sampled].sum(axis=0) / sampled_rows

    point_counts = counts.sum(axis=0)
    row_count = int(sizes.sum())
    alpha = 1.0 - confidence_level
    lower = np.quantile(bootstrap_rates, alpha / 2.0, axis=0)
    upper = np.quantile(bootstrap_rates, 1.0 - alpha / 2.0, axis=0)
    intervals = {
        rate_name: {
            "point_estimate": float(point_counts[index] / row_count),
            "bootstrap_mean": float(bootstrap_rates[:, index].mean()),
            "standard_error": float(bootstrap_rates[:, index].std(ddof=1)),
            "ci_lower": float(lower[index]),
            "ci_upper": float(upper[index]),
        }
        for index, rate_name in enumerate(RATE_NAMES)
    }
    return {
        "schema_version": 1,
        "method": "cluster percentile bootstrap",
        "comparison": False,
        "resampling_unit": "bidNtceNo",
        "rows": row_count,
        "clusters": cluster_count,
        "resamples": int(resamples),
        "random_state": int(random_state),
        "confidence_level": float(confidence_level),
        "point_counts": {
            name: int(point_counts[index])
            for index, name in enumerate(OUTCOMES)
        },
        "intervals": intervals,
    }


def write_records_parquet(path: Path, records: Sequence[dict[str, Any]]) -> None:
    if not records:
        raise DRFPipelineError("Cannot write an empty prediction table")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    process_id = os.getpid()
    json_path = path.with_name(f".{path.name}.{process_id}.jsonl.tmp")
    parquet_path = path.with_name(f".{path.name}.{process_id}.parquet.tmp")
    try:
        with json_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                )
                handle.write("\n")
        input_sql = json_path.resolve().as_posix().replace("'", "''")
        output_sql = parquet_path.resolve().as_posix().replace("'", "''")
        connection = duckdb.connect()
        try:
            connection.execute(
                "COPY (SELECT * FROM read_json_auto("
                f"'{input_sql}', format='newline_delimited')) "
                f"TO '{output_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
        finally:
            connection.close()
        os.replace(parquet_path, path)
    finally:
        json_path.unlink(missing_ok=True)
        parquet_path.unlink(missing_ok=True)
