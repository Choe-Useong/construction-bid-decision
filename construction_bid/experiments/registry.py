from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from construction_bid.drf.pipeline import DRFPipelineError, save_json


def load_registry(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {"schema_version": 1, "runs": {}, "latest_completed": {}}
    with path.open("r", encoding="utf-8") as handle:
        values = json.load(handle)
    if values.get("schema_version") != 1 or not isinstance(values.get("runs"), dict):
        raise DRFPipelineError(f"Invalid model registry: {path}")
    values.setdefault("latest_completed", {})
    return values


def register_run(path: Path, entry: dict[str, Any]) -> None:
    run_id = entry.get("run_id")
    experiment_name = entry.get("experiment_name")
    if not isinstance(run_id, str) or not run_id:
        raise DRFPipelineError("Registry entry requires run_id")
    if not isinstance(experiment_name, str) or not experiment_name:
        raise DRFPipelineError("Registry entry requires experiment_name")
    values = load_registry(path)
    values["runs"][run_id] = entry
    if entry.get("status") == "complete":
        values["latest_completed"][experiment_name] = run_id
    save_json(path, values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect saved model runs.")
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list")
    show = subparsers.add_parser("show")
    show.add_argument("run_id")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    registry = load_registry(args.artifact_root / "registry.json")
    if args.command == "show":
        entry = registry["runs"].get(args.run_id)
        if entry is None:
            raise DRFPipelineError(f"Unknown run_id: {args.run_id}")
        print(json.dumps(entry, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    runs = sorted(
        registry["runs"].values(),
        key=lambda entry: entry.get("created_at_utc", ""),
        reverse=True,
    )
    if not runs:
        print("No registered model runs.")
        return 0
    print("run_id\tstatus\texperiment\tmodel\tinterval_hit_rate")
    for entry in runs:
        metrics = entry.get("test_metrics") or {}
        hit = metrics.get("interval_hit_rate")
        hit_text = "" if hit is None else f"{float(hit):.6f}"
        print(
            f"{entry.get('run_id', '')}\t{entry.get('status', '')}\t"
            f"{entry.get('experiment_name', '')}\t{entry.get('model_type', '')}\t"
            f"{hit_text}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
