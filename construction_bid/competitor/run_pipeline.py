from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from construction_bid.competitor.config import load_competitor_config
from construction_bid.drf.pipeline import DRFPipelineError, model_base_fingerprint, save_json
from construction_bid.experiments.config import experiment_config_hash
from construction_bid.experiments.registry import register_run


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run tuning, final training and backtesting for a C-only model."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def run(command: list[str], *, dry_run: bool = False) -> None:
    print(f"> {subprocess.list2cmdline(command)}")
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    args = build_parser().parse_args()
    config_path = args.config.resolve()
    config = load_competitor_config(config_path)
    config_hash = experiment_config_hash(config)
    experiment_name = config["experiment_name"]
    model_config = config["model"]
    tuning = config["tuning"]
    backtest = config["backtest"]
    artifact_root = resolve_path(args.artifact_root or config["output"]["artifact_root"])
    model_base = resolve_path(config["data"]["model_base"])
    if not model_base.is_file():
        raise DRFPipelineError(f"Model base not found: {model_base}")
    fingerprint = model_base_fingerprint(model_base)
    version_name = (
        ("smoke_" if args.smoke_test else "")
        + f"{config_hash[:8]}_{fingerprint['sha256'][:12]}"
    )
    study_dir = artifact_root / "studies" / experiment_name / version_name
    best_params = study_dir / "best_params.json"
    tune_command = [
        sys.executable,
        "-m",
        "construction_bid.competitor.tune",
        "--config",
        str(config_path),
        "--output-dir",
        str(study_dir),
        "--study-name",
        f"{experiment_name}_{version_name}",
    ]
    if args.smoke_test:
        tune_command.extend(
            [
                "--n-trials", "1",
                "--confirm-top", "1",
                "--confirm-seeds", "1",
                "--train-limit", "100",
                "--validation-limit", "50",
            ]
        )
        if model_config["type"] != "random_forest":
            tune_command.extend(
                ["--search-estimators", "2", "--confirm-estimators", "2"]
            )
    run(tune_command, dry_run=args.dry_run)
    if args.dry_run:
        print(f"Run output: {artifact_root / 'runs' / experiment_name / '<run_id>'}")
        return 0
    if not best_params.is_file():
        raise DRFPipelineError(f"Tuning did not create: {best_params}")

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"_{config_hash[:8]}_{uuid.uuid4().hex[:6]}"
    )
    run_dir = artifact_root / "runs" / experiment_name / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir / "experiment_config.json", config)
    save_json(run_dir / "best_params.json", read_json(best_params))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_name": experiment_name,
        "scope_name": config["scope"]["name"],
        "model_type": model_config["type"],
        "target": "target_valid_bid_ratio",
        "run_id": run_id,
        "config_sha256": config_hash,
        "model_base_sha256": fingerprint["sha256"],
        "config_path": str(config_path),
        "artifact_dir": str(run_dir),
        "smoke_test": args.smoke_test,
        "status": "training",
    }
    registry_path = artifact_root / "registry.json"
    save_json(run_dir / "run_manifest.json", manifest)
    register_run(registry_path, manifest)

    train_command = [
        sys.executable,
        "-m",
        "construction_bid.competitor.train",
        "--model-base", str(model_base),
        "--params-file", str(best_params),
        "--artifact-dir", str(run_dir),
        "--experiment-name", experiment_name,
        "--run-id", run_id,
        "--random-state", str(model_config["random_state"]),
        "--batch-size", str(tuning["batch_size"]),
    ]
    backtest_command = [
        sys.executable,
        "-m",
        "construction_bid.competitor.backtest",
        "--model-base", str(model_base),
        "--artifact-dir", str(run_dir),
        "--batch-size", str(backtest["batch_size"]),
        "--bootstrap-resamples", str(backtest.get("bootstrap_resamples", 10_000)),
        "--bootstrap-random-state", str(backtest.get("bootstrap_random_state", 42)),
        "--bootstrap-confidence-level", str(backtest.get("bootstrap_confidence_level", 0.95)),
    ]
    if args.smoke_test:
        train_command.extend(
            ["--train-limit", "100", "--validation-limit", "50", "--allow-limited-params"]
        )
        backtest_command.extend(["--test-limit", "25", "--allow-limited-artifact"])
    elif backtest.get("test_limit") is not None:
        backtest_command.extend(["--test-limit", str(backtest["test_limit"])])

    try:
        run(train_command)
        manifest["status"] = "trained"
        save_json(run_dir / "run_manifest.json", manifest)
        register_run(registry_path, manifest)
        run(backtest_command)
        metadata = read_json(run_dir / "metadata.json")
        report = read_json(run_dir / "backtest_metrics.json")
        manifest["status"] = "complete"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["selected_params"] = metadata["selected_params"]
        metrics = report["metrics"]
        manifest["test_metrics"] = {
            name: metrics[name]
            for name in (
                "rows",
                "interval_hit_rate",
                "below_floor_rate",
                "above_competitor_rate",
                "competitor_mae_bps",
                "pinball_loss_bps",
                "mean_recommended_ratio",
            )
        }
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        save_json(run_dir / "run_manifest.json", manifest)
        register_run(registry_path, manifest)
        raise
    save_json(run_dir / "run_manifest.json", manifest)
    register_run(registry_path, manifest)
    print(f"Completed competitor model run: {run_id}")
    print(f"Artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
