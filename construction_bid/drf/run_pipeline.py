from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from construction_bid.drf.pipeline import (
    RAW_RATIO,
    DRFPipelineError,
    model_base_fingerprint,
    save_json,
)
from construction_bid.experiments.config import (
    experiment_config_hash,
    load_experiment_config,
)
from construction_bid.experiments.registry import register_run


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run tuning, final DRF training and untouched-period backtesting."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        help="Override output.artifact_root, primarily for isolated tests.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use isolated one-tree development limits instead of a production run.",
    )
    return parser


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _command_text(command: list[str]) -> str:
    return subprocess.list2cmdline(command)


def _run(command: list[str], *, dry_run: bool) -> None:
    print(f"> {_command_text(command)}")
    if not dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _new_run_id(config_hash: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:6]
    return f"{timestamp}_{config_hash[:8]}_{suffix}"


def _scope_args(scope: dict[str, Any]) -> list[str]:
    arguments: list[str] = []
    required_license = scope.get("required_license")
    if required_license is not None:
        arguments.extend(["--required-license", required_license])
    max_price = scope.get("max_estimated_price_exclusive")
    if max_price is not None:
        arguments.extend(["--max-estimated-price", str(max_price)])
    return arguments


def main() -> int:
    args = build_parser().parse_args()
    config_path = args.config.resolve()
    config = load_experiment_config(config_path)
    config_hash = experiment_config_hash(config)
    experiment_name = config["experiment_name"]
    data = config["data"]
    scope = config["scope"]
    model = config["model"]
    target_coordinate = model.get("target_coordinate", RAW_RATIO)
    tuning = config["tuning"]
    backtest = config["backtest"]
    artifact_root = _resolve_project_path(
        args.artifact_root or config["output"]["artifact_root"]
    )
    model_base = _resolve_project_path(data["model_base"])
    if not model_base.is_file():
        raise DRFPipelineError(f"Model base not found: {model_base}")

    base_fingerprint = model_base_fingerprint(model_base)
    study_version = (
        ("smoke_" if args.smoke_test else "")
        + f"{config_hash[:8]}_{base_fingerprint['sha256'][:12]}"
    )
    study_dir = artifact_root / "studies" / experiment_name / study_version
    study_name = f"{experiment_name}_{study_version}"
    best_params = study_dir / "best_params.json"
    registry_path = artifact_root / "registry.json"
    if not args.dry_run:
        study_dir.mkdir(parents=True, exist_ok=True)

    tune_trials = 1 if args.smoke_test else tuning["trials"]
    search_estimators = 1 if args.smoke_test else tuning["search_estimators"]
    confirm_top = 1 if args.smoke_test else tuning["confirm_top"]
    confirm_estimators = 1 if args.smoke_test else tuning["confirm_estimators"]
    confirm_seeds = 1 if args.smoke_test else tuning["confirm_seeds"]
    final_estimators = 1 if args.smoke_test else model["final_estimators"]
    bandwidth_pairs = 10_000 if args.smoke_test else tuning["bandwidth_pairs"]

    tune_command = [
        sys.executable,
        "-m",
        "construction_bid.drf.tune",
        "--model-base",
        str(model_base),
        "--output-dir",
        str(study_dir),
        "--study-name",
        study_name,
        "--train-end",
        data["train_end_exclusive"],
        "--validation-end",
        data["validation_end_exclusive"],
        "--target-coordinate",
        target_coordinate,
        "--search-space-file",
        str(config_path),
        "--n-trials",
        str(tune_trials),
        "--search-estimators",
        str(search_estimators),
        "--confirm-top",
        str(confirm_top),
        "--confirm-estimators",
        str(confirm_estimators),
        "--confirm-seeds",
        str(confirm_seeds),
        "--final-estimators",
        str(final_estimators),
        "--bandwidth-pairs",
        str(bandwidth_pairs),
        "--batch-size",
        str(tuning["batch_size"]),
        "--random-state",
        str(model["random_state"]),
        "--validation-method",
        tuning.get("validation_method", "holdout"),
        "--folds",
        str(tuning.get("folds", 5)),
        "--shuffle" if tuning.get("shuffle", True) else "--no-shuffle",
        "--fold-random-state",
        str(tuning.get("fold_random_state", 42)),
        *_scope_args(scope),
    ]
    if args.smoke_test:
        tune_command.extend(["--validation-limit", "50"])
    _run(tune_command, dry_run=args.dry_run)
    if args.dry_run:
        print(
            f"Run output: {artifact_root / 'runs' / experiment_name / '<run_id>'}"
        )
        return 0
    if not best_params.is_file():
        raise DRFPipelineError(f"Tuning did not create: {best_params}")

    run_id = _new_run_id(config_hash)
    run_dir = artifact_root / "runs" / experiment_name / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir / "experiment_config.json", config)
    save_json(run_dir / "best_params.json", _read_json(best_params))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_name": experiment_name,
        "scope_name": scope["name"],
        "model_type": model["type"],
        "target_coordinate": target_coordinate,
        "run_id": run_id,
        "config_sha256": config_hash,
        "model_base_sha256": base_fingerprint["sha256"],
        "config_path": str(config_path),
        "artifact_dir": str(run_dir),
        "smoke_test": args.smoke_test,
        "status": "training",
    }
    save_json(run_dir / "run_manifest.json", manifest)
    register_run(registry_path, manifest)

    train_command = [
        sys.executable,
        "-m",
        "construction_bid.drf.train",
        "--model-base",
        str(model_base),
        "--params-file",
        str(best_params),
        "--artifact-dir",
        str(run_dir),
        "--experiment-name",
        experiment_name,
        "--run-id",
        run_id,
        "--random-state",
        str(model["random_state"]),
        "--target-coordinate",
        target_coordinate,
        "--bandwidth-pairs",
        str(bandwidth_pairs),
        "--batch-size",
        str(tuning["batch_size"]),
    ]
    if args.smoke_test:
        train_command.extend(
            ["--validation-limit", "50", "--allow-limited-params"]
        )

    backtest_command = [
        sys.executable,
        "-m",
        "construction_bid.drf.backtest",
        "--model-base",
        str(model_base),
        "--artifact-dir",
        str(run_dir),
        "--batch-size",
        str(backtest["batch_size"]),
        "--bootstrap-resamples",
        str(backtest.get("bootstrap_resamples", 10_000)),
        "--bootstrap-random-state",
        str(backtest.get("bootstrap_random_state", 42)),
        "--bootstrap-confidence-level",
        str(backtest.get("bootstrap_confidence_level", 0.95)),
    ]
    test_limit = 10 if args.smoke_test else backtest.get("test_limit")
    if test_limit is not None:
        backtest_command.extend(["--test-limit", str(test_limit)])
    if args.smoke_test:
        backtest_command.append("--allow-limited-artifact")

    try:
        _run(train_command, dry_run=False)
        manifest["status"] = "trained"
        save_json(run_dir / "run_manifest.json", manifest)
        register_run(registry_path, manifest)
        _run(backtest_command, dry_run=False)
        metadata = _read_json(run_dir / "metadata.json")
        report = _read_json(run_dir / "backtest_metrics.json")
        manifest["status"] = "complete"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["model_base_sha256"] = metadata["model_base"]["sha256"]
        manifest["selected_params"] = metadata["selected_params"]
        metrics = report["metrics"]
        manifest["test_metrics"] = {
            name: metrics[name]
            for name in (
                "rows",
                "interval_hit_rate",
                "below_floor_rate",
                "above_competitor_rate",
                "brier_score",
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
    print(f"Completed model run: {run_id}")
    print(f"Artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
