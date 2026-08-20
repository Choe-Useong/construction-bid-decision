from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.metadata
import json
import platform
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import catboost

from construction_bid.bid_mc.config import load_bid_mc_config
from construction_bid.bid_mc.experiment import (
    HistoricalParticipantSampler,
    TuningResult,
    bootstrap_decisions,
    build_notice_table,
    evaluate_decisions,
    event_indices_for_notices,
    fit_bid_models,
    load_bidder_events,
    load_participant_history,
    model_diagnostics,
    tune_bid_models,
)
from construction_bid.drf.pipeline import DRFPipelineError, model_base_fingerprint, save_json
from construction_bid.evaluation.backtest_statistics import write_records_parquet
from construction_bid.experiments.config import experiment_config_hash
from construction_bid.experiments.registry import register_run


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_SOURCE_FILES = (
    "construction_bid/evaluation/backtest_statistics.py",
    "construction_bid/bid_mc/config.py",
    "construction_bid/bid_mc/experiment.py",
    "construction_bid/bid_mc/pipeline.py",
    "construction_bid/evaluation/optimize_bid.py",
    "construction_bid/bid_mc/reserve_floor.py",
    "construction_bid/bid_mc/run_pipeline.py",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tune and test the theoretical-floor plus censored-bidder Monte "
            "Carlo bidding model."
        )
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--tuning-trials", type=int)
    parser.add_argument("--test-limit", type=int)
    parser.add_argument("--reuse-study-best", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _resolve_glob(value: str | Path) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else PROJECT_ROOT / path)


def _glob_fingerprint(pattern: str) -> dict[str, Any]:
    paths = sorted(Path(value).resolve() for value in glob.glob(pattern))
    if not paths:
        raise DRFPipelineError(f"participant history glob matched no files: {pattern}")

    digest = hashlib.sha256()
    files: list[dict[str, Any]] = []
    total_size = 0
    for path in paths:
        fingerprint = model_base_fingerprint(path)
        try:
            name = path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            name = str(path)
        size = int(fingerprint["size"])
        file_hash = str(fingerprint["sha256"])
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\0")
        total_size += size
        files.append({"path": str(path), "size": size, "sha256": file_hash})
    return {
        "pattern": pattern,
        "file_count": len(files),
        "size": total_size,
        "sha256": digest.hexdigest(),
        "files": files,
    }


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _pipeline_fingerprint() -> dict[str, Any]:
    digest = hashlib.sha256()
    files: dict[str, str] = {}
    for name in PIPELINE_SOURCE_FILES:
        content = (PROJECT_ROOT / name).read_bytes()
        file_hash = hashlib.sha256(content).hexdigest()
        files[name] = file_hash
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")
    dependency_versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "catboost": catboost.__version__,
        "duckdb": importlib.metadata.version("duckdb"),
        "optuna": importlib.metadata.version("optuna"),
    }
    for name, version in sorted(dependency_versions.items()):
        digest.update(name.encode("ascii"))
        digest.update(b"\0")
        digest.update(version.encode("ascii"))
        digest.update(b"\0")
    return {
        "sha256": digest.hexdigest(),
        "files": files,
        "dependencies": dependency_versions,
    }


def _tuning_result_from_json(values: dict[str, Any]) -> TuningResult:
    return TuningResult(
        model_params=dict(values["model_params"]),
        effective_count_power=float(values["effective_count_power"]),
        clearance_iterations=int(values["clearance_iterations"]),
        gap_iterations=int(values["gap_iterations"]),
        report=dict(values["report"]),
    )


def _tuning_result_json(result: TuningResult) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "model_params": result.model_params,
        "effective_count_power": result.effective_count_power,
        "clearance_iterations": result.clearance_iterations,
        "gap_iterations": result.gap_iterations,
        "report": result.report,
    }


def _partition_notices(
    opening_dates: np.ndarray,
    train_end: str,
    validation_end: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dates = np.asarray(opening_dates, dtype="datetime64[us]")
    train_boundary = np.datetime64(train_end, "us")
    validation_boundary = np.datetime64(validation_end, "us")
    return (
        np.flatnonzero(dates < train_boundary),
        np.flatnonzero(
            (dates >= train_boundary) & (dates < validation_boundary)
        ),
        np.flatnonzero(dates >= validation_boundary),
    )


def _require_partitions(
    train: np.ndarray, validation: np.ndarray, test: np.ndarray
) -> None:
    for name, values in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        if len(values) == 0:
            raise DRFPipelineError(f"{name} date partition contains zero notices")


def _limit_for_smoke(
    train: np.ndarray, validation: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        train[-min(70, len(train)) :],
        validation[: min(30, len(validation))],
        test[: min(20, len(test))],
    )


def _register(
    registry_path: Path,
    run_dir: Path,
    manifest: dict[str, Any],
) -> None:
    save_json(run_dir / "run_manifest.json", manifest)
    register_run(registry_path, manifest)


def main() -> int:
    args = build_parser().parse_args()
    if args.tuning_trials is not None and args.tuning_trials <= 0:
        raise DRFPipelineError("--tuning-trials must be positive")
    if args.test_limit is not None and args.test_limit <= 0:
        raise DRFPipelineError("--test-limit must be positive")

    config_path = args.config.resolve()
    config = load_bid_mc_config(config_path)
    config_hash = experiment_config_hash(config)
    pipeline_fingerprint = _pipeline_fingerprint()
    events_path = _resolve_path(config["data"]["events"])
    participant_history_pattern = _resolve_glob(
        config["data"]["participant_history_glob"]
    )
    participant_history_fingerprint = _glob_fingerprint(
        participant_history_pattern
    )
    artifact_root = _resolve_path(
        args.artifact_root or config["output"]["artifact_root"]
    )
    fingerprint = model_base_fingerprint(events_path)
    experiment_name = f"{config['scope']['name']}_bid_mc_v2"
    version_name = (
        ("smoke_" if args.smoke_test else "")
        + f"{config_hash[:8]}_{fingerprint['sha256'][:12]}_"
        + participant_history_fingerprint["sha256"][:10] + "_"
        + pipeline_fingerprint["sha256"][:10]
    )
    study_dir = artifact_root / "studies" / experiment_name / version_name
    selected_path = study_dir / "selected_tuning.json"

    scope = config["scope"]
    rows = load_bidder_events(
        events_path,
        required_license=scope["required_license"],
        site_region_prefix=scope["site_region_prefix"],
        max_estimated_price_exclusive=scope["max_estimated_price_exclusive"],
        reserve_range_tolerance_pct=float(scope["reserve_range_tolerance_pct"]),
    )
    participant_history = load_participant_history(
        participant_history_pattern,
        required_license=scope["required_license"],
        site_region_prefix=scope["site_region_prefix"],
        max_estimated_price_exclusive=scope["max_estimated_price_exclusive"],
        reserve_range_tolerance_pct=float(scope["reserve_range_tolerance_pct"]),
    )
    notices = build_notice_table(rows)
    train_notices, validation_notices, test_notices = _partition_notices(
        notices.opening_dates,
        config["data"]["train_end_exclusive"],
        config["data"]["validation_end_exclusive"],
    )
    _require_partitions(train_notices, validation_notices, test_notices)
    if args.smoke_test:
        train_notices, validation_notices, test_notices = _limit_for_smoke(
            train_notices, validation_notices, test_notices
        )
    requested_test_limit = args.test_limit or config["backtest"]["test_limit"]
    if requested_test_limit is not None:
        test_notices = test_notices[: int(requested_test_limit)]

    print(
        f"Bidder events: {len(rows['opening_date']):,} rows; "
        f"supported notices: {len(notices):,}"
    )
    print(
        f"Notice split: train={len(train_notices):,}, "
        f"validation={len(validation_notices):,}, test={len(test_notices):,}"
    )
    history_statuses, history_status_counts = np.unique(
        participant_history.statuses, return_counts=True
    )
    status_summary = ", ".join(
        f"{status}={int(count):,}"
        for status, count in zip(
            history_statuses, history_status_counts, strict=True
        )
    )
    print(
        f"Unconditional participant history: {len(participant_history):,} rows "
        f"({status_summary})"
    )
    print(
        "Model: theoretical unconditional F + censored bidder clearance/gap; "
        "participants=historical_anonymous"
    )

    if args.reuse_study_best:
        if not selected_path.is_file():
            raise DRFPipelineError(
                f"--reuse-study-best requested but tuning result is missing: {selected_path}"
            )
        tuning_result = _tuning_result_from_json(_read_json(selected_path))
        print(f"Reusing tuning result: {selected_path}")
    else:
        print("Starting expanding-time Optuna tuning...")
        tuning_result = tune_bid_models(
            rows,
            notices,
            config,
            study_dir,
            participant_history=participant_history,
            trial_override=args.tuning_trials,
            smoke_test=args.smoke_test,
        )
        save_json(selected_path, _tuning_result_json(tuning_result))
        print(
            f"Best tuning objective: {tuning_result.report['best_objective']:.6f}; "
            f"saved: {selected_path}"
        )

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"_{config_hash[:8]}_{uuid.uuid4().hex[:6]}"
    )
    run_dir = artifact_root / "runs" / experiment_name / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir / "experiment_config.json", config)
    save_json(run_dir / "selected_tuning.json", _tuning_result_json(tuning_result))
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_name": experiment_name,
        "scope_name": scope["name"],
        "model_type": config["model"]["type"],
        "target": "maximize P(F <= integer_bid < C | completed opening, N>=2)",
        "run_id": run_id,
        "config_sha256": config_hash,
        "bidder_events_sha256": fingerprint["sha256"],
        "participant_history_sha256": participant_history_fingerprint["sha256"],
        "pipeline_sha256": pipeline_fingerprint["sha256"],
        "config_path": str(config_path),
        "artifact_dir": str(run_dir),
        "participant_mode": "historical_anonymous",
        "conditional_on_completed_openings": True,
        "conditioned_on_at_least_one_valid_competitor": True,
        "conditioned_on_participant_count_at_least": int(
            config["participants"]["min_count"]
        ),
        "reserve_floor_source": "theoretical_unconditional_rule",
        "smoke_test": args.smoke_test,
        "status": "training",
    }
    registry_path = artifact_root / "registry.json"
    _register(registry_path, run_dir, manifest)

    model_config = config["model"]
    participant_config = config["participants"]
    simulation_config = config["simulation"]
    backtest_config = config["backtest"]
    quantiles = tuple(float(value) for value in model_config["quantiles"])
    final_samples = (
        min(int(simulation_config["final_samples"]), 64)
        if args.smoke_test
        else int(simulation_config["final_samples"])
    )

    try:
        train_events = event_indices_for_notices(
            notices, train_notices, len(rows["opening_date"])
        )
        validation_events = event_indices_for_notices(
            notices, validation_notices, len(rows["opening_date"])
        )
        print("Fitting fixed tuned tree counts before the untouched validation period...")
        selection_models = fit_bid_models(
            rows,
            train_events,
            quantiles=quantiles,
            model_params=tuning_result.model_params,
            clearance_iterations=tuning_result.clearance_iterations,
            gap_iterations=tuning_result.gap_iterations,
            random_state=int(model_config["random_state"]),
        )
        validation_sampler = HistoricalParticipantSampler.from_history(
            participant_history,
            config["data"]["train_end_exclusive"],
            regional_min_notices=int(participant_config["regional_min_notices"]),
            minimum=int(participant_config["min_count"]),
            maximum=int(participant_config["max_count"]),
        )
        validation_metrics, validation_records, _, _ = evaluate_decisions(
            rows,
            notices,
            validation_notices,
            selection_models,
            validation_sampler,
            quantiles=quantiles,
            samples=final_samples,
            seed=int(simulation_config["seed"]) + 50_000,
            rule_version=scope["reserve_rule"],
            effective_count_power=tuning_result.effective_count_power,
        )
        if np.isclose(tuning_result.effective_count_power, 1.0):
            validation_iid_metrics = validation_metrics
            validation_iid_records = validation_records
        else:
            (
                validation_iid_metrics,
                validation_iid_records,
                _,
                _,
            ) = evaluate_decisions(
                rows,
                notices,
                validation_notices,
                selection_models,
                validation_sampler,
                quantiles=quantiles,
                samples=final_samples,
                seed=int(simulation_config["seed"]) + 50_000,
                rule_version=scope["reserve_rule"],
                effective_count_power=1.0,
            )
        validation_diagnostics = model_diagnostics(
            rows, validation_events, selection_models, quantiles
        )
        write_records_parquet(
            run_dir / "validation_predictions.parquet", validation_records
        )
        write_records_parquet(
            run_dir / "validation_iid_competitor_predictions.parquet",
            validation_iid_records,
        )
        save_json(
            run_dir / "validation_report.json",
            {
                "metrics": validation_metrics,
                "iid_competitor_baseline_metrics": validation_iid_metrics,
                "oracle_conditioned_model_diagnostics": validation_diagnostics,
            },
        )

        selected_clearance_iterations = selection_models.clearance_iterations
        selected_gap_iterations = selection_models.gap_iterations
        combined_notices = np.sort(
            np.concatenate((train_notices, validation_notices))
        )
        combined_events = event_indices_for_notices(
            notices, combined_notices, len(rows["opening_date"])
        )
        print(
            "Refitting on train+validation: "
            f"clearance trees={selected_clearance_iterations}, "
            f"gap trees={selected_gap_iterations}"
        )
        final_models = fit_bid_models(
            rows,
            combined_events,
            quantiles=quantiles,
            model_params=tuning_result.model_params,
            clearance_iterations=selected_clearance_iterations,
            gap_iterations=selected_gap_iterations,
            random_state=int(model_config["random_state"]),
        )
        final_models.clearance.save_model(str(run_dir / "clearance_model.cbm"))
        final_models.gap.save_model(str(run_dir / "gap_quantile_model.cbm"))

        final_sampler = HistoricalParticipantSampler.from_history(
            participant_history,
            config["data"]["validation_end_exclusive"],
            regional_min_notices=int(participant_config["regional_min_notices"]),
            minimum=int(participant_config["min_count"]),
            maximum=int(participant_config["max_count"]),
        )
        save_json(run_dir / "participant_pool.json", final_sampler.to_dict())
        print(
            f"Backtesting {len(test_notices):,} future notices with "
            f"{final_samples:,} scenarios each..."
        )
        test_metrics, test_records, _, _ = evaluate_decisions(
            rows,
            notices,
            test_notices,
            final_models,
            final_sampler,
            quantiles=quantiles,
            samples=final_samples,
            seed=int(simulation_config["seed"]) + 100_000,
            rule_version=scope["reserve_rule"],
            effective_count_power=tuning_result.effective_count_power,
        )
        if np.isclose(tuning_result.effective_count_power, 1.0):
            test_iid_metrics = test_metrics
            test_iid_records = test_records
        else:
            test_iid_metrics, test_iid_records, _, _ = evaluate_decisions(
                rows,
                notices,
                test_notices,
                final_models,
                final_sampler,
                quantiles=quantiles,
                samples=final_samples,
                seed=int(simulation_config["seed"]) + 100_000,
                rule_version=scope["reserve_rule"],
                effective_count_power=1.0,
            )
        test_events = event_indices_for_notices(
            notices, test_notices, len(rows["opening_date"])
        )
        test_diagnostics = model_diagnostics(
            rows, test_events, final_models, quantiles
        )
        bootstrap_resamples = (
            min(int(backtest_config["bootstrap_resamples"]), 200)
            if args.smoke_test
            else int(backtest_config["bootstrap_resamples"])
        )
        bootstrap = bootstrap_decisions(
            test_records,
            resamples=bootstrap_resamples,
            random_state=int(backtest_config["random_state"]),
            confidence_level=float(backtest_config["confidence"]),
        )
        write_records_parquet(run_dir / "test_predictions.parquet", test_records)
        write_records_parquet(
            run_dir / "test_iid_competitor_predictions.parquet",
            test_iid_records,
        )
        test_report = {
            "schema_version": 2,
            "metrics": test_metrics,
            "iid_competitor_baseline_metrics": test_iid_metrics,
            "oracle_conditioned_model_diagnostics": test_diagnostics,
            "bootstrap": bootstrap,
            "interpretation_limits": {
                "conditional_on_completed_openings": True,
                "conditioned_on_at_least_one_valid_competitor": True,
                "conditioned_on_participant_count_at_least": int(
                    participant_config["min_count"]
                ),
                "unconditional_no_clear_probability_estimated": True,
                "participant_mode": "historical_anonymous",
                "current_participant_ids_used": False,
                "floor_distribution": (
                    "official-rule theoretical prior, completion-probability weighted"
                ),
                "floor_miss_amounts": "left-censored; used only in clearance model",
                "model_diagnostics_conditioning": (
                    "uses realized floor and post-opening participant count; "
                    "diagnostic only, not decision input"
                ),
                "competitor_dependence": (
                    "effective-cluster heuristic calibrated by effective_count_power; "
                    "alpha=1 independent-competitor baseline is reported separately"
                ),
                "completed_sample_probability_correction": (
                    "classifier q=P(valid_i|K>=1) is inverted via "
                    "q=p/[1-(1-p)^N_eff] before completion weighting"
                ),
                "unconditional_probability_validation": (
                    "estimated indirectly from completed rows under the "
                    "effective-competitor approximation; not directly observed"
                ),
                "participant_count_distribution": (
                    "status-unfiltered opening history before the split cutoff; "
                    "hierarchical site-region, estimated-price-band, award-method pools"
                ),
                "estimated_success_probability": (
                    "same-sample Monte Carlo selection coverage; diagnostic, not "
                    "an independently calibrated probability"
                ),
                "completion_weighting_diagnostics": (
                    "weighted simulated participant/floor-position means are compared "
                    "with realized completed-opening means; diagnostic, not a proof"
                ),
            },
        }
        save_json(run_dir / "test_report.json", test_report)
        save_json(
            run_dir / "metadata.json",
            {
                "schema_version": 2,
                "bidder_events_fingerprint": fingerprint,
                "participant_history_fingerprint": participant_history_fingerprint,
                "pipeline_fingerprint": pipeline_fingerprint,
                "feature_names": [
                    "log_basis_amount",
                    "log_estimated_price",
                    "lower_rate",
                    "floor_range_min",
                    "floor_range_max",
                    "floor_range_width",
                    "a_value_ratio",
                    "license_limit_count",
                    "floor_range_position",
                    "log_participant_count",
                    "site_region",
                    "notice_institution",
                    "demand_institution",
                    "bid_method",
                    "contract_method",
                    "award_method_code",
                    "planned_price_method",
                    "main_construction_type",
                    "a_value_applied",
                    "renotice",
                    "regional_joint_contract",
                    "joint_contract_method",
                ],
                "quantiles": list(quantiles),
                "model_params": tuning_result.model_params,
                "effective_count_power": tuning_result.effective_count_power,
                "clearance_iterations": selected_clearance_iterations,
                "gap_iterations": selected_gap_iterations,
                "participant_mode": "historical_anonymous",
                "conditional_on_completed_openings": True,
                "conditioned_on_at_least_one_valid_competitor": True,
                "conditioned_on_participant_count_at_least": int(
                    participant_config["min_count"]
                ),
                "reserve_rule": scope["reserve_rule"],
                "simulation_seed": int(simulation_config["seed"]),
                "participant_pool_artifact": "participant_pool.json",
                "participant_count_distribution_source": (
                    "status-unfiltered opening_master rows strictly before each "
                    "evaluation cutoff"
                ),
                "historical_field_interpretation": (
                    "sampled historical participants are treated as competitors; "
                    "the hypothetical company bid is added to that field"
                ),
                "completed_sample_probability_correction": (
                    "q=p/[1-(1-p)^N_eff] inversion; alpha<1 is an empirically "
                    "tuned effective-cluster heuristic and alpha=1 is the iid baseline"
                ),
                "bidder_model_loss_weighting": (
                    "equal bidder-row weight; final decision metric is equal per notice"
                ),
            },
        )

        strategy_metrics = test_metrics["strategy"]
        manifest["status"] = "complete"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["selected_params"] = {
            **tuning_result.model_params,
            "effective_count_power": tuning_result.effective_count_power,
            "clearance_iterations": selected_clearance_iterations,
            "gap_iterations": selected_gap_iterations,
        }
        manifest["test_metrics"] = dict(strategy_metrics)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        _register(registry_path, run_dir, manifest)
        raise

    _register(registry_path, run_dir, manifest)
    strategy = manifest["test_metrics"]
    print(
        f"Test interval hit: {strategy['interval_hits']}/{strategy['rows']} "
        f"({strategy['interval_hit_rate']:.4%})"
    )
    print(f"Completed run: {run_id}")
    print(f"Artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DRFPipelineError as exc:
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
