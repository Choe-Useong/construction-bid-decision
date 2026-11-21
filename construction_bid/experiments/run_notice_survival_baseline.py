from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import bootstrap_strategy_metrics
from construction_bid.experiments.run_linear_cdf_baseline import (
    paired_hit_bootstrap,
    time_partitions,
)
from construction_bid.experiments.run_pooled_bid_cdf_baseline import (
    DEFAULT_CONFIG,
    _baseline_amounts,
    _candidate_grid,
    _evaluate_amounts,
    _event_partition,
    _fit_variants,
    _floor_scenario_matrix,
    _historical_competitor_counts,
    _strategy_result,
    load_config,
    load_rows as load_bidder_rows,
    maximize_competition_score,
)


@dataclass(frozen=True)
class NoticeSurvivalCurve:
    positions: np.ndarray
    floor_pass_counts: np.ndarray
    success_counts: np.ndarray
    conditional_survival: np.ndarray


@dataclass(frozen=True)
class NoticeSurvivalChoice:
    best_position: float
    best_score: float
    scores: np.ndarray
    theoretical_floor_pass: np.ndarray


def estimate_notice_survival(
    actual_floor_positions: np.ndarray,
    actual_competitor_positions: np.ndarray,
    candidate_positions: np.ndarray,
    *,
    prior_weight: float = 1.0,
) -> NoticeSurvivalCurve:
    floors = np.asarray(actual_floor_positions, dtype=np.float64)
    competitors = np.asarray(actual_competitor_positions, dtype=np.float64)
    candidates = np.asarray(candidate_positions, dtype=np.float64)
    if floors.ndim != 1 or competitors.shape != floors.shape:
        raise ValueError("actual floor and competitor positions must be aligned")
    if candidates.ndim != 1 or len(candidates) == 0:
        raise ValueError("candidate positions must be a non-empty vector")
    if not np.isfinite(floors).all() or not np.isfinite(competitors).all():
        raise ValueError("historical notice positions must be finite")
    if not np.isfinite(candidates).all() or np.any(np.diff(candidates) <= 0):
        raise ValueError("candidate positions must be finite and increasing")
    if not math.isfinite(prior_weight) or prior_weight < 0:
        raise ValueError("prior weight must be finite and non-negative")

    floor_pass_counts = np.empty(len(candidates), dtype=np.int64)
    success_counts = np.empty(len(candidates), dtype=np.int64)
    for index, candidate in enumerate(candidates):
        floor_pass = floors <= candidate
        floor_pass_counts[index] = int(np.count_nonzero(floor_pass))
        success_counts[index] = int(
            np.count_nonzero(floor_pass & (competitors > candidate))
        )
    # Jeffreys-style symmetric shrinkage prevents unstable 0/1 estimates in
    # the extreme tail. A zero prior weight returns the raw empirical ratio.
    conditional_survival = (
        success_counts.astype(np.float64) + 0.5 * prior_weight
    ) / (floor_pass_counts.astype(np.float64) + prior_weight)
    return NoticeSurvivalCurve(
        positions=candidates,
        floor_pass_counts=floor_pass_counts,
        success_counts=success_counts,
        conditional_survival=conditional_survival,
    )


def maximize_notice_survival_score(
    theoretical_floor_samples: np.ndarray,
    curve: NoticeSurvivalCurve,
    *,
    minimum_floor_passes: int,
) -> NoticeSurvivalChoice:
    samples = np.asarray(theoretical_floor_samples, dtype=np.float64).reshape(-1)
    if len(samples) == 0 or not np.isfinite(samples).all():
        raise ValueError("theoretical floor samples must be finite and non-empty")
    if minimum_floor_passes <= 0:
        raise ValueError("minimum floor passes must be positive")
    ordered = np.sort(samples)
    floor_pass = np.searchsorted(
        ordered, curve.positions, side="right"
    ).astype(np.float64) / len(ordered)
    return maximize_notice_survival_from_floor_cdf(
        floor_pass,
        curve,
        minimum_floor_passes=minimum_floor_passes,
    )


def maximize_notice_survival_from_floor_cdf(
    theoretical_floor_pass: np.ndarray,
    curve: NoticeSurvivalCurve,
    *,
    minimum_floor_passes: int,
) -> NoticeSurvivalChoice:
    floor_pass = np.asarray(theoretical_floor_pass, dtype=np.float64)
    if floor_pass.shape != curve.positions.shape:
        raise ValueError("theoretical floor CDF must align with the curve")
    if not np.isfinite(floor_pass).all() or np.any(
        (floor_pass < 0.0) | (floor_pass > 1.0)
    ):
        raise ValueError("theoretical floor CDF must lie in [0, 1]")
    if np.any(np.diff(floor_pass) < -1e-12):
        raise ValueError("theoretical floor CDF must be non-decreasing")
    if minimum_floor_passes <= 0:
        raise ValueError("minimum floor passes must be positive")
    scores = floor_pass * curve.conditional_survival
    eligible = curve.floor_pass_counts >= minimum_floor_passes
    if not np.any(eligible):
        raise DRFPipelineError(
            "no candidate has enough historical floor-passing notices"
        )
    selectable = np.where(eligible, scores, -np.inf)
    best_score = float(np.max(selectable))
    ties = np.flatnonzero(np.isclose(selectable, best_score, rtol=0, atol=1e-15))
    best_index = int(ties[-1])
    return NoticeSurvivalChoice(
        best_position=float(curve.positions[best_index]),
        best_score=best_score,
        scores=scores,
        theoretical_floor_pass=floor_pass,
    )


def _actual_positions(
    notices: Mapping[str, np.ndarray], indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(indices, dtype=np.int64)
    minimum = np.asarray(notices["floor_range_min"], dtype=np.float64)[selected]
    maximum = np.asarray(notices["floor_range_max"], dtype=np.float64)[selected]
    width = maximum - minimum
    floors = (
        np.asarray(notices["actual_floor_ratio"], dtype=np.float64)[selected]
        - minimum
    ) / width
    competitors = (
        np.asarray(notices["actual_competitor_ratio"], dtype=np.float64)[selected]
        - minimum
    ) / width
    if np.any(width <= 0) or not np.isfinite(floors).all() or not np.isfinite(
        competitors
    ).all():
        raise DRFPipelineError("notice floor/competitor positions are invalid")
    return floors, competitors


def _load_model_base_notices(
    model_base: Path,
    config: Mapping[str, Any],
    *,
    required_license: str | None,
    site_region_prefix: str | None,
    max_estimated_price_exclusive: int | None,
) -> dict[str, np.ndarray]:
    path = model_base.resolve()
    if not path.is_file():
        raise DRFPipelineError(f"model base not found: {path}")
    scope = config["scope"]
    tolerance = float(scope["reserve_range_tolerance_pct"])
    conditions = [
        "is_competitor_model_eligible",
        "is_standard_bid_scope",
        "reserve_total_count = 15",
        "reserve_drawn_count = 4",
        "abs(least(rsrvtnPrceRngBgnRate, rsrvtnPrceRngEndRate) + 3.0) <= ?",
        "abs(greatest(rsrvtnPrceRngBgnRate, rsrvtnPrceRngEndRate) - 3.0) <= ?",
    ]
    parameters: list[Any] = [str(path), tolerance, tolerance]
    if required_license:
        conditions.append(
            "list_contains(string_split(coalesce(license_list, ''), ' | '), ?)"
        )
        parameters.append(required_license.strip())
    if site_region_prefix:
        conditions.append("starts_with(coalesce(cnstrtsiteRgnNm, ''), ?)")
        parameters.append(site_region_prefix.strip())
    if max_estimated_price_exclusive is not None:
        conditions.append("presmptPrce < ?")
        parameters.append(int(max_estimated_price_exclusive))
    query = f"""
        SELECT
            bidNtceNo::VARCHAR AS notice_no,
            bidNtceOrd::VARCHAR AS notice_order,
            bidClsfcNo::VARCHAR AS classification_no,
            rbidNo::VARCHAR AS rebid_no,
            rlOpengDt AS opening_date,
            cnstrtsiteRgnNm::VARCHAR AS site_region,
            bssamt::BIGINT AS basis_amount,
            coalesce(a_value_total, 0)::BIGINT AS a_value_total,
            sucsfbidLwltRate::DOUBLE AS lower_rate,
            possible_floor_min_ratio::DOUBLE AS floor_range_min,
            possible_floor_max_ratio::DOUBLE AS floor_range_max,
            target_actual_floor_ratio::DOUBLE AS actual_floor_ratio,
            target_valid_bid_ratio::DOUBLE AS actual_competitor_ratio,
            post_prtcptCnum::INTEGER AS participants
        FROM read_parquet(?)
        WHERE {' AND '.join(conditions)}
        ORDER BY rlOpengDt, bidNtceNo, bidNtceOrd, bidClsfcNo, rbidNo
    """
    connection = duckdb.connect()
    try:
        result = connection.execute(query, parameters).fetchnumpy()
    except duckdb.Error as exc:
        raise DRFPipelineError(f"could not load model-base notices: {exc}") from exc
    finally:
        connection.close()
    notices = {
        name: np.asarray(values.filled(np.nan))
        if np.ma.isMaskedArray(values)
        else np.asarray(values)
        for name, values in result.items()
    }
    if not notices or len(notices["opening_date"]) == 0:
        raise DRFPipelineError("model-base notice scope produced zero rows")
    return notices


def _historical_fixed_choice(
    curve: NoticeSurvivalCurve, historical_notice_count: int
) -> tuple[float, float]:
    if historical_notice_count <= 0:
        raise ValueError("historical notice count must be positive")
    best_count = int(np.max(curve.success_counts))
    ties = np.flatnonzero(curve.success_counts == best_count)
    best_index = int(ties[-1])
    return (
        float(curve.positions[best_index]),
        float(best_count / historical_notice_count),
    )


def _sample_notice_indices(indices: np.ndarray, limit: int) -> np.ndarray:
    selected = np.asarray(indices, dtype=np.int64)
    if limit <= 0 or len(selected) <= limit:
        return selected
    offsets = np.linspace(0, len(selected) - 1, limit, dtype=np.int64)
    return selected[offsets]


def _combined_floor_cdf(
    notices: dict[str, np.ndarray],
    indices: np.ndarray,
    config: Mapping[str, Any],
    candidates: np.ndarray,
    *,
    base_seed_offset: int,
    repetitions: int,
    notice_sample_limit: int,
    chunk_size: int = 64,
) -> tuple[np.ndarray, int]:
    sampled = _sample_notice_indices(indices, notice_sample_limit)
    counts = np.zeros(len(candidates), dtype=np.int64)
    total = 0
    for repetition in range(repetitions):
        seed_offset = base_seed_offset + repetition * 10_000
        for start in range(0, len(sampled), chunk_size):
            chunk = sampled[start : start + chunk_size]
            values = _floor_scenario_matrix(
                notices,
                chunk,
                config,
                seed_offset=seed_offset,
                smoke_test=False,
            ).reshape(-1)
            bins = np.searchsorted(candidates, values, side="left")
            inside = bins < len(candidates)
            counts += np.bincount(
                bins[inside], minlength=len(candidates)
            ).astype(np.int64)
            total += len(values)
    if total == 0:
        raise DRFPipelineError("theoretical floor CDF received no samples")
    return np.cumsum(counts, dtype=np.int64) / total, int(len(sampled))


def _combined_floor_samples(
    notices: dict[str, np.ndarray],
    indices: np.ndarray,
    config: Mapping[str, Any],
    *,
    base_seed_offset: int,
    repetitions: int,
    smoke_test: bool,
) -> np.ndarray:
    matrices = [
        _floor_scenario_matrix(
            notices,
            indices,
            config,
            seed_offset=base_seed_offset + repetition * 10_000,
            smoke_test=smoke_test,
        )
        for repetition in range(repetitions)
    ]
    return np.concatenate(matrices, axis=1).reshape(-1)


def _curve_records(
    curve: NoticeSurvivalCurve, choice: NoticeSurvivalChoice
) -> list[dict[str, Any]]:
    return [
        {
            "position": float(position),
            "floor_pass_count": int(floor_count),
            "success_count": int(success_count),
            "conditional_survival": float(survival),
            "theoretical_floor_pass": float(theoretical),
            "score": float(score),
        }
        for position, floor_count, success_count, survival, theoretical, score in zip(
            curve.positions,
            curve.floor_pass_counts,
            curve.success_counts,
            curve.conditional_survival,
            choice.theoretical_floor_pass,
            choice.scores,
            strict=True,
        )
    ]


def _write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate P(C>q | F<=q) directly per historical notice and combine "
            "it with the theoretical reserve-floor distribution without ML."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--model-base",
        type=Path,
        help=(
            "Use one-row-per-notice model_base data instead of bidder events. "
            "This mode supports national notice-survival and fixed baselines."
        ),
    )
    parser.add_argument("--required-license")
    parser.add_argument("--site-region-prefix")
    parser.add_argument("--max-estimated-price-exclusive", type=int)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--floor-seed-repetitions", type=int, default=8)
    parser.add_argument("--floor-notice-sample-limit", type=int, default=512)
    parser.add_argument("--minimum-floor-passes", type=int, default=30)
    parser.add_argument("--prior-weight", type=float, default=1.0)
    parser.add_argument("--reference-position", type=float, default=0.319)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _default_artifact_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("artifacts") / "runs" / "notice_survival_baseline" / timestamp


def _run_model_base_mode(
    args: argparse.Namespace,
    config: Mapping[str, Any],
    artifact_dir: Path,
) -> int:
    scope = config["scope"]
    data = config["data"]
    distribution = config["distribution"]
    backtest = config["backtest"]
    required_license = args.required_license or scope.get("required_license")
    max_price = (
        args.max_estimated_price_exclusive
        if args.max_estimated_price_exclusive is not None
        else scope.get("max_estimated_price_exclusive")
    )
    notices = _load_model_base_notices(
        args.model_base,
        config,
        required_license=required_license,
        site_region_prefix=args.site_region_prefix,
        max_estimated_price_exclusive=max_price,
    )
    train, validation, final_train, test = time_partitions(
        notices["opening_date"],
        notices["site_region"],
        train_end_exclusive=data["train_end_exclusive"],
        validation_end_exclusive=data["validation_end_exclusive"],
        evaluation_region_prefix=None,
    )
    if args.smoke_test:
        train = train[-min(len(train), 500) :]
        validation = validation[: min(len(validation), 100)]
        final_train = final_train[-min(len(final_train), 600) :]
        test = test[: min(len(test), 100)]
    if min(len(train), len(validation), len(final_train), len(test)) == 0:
        raise DRFPipelineError("national notice-survival time partition is empty")

    candidates = _candidate_grid(config)
    train_f, train_c = _actual_positions(notices, train)
    final_f, final_c = _actual_positions(notices, final_train)
    train_curve = estimate_notice_survival(
        train_f, train_c, candidates, prior_weight=args.prior_weight
    )
    final_curve = estimate_notice_survival(
        final_f, final_c, candidates, prior_weight=args.prior_weight
    )
    repetitions = 1 if args.smoke_test else args.floor_seed_repetitions
    notice_limit = (
        min(args.floor_notice_sample_limit, 32)
        if args.smoke_test
        else args.floor_notice_sample_limit
    )
    minimum_floor_passes = (
        min(args.minimum_floor_passes, 10)
        if args.smoke_test
        else args.minimum_floor_passes
    )
    validation_floor_cdf, validation_floor_notices = _combined_floor_cdf(
        notices,
        validation,
        config,
        candidates,
        base_seed_offset=2700,
        repetitions=repetitions,
        notice_sample_limit=notice_limit,
    )
    test_floor_cdf, test_floor_notices = _combined_floor_cdf(
        notices,
        test,
        config,
        candidates,
        base_seed_offset=2800,
        repetitions=repetitions,
        notice_sample_limit=notice_limit,
    )
    validation_choice = maximize_notice_survival_from_floor_cdf(
        validation_floor_cdf,
        train_curve,
        minimum_floor_passes=minimum_floor_passes,
    )
    test_choice = maximize_notice_survival_from_floor_cdf(
        test_floor_cdf,
        final_curve,
        minimum_floor_passes=minimum_floor_passes,
    )
    validation_survival_metrics, _, _ = _strategy_result(
        validation_choice.best_position,
        validation_choice.best_score,
        notices,
        validation,
    )
    test_survival_metrics, test_survival_outcomes, _ = _strategy_result(
        test_choice.best_position,
        test_choice.best_score,
        notices,
        test,
    )

    train_fixed_position, train_fixed_score = _historical_fixed_choice(
        train_curve, len(train)
    )
    final_fixed_position, final_fixed_score = _historical_fixed_choice(
        final_curve, len(final_train)
    )
    validation_fixed_metrics, _, _ = _strategy_result(
        train_fixed_position,
        train_fixed_score,
        notices,
        validation,
    )
    test_fixed_metrics, test_fixed_outcomes, _ = _strategy_result(
        final_fixed_position,
        final_fixed_score,
        notices,
        test,
    )
    reference_position = float(args.reference_position)
    reference_amounts = _baseline_amounts(notices, test, reference_position)
    reference_metrics, reference_outcomes, _ = _evaluate_amounts(
        reference_amounts, notices, test
    )
    reference_metrics["position"] = reference_position

    clusters = [str(notices["notice_no"][index]) for index in test]
    resamples = (
        min(int(backtest["bootstrap_resamples"]), 200)
        if args.smoke_test
        else int(backtest["bootstrap_resamples"])
    )
    random_state = int(distribution["random_state"])
    bootstrap = bootstrap_strategy_metrics(
        test_survival_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state,
    )
    paired_minus_fixed = paired_hit_bootstrap(
        test_survival_outcomes,
        test_fixed_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state,
    )
    paired_minus_reference = paired_hit_bootstrap(
        test_survival_outcomes,
        reference_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state + 1,
    )
    report = {
        "schema_version": 1,
        "experiment": "national_notice_survival_vs_national_fixed",
        "no_machine_learning": True,
        "data_source": str(args.model_base.resolve()),
        "scope": {
            "required_license": required_license,
            "site_region_prefix": args.site_region_prefix,
            "max_estimated_price_exclusive": max_price,
            "reserve_range_tolerance_pct": scope["reserve_range_tolerance_pct"],
        },
        "date_split": {
            "train_end_exclusive": data["train_end_exclusive"],
            "validation_end_exclusive": data["validation_end_exclusive"],
            "train_notices": int(len(train)),
            "validation_notices": int(len(validation)),
            "final_train_notices": int(len(final_train)),
            "test_notices": int(len(test)),
        },
        "method": {
            "notice_survival_score": (
                "P_theory(F<=q) * P_empirical(C>q | F<=q, completed)"
            ),
            "national_fixed_selection": (
                "maximize historical interval hits before the evaluation cutoff"
            ),
            "uses_bidder_rows": False,
            "uses_competitor_count_exponent": False,
            "prior_weight": float(args.prior_weight),
            "minimum_floor_passes": int(minimum_floor_passes),
            "floor_seed_repetitions": int(repetitions),
            "floor_samples_per_sampled_notice": int(
                distribution["floor_samples"] * repetitions
            ),
            "validation_floor_notice_sample": validation_floor_notices,
            "test_floor_notice_sample": test_floor_notices,
        },
        "validation": {
            "notice_survival": validation_survival_metrics,
            "national_fixed_selected_on_train": validation_fixed_metrics,
        },
        "test": {
            "notice_survival": test_survival_metrics,
            "national_fixed_selected_before_test": test_fixed_metrics,
            "gangwon_0319_reference_only": reference_metrics,
        },
        "bootstrap_notice_survival": bootstrap,
        "paired_notice_survival_minus_national_fixed": paired_minus_fixed,
        "paired_notice_survival_minus_gangwon_reference": paired_minus_reference,
        "interpretation_limits": {
            "conditional_on_completed_openings": True,
            "historical_market_mix_assumed_transportable": True,
            "test_labels_not_used_for_position_selection": True,
            "gangwon_0319_not_a_nationally_selected_baseline": True,
        },
    }
    save_json(artifact_dir / "report.json", report)
    save_json(artifact_dir / "resolved_config.json", config)
    _write_csv(
        artifact_dir / "train_survival_curve.csv",
        _curve_records(train_curve, validation_choice),
    )
    _write_csv(
        artifact_dir / "final_train_survival_curve.csv",
        _curve_records(final_curve, test_choice),
    )
    print(json.dumps(report["date_split"], ensure_ascii=False))
    print(
        f"National notice survival: position={test_survival_metrics['position']:.4f}, "
        f"hit={test_survival_metrics['interval_hit_rate']:.4%}"
    )
    print(
        f"National fixed: position={test_fixed_metrics['position']:.4f}, "
        f"hit={test_fixed_metrics['interval_hit_rate']:.4%}"
    )
    print(
        f"Gangwon 0.319 reference: "
        f"hit={reference_metrics['interval_hit_rate']:.4%}"
    )
    print(f"Artifacts: {artifact_dir.resolve()}")
    return 0


def main() -> int:
    args = build_parser().parse_args()
    if args.floor_seed_repetitions <= 0:
        raise DRFPipelineError("floor seed repetitions must be positive")
    if args.floor_notice_sample_limit <= 0:
        raise DRFPipelineError("floor notice sample limit must be positive")
    if args.minimum_floor_passes <= 0:
        raise DRFPipelineError("minimum floor passes must be positive")
    if not math.isfinite(args.prior_weight) or args.prior_weight < 0:
        raise DRFPipelineError("prior weight must be finite and non-negative")
    if args.max_estimated_price_exclusive is not None and (
        args.max_estimated_price_exclusive <= 0
    ):
        raise DRFPipelineError("maximum estimated price must be positive")
    if not 0.0 <= args.reference_position <= 1.0:
        raise DRFPipelineError("reference position must lie in [0, 1]")

    config = load_config(args.config)
    artifact_dir = args.artifact_dir or _default_artifact_dir()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if args.model_base is not None:
        return _run_model_base_mode(args, config, artifact_dir)

    events, notices = load_bidder_rows(config)
    data = config["data"]
    scope = config["scope"]
    distribution = config["distribution"]
    competition = config["competition"]
    backtest = config["backtest"]
    random_state = int(distribution["random_state"])

    train, validation, final_train, test = time_partitions(
        notices["opening_date"],
        notices["site_region"],
        train_end_exclusive=data["train_end_exclusive"],
        validation_end_exclusive=data["validation_end_exclusive"],
        evaluation_region_prefix=scope.get("evaluation_region_prefix"),
    )
    if args.smoke_test:
        train = train[-min(len(train), 100) :]
        validation = validation[: min(len(validation), 30)]
        final_train = final_train[-min(len(final_train), 130) :]
        test = test[: min(len(test), 30)]
    if min(len(train), len(validation), len(final_train), len(test)) == 0:
        raise DRFPipelineError("notice-survival time partition is empty")

    repetitions = 1 if args.smoke_test else args.floor_seed_repetitions
    minimum_floor_passes = (
        min(args.minimum_floor_passes, 5)
        if args.smoke_test
        else args.minimum_floor_passes
    )
    candidates = _candidate_grid(config)
    train_f, train_c = _actual_positions(notices, train)
    final_f, final_c = _actual_positions(notices, final_train)
    train_curve = estimate_notice_survival(
        train_f, train_c, candidates, prior_weight=args.prior_weight
    )
    final_curve = estimate_notice_survival(
        final_f, final_c, candidates, prior_weight=args.prior_weight
    )
    validation_floors = _combined_floor_samples(
        notices,
        validation,
        config,
        base_seed_offset=1700,
        repetitions=repetitions,
        smoke_test=args.smoke_test,
    )
    test_floors = _combined_floor_samples(
        notices,
        test,
        config,
        base_seed_offset=1800,
        repetitions=repetitions,
        smoke_test=args.smoke_test,
    )
    validation_choice = maximize_notice_survival_score(
        validation_floors,
        train_curve,
        minimum_floor_passes=minimum_floor_passes,
    )
    test_choice = maximize_notice_survival_score(
        test_floors,
        final_curve,
        minimum_floor_passes=minimum_floor_passes,
    )
    validation_metrics, _, _ = _strategy_result(
        validation_choice.best_position,
        validation_choice.best_score,
        notices,
        validation,
    )
    test_metrics, test_outcomes, _ = _strategy_result(
        test_choice.best_position,
        test_choice.best_score,
        notices,
        test,
    )

    train_events = _event_partition(
        events, data["train_end_exclusive"], smoke_test=args.smoke_test
    )
    final_events = _event_partition(
        events, data["validation_end_exclusive"], smoke_test=args.smoke_test
    )
    train_cdf = _fit_variants(events, train_events, config)["left_censored"]
    final_cdf = _fit_variants(events, final_events, config)["left_censored"]
    train_counts = _historical_competitor_counts(notices, train, config)
    final_counts = _historical_competitor_counts(notices, final_train, config)
    validation_hn = maximize_competition_score(
        validation_floors,
        train_cdf,
        candidates,
        train_counts,
        pgf_grid_size=int(competition["pgf_grid_size"]),
    )
    test_hn = maximize_competition_score(
        test_floors,
        final_cdf,
        candidates,
        final_counts,
        pgf_grid_size=int(competition["pgf_grid_size"]),
    )
    validation_hn_metrics, _, _ = _strategy_result(
        validation_hn.best_position,
        validation_hn.best_score,
        notices,
        validation,
    )
    test_hn_metrics, test_hn_outcomes, _ = _strategy_result(
        test_hn.best_position,
        test_hn.best_score,
        notices,
        test,
    )

    baseline_position = float(backtest["baseline_position"])
    baseline_amounts = _baseline_amounts(notices, test, baseline_position)
    baseline_metrics, baseline_outcomes, _ = _evaluate_amounts(
        baseline_amounts, notices, test
    )
    baseline_metrics["position"] = baseline_position
    clusters = [str(notices["notice_no"][index]) for index in test]
    resamples = (
        min(int(backtest["bootstrap_resamples"]), 200)
        if args.smoke_test
        else int(backtest["bootstrap_resamples"])
    )
    bootstrap = bootstrap_strategy_metrics(
        test_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state,
    )
    paired_minus_hn = paired_hit_bootstrap(
        test_outcomes,
        test_hn_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state,
    )
    paired_minus_fixed = paired_hit_bootstrap(
        test_outcomes,
        baseline_outcomes,
        clusters,
        resamples=resamples,
        random_state=random_state + 1,
    )

    report = {
        "schema_version": 1,
        "experiment": "notice_level_conditional_competitor_survival",
        "no_machine_learning": True,
        "scope": dict(scope),
        "date_split": {
            "train_end_exclusive": data["train_end_exclusive"],
            "validation_end_exclusive": data["validation_end_exclusive"],
            "train_notices": int(len(train)),
            "validation_notices": int(len(validation)),
            "final_train_notices": int(len(final_train)),
            "test_notices": int(len(test)),
        },
        "method": {
            "score": "P_theory(F<=q) * P_empirical(C>q | F<=q, completed)",
            "notice_is_the_observation_unit": True,
            "uses_bidder_independence_assumption": False,
            "uses_competitor_count_exponent": False,
            "prior_weight": float(args.prior_weight),
            "minimum_floor_passes": int(minimum_floor_passes),
            "floor_seed_repetitions": int(repetitions),
            "floor_samples_per_notice": int(
                distribution["floor_samples"] * repetitions
            ),
        },
        "validation": {
            "notice_survival": validation_metrics,
            "pooled_hn_alpha_1": validation_hn_metrics,
        },
        "test": {
            "notice_survival": test_metrics,
            "pooled_hn_alpha_1": test_hn_metrics,
            "fixed_position": baseline_metrics,
        },
        "bootstrap_notice_survival": bootstrap,
        "paired_notice_survival_minus_hn": paired_minus_hn,
        "paired_notice_survival_minus_fixed": paired_minus_fixed,
        "interpretation_limits": {
            "conditional_on_completed_openings": True,
            "historical_market_mix_assumed_transportable": True,
            "participant_count_and_company_identity_not_conditioned": True,
            "test_labels_not_used_for_position_selection": True,
        },
    }
    save_json(artifact_dir / "report.json", report)
    save_json(artifact_dir / "resolved_config.json", config)
    _write_csv(
        artifact_dir / "train_survival_curve.csv",
        _curve_records(train_curve, validation_choice),
    )
    _write_csv(
        artifact_dir / "final_train_survival_curve.csv",
        _curve_records(final_curve, test_choice),
    )
    print(json.dumps(report["date_split"], ensure_ascii=False))
    print(
        f"Notice survival: position={test_metrics['position']:.4f}, "
        f"hit={test_metrics['interval_hit_rate']:.4%}"
    )
    print(
        f"H+N alpha=1: position={test_hn_metrics['position']:.4f}, "
        f"hit={test_hn_metrics['interval_hit_rate']:.4%}"
    )
    print(
        f"Fixed {baseline_position:.3f}: "
        f"hit={baseline_metrics['interval_hit_rate']:.4%}"
    )
    print(f"Artifacts: {artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
