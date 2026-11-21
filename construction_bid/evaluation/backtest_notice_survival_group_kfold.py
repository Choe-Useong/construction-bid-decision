from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from construction_bid.drf.pipeline import DRFPipelineError, save_json
from construction_bid.evaluation.backtest_statistics import bootstrap_strategy_metrics
from construction_bid.evaluation.backtest_notice_survival_rolling import outcome_metrics
from construction_bid.experiments.run_linear_cdf_baseline import paired_hit_bootstrap
from construction_bid.experiments.beta_binomial_hn import (
    build_interval_count_observations,
    fit_beta_binomial,
    maximize_beta_binomial_score,
)
from construction_bid.experiments.run_notice_survival_baseline import (
    _actual_positions,
    _combined_floor_samples,
    estimate_notice_survival,
    maximize_notice_survival_score,
)


BETA_BINOMIAL_INTERVAL_OFFSETS = (0.01, 0.025, 0.05, 0.10, 0.20)
from construction_bid.experiments.run_pooled_bid_cdf_baseline import (
    DEFAULT_CONFIG,
    _amounts_from_positions,
    _baseline_amounts,
    _candidate_grid,
    _evaluate_amounts,
    _fit_variants,
    _historical_competitor_counts,
    _probability_generating_lookup,
    _strategy_result,
    SmoothCdf,
    load_config,
    load_rows,
    maximize_competition_score,
    recommend_actual_n_oracle,
)


@dataclass(frozen=True)
class WeightedCdf:
    components: tuple[SmoothCdf, ...]
    weights: np.ndarray

    def __post_init__(self) -> None:
        weights = np.asarray(self.weights, dtype=np.float64)
        if (
            not self.components
            or weights.shape != (len(self.components),)
            or not np.isfinite(weights).all()
            or np.any(weights < 0.0)
            or float(np.sum(weights)) <= 0.0
        ):
            raise ValueError("weighted CDF requires finite non-negative weights")
        object.__setattr__(self, "weights", weights / np.sum(weights))

    def evaluate(
        self, positions: np.ndarray | Sequence[float] | float
    ) -> np.ndarray:
        values = np.asarray(
            [component.evaluate(positions) for component in self.components],
            dtype=np.float64,
        )
        return np.tensordot(self.weights, values, axes=(0, 0))


def _basis_band(values: np.ndarray) -> np.ndarray:
    return np.searchsorted(
        np.asarray([50_000_000, 100_000_000, 200_000_000], dtype=np.int64),
        np.asarray(values, dtype=np.int64),
        side="right",
    )


def _notice_keys(values: Mapping[str, np.ndarray]) -> np.ndarray:
    columns = (
        "notice_no",
        "notice_order",
        "classification_no",
        "rebid_no",
    )
    length = len(np.asarray(values[columns[0]]))
    return np.fromiter(
        (
            "\x1f".join(str(np.asarray(values[column])[index]) for column in columns)
            for index in range(length)
        ),
        dtype=object,
        count=length,
    )


def _exact_positions_by_notice(
    events: Mapping[str, np.ndarray], notices: Mapping[str, np.ndarray]
) -> tuple[np.ndarray, ...]:
    grouped: dict[str, list[float]] = {}
    event_keys = _notice_keys(events)
    exact = np.asarray(events["exact_position"], dtype=np.float64)
    for key, position in zip(event_keys, exact, strict=True):
        if np.isfinite(position):
            grouped.setdefault(str(key), []).append(float(position))
    output: list[np.ndarray] = []
    for key in _notice_keys(notices):
        positions = np.sort(
            np.asarray(grouped.get(str(key), ()), dtype=np.float64)
        )
        if len(positions) == 0:
            raise DRFPipelineError("completed notice has no exact valid bid")
        output.append(positions)
    return tuple(output)


def _fit_local_cdf(
    events: Mapping[str, np.ndarray],
    indices: np.ndarray,
    config: Mapping[str, Any],
    *,
    minimum_notices: int,
) -> tuple[SmoothCdf, int] | None:
    selected = np.asarray(indices, dtype=np.int64)
    notice_count = len(np.unique(np.asarray(events["notice_no"])[selected]))
    if notice_count < minimum_notices:
        return None
    exact = np.asarray(events["exact_position"], dtype=np.float64)[selected]
    if not np.isfinite(exact).any():
        return None
    return _fit_variants(events, selected, config)["left_censored"], notice_count


def _shrunk_cdf(
    global_cdf: SmoothCdf,
    local_models: Sequence[tuple[SmoothCdf, int]],
    *,
    shrinkage_notices: float,
) -> WeightedCdf:
    components: list[SmoothCdf] = [global_cdf]
    local_weights: list[float] = []
    global_weight = 1.0
    for local_cdf, notice_count in local_models:
        reliability = float(notice_count / (notice_count + shrinkage_notices))
        components.append(local_cdf)
        local_weights.append(reliability)
        global_weight += 1.0 - reliability
    return WeightedCdf(
        components=tuple(components),
        weights=np.asarray([global_weight, *local_weights], dtype=np.float64),
    )


def hierarchical_cdfs(
    events: Mapping[str, np.ndarray],
    notices: Mapping[str, np.ndarray],
    train_event_indices: np.ndarray,
    test_notice_indices: np.ndarray,
    config: Mapping[str, Any],
    *,
    minimum_notices: int,
    shrinkage_notices: float,
    recent_days: int,
) -> tuple[tuple[WeightedCdf, ...], dict[str, Any]]:
    train_events = np.asarray(train_event_indices, dtype=np.int64)
    test = np.asarray(test_notice_indices, dtype=np.int64)
    global_cdf = _fit_variants(events, train_events, config)["left_censored"]
    event_regions = np.asarray(events["site_region"], dtype=object)
    event_bands = _basis_band(np.asarray(events["basis_amount"]))
    event_dates = np.asarray(events["opening_date"], dtype="datetime64[D]")
    test_regions = np.asarray(notices["site_region"], dtype=object)[test]
    test_bands = _basis_band(np.asarray(notices["basis_amount"])[test])
    test_months = np.asarray(notices["opening_date"], dtype="datetime64[M]")[test]

    city_models: dict[str, tuple[SmoothCdf, int]] = {}
    for region in np.unique(test_regions):
        subset = train_events[event_regions[train_events] == region]
        fitted = _fit_local_cdf(
            events, subset, config, minimum_notices=minimum_notices
        )
        if fitted is not None:
            city_models[str(region)] = fitted

    band_models: dict[int, tuple[SmoothCdf, int]] = {}
    for band in np.unique(test_bands):
        subset = train_events[event_bands[train_events] == band]
        fitted = _fit_local_cdf(
            events, subset, config, minimum_notices=minimum_notices
        )
        if fitted is not None:
            band_models[int(band)] = fitted

    recent_models: dict[np.datetime64, tuple[SmoothCdf, int]] = {}
    for month in np.unique(test_months):
        cutoff = month.astype("datetime64[D]")
        start = cutoff - np.timedelta64(recent_days, "D")
        mask = (event_dates[train_events] >= start) & (
            event_dates[train_events] < cutoff
        )
        fitted = _fit_local_cdf(
            events,
            train_events[mask],
            config,
            minimum_notices=minimum_notices,
        )
        if fitted is not None:
            recent_models[month] = fitted

    output: list[WeightedCdf] = []
    local_component_counts: list[int] = []
    for region, band, month in zip(
        test_regions, test_bands, test_months, strict=True
    ):
        local: list[tuple[SmoothCdf, int]] = []
        city = city_models.get(str(region))
        price = band_models.get(int(band))
        recent = recent_models.get(month)
        if city is not None:
            local.append(city)
        if price is not None:
            local.append(price)
        if recent is not None:
            local.append(recent)
        output.append(
            _shrunk_cdf(
                global_cdf,
                local,
                shrinkage_notices=shrinkage_notices,
            )
        )
        local_component_counts.append(len(local))
    return tuple(output), {
        "city_models": len(city_models),
        "price_band_models": len(band_models),
        "recent_month_models": len(recent_models),
        "mean_local_components_per_notice": float(
            np.mean(local_component_counts)
        ),
    }


def grouped_fold_indices(
    group_ids: Sequence[str],
    *,
    folds: int,
    random_state: int,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    groups = np.asarray([str(value) for value in group_ids], dtype=object)
    if groups.ndim != 1 or len(groups) == 0:
        raise ValueError("group IDs must be a non-empty vector")
    unique, inverse, counts = np.unique(
        groups, return_inverse=True, return_counts=True
    )
    if folds < 2 or folds > len(unique):
        raise ValueError("fold count must lie between 2 and unique group count")
    rng = np.random.default_rng(random_state)
    order = rng.permutation(len(unique))
    # Greedy placement keeps row counts balanced while the initial shuffle
    # prevents any date or identifier ordering from defining the folds.
    order = order[np.argsort(-counts[order], kind="stable")]
    fold_sizes = np.zeros(folds, dtype=np.int64)
    assignment = np.empty(len(unique), dtype=np.int64)
    for group_index in order:
        fold = int(np.argmin(fold_sizes))
        assignment[group_index] = fold
        fold_sizes[fold] += int(counts[group_index])
    output: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(folds):
        test = np.flatnonzero(assignment[inverse] == fold)
        train = np.flatnonzero(assignment[inverse] != fold)
        output.append((train, test))
    return tuple(output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Group-K-fold diagnostic for notice survival, pooled H+N, "
            "actual-N oracle, and a fixed position. All rows sharing "
            "bidNtceNo remain in one fold."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--fixed-position", type=float, default=0.319)
    parser.add_argument("--floor-seed-repetitions", type=int, default=8)
    parser.add_argument("--minimum-floor-passes", type=int, default=30)
    parser.add_argument("--prior-weight", type=float, default=1.0)
    parser.add_argument("--hierarchical-minimum-notices", type=int, default=30)
    parser.add_argument("--hierarchical-shrinkage-notices", type=float, default=200.0)
    parser.add_argument("--hierarchical-recent-days", type=int, default=365)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    return parser


def _default_artifact_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("artifacts") / "runs" / "notice_survival_group_kfold" / timestamp


def main() -> int:
    args = build_parser().parse_args()
    if not 0.0 <= args.fixed_position <= 1.0:
        raise DRFPipelineError("fixed position must lie in [0, 1]")
    if args.floor_seed_repetitions <= 0:
        raise DRFPipelineError("floor seed repetitions must be positive")
    if args.minimum_floor_passes <= 0:
        raise DRFPipelineError("minimum floor passes must be positive")
    if args.prior_weight < 0 or not np.isfinite(args.prior_weight):
        raise DRFPipelineError("prior weight must be finite and non-negative")
    if args.hierarchical_minimum_notices <= 0:
        raise DRFPipelineError("hierarchical minimum notices must be positive")
    if (
        args.hierarchical_shrinkage_notices <= 0
        or not np.isfinite(args.hierarchical_shrinkage_notices)
    ):
        raise DRFPipelineError("hierarchical shrinkage must be finite and positive")
    if args.hierarchical_recent_days <= 0:
        raise DRFPipelineError("hierarchical recent days must be positive")

    config = load_config(args.config)
    events, notices = load_rows(config)
    exact_positions_by_notice = _exact_positions_by_notice(events, notices)
    notice_groups = np.asarray(notices["notice_no"], dtype=object)
    event_groups = np.asarray(events["notice_no"], dtype=object)
    splits = grouped_fold_indices(
        notice_groups,
        folds=int(args.folds),
        random_state=int(args.random_state),
    )
    if args.smoke_test:
        splits = tuple(
            (train[-min(len(train), 200) :], test[: min(len(test), 30)])
            for train, test in splits
        )

    candidates = _candidate_grid(config)
    distribution = config["distribution"]
    competition = config["competition"]
    backtest = config["backtest"]
    repetitions = 1 if args.smoke_test else args.floor_seed_repetitions
    minimum_floor_passes = (
        min(args.minimum_floor_passes, 5)
        if args.smoke_test
        else args.minimum_floor_passes
    )
    fold_reports: list[dict[str, Any]] = []
    survival_outcomes_all: list[str] = []
    hn_outcomes_all: list[str] = []
    beta_binomial_outcomes_all: list[str] = []
    hierarchical_outcomes_all: list[str] = []
    oracle_outcomes_all: list[str] = []
    fixed_outcomes_all: list[str] = []
    output_groups: list[str] = []
    output_indices: list[int] = []

    for fold_index, (train, test) in enumerate(splits):
        train_groups = np.unique(notice_groups[train])
        test_groups = np.unique(notice_groups[test])
        if np.intersect1d(train_groups, test_groups).size:
            raise DRFPipelineError("a notice group crosses train and test")
        train_f, train_c = _actual_positions(notices, train)
        curve = estimate_notice_survival(
            train_f,
            train_c,
            candidates,
            prior_weight=float(args.prior_weight),
        )
        floors = _combined_floor_samples(
            notices,
            test,
            config,
            base_seed_offset=4700 + fold_index * 100,
            repetitions=repetitions,
            smoke_test=args.smoke_test,
        )
        survival_choice = maximize_notice_survival_score(
            floors,
            curve,
            minimum_floor_passes=minimum_floor_passes,
        )
        survival_metrics, survival_outcomes, _ = _strategy_result(
            survival_choice.best_position,
            survival_choice.best_score,
            notices,
            test,
        )

        train_event_mask = ~np.isin(event_groups, test_groups)
        train_events = np.flatnonzero(train_event_mask)
        bid_cdf = _fit_variants(events, train_events, config)["left_censored"]
        counts = _historical_competitor_counts(notices, train, config)
        hn_choice = maximize_competition_score(
            floors,
            bid_cdf,
            candidates,
            counts,
            pgf_grid_size=int(competition["pgf_grid_size"]),
        )
        hn_metrics, hn_outcomes, _ = _strategy_result(
            hn_choice.best_position,
            hn_choice.best_score,
            notices,
            test,
        )
        beta_observations = build_interval_count_observations(
            train_f,
            tuple(exact_positions_by_notice[index] for index in train),
            np.rint(
                np.asarray(notices["participants"], dtype=np.float64)[train]
            ).astype(np.int64),
            bid_cdf,
            offsets=BETA_BINOMIAL_INTERVAL_OFFSETS,
        )
        beta_fit = fit_beta_binomial(beta_observations)
        beta_choice = maximize_beta_binomial_score(
            floors,
            bid_cdf,
            candidates,
            counts,
            beta_fit.concentration,
            lookup_size=int(competition["pgf_grid_size"]),
        )
        beta_metrics, beta_outcomes, _ = _strategy_result(
            beta_choice.best_position,
            beta_choice.best_score,
            notices,
            test,
        )
        conditional_cdfs, conditional_diagnostics = hierarchical_cdfs(
            events,
            notices,
            train_events,
            test,
            config,
            minimum_notices=int(args.hierarchical_minimum_notices),
            shrinkage_notices=float(args.hierarchical_shrinkage_notices),
            recent_days=int(args.hierarchical_recent_days),
        )
        floor_matrix = floors.reshape(len(test), -1)
        pgf_lookup = _probability_generating_lookup(
            counts,
            size=int(competition["pgf_grid_size"]),
        )
        hierarchical_positions = np.empty(len(test), dtype=np.float64)
        hierarchical_scores = np.empty(len(test), dtype=np.float64)
        for local_index, conditional_cdf in enumerate(conditional_cdfs):
            choice = maximize_competition_score(
                floor_matrix[local_index],
                conditional_cdf,
                candidates,
                counts,
                pgf_grid_size=int(competition["pgf_grid_size"]),
                pgf_lookup=pgf_lookup,
            )
            hierarchical_positions[local_index] = choice.best_position
            hierarchical_scores[local_index] = choice.best_score
        hierarchical_amounts = _amounts_from_positions(
            notices,
            test,
            hierarchical_positions,
        )
        hierarchical_metrics, hierarchical_outcomes, _ = _evaluate_amounts(
            hierarchical_amounts,
            notices,
            test,
        )
        hierarchical_metrics.update(
            {
                "mean_position": float(np.mean(hierarchical_positions)),
                "median_position": float(np.median(hierarchical_positions)),
                "mean_estimated_score": float(np.mean(hierarchical_scores)),
            }
        )
        oracle_choice = recommend_actual_n_oracle(
            floor_matrix,
            bid_cdf,
            candidates,
            np.asarray(notices["participants"], dtype=np.float64)[test],
            pgf_grid_size=int(competition["pgf_grid_size"]),
        )
        oracle_amounts = _amounts_from_positions(
            notices,
            test,
            oracle_choice.positions,
        )
        oracle_metrics, oracle_outcomes, _ = _evaluate_amounts(
            oracle_amounts,
            notices,
            test,
        )
        oracle_metrics.update(
            {
                "mean_position": float(np.mean(oracle_choice.positions)),
                "median_position": float(np.median(oracle_choice.positions)),
                "mean_estimated_score": float(np.mean(oracle_choice.scores)),
            }
        )
        fixed_amounts = _baseline_amounts(
            notices, test, float(args.fixed_position)
        )
        fixed_metrics, fixed_outcomes, _ = _evaluate_amounts(
            fixed_amounts, notices, test
        )
        fixed_metrics["position"] = float(args.fixed_position)

        survival_outcomes_all.extend(survival_outcomes)
        hn_outcomes_all.extend(hn_outcomes)
        beta_binomial_outcomes_all.extend(beta_outcomes)
        hierarchical_outcomes_all.extend(hierarchical_outcomes)
        oracle_outcomes_all.extend(oracle_outcomes)
        fixed_outcomes_all.extend(fixed_outcomes)
        output_groups.extend(str(notice_groups[index]) for index in test)
        output_indices.extend(int(index) for index in test)
        fold_reports.append(
            {
                "fold": fold_index + 1,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "train_groups": int(len(train_groups)),
                "test_groups": int(len(test_groups)),
                "notice_survival": survival_metrics,
                "pooled_hn_alpha_1": hn_metrics,
                "beta_binomial_hn": beta_metrics,
                "beta_binomial_fit": {
                    "concentration": beta_fit.concentration,
                    "intraclass_correlation": beta_fit.intraclass_correlation,
                    "composite_log_likelihood": beta_fit.composite_log_likelihood,
                    "independent_log_likelihood": beta_fit.independent_log_likelihood,
                    "observations": beta_fit.observations,
                    "notices": beta_fit.notices,
                },
                "hierarchical_hn": hierarchical_metrics,
                "hierarchical_diagnostics": conditional_diagnostics,
                "actual_n_oracle": oracle_metrics,
                "fixed_0319": fixed_metrics,
            }
        )

    if not args.smoke_test:
        tested = np.asarray(output_indices, dtype=np.int64)
        if len(tested) != len(notices["notice_no"]) or len(np.unique(tested)) != len(
            tested
        ):
            raise DRFPipelineError("full Group-K-fold must test every notice once")
    resamples = (
        min(int(backtest["bootstrap_resamples"]), 200)
        if args.smoke_test
        else int(backtest["bootstrap_resamples"])
    )
    random_state = int(args.random_state)
    bootstrap = bootstrap_strategy_metrics(
        survival_outcomes_all,
        output_groups,
        resamples=resamples,
        random_state=random_state,
    )
    paired_survival_hn = paired_hit_bootstrap(
        survival_outcomes_all,
        hn_outcomes_all,
        output_groups,
        resamples=resamples,
        random_state=random_state,
    )
    paired_survival_fixed = paired_hit_bootstrap(
        survival_outcomes_all,
        fixed_outcomes_all,
        output_groups,
        resamples=resamples,
        random_state=random_state + 1,
    )
    paired_hn_fixed = paired_hit_bootstrap(
        hn_outcomes_all,
        fixed_outcomes_all,
        output_groups,
        resamples=resamples,
        random_state=random_state + 2,
    )
    paired_beta_hn = paired_hit_bootstrap(
        beta_binomial_outcomes_all,
        hn_outcomes_all,
        output_groups,
        resamples=resamples,
        random_state=random_state + 3,
    )
    paired_beta_fixed = paired_hit_bootstrap(
        beta_binomial_outcomes_all,
        fixed_outcomes_all,
        output_groups,
        resamples=resamples,
        random_state=random_state + 4,
    )
    paired_hierarchical_hn = paired_hit_bootstrap(
        hierarchical_outcomes_all,
        hn_outcomes_all,
        output_groups,
        resamples=resamples,
        random_state=random_state + 5,
    )
    paired_hierarchical_fixed = paired_hit_bootstrap(
        hierarchical_outcomes_all,
        fixed_outcomes_all,
        output_groups,
        resamples=resamples,
        random_state=random_state + 6,
    )
    paired_oracle_hn = paired_hit_bootstrap(
        oracle_outcomes_all,
        hn_outcomes_all,
        output_groups,
        resamples=resamples,
        random_state=random_state + 7,
    )
    paired_oracle_fixed = paired_hit_bootstrap(
        oracle_outcomes_all,
        fixed_outcomes_all,
        output_groups,
        resamples=resamples,
        random_state=random_state + 8,
    )
    report = {
        "schema_version": 1,
        "experiment": "gangwon_notice_survival_group_kfold",
        "scope": dict(config["scope"]),
        "cross_validation": {
            "folds": int(args.folds),
            "group_key": "bidNtceNo",
            "random_state": random_state,
            "rows": len(survival_outcomes_all),
            "groups": len(set(output_groups)),
            "floor_seed_repetitions": int(repetitions),
            "floor_samples_per_notice": int(
                distribution["floor_samples"] * repetitions
            ),
        },
        "fold_results": fold_reports,
        "overall": {
            "notice_survival": outcome_metrics(survival_outcomes_all),
            "pooled_hn_alpha_1": outcome_metrics(hn_outcomes_all),
            "beta_binomial_hn": outcome_metrics(beta_binomial_outcomes_all),
            "hierarchical_hn": outcome_metrics(hierarchical_outcomes_all),
            "actual_n_oracle": outcome_metrics(oracle_outcomes_all),
            "fixed_0319": outcome_metrics(fixed_outcomes_all),
        },
        "bootstrap_notice_survival": bootstrap,
        "paired_notice_survival_minus_hn": paired_survival_hn,
        "paired_notice_survival_minus_fixed": paired_survival_fixed,
        "paired_hn_minus_fixed": paired_hn_fixed,
        "paired_beta_binomial_hn_minus_hn": paired_beta_hn,
        "paired_beta_binomial_hn_minus_fixed": paired_beta_fixed,
        "paired_hierarchical_hn_minus_hn": paired_hierarchical_hn,
        "paired_hierarchical_hn_minus_fixed": paired_hierarchical_fixed,
        "paired_actual_n_oracle_minus_hn": paired_oracle_hn,
        "paired_actual_n_oracle_minus_fixed": paired_oracle_fixed,
        "interpretation_limits": {
            "not_a_future_time_backtest": True,
            "future_dates_can_appear_in_training": True,
            "same_notice_number_never_crosses_fold": True,
            "diagnoses_stationary_cross_notice_signal": True,
            "actual_n_oracle_uses_post_opening_information": True,
            "actual_n_oracle_is_not_deployable": True,
            "hierarchical_city_and_price_use_non_temporal_fold_training": True,
            "hierarchical_recent_component_uses_strictly_prior_months": True,
        },
        "hierarchical_hn": {
            "minimum_notices": int(args.hierarchical_minimum_notices),
            "shrinkage_notices": float(args.hierarchical_shrinkage_notices),
            "recent_days": int(args.hierarchical_recent_days),
            "basis_amount_bands": [0, 50_000_000, 100_000_000, 200_000_000],
            "competitor_count_distribution": "same fold-global empirical N as pooled HN",
        },
        "beta_binomial_hn": {
            "interval_offsets": list(BETA_BINOMIAL_INTERVAL_OFFSETS),
            "dependence_model": "shared beta latent interval probability",
            "competitor_count_distribution": "same fold-global empirical N as pooled HN",
            "fit_uses_training_notices_only": True,
            "composite_likelihood_reuses_each_notice_across_offsets": True,
        },
    }
    artifact_dir = args.artifact_dir or _default_artifact_dir()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    save_json(artifact_dir / "report.json", report)
    save_json(artifact_dir / "resolved_config.json", config)
    print(
        json.dumps(
            {
                "folds": len(fold_reports),
                "test_notices": len(survival_outcomes_all),
                "notice_groups": len(set(output_groups)),
            },
            ensure_ascii=False,
        )
    )
    for name, metrics in report["overall"].items():
        print(
            f"{name}: {metrics['interval_hits']}/{metrics['rows']} "
            f"({metrics['interval_hit_rate']:.4%})"
        )
    print(f"Artifacts: {artifact_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
