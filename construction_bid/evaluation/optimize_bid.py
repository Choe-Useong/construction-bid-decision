from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from construction_bid.drf.pipeline import (
    DEFAULT_ARTIFACT_DIR,
    FLOOR_RANGE_POSITION,
    RAW_RATIO,
    TARGET_COORDINATES,
    DRFPipelineError,
    DRFPreprocessor,
    load_artifact,
    rows_from_records,
)


@dataclass(frozen=True)
class BidRecommendation:
    bid_amount: int
    bid_ratio: float
    score: float
    effective_weight: float
    supporting_observations: int


def _snap_near_integer(value: float) -> float:
    nearest = round(value)
    tolerance = max(1e-7, 8.0 * math.ulp(value))
    if abs(value - nearest) <= tolerance:
        return float(nearest)
    return value


def _inclusive_lower_amount(ratio: float, basis_amount: int) -> int:
    return math.ceil(_snap_near_integer(ratio * basis_amount))


def exclusive_upper_amount(ratio: float, basis_amount: int) -> int:
    if basis_amount <= 0:
        raise DRFPipelineError("basis_amount must be positive")
    if not math.isfinite(ratio):
        raise DRFPipelineError("ratio must be finite")
    return math.ceil(_snap_near_integer(ratio * basis_amount))


def optimize_sparse_weights(
    indices: np.ndarray,
    weights: np.ndarray,
    train_targets: np.ndarray,
    basis_amount: int,
    *,
    target_coordinate: str = RAW_RATIO,
    possible_floor_min_ratio: float | None = None,
    possible_floor_max_ratio: float | None = None,
) -> BidRecommendation:
    if basis_amount <= 0:
        raise DRFPipelineError("basis_amount must be positive")
    if target_coordinate not in TARGET_COORDINATES:
        raise DRFPipelineError(
            f"Unsupported target coordinate: {target_coordinate}"
        )
    if target_coordinate == FLOOR_RANGE_POSITION:
        if possible_floor_min_ratio is None or possible_floor_max_ratio is None:
            raise DRFPipelineError(
                "Normalized targets require possible floor minimum and maximum"
            )
        if (
            not math.isfinite(possible_floor_min_ratio)
            or not math.isfinite(possible_floor_max_ratio)
            or possible_floor_max_ratio <= possible_floor_min_ratio
        ):
            raise DRFPipelineError("Possible floor range must be finite and positive")
        target_scale = possible_floor_max_ratio - possible_floor_min_ratio
        target_offset = possible_floor_min_ratio
    else:
        target_scale = 1.0
        target_offset = 0.0
    targets = np.asarray(train_targets, dtype=np.float64)
    indices = np.asarray(indices, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise DRFPipelineError("train_targets must have shape (n, 2)")
    if len(indices) != len(weights):
        raise DRFPipelineError("Sparse indices and weights have different lengths")
    if len(indices) == 0:
        raise DRFPipelineError("No positive DRF weights were supplied")
    if np.any(indices < 0) or np.any(indices >= len(targets)):
        raise DRFPipelineError("Sparse weight index is outside train_targets")

    events: dict[int, float] = {}
    valid_starts: list[int] = []
    valid_ends: list[int] = []
    effective_weight = 0.0
    for index, weight in zip(indices, weights, strict=True):
        if not math.isfinite(float(weight)) or weight <= 0:
            continue
        floor_target, competitor_target = targets[index]
        floor_ratio = target_offset + float(floor_target) * target_scale
        competitor_ratio = target_offset + float(competitor_target) * target_scale
        if (
            not math.isfinite(float(floor_ratio))
            or not math.isfinite(float(competitor_ratio))
            or competitor_ratio <= floor_ratio
        ):
            continue
        start = _inclusive_lower_amount(float(floor_ratio), basis_amount)
        end_exclusive = exclusive_upper_amount(float(competitor_ratio), basis_amount)
        if end_exclusive <= start:
            continue
        events[start] = events.get(start, 0.0) + float(weight)
        events[end_exclusive] = events.get(end_exclusive, 0.0) - float(weight)
        valid_starts.append(start)
        valid_ends.append(end_exclusive)
        effective_weight += float(weight)

    positions = sorted(events)
    if len(positions) < 2:
        raise DRFPipelineError("DRF weights contain no valid F-to-C bid interval")

    current_score = 0.0
    best_score = -1.0
    best_amount: int | None = None
    for offset, position in enumerate(positions[:-1]):
        current_score += events[position]
        next_position = positions[offset + 1]
        if next_position <= position or current_score <= 0:
            continue
        candidate_amount = next_position - 1
        if (
            current_score > best_score + 1e-12
            or (
                abs(current_score - best_score) <= 1e-12
                and (best_amount is None or candidate_amount > best_amount)
            )
        ):
            best_score = current_score
            best_amount = candidate_amount

    if best_amount is None:
        raise DRFPipelineError("Could not find a positive-score integer bid amount")
    supporting = sum(
        start <= best_amount < end
        for start, end in zip(valid_starts, valid_ends, strict=True)
    )
    return BidRecommendation(
        bid_amount=best_amount,
        bid_ratio=best_amount / basis_amount,
        score=min(max(best_score, 0.0), 1.0),
        effective_weight=effective_weight,
        supporting_observations=supporting,
    )


def optimize_bid(
    weight_row: sparse.spmatrix | np.ndarray,
    train_targets: np.ndarray,
    basis_amount: int,
    *,
    target_coordinate: str = RAW_RATIO,
    possible_floor_min_ratio: float | None = None,
    possible_floor_max_ratio: float | None = None,
) -> BidRecommendation:
    if sparse.issparse(weight_row):
        row = weight_row.tocsr()
        if row.shape[0] != 1:
            raise DRFPipelineError("A sparse weight row must have shape (1, n_train)")
        return optimize_sparse_weights(
            row.indices,
            row.data,
            train_targets,
            basis_amount,
            target_coordinate=target_coordinate,
            possible_floor_min_ratio=possible_floor_min_ratio,
            possible_floor_max_ratio=possible_floor_max_ratio,
        )
    dense = np.asarray(weight_row, dtype=np.float64).reshape(-1)
    indices = np.flatnonzero(dense > 0)
    return optimize_sparse_weights(
        indices,
        dense[indices],
        train_targets,
        basis_amount,
        target_coordinate=target_coordinate,
        possible_floor_min_ratio=possible_floor_min_ratio,
        possible_floor_max_ratio=possible_floor_max_ratio,
    )


def assess_bid(
    bid_amount: int,
    actual_floor_ratio: float,
    actual_competitor_ratio: float,
    basis_amount: int,
) -> str:
    floor_amount = _inclusive_lower_amount(actual_floor_ratio, basis_amount)
    competitor_amount = exclusive_upper_amount(actual_competitor_ratio, basis_amount)
    if bid_amount < floor_amount:
        return "below_floor"
    if bid_amount >= competitor_amount:
        return "above_competitor"
    return "interval_hit"


def backtest_model(
    model: Any,
    features: np.ndarray,
    targets: np.ndarray,
    basis_amounts: np.ndarray,
    *,
    batch_size: int = 256,
    target_coordinate: str = RAW_RATIO,
    possible_floor_min_ratios: np.ndarray | None = None,
    possible_floor_max_ratios: np.ndarray | None = None,
    include_predictions: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, list[Any]]]:
    features = np.asarray(features, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    basis_amounts = np.asarray(basis_amounts, dtype=np.int64)
    if target_coordinate not in TARGET_COORDINATES:
        raise DRFPipelineError(
            f"Unsupported target coordinate: {target_coordinate}"
        )
    if len(features) != len(targets) or len(features) != len(basis_amounts):
        raise DRFPipelineError("Backtest arrays have different row counts")
    if len(features) == 0:
        raise DRFPipelineError("Backtest requires at least one row")
    if batch_size <= 0:
        raise DRFPipelineError("batch_size must be positive")
    if target_coordinate == FLOOR_RANGE_POSITION:
        if possible_floor_min_ratios is None or possible_floor_max_ratios is None:
            raise DRFPipelineError(
                "Normalized backtesting requires possible floor ranges"
            )
        possible_floor_min_ratios = np.asarray(
            possible_floor_min_ratios, dtype=np.float64
        )
        possible_floor_max_ratios = np.asarray(
            possible_floor_max_ratios, dtype=np.float64
        )
        if (
            len(possible_floor_min_ratios) != len(features)
            or len(possible_floor_max_ratios) != len(features)
        ):
            raise DRFPipelineError("Backtest floor-range arrays have different rows")
    train_targets = np.asarray(model.y_train_, dtype=np.float64)

    outcomes: Counter[str] = Counter()
    scores: list[float] = []
    hits: list[float] = []
    floor_margins_bps: list[float] = []
    competitor_margins_bps: list[float] = []
    recommended_ratios: list[float] = []
    recommended_amounts: list[int] = []
    outcome_labels: list[str] = []

    for batch_start in range(0, len(features), batch_size):
        batch_end = min(batch_start + batch_size, len(features))
        batch_weights = model.predict_weights(features[batch_start:batch_end]).tocsr()
        for local_index in range(batch_end - batch_start):
            row_index = batch_start + local_index
            start = batch_weights.indptr[local_index]
            end = batch_weights.indptr[local_index + 1]
            recommendation = optimize_sparse_weights(
                batch_weights.indices[start:end],
                batch_weights.data[start:end],
                train_targets,
                int(basis_amounts[row_index]),
                target_coordinate=target_coordinate,
                possible_floor_min_ratio=(
                    float(possible_floor_min_ratios[row_index])
                    if possible_floor_min_ratios is not None
                    else None
                ),
                possible_floor_max_ratio=(
                    float(possible_floor_max_ratios[row_index])
                    if possible_floor_max_ratios is not None
                    else None
                ),
            )
            floor_ratio, competitor_ratio = targets[row_index]
            outcome = assess_bid(
                recommendation.bid_amount,
                float(floor_ratio),
                float(competitor_ratio),
                int(basis_amounts[row_index]),
            )
            hit = float(outcome == "interval_hit")
            outcomes[outcome] += 1
            recommended_amounts.append(recommendation.bid_amount)
            scores.append(recommendation.score)
            hits.append(hit)
            outcome_labels.append(outcome)
            recommended_ratios.append(recommendation.bid_ratio)
            floor_margins_bps.append(
                (recommendation.bid_ratio - float(floor_ratio)) * 10_000.0
            )
            competitor_margins_bps.append(
                (float(competitor_ratio) - recommendation.bid_ratio) * 10_000.0
            )

    score_array = np.asarray(scores, dtype=np.float64)
    hit_array = np.asarray(hits, dtype=np.float64)
    total = len(features)
    calibration: list[dict[str, Any]] = []
    for lower in np.linspace(0.0, 0.8, 5):
        upper = lower + 0.2
        if upper >= 1.0:
            mask = (score_array >= lower) & (score_array <= upper)
        else:
            mask = (score_array >= lower) & (score_array < upper)
        if not mask.any():
            continue
        calibration.append(
            {
                "score_from": round(float(lower), 2),
                "score_to": round(float(upper), 2),
                "rows": int(mask.sum()),
                "mean_score": float(score_array[mask].mean()),
                "actual_hit_rate": float(hit_array[mask].mean()),
            }
        )

    metrics = {
        "rows": total,
        "interval_hits": outcomes["interval_hit"],
        "below_floor": outcomes["below_floor"],
        "above_competitor": outcomes["above_competitor"],
        "interval_hit_rate": outcomes["interval_hit"] / total,
        "below_floor_rate": outcomes["below_floor"] / total,
        "above_competitor_rate": outcomes["above_competitor"] / total,
        "mean_predicted_score": float(score_array.mean()),
        "brier_score": float(np.mean((score_array - hit_array) ** 2)),
        "mean_recommended_ratio": float(np.mean(recommended_ratios)),
        "mean_floor_margin_bps": float(np.mean(floor_margins_bps)),
        "mean_competitor_margin_bps": float(np.mean(competitor_margins_bps)),
        "calibration": calibration,
    }
    if not include_predictions:
        return metrics
    return metrics, {
        "recommended_bid_amount": recommended_amounts,
        "recommended_bid_ratio": recommended_ratios,
        "predicted_score": scores,
        "outcome": outcome_labels,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Choose an integer bid amount from a saved DRF artifact."
    )
    parser.add_argument("--input", type=Path, required=True, help="One JSON bid record")
    parser.add_argument(
        "--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    with args.input.open("r", encoding="utf-8") as handle:
        record = json.load(handle)
    if not isinstance(record, dict):
        raise DRFPipelineError("Input JSON must be one object")

    model, metadata = load_artifact(args.artifact_dir)
    preprocessor = DRFPreprocessor.from_dict(metadata["preprocessing"])
    rows = rows_from_records([record])
    features = preprocessor.transform(rows)
    if features.shape[1] != model.n_features_in_:
        raise DRFPipelineError("Prepared input does not match the saved model")
    weights = model.predict_weights(features)
    recommendation = optimize_bid(
        weights,
        model.y_train_,
        int(record["bssamt"]),
        target_coordinate=metadata.get("target_coordinate", RAW_RATIO),
        possible_floor_min_ratio=float(record["possible_floor_min_ratio"]),
        possible_floor_max_ratio=float(record["possible_floor_max_ratio"]),
    )
    print(json.dumps(asdict(recommendation), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
