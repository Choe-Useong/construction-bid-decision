from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import comb

import numpy as np
from numpy.random import Generator
from scipy.spatial.distance import pdist

from drforest.criteria import Criterion, MmdRffCriterion, Split


@dataclass(frozen=True)
class BandwidthEstimate:
    sigma: float
    evaluated_pairs: int
    total_pairs: int
    sampled: bool
    random_state: int

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


def estimate_median_bandwidth(
    targets: np.ndarray,
    *,
    max_pairs: int = 1_000_000,
    random_state: int = 42,
) -> BandwidthEstimate:
    """Estimate the median response distance without quadratic memory use."""
    targets = np.ascontiguousarray(targets, dtype=np.float64)
    if targets.ndim != 2:
        raise ValueError(f"targets must be 2-D; got shape {targets.shape}")
    if targets.shape[0] < 2:
        raise ValueError("bandwidth estimation needs at least two target rows")
    if max_pairs < 1:
        raise ValueError(f"max_pairs must be positive; got {max_pairs}")
    if not np.isfinite(targets).all():
        raise ValueError("targets contain non-finite values")

    row_count = targets.shape[0]
    total_pairs = comb(row_count, 2)
    if total_pairs <= max_pairs:
        distances = pdist(targets, metric="euclidean")
        sampled = False
    else:
        rng = np.random.default_rng(random_state)
        left = rng.integers(0, row_count, size=max_pairs)
        right = rng.integers(0, row_count - 1, size=max_pairs)
        right += right >= left
        distances = np.linalg.norm(targets[left] - targets[right], axis=1)
        sampled = True

    sigma = float(np.median(distances))
    if sigma <= 0.0:
        raise ValueError("degenerate targets: median pairwise distance is zero")
    return BandwidthEstimate(
        sigma=sigma,
        evaluated_pairs=int(distances.shape[0]),
        total_pairs=total_pairs,
        sampled=sampled,
        random_state=int(random_state),
    )


class StrictUpperBoundCriterion(Criterion):
    """Keep a criterion threshold inside both split and honest bounds."""

    def __init__(self, criterion: Criterion) -> None:
        self.criterion = criterion
        self.repair_count = 0

    def best_split(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        features: Sequence[int],
        rng: Generator,
        min_leaf: int,
        threshold_bounds: np.ndarray | None,
        max_cutpoints: int | None = None,
    ) -> Split | None:
        split = self.criterion.best_split(
            X,
            Y,
            features,
            rng,
            min_leaf,
            threshold_bounds,
            max_cutpoints,
        )
        if split is None or threshold_bounds is None:
            return split

        candidate_index = next(
            (index for index, feature in enumerate(features) if int(feature) == split.feature),
            None,
        )
        if candidate_index is None:
            return split

        honest_lower, honest_upper = np.asarray(
            threshold_bounds,
            dtype=np.float64,
        )[candidate_index]
        feature_values = np.asarray(X[:, split.feature], dtype=np.float64)
        if feature_values.shape[0] < 2 * min_leaf:
            return split

        split_edges = np.partition(
            feature_values,
            (min_leaf - 1, feature_values.shape[0] - min_leaf),
        )
        split_lower = float(split_edges[min_leaf - 1])
        split_upper = float(split_edges[feature_values.shape[0] - min_leaf])
        lower = max(float(honest_lower), split_lower)
        upper = min(float(honest_upper), split_upper)
        if lower >= upper:
            raise ValueError(
                "no threshold satisfies both split-sample and honest bounds: "
                f"[{lower}, {upper})"
            )

        repaired = float(split.threshold)
        if repaired < lower:
            repaired = lower
        if repaired >= upper:
            repaired = float(np.nextafter(upper, -np.inf))
        if repaired < lower:
            raise ValueError(
                "no representable threshold exists inside the feasible bounds: "
                f"[{lower}, {upper})"
            )
        if repaired == split.threshold:
            return split

        self.repair_count += 1
        return Split(split.feature, repaired, split.score)


@dataclass(frozen=True)
class SafeMmdCriterionFactory:
    sigma: float
    n_random_features: int = 128

    def __call__(self, targets: np.ndarray) -> Criterion:
        if targets.ndim != 2:
            raise ValueError(f"targets must be 2-D; got shape {targets.shape}")
        criterion = MmdRffCriterion(
            n_features=self.n_random_features,
            sigma=self.sigma,
            dim=targets.shape[1],
        )
        return StrictUpperBoundCriterion(criterion)


def threshold_repair_count(model: object) -> int:
    criterion = getattr(model, "criterion_", None)
    return int(getattr(criterion, "repair_count", 0))
