from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import numpy as np
from drforest import DistributionalRandomForest

from construction_bid.drf.criterion import SafeMmdCriterionFactory


def fit_drf(
    params: Mapping[str, Any],
    features: np.ndarray,
    targets: np.ndarray,
    *,
    sigma: float,
    n_random_features: int = 128,
) -> tuple[DistributionalRandomForest, float]:
    started = time.perf_counter()
    model = DistributionalRandomForest(
        criterion_factory=SafeMmdCriterionFactory(
            sigma=sigma,
            n_random_features=n_random_features,
        ),
        **dict(params),
    )
    model.fit(features, targets)
    return model, time.perf_counter() - started
