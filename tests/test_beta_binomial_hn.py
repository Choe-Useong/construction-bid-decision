from __future__ import annotations

import unittest

import numpy as np

from construction_bid.experiments.beta_binomial_hn import (
    IntervalCountObservations,
    beta_binomial_zero_probability,
    fit_beta_binomial,
)


class BetaBinomialHnTests(unittest.TestCase):
    def test_positive_correlation_increases_zero_count_probability(self) -> None:
        probability = np.asarray(0.02)
        participants = np.asarray(100)
        correlated = float(
            beta_binomial_zero_probability(probability, participants, 9.0)
        )
        independent = float((1.0 - probability) ** participants)
        self.assertGreater(correlated, independent)

    def test_fit_recovers_synthetic_positive_correlation(self) -> None:
        rng = np.random.default_rng(23)
        size = 3000
        probabilities = rng.uniform(0.01, 0.12, size=size)
        participants = rng.integers(20, 150, size=size)
        concentration = 14.0
        latent = rng.beta(
            probabilities * concentration,
            (1.0 - probabilities) * concentration,
        )
        counts = rng.binomial(participants, latent)
        fit = fit_beta_binomial(
            IntervalCountObservations(
                probabilities=probabilities,
                interval_counts=counts,
                participant_counts=participants,
                notice_indices=np.arange(size),
            )
        )
        self.assertAlmostEqual(fit.concentration, concentration, delta=3.0)
        self.assertGreater(
            fit.composite_log_likelihood, fit.independent_log_likelihood
        )


if __name__ == "__main__":
    unittest.main()
