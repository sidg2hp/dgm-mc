import numpy as np
import pytest
import torch

from dgm_mc.matched_payoffs import (B, DISC, DRIFT, DT, GEO, MARKET, VANILLA,
                                    coefficients, sample, target)
from dgm_mc.market import payoff


@pytest.mark.parametrize("kind", ["arithmetic", "max"])
def test_payoff_and_predictable_constant_hedge(kind):
    seed, n = 142, 17
    noise = np.random.default_rng(seed).standard_normal((n, 8, 5)) @ B.T * np.sqrt(DT)
    terminal = noise.sum(1) + DRIFT
    y, controls = sample(np.random.default_rng(seed), n, kind, "pde", lambda t, x: np.ones_like(x))
    np.testing.assert_allclose(y, DISC * target(torch.tensor(terminal), kind).numpy())
    np.testing.assert_allclose(controls[:, 0], DISC * payoff(terminal, MARKET, "geometric") - GEO)
    discounts = np.exp(-MARKET.rate * DT * np.arange(8))
    np.testing.assert_allclose(controls[:, 1], (noise.sum(2) * discounts).sum(1))


def test_vanilla_center_and_pilot_coefficients():
    seed = 190
    x = np.random.default_rng(seed).standard_normal((100, 5)) @ B.T + DRIFT
    _, c = sample(np.random.default_rng(seed), 100, "max", "geo_vanilla")
    individual = np.maximum(np.exp(x) - 1, 0).mean(1)
    np.testing.assert_allclose(c[:, 1], DISC * individual - VANILLA)
    np.testing.assert_allclose(coefficients(2 + c @ [3, -4], c), [3, -4])


def test_best_of_quadrature_matches_independent_simulation_reference():
    from dgm_mc.matched_report import best_of_quadrature
    from dgm_mc.matched_payoffs import reference

    ref = reference("max")
    assert abs(ref["value"] - best_of_quadrature()) < 4 * ref["se"]
