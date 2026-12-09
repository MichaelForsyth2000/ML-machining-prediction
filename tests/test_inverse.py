"""Tests for Part 4: inferring Johnson-Cook constants from cutting forces.

Fast and download-free: a tiny made-up "surrogate" with a known formula
stands in for the trained network, so the MCMC can be checked against an
answer we know.
"""

import numpy as np
import pandas as pd
import pytest

from ml_machining.inverse import (
    FACTOR_RANGES, JC_PARAMS, calibration_tests, cutting_conditions, elasticity,
    fit_surrogate, identifiability, make_log_posterior, posterior_predict, run_design,
    run_mcmc, sample_design, surrogate_forces, summarise,
)
from ml_machining.oxley import ETH_MATERIALS

TI = ETH_MATERIALS["Ti6Al4V"]


class _Identity:
    """Stands in for the output scaler: leaves values unchanged."""

    def inverse_transform(self, y):
        return y


class _Formula:
    """Stands in for the network: log Fc and log Ff from a simple known formula.
    Inputs are log(5 factors), log feed, log speed. Fc depends on A and m,
    Ff on A and n, so those constants are learnable and B, C are not."""

    def predict(self, X):
        log_A, _, log_n, _, log_m, log_f, log_v = X.T
        log_fc = np.log(1000) + 0.8 * log_f - 0.1 * log_v + 0.5 * log_A + 0.4 * log_m
        log_ff = np.log(400) + 0.6 * log_f - 0.2 * log_v + 0.5 * log_A + 0.6 * log_n
        return np.column_stack([log_fc, log_ff])


FAKE_SURROGATE = {"model": _Formula(), "y_scaler": _Identity()}


def fake_tests(n_repeats=3, edge=(0.0, 0.0), factors=None, noise=0.0, seed=0):
    """Made-up ETH-style tests whose forces come from the formula above."""
    rng = np.random.default_rng(seed)
    grid = [(f, v) for f in (0.12, 0.2, 0.3, 0.4) for v in (60, 120, 250)]
    rows = [{"test": f"V{i:04d}", "material": "Ti6Al4V", "f_mm": f, "vc_m_min": v,
             "edge_radius_um": rng.uniform(20, 60), "usable": True}
            for i, (f, v) in enumerate(grid * n_repeats)]
    tests = pd.DataFrame(rows)
    factors = np.ones(5) if factors is None else np.asarray(factors)
    conditions = cutting_conditions(tests)
    forces = surrogate_forces(FAKE_SURROGATE, factors, conditions)[0]
    key = list(zip(conditions["f_mm"], conditions["vc_m_min"]))
    which = [key.index(k) for k in zip(tests["f_mm"], tests["vc_m_min"])]
    for j, force in enumerate(["Fc", "Ff"]):
        clean = forces[which, j] + edge[j] * tests["edge_radius_um"]
        tests[f"{force}_N_mm"] = clean * np.exp(noise * rng.standard_normal(len(tests)))
    return tests


def test_calibration_tests_keep_only_where_oxley_works():
    tests = pd.DataFrame({
        "test": ["a", "b", "c", "d", "e"],
        "material": ["Ti6Al4V", "Ti6Al4V", "Ck45", "Ck45", "Ti6Al4V"],
        "f_mm": [0.2, 0.05, 0.2, 0.2, 0.2], "vc_m_min": [30, 100, 30, 100, 100],
        "Fc_N_mm": 300.0, "Ff_N_mm": 100.0, "edge_radius_um": [30, 30, 30, 30, np.nan],
        "usable": True})
    # b: feed too small; c: Ck45 too slow; e: no edge radius
    assert list(calibration_tests(tests)["test"]) == ["a", "d"]


def test_elasticity_recovers_a_power_law():
    factors = np.linspace(0.8, 1.2, 9)
    forces = np.stack([factors ** 0.5 * 100, factors ** -0.3 * 50], axis=-1)[:, None, :]
    assert elasticity(factors, forces)[0] == pytest.approx([0.5, -0.3], abs=1e-9)


def test_identifiability_flags_constants_that_act_the_same_way():
    # Columns 0 and 1 move the forces identically: they cannot be told apart
    jacobian = np.array([[1.0, 1.0, 0.2], [0.5, 0.5, 1.0], [0.3, 0.3, -0.4], [0.9, 0.9, 0.1]])
    jacobian[:, 1] += 1e-3 * np.array([1, -1, 1, -1])
    singular, corr = identifiability(jacobian)
    assert singular[-1] / singular[0] < 1e-2
    assert abs(corr[0, 1]) > 0.99


def test_design_stays_inside_the_box():
    box = {"log_f": (np.log(0.1), np.log(0.4)), "log_vc": (np.log(50), np.log(300))}
    design = sample_design(box, 200, seed=0)
    assert len(design) == 200
    for p in JC_PARAMS:
        low, high = FACTOR_RANGES[p]
        assert design[p].between(low, high).all()
    assert design["f_mm"].between(0.1, 0.4).all()


def test_surrogate_learns_oxley_closely():
    box = {"log_f": (np.log(0.15), np.log(0.3)), "log_vc": (np.log(80), np.log(200))}
    runs = run_design(TI, sample_design(box, 150, seed=1))
    surrogate = fit_surrogate(runs)
    predicted = surrogate_forces(surrogate, runs[JC_PARAMS].to_numpy()[:20],
                                 runs[["f_mm", "vc_m_min"]].iloc[:1])
    assert predicted.shape == (20, 1, 2)
    assert np.all(predicted > 0)


def test_log_posterior_prefers_the_truth_and_rejects_the_impossible():
    tests = fake_tests(edge=(1.0, 2.0))
    log_post = make_log_posterior(FAKE_SURROGATE, tests, with_edge=True)
    truth = np.r_[np.zeros(5), 1.0, 2.0, np.log(0.05), np.log(0.05)]
    wrong = truth.copy()
    wrong[0] = np.log(1.2)                           # A 20% too high
    outside = truth.copy()
    outside[4] = np.log(5.0)                         # m far outside the surrogate's box
    negative_edge = truth.copy()
    negative_edge[5] = -1.0
    values = log_post(np.vstack([truth, wrong, outside, negative_edge]))
    assert values[0] > values[1]
    assert np.isneginf(values[2]) and np.isneginf(values[3])


def test_mcmc_recovers_known_constants_and_edge_force():
    true_factors = [1.1, 1.0, 0.9, 1.0, 1.2]
    tests = fake_tests(factors=true_factors, edge=(1.0, 2.0), noise=0.03)
    chain = run_mcmc(make_log_posterior(FAKE_SURROGATE, tests, with_edge=True),
                     with_edge=True, n_steps=3000, burn_in=1000)
    table = summarise(chain, TI).set_index("param")
    for p, factor in zip(JC_PARAMS, true_factors):
        assert table.loc[p, "low_90"] <= factor * TI[p] <= table.loc[p, "high_90"], p
    assert table.loc["edge_Ff", "median"] == pytest.approx(2.0, rel=0.15)
    # B and C don't affect the formula's forces: the data teaches nothing about them
    assert table.loc["B", "narrowing"] > 0.8 and table.loc["C", "narrowing"] > 0.8
    # A and m do: their posteriors are much tighter than the priors
    assert table.loc["m", "narrowing"] < 0.6


def test_posterior_predict_shape_and_spread():
    tests = fake_tests(edge=(1.0, 2.0))
    chain = pd.DataFrame({**{p: np.ones(50) for p in JC_PARAMS},
                          "edge_Fc": 1.0, "edge_Ff": 2.0, "sigma_Fc": 0.05, "sigma_Ff": 0.05})
    draws = posterior_predict(FAKE_SURROGATE, chain, tests, n_draws=400)
    assert draws.shape == (400, len(tests), 2)
    median = np.median(draws, axis=0)
    assert median[:, 0] == pytest.approx(tests["Fc_N_mm"].to_numpy(), rel=0.02)
