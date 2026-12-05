"""Tests for Part 2: the Kienzle law, synthetic materials and the force models.

All data here is generated on the fly and kept small, so these run in a few
seconds and need no downloads.
"""

import numpy as np
import pandas as pd
import pytest

from ml_machining.force_models import (
    MODELS, conformal_interval, few_test_predictions, fit_hybrid, fit_speed_law,
    lomo_predictions, percent_errors,
)
from ml_machining.kienzle import fit_kienzle, kienzle_force
from ml_machining.synthetic import MATERIAL_FEATURES, make_materials, simulate_forces


@pytest.fixture(scope="module")
def synthetic():
    """Six small synthetic materials, 30 tests each."""
    materials = make_materials(6, seed=0)
    return simulate_forces(materials, tests_per_material=30, seed=1)


def test_kienzle_fit_recovers_constants():
    h = np.array([0.02, 0.05, 0.1, 0.2, 0.4])
    force = kienzle_force(h, k11=1500, mc=0.25)
    k11, mc = fit_kienzle(h, force)
    assert k11 == pytest.approx(1500)
    assert mc == pytest.approx(0.25)


def test_kienzle_force_scales_with_width():
    assert kienzle_force(0.1, 1000, 0.2, b_mm=2) == pytest.approx(2 * kienzle_force(0.1, 1000, 0.2))


def test_materials_are_reproducible():
    pd.testing.assert_frame_equal(make_materials(5, seed=3), make_materials(5, seed=3))


def test_simulated_tests_hide_the_true_effects(synthetic):
    assert len(synthetic) == 6 * 30
    assert (synthetic[["Fc_N_mm", "Ff_N_mm"]] > 0).all().all()
    assert set(MATERIAL_FEATURES) <= set(synthetic.columns)
    # The hidden "true_" effects must never reach the models
    assert not any(c.startswith("true_") for c in synthetic.columns)


def test_lomo_gives_one_error_per_material_and_model(synthetic):
    errors = percent_errors(lomo_predictions(synthetic, "Fc"))
    assert errors.shape == (6, len(MODELS))
    assert errors.notna().all().all()


def test_speed_law_recovers_speed_exponent():
    rng = np.random.default_rng(0)
    tests = pd.DataFrame({"h_mm": rng.uniform(0.02, 0.4, 20),
                          "vc_m_min": rng.uniform(10, 500, 20)})
    tests["Fc_N_mm"] = 1200 * tests["h_mm"] ** 0.7 * tests["vc_m_min"] ** -0.1
    intercept, h_exponent, vc_exponent = fit_speed_law(tests, "Fc")
    assert h_exponent == pytest.approx(0.7)
    assert vc_exponent == pytest.approx(-0.1)


def test_few_test_predictions_and_intervals(synthetic):
    held_out = synthetic["material"] == "M00"
    residual_model = fit_hybrid(synthetic[~held_out], "Fc")
    tests = synthetic[held_out].reset_index(drop=True)
    train, test = tests.iloc[:12], tests.iloc[12:]

    predictions = few_test_predictions(train, test, residual_model, "Fc")
    assert set(predictions) == {"Kienzle", "Kienzle + speed", "Hybrid"}
    for predicted in predictions.values():
        assert len(predicted) == len(test)
        assert np.all(predicted > 0)

    for center, lower, upper in conformal_interval(train, test, residual_model, "Fc").values():
        assert np.all(lower <= center) and np.all(center <= upper)
        assert np.all(np.isfinite(upper))


def test_too_few_tests_give_an_infinite_interval(synthetic):
    """With 8 tests no finite interval can promise 90%, so it must not pretend to."""
    held_out = synthetic["material"] == "M00"
    residual_model = fit_hybrid(synthetic[~held_out], "Fc")
    tests = synthetic[held_out].reset_index(drop=True)
    intervals = conformal_interval(tests.iloc[:8], tests.iloc[8:], residual_model, "Fc")
    for center, lower, upper in intervals.values():
        assert np.all(np.isinf(upper))
