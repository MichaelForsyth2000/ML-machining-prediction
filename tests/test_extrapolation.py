"""Tests for Part 3: Oxley's model, the Johnson-Cook materials and the
extrapolation tools. Small and fast; no downloads."""

import numpy as np
import pandas as pd
import pytest

from ml_machining.extrapolation import (
    MATERIAL_FEATURES, PROPERTY_RANGES, conformal_quantile, in_convex_hull,
    make_jc_materials, merchant_forces, nearest_distance, simulate_jc_forces,
)
from ml_machining.oxley import ETH_MATERIALS, oxley_forces

TI = ETH_MATERIALS["Ti6Al4V"]


def test_oxley_gives_realistic_titanium_force():
    # Measured at ETH for f = 0.2 mm, vc = 100 m/min: about 330 N/mm
    forces = oxley_forces(TI, 0.2, 100)
    assert 250 < forces["Fc"] < 400
    assert 0 < forces["Ff"] < forces["Fc"]
    assert 5 < forces["phi_deg"] < 45


def test_oxley_force_rises_with_feed_and_falls_with_speed():
    assert oxley_forces(TI, 0.3, 100)["Fc"] > oxley_forces(TI, 0.1, 100)["Fc"]
    assert oxley_forces(TI, 0.2, 300)["Fc"] < oxley_forces(TI, 0.2, 30)["Fc"]


def test_stronger_material_needs_more_force():
    stronger = {**TI, "A": 2 * TI["A"]}
    assert oxley_forces(stronger, 0.2, 100)["Fc"] > oxley_forces(TI, 0.2, 100)["Fc"]


def test_materials_are_reproducible_and_within_limits():
    a, b = make_jc_materials(20, seed=1), make_jc_materials(20, seed=1)
    pd.testing.assert_frame_equal(a, b)
    for name, (_, _, _, (low, high)) in PROPERTY_RANGES.items():
        assert a[name].between(low, high).all()


def test_simulated_forces_are_positive():
    tests = simulate_jc_forces(make_jc_materials(2, seed=0), tests_per_material=3, seed=0)
    assert len(tests) > 0
    assert (tests[["Fc_N_mm", "Ff_N_mm"]] > 0).all().all()
    assert set(MATERIAL_FEATURES) <= set(tests.columns)


def test_merchant_force_is_proportional_to_feed():
    materials = make_jc_materials(1, seed=0)
    cuts = pd.concat([materials] * 2, ignore_index=True).assign(h_mm=[0.1, 0.2])
    Fc = merchant_forces(cuts)["Fc"]
    assert Fc[1] == pytest.approx(2 * Fc[0])


def test_convex_hull_membership():
    square = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    inside = in_convex_hull([[0.5, 0.5], [1.5, 0.5], [0, 0]], square)
    assert inside.tolist() == [True, False, True]


def test_training_materials_are_at_distance_zero():
    materials = make_jc_materials(10, seed=0)
    assert np.allclose(nearest_distance(materials, materials), 0)


def test_conformal_quantile():
    scores = np.arange(1, 20)               # 19 scores: rank ceil(20 * 0.9) = 18
    assert conformal_quantile(scores) == 18
