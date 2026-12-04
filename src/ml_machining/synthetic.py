"""Synthetic orthogonal cutting data for many made-up materials.

Real force data exists for only two materials (Ti6Al4V and Ck45, see
scripts/prepare_eth.py), which is too few to test whether a model generalises
to a material it has never seen. This module invents a family of materials and
simulates cutting tests on them, so that leave-one-material-out validation has
something to work with.

Each simulated force is the Kienzle law plus three effects Kienzle leaves out,
all seen in the real ETH data:

1. Thermal softening: force falls as cutting speed rises, more strongly for
   materials that conduct heat poorly (titanium, ~7 W/mK) than for good
   conductors (steel ~50, aluminium ~150).
2. Edge ploughing: a rounded cutting edge adds a force proportional to the
   edge radius that does not shrink with chip thickness, so it dominates thin
   chips and the feed force. Taken here to scale with hardness.
3. Built-up edge: in some ductile materials, a band of medium speeds where
   material sticks to the tool and changes the forces (seen in the Ck45 tests).

Plus 8% random scatter. The sizes of these effects were tuned so that a
Kienzle fit misses the synthetic forces by about as much as it misses the
real ETH forces (scripts/make_synthetic_forces.py prints both). These relationships are modelling assumptions chosen
to be plausible, not measured laws: the synthetic data demonstrates the method,
it does not validate accuracy on real materials.
"""

import numpy as np
import pandas as pd

from ml_machining.kienzle import kienzle_force

# What a user would know about a material before cutting it
MATERIAL_FEATURES = ["k11_c", "mc_c", "k11_f", "mc_f", "conductivity_W_mK", "hardness_HV"]
# What changes from test to test
CONDITION_FEATURES = ["h_mm", "vc_m_min", "edge_radius_um"]


def make_materials(n, seed=0):
    """Invent n materials. Returns one row per material.

    The handbook-style Kienzle constants (k11_c, mc_c, k11_f, mc_f) are what
    a user would look up. The hidden "true_" columns control the effects
    Kienzle leaves out and are never given to a model.
    """
    rng = np.random.default_rng(seed)
    conductivity = np.exp(rng.uniform(np.log(5), np.log(200), n))  # 5-200 W/mK
    hardness = rng.uniform(80, 400, n)                              # HV
    k11_c = rng.uniform(600, 2600, n)                               # N/mm^2
    materials = pd.DataFrame({
        "material": [f"M{i:02d}" for i in range(n)],
        "k11_c": k11_c,
        "mc_c": rng.uniform(0.12, 0.40, n),
        "k11_f": k11_c * rng.uniform(0.25, 0.75, n),
        "mc_f": rng.uniform(0.15, 0.70, n),
        "conductivity_W_mK": conductivity,
        "hardness_HV": hardness,
    })
    # 1. Speed exponent: strong softening for poor conductors (Ti ~0.07), ~0 for good ones
    materials["true_softening"] = 0.15 * np.exp(-conductivity / 15) + rng.normal(0, 0.03, n)
    # 2. Ploughing stress (N/mm^2): rises with hardness; larger on the feed force
    materials["true_plough_c"] = 1.2 * hardness * rng.uniform(0.5, 1.5, n)
    materials["true_plough_f"] = 4.0 * hardness * rng.uniform(0.5, 1.5, n)
    # 3. Built-up edge: only in about half of the materials, at medium speeds
    has_bue = rng.random(n) < 0.5
    materials["true_bue_size"] = np.where(has_bue, rng.uniform(0.2, 0.6, n), 0.0)
    materials["true_bue_speed"] = np.exp(rng.uniform(np.log(30), np.log(150), n))
    return materials


def simulate_forces(materials, tests_per_material=60, seed=1, noise=0.08):
    """Simulate orthogonal cutting tests (forces per mm of width) on each material."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in materials.to_dict("records"):
        n = tests_per_material
        h = np.exp(rng.uniform(np.log(0.01), np.log(0.4), n))   # mm, like the ETH tests
        vc = np.exp(rng.uniform(np.log(10), np.log(500), n))    # m/min
        rn = rng.uniform(20, 50, n)                             # µm, like the ETH inserts

        softening = (vc / 100) ** (-m["true_softening"])
        # Built-up edge: a bump in log-speed that raises Fc a little and Ff more
        bue = m["true_bue_size"] * np.exp(-0.5 * (np.log(vc / m["true_bue_speed"]) / 0.4) ** 2)

        Fc = (kienzle_force(h, m["k11_c"], m["mc_c"]) * softening * (1 + 0.3 * bue)
              + m["true_plough_c"] * rn / 1000)
        Ff = (kienzle_force(h, m["k11_f"], m["mc_f"]) * softening * (1 + bue)
              + m["true_plough_f"] * rn / 1000)

        Fc *= np.exp(rng.normal(0, noise, n))
        Ff *= np.exp(rng.normal(0, noise, n))
        for i in range(n):
            rows.append({"material": m["material"], "h_mm": h[i], "vc_m_min": vc[i],
                         "edge_radius_um": rn[i], "Fc_N_mm": Fc[i], "Ff_N_mm": Ff[i]})
    tests = pd.DataFrame(rows)
    return tests.merge(materials[["material", *MATERIAL_FEATURES]], on="material")
