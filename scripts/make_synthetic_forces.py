"""Generate the synthetic multi-material cutting data and compare it with the real tests.

Saves data/processed/synthetic_forces.csv (30 materials x 60 tests) and prints
how far plain Kienzle is from the forces, for synthetic and real data side by
side. If the synthetic data is realistic, the two error levels should be similar.
"""

import numpy as np
import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.kienzle import fit_kienzle, kienzle_force
from ml_machining.synthetic import make_materials, simulate_forces

OUT = REPO_ROOT / "data" / "processed" / "synthetic_forces.csv"
REAL = REPO_ROOT / "data" / "processed" / "eth_tests.csv"


def kienzle_error(h, force):
    """Mean absolute % error of the best single Kienzle fit to these tests."""
    k11, mc = fit_kienzle(h, force)
    return 100 * np.mean(np.abs(kienzle_force(h, k11, mc) - force) / force)


def main():
    materials = make_materials(30, seed=0)
    tests = simulate_forces(materials, tests_per_material=60, seed=1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tests.to_csv(OUT, index=False)
    print(f"Saved {len(tests)} synthetic tests on {len(materials)} materials to {OUT}")

    rows = []
    for material, g in tests.groupby("material"):
        rows.append({"data": "synthetic", "material": material,
                     "Fc": kienzle_error(g["h_mm"], g["Fc_N_mm"]),
                     "Ff": kienzle_error(g["h_mm"], g["Ff_N_mm"])})
    real = pd.read_csv(REAL)
    for material, g in real[real["usable"]].groupby("material"):
        rows.append({"data": "real", "material": material,
                     "Fc": kienzle_error(g["f_mm"], g["Fc_N_mm"]),
                     "Ff": kienzle_error(g["f_mm"], g["Ff_N_mm"])})
    errors = pd.DataFrame(rows)

    print("\nKienzle fit error per material (mean absolute %):")
    print(errors.groupby("data")[["Fc", "Ff"]].describe()
          .loc[:, (slice(None), ["min", "50%", "max"])].round(1).to_string())
    print(errors[errors["data"] == "real"].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
