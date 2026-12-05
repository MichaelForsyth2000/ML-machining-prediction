"""One-command demo of Part 2, with no downloads (runs in CI in a few seconds).

    python3 scripts/demo_cutting_force.py

1. Invents 20 synthetic materials and simulates cutting tests on them.
2. Leave-one-material-out: Kienzle vs pure ML vs the hybrid on unseen materials.
3. Picks one unseen material, pretends only 10 tests have been run on it, and
   predicts a new cutting condition with a 90% conformal interval.

The real-data results (ETH Ti6Al4V and Ck45) need the ETH download; see
scripts/run_eth_few_tests.py and scripts/run_eth_intervals.py.
"""

from ml_machining.force_models import (
    conformal_interval, fit_hybrid, lomo_predictions, percent_errors,
)
from ml_machining.synthetic import make_materials, simulate_forces


def main():
    materials = make_materials(20, seed=0)
    tests = simulate_forces(materials, tests_per_material=40, seed=1)
    print(f"1. Simulated {len(tests)} cutting tests on {len(materials)} synthetic materials.\n")

    errors = percent_errors(lomo_predictions(tests, "Fc"))
    print("2. Cutting force Fc on unseen materials, mean absolute % error:")
    print(errors.describe().loc[["mean", "50%", "max"]].round(1).to_string(), "\n")

    new = tests["material"] == "M00"
    residual_model = fit_hybrid(tests[~new], "Fc")
    m00 = tests[new].reset_index(drop=True)
    measured, condition = m00.iloc[:10], m00.iloc[[10]]
    print("3. New material M00, only 10 tests measured. Predicting this condition:")
    print(f"   feed {condition['h_mm'].iloc[0]:.3f} mm, speed {condition['vc_m_min'].iloc[0]:.0f} m/min,"
          f" edge radius {condition['edge_radius_um'].iloc[0]:.0f} µm")
    print(f"   measured Fc = {condition['Fc_N_mm'].iloc[0]:.0f} N/mm")
    for model, (center, lower, upper) in conformal_interval(measured, condition, residual_model, "Fc").items():
        print(f"   {model:16s} {center[0]:6.0f} N/mm   90% interval {lower[0]:.0f} to {upper[0]:.0f}")


if __name__ == "__main__":
    main()
    