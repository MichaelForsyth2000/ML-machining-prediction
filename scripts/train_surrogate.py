"""Train and check a fast surrogate of Oxley's theory (Part 4, step F2).

For each ETH material: run Oxley on 4,000 Latin-hypercube points spanning
the Johnson-Cook constants (as factors on the tensile values) and the
calibration feeds and speeds, train a small neural network on 80% of them,
and measure its error on the other 20%.

Needs data/processed/eth_tests.csv. Takes about 5 minutes (almost all of it
running Oxley). Writes data/processed/surrogate_<material>.joblib and
oxley_runs_<material>.csv (both gitignored), results/surrogate_check.csv and
figures/surrogate_check.png.
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.inverse import (FORCES, JC_PARAMS, calibration_tests, condition_box,
                                  cutting_conditions, fit_surrogate, run_design,
                                  sample_design, surrogate_forces,
                                  surrogate_predict, sweep)
from ml_machining.oxley import ETH_MATERIALS

PROCESSED = REPO_ROOT / "data" / "processed"
N_RUNS = 4000


def main():
    tests = calibration_tests(pd.read_csv(PROCESSED / "eth_tests.csv"))
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), layout="constrained")

    for i, (name, material) in enumerate(ETH_MATERIALS.items()):
        conditions = cutting_conditions(tests[tests["material"] == name])
        box = condition_box(conditions)
        print(f"{name}: running Oxley {N_RUNS} times...", flush=True)
        runs = run_design(material, sample_design(box, N_RUNS, seed=i))
        runs.to_csv(PROCESSED / f"oxley_runs_{name}.csv", index=False)
        print(f"  {len(runs)} runs with a solution ({N_RUNS - len(runs)} dropped)")

        # Train on 80%, check on the 20% the network never saw
        test_mask = np.random.default_rng(0).random(len(runs)) < 0.2
        surrogate = fit_surrogate(runs[~test_mask])
        held_out = runs[test_mask]
        predicted = surrogate_predict(surrogate, held_out[JC_PARAMS].to_numpy(),
                                      held_out["f_mm"], held_out["vc_m_min"])
        error_pct = 100 * (predicted / held_out[FORCES].to_numpy() - 1)
        for j, force in enumerate(FORCES):
            e = np.abs(error_pct[:, j])
            rows.append({"material": name, "force": force, "n_train": int((~test_mask).sum()),
                         "n_test": len(held_out), "median_abs_pct": np.median(e),
                         "p95_abs_pct": np.percentile(e, 95), "max_abs_pct": e.max()})
            ax = axes[i, j]
            ax.scatter(held_out[force], predicted[:, j], s=5, alpha=0.5)
            top = 1.05 * held_out[force].max()
            ax.plot([0, top], [0, top], "k--", lw=1)
            ax.set_title(f"{name}, {force}: median error {np.median(e):.2f}%")
            ax.set_xlabel("Oxley (N/mm)")
            ax.set_ylabel("Surrogate (N/mm)")
        joblib.dump(surrogate, PROCESSED / f"surrogate_{name}.joblib")

        # Smoothness: sweep m at a middle condition, Oxley vs surrogate
        middle = conditions.iloc[[len(conditions) // 2]]
        factors = np.linspace(0.4, 2.0, 41)
        oxley = sweep(material, middle, "m", factors)[:, 0, 0]
        grid = np.ones((len(factors), len(JC_PARAMS)))
        grid[:, JC_PARAMS.index("m")] = factors
        smooth = surrogate_forces(surrogate, grid, middle)[:, 0, 0]
        ax = axes[i, 2]
        ax.plot(factors, oxley, "o-", ms=3, label="Oxley")
        ax.plot(factors, smooth, lw=2, label="surrogate")
        c = middle.iloc[0]
        ax.set_title(f"{name}: Fc vs m (f = {c.f_mm} mm, vc = {c.vc_m_min:.0f} m/min)")
        ax.set_xlabel("m / literature value")
        ax.set_ylabel("Fc (N/mm)")
        ax.legend()

    table = pd.DataFrame(rows)
    table.to_csv(REPO_ROOT / "results" / "surrogate_check.csv", index=False)
    fig.suptitle("Surrogate vs Oxley on held-out runs (left, middle) and smoothness (right)")
    fig.savefig(REPO_ROOT / "figures" / "surrogate_check.png", dpi=150)
    print("\nSurrogate error on held-out Oxley runs (%):")
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
