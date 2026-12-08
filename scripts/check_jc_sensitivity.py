"""Which Johnson-Cook constants can the ETH forces pin down? (Part 4, step F1)

For each material, every JC constant is scaled from 0.8x to 1.2x of the
tensile-test value, one at a time, and Oxley's forces are recomputed at
every cutting condition used for calibration. The results show which
constants move the forces, and which pairs move them the same way (and so
cannot be separated).

Needs data/processed/eth_tests.csv (scripts/prepare_eth.py). Takes about
1-2 minutes. Writes results/jc_sensitivity.csv and figures/jc_sensitivity.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.inverse import (FORCES, JC_PARAMS, calibration_tests, cutting_conditions,
                                  elasticity, identifiability, sweep)
from ml_machining.oxley import ETH_MATERIALS

TESTS = REPO_ROOT / "data" / "processed" / "eth_tests.csv"
FACTORS = np.linspace(0.8, 1.2, 9)


def main():
    tests = calibration_tests(pd.read_csv(TESTS))
    print("Calibration tests (feed > 0.1 mm; Ck45 also >= 60 m/min):")
    print(tests.groupby("material").size().to_string(), "\n")

    rows = []
    fig, axes = plt.subplots(2, len(JC_PARAMS), figsize=(15, 6.5), sharey="row",
                             layout="constrained")
    for i, (name, material) in enumerate(ETH_MATERIALS.items()):
        conditions = cutting_conditions(tests[tests["material"] == name])
        print(f"{name}: {len(conditions)} distinct feed/speed conditions")
        jacobian = []
        for k, param in enumerate(JC_PARAMS):
            forces = sweep(material, conditions, param, FACTORS)
            slopes = elasticity(FACTORS, forces)            # (n_conditions, 2)
            jacobian.append(slopes.ravel())
            for c, (s_fc, s_ff) in zip(conditions.itertuples(), slopes):
                rows.append({"material": name, "param": param, "f_mm": c.f_mm,
                             "vc_m_min": c.vc_m_min, "Fc": s_fc, "Ff": s_ff})

            # Force relative to the tensile-test constants, median over conditions
            relative = forces / forces[len(FACTORS) // 2]
            ax = axes[i, k]
            for j, (force, colour) in enumerate(zip(FORCES, ["C0", "C1"])):
                ax.plot(FACTORS, relative[:, :, j], color=colour, alpha=0.15, lw=0.8)
                ax.plot(FACTORS, np.nanmedian(relative[:, :, j], axis=1), color=colour,
                        lw=2.5, label=force)
            ax.axhline(1, color="k", lw=0.5)
            ax.set_title(f"{name}: {param}")
            ax.set_xlabel(f"{param} / tensile-test value")
        axes[i, 0].set_ylabel("Force / force at tensile values")
    axes[0, 0].legend()
    fig.suptitle("How each Johnson-Cook constant moves Oxley's forces "
                 "(thin: each condition, thick: median)")

    table = pd.DataFrame(rows)
    table.to_csv(REPO_ROOT / "results" / "jc_sensitivity.csv", index=False)
    fig.savefig(REPO_ROOT / "figures" / "jc_sensitivity.png", dpi=150)

    print("\nMedian elasticity (% force change per % change in the constant):")
    print(table.groupby(["material", "param"], sort=False)[FORCES].median()
          .unstack("material").round(2).to_string())

    for name in ETH_MATERIALS:
        part = table[table["material"] == name]
        jacobian = np.column_stack([part.loc[part["param"] == p, FORCES].to_numpy().ravel()
                                    for p in JC_PARAMS])
        singular, corr = identifiability(jacobian)
        print(f"\n{name}: singular values {np.round(singular, 2)} "
              f"(ratio largest/smallest {singular[0] / singular[-1]:.0f})")
        print("Correlation between estimates (near +-1 = cannot be told apart):")
        print(pd.DataFrame(corr, index=JC_PARAMS, columns=JC_PARAMS).round(2).to_string())


if __name__ == "__main__":
    main()
