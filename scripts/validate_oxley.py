"""How well does Oxley's theory predict the real ETH forces? (Part 3, step E1)

Oxley's model uses only the material constants and the cutting conditions,
never the measured forces, so this is a genuine prediction. Every usable ETH
test is compared with Oxley's forecast.

Needs data/processed/eth_tests.csv (scripts/prepare_eth.py). Takes about
15 seconds. Writes results/oxley_vs_eth.csv and figures/oxley_vs_eth.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from ml_machining.data import REPO_ROOT
from ml_machining.oxley import ETH_MATERIALS, ETH_RAKE_DEG, oxley_forces

TESTS = REPO_ROOT / "data" / "processed" / "eth_tests.csv"


def main():
    tests = pd.read_csv(TESTS)
    tests = tests[tests["usable"]].reset_index(drop=True)

    predicted = [oxley_forces(ETH_MATERIALS[t.material], t.f_mm, t.vc_m_min, ETH_RAKE_DEG)
                 for t in tests.itertuples()]
    predicted = pd.DataFrame(predicted).add_suffix("_oxley")
    results = pd.concat([tests[["test", "material", "vc_m_min", "f_mm", "edge_radius_um",
                                "Fc_N_mm", "Ff_N_mm"]], predicted], axis=1)
    for force in ["Fc", "Ff"]:
        results[f"{force}_error_pct"] = 100 * (results[f"{force}_oxley"] / results[f"{force}_N_mm"] - 1)
    results.to_csv(REPO_ROOT / "results" / "oxley_vs_eth.csv", index=False)

    # Median signed error (+ means Oxley predicts too high), by feed and by speed
    results["feed"] = pd.cut(results["f_mm"], [0, 0.05, 0.1, 0.4],
                             labels=["0.01-0.05", "0.06-0.1", "0.12-0.4"])
    results["speed"] = pd.cut(results["vc_m_min"], [0, 60, 500], labels=["< 60", ">= 60"])
    errors = ["Fc_error_pct", "Ff_error_pct"]
    print("Median error of Oxley vs measured (%, + means too high), by feed (mm):")
    print(results.groupby(["material", "feed"], observed=True)[errors].median().round(0).to_string())
    print("\nBy cutting speed (m/min), feeds above 0.1 mm only:")
    thick = results[results["f_mm"] > 0.1]
    print(thick.groupby(["material", "speed"], observed=True)[errors].median().round(0).to_string())
    print(f"\nNo solution found for {results['Fc_oxley'].isna().sum()} tests.")

    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for row, material in enumerate(ETH_MATERIALS):
        part = results[results["material"] == material]
        for col, force in enumerate(["Fc", "Ff"]):
            ax = axes[row, col]
            points = ax.scatter(part[f"{force}_N_mm"], part[f"{force}_oxley"],
                                c=part["vc_m_min"], cmap="viridis", norm=LogNorm(10, 500),
                                s=12 + 60 * part["f_mm"])
            top = 1.05 * np.nanmax(part[[f"{force}_N_mm", f"{force}_oxley"]].to_numpy())
            ax.plot([0, top], [0, top], "k--", lw=1, label="perfect prediction")
            ax.set_xlim(0, top)
            ax.set_ylim(0, top)
            ax.set_title(f"{material}, {force}")
            ax.set_xlabel("Measured (N/mm)")
            ax.set_ylabel("Oxley prediction (N/mm)")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper left")
    fig.colorbar(points, ax=axes, label="Cutting speed (m/min)", shrink=0.6)
    fig.suptitle("Oxley's theory vs real ETH forces (dot size = feed)")
    fig.savefig(REPO_ROOT / "figures" / "oxley_vs_eth.png", dpi=150)


if __name__ == "__main__":
    main()

