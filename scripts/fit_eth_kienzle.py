"""Fit the Kienzle law to the real ETH tests and plot how well it does.

One fit per material and force component (cutting force Fc, feed force Ff),
using all usable tests at every cutting speed. Saves the fitted constants to
results/eth_kienzle_fit.csv and a figure to figures/eth_kienzle_fit.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.kienzle import fit_kienzle, kienzle_force

TESTS = REPO_ROOT / "data" / "processed" / "eth_tests.csv"
FORCES = {"Fc": "Cutting force Fc", "Ff": "Feed force Ff"}


def main():
    tests = pd.read_csv(TESTS)
    tests = tests[tests["usable"]]

    rows = []
    for material, group in tests.groupby("material"):
        for force in FORCES:
            measured = group[f"{force}_N_mm"]
            k11, mc = fit_kienzle(group["f_mm"], measured)
            predicted = kienzle_force(group["f_mm"], k11, mc)
            error = (predicted - measured) / measured
            rows.append({"material": material, "force": force, "n_tests": len(group),
                         "k11_N_mm2": round(k11), "mc": round(mc, 3),
                         "mean_abs_error_pct": round(100 * error.abs().mean(), 1)})
    fits = pd.DataFrame(rows)
    fits.to_csv(REPO_ROOT / "results" / "eth_kienzle_fit.csv", index=False)
    print(fits.to_string(index=False))

    # One panel per material: measured cutting force vs feed, coloured by speed
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (material, group) in zip(axes, tests.groupby("material")):
        points = ax.scatter(group["f_mm"], group["Fc_N_mm"], c=group["vc_m_min"],
                            cmap="viridis", s=18, norm=plt.matplotlib.colors.LogNorm())
        fit = fits[(fits["material"] == material) & (fits["force"] == "Fc")].iloc[0]
        f = np.geomspace(group["f_mm"].min(), group["f_mm"].max(), 50)
        ax.plot(f, kienzle_force(f, fit["k11_N_mm2"], fit["mc"]), "k--",
                label=f"Kienzle: k11 = {fit['k11_N_mm2']} N/mm², mc = {fit['mc']}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{material} ({len(group)} tests)")
        ax.set_xlabel("Feed = uncut chip thickness h (mm)")
        ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("Cutting force Fc (N per mm width)")
    fig.colorbar(points, ax=axes, label="Cutting speed (m/min)")
    fig.suptitle("Real orthogonal cutting tests (Klippel et al. 2024) vs a single Kienzle fit")
    fig.savefig(REPO_ROOT / "figures" / "eth_kienzle_fit.png", dpi=150, bbox_inches="tight")
    print("Saved figures/eth_kienzle_fit.png")


if __name__ == "__main__":
    main()

