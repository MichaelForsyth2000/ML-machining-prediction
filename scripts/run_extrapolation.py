"""How do the force models cope outside their training data? (Part 3, step E2)

Two experiments on the Oxley-generated data:

1. New materials: train on central materials, test on materials at
   increasing distance from them.
2. New cutting conditions: train on a central box of feeds and speeds,
   test on cuts outside it. Here the convex hull is meaningful (2D, many cuts).

Needs data/processed/jc_forces.csv (scripts/make_jc_forces.py). Takes about
30 seconds. Writes results/extrapolation_materials.csv,
results/extrapolation_conditions.csv, figures/extrapolation.png and
figures/extrapolation_hull.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from ml_machining.data import REPO_ROOT
from ml_machining.extrapolation import (
    FORCES, MODELS, condition_experiment, material_experiment,
)

TESTS = REPO_ROOT / "data" / "processed" / "jc_forces.csv"
MATERIAL_BINS = [0, 1.5, 2.5, 3.5, 10]
CONDITION_BINS = [0, 0.3, 1, 2, 5]


def main():
    tests = pd.read_csv(TESTS)
    materials = tests.drop_duplicates("material").reset_index(drop=True)

    by_material = material_experiment(tests, materials)
    by_material.to_csv(REPO_ROOT / "results" / "extrapolation_materials.csv", index=False)
    by_cut, train_cuts = condition_experiment(tests, materials)
    by_cut.to_csv(REPO_ROOT / "results" / "extrapolation_conditions.csv", index=False)

    n_test = by_material["material"].nunique()
    n_inside = by_material.drop_duplicates("material")["inside_hull"].sum()
    print(f"1. New materials: {n_test} test materials, {n_inside} inside the training hull.")
    print("Median % error per test material, by distance from the training materials:")
    by_material["distance band"] = pd.cut(by_material["distance"], MATERIAL_BINS)
    print(by_material.pivot_table(index=["force", "model"], columns="distance band",
                                  values="error_pct", aggfunc="median", observed=True)
          .round(1).to_string())

    print(f"\n2. New cutting conditions: {len(train_cuts)} training cuts, {len(by_cut)} test cuts, "
          f"{by_cut['inside_hull'].sum()} inside the hull.")
    for force in FORCES:
        columns = [f"{force}_{model}_error_pct" for model in MODELS]
        table = by_cut.groupby("inside_hull")[columns].median()
        table.columns = MODELS
        table.index = ["outside hull", "inside hull"]
        print(f"Median % error per cut, {force}:")
        print(table.round(1).to_string())

    # Figure 1: error vs distance, both experiments
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True, layout="constrained")
    for col, force in enumerate(FORCES):
        for model in MODELS:
            part = by_material[(by_material["force"] == force) & (by_material["model"] == model)]
            medians = part.groupby("distance band", observed=True)["error_pct"].median()
            centres = [interval.mid for interval in medians.index]
            axes[0, col].plot(centres, medians, marker="o", label=model)

            bands = pd.cut(by_cut["distance"], CONDITION_BINS, include_lowest=True)
            medians = by_cut.groupby(bands, observed=True)[f"{force}_{model}_error_pct"].median()
            axes[1, col].plot([i.mid for i in medians.index], medians, marker="o", label=model)
        axes[0, col].set_title(f"New materials, {force}")
        axes[0, col].set_xlabel("Distance to nearest training material (scaled)")
        axes[1, col].set_title(f"New cutting conditions, {force}")
        axes[1, col].set_xlabel("Distance to nearest training cut (scaled log feed and speed)")
    for ax in axes.flat:
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
    for ax in axes[:, 0]:
        ax.set_ylabel("Median error (%)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Error grows with distance from the training data (truth = Oxley)")
    fig.savefig(REPO_ROOT / "figures" / "extrapolation.png", dpi=150)

    # Figure 2: the training region of cutting conditions and its convex hull
    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    train_points = np.log(train_cuts[["h_mm", "vc_m_min"]].to_numpy())
    hull = ConvexHull(train_points)
    error = by_cut["Fc_Hybrid (ANN)_error_pct"]
    points = ax.scatter(by_cut["h_mm"], by_cut["vc_m_min"], c=error, cmap="magma_r",
                        vmin=0, vmax=30, s=10, label="test cuts (colour = error)")
    ax.scatter(train_cuts["h_mm"], train_cuts["vc_m_min"], c="tab:blue", s=8,
               marker="x", label="training cuts")
    loop = np.r_[hull.vertices, hull.vertices[0]]
    ax.plot(np.exp(train_points[loop, 0]), np.exp(train_points[loop, 1]), "k-", lw=1.5,
            label="convex hull of training cuts")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5], labels=["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.set_yticks([20, 50, 100, 200, 500], labels=["20", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set_xlabel("Feed (mm)")
    ax.set_ylabel("Cutting speed (m/min)")
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(points, label="Hybrid (ANN) error on Fc (%)")
    ax.set_title("Cutting conditions: inside the hull = interpolation, outside = extrapolation")
    fig.savefig(REPO_ROOT / "figures" / "extrapolation_hull.png", dpi=150)


if __name__ == "__main__":
    main()

