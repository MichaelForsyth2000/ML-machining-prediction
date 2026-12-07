"""A 2D picture of the material space (Part 3).

Shows the training and test materials by their two strength constants, A and
B, with the convex hull of the training materials, test materials coloured by
the Hybrid (trees) error on Fc. In these two dimensions the hull looks
sensible, but the same materials are judged against all 8 properties, where
almost every test material is outside the hull.

Needs data/processed/jc_forces.csv and results/extrapolation_materials.csv
(scripts/run_extrapolation.py). Writes figures/extrapolation_material_space.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from ml_machining.data import REPO_ROOT
from ml_machining.extrapolation import in_convex_hull, split_materials


def main():
    tests = pd.read_csv(REPO_ROOT / "data" / "processed" / "jc_forces.csv")
    materials = tests.drop_duplicates("material").reset_index(drop=True)
    train_m, test_m = split_materials(materials)
    errors = pd.read_csv(REPO_ROOT / "results" / "extrapolation_materials.csv")
    errors = errors[(errors["force"] == "Fc") & (errors["model"] == "Hybrid (trees)")]
    test_m = test_m.merge(errors[["material", "error_pct", "inside_hull"]], on="material")

    train_ab = np.log(train_m[["A", "B"]].to_numpy())
    test_ab = np.log(test_m[["A", "B"]].to_numpy())
    inside_2d = in_convex_hull(test_ab, train_ab)
    print(f"Test materials inside the training hull: {inside_2d.sum()} of {len(test_m)} "
          f"using A and B only, {test_m['inside_hull'].sum()} using all 8 properties.")

    fig, ax = plt.subplots(figsize=(7, 5.5), layout="constrained")
    hull = ConvexHull(train_ab)
    loop = np.r_[hull.vertices, hull.vertices[0]]
    ax.plot(np.exp(train_ab[loop, 0]), np.exp(train_ab[loop, 1]), "k-", lw=1.5,
            label="convex hull of training materials (A, B)")
    ax.scatter(train_m["A"], train_m["B"], marker="x", c="tab:blue", label="training materials")
    points = ax.scatter(test_m["A"], test_m["B"], c=test_m["error_pct"], cmap="magma_r",
                        vmin=0, vmax=40, s=40, edgecolor="grey", label="test materials")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [200, 500, 1000, 2000]
    ax.set_xticks(ticks, labels=ticks)
    ax.set_yticks(ticks, labels=ticks)
    ax.minorticks_off()
    ax.set_xlabel("Johnson-Cook A, yield strength (MPa)")
    ax.set_ylabel("Johnson-Cook B, hardening (MPa)")
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(points, label="Hybrid (trees) error on Fc (%)")
    ax.set_title(f"Inside the hull in 2D: {inside_2d.sum()} of {len(test_m)} test materials. "
                 f"In all 8D: {test_m['inside_hull'].sum()}", fontsize=10)
    fig.savefig(REPO_ROOT / "figures" / "extrapolation_material_space.png", dpi=150)


if __name__ == "__main__":
    main()
