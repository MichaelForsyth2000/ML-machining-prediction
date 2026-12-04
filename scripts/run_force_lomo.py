"""Leave-one-material-out comparison of Kienzle, pure ML and the hybrid model.

Uses the synthetic data (30 materials). Saves per-material errors to
results/force_lomo.csv and a figure to figures/force_lomo.png. Takes about a minute.
"""

import matplotlib.pyplot as plt
import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.force_models import MODELS, lomo_predictions, percent_errors

DATA = REPO_ROOT / "data" / "processed" / "synthetic_forces.csv"


def main():
    tests = pd.read_csv(DATA)
    tables = []
    for force in ["Fc", "Ff"]:
        errors = percent_errors(lomo_predictions(tests, force))
        tables.append(errors.assign(force=force).reset_index())
        print(f"\n{force}: mean absolute % error on the held-out material")
        print(errors.describe().loc[["mean", "50%", "max"]].round(1).to_string())

    results = pd.concat(tables)
    results.to_csv(REPO_ROOT / "results" / "force_lomo.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, force in zip(axes, ["Fc", "Ff"]):
        data = results[results["force"] == force]
        ax.boxplot([data[m] for m in MODELS], tick_labels=MODELS)
        ax.set_title({"Fc": "Cutting force Fc", "Ff": "Feed force Ff"}[force])
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Error on the unseen material (%)")
    fig.suptitle("Leave-one-material-out, 30 synthetic materials: each box is 30 held-out materials")
    fig.savefig(REPO_ROOT / "figures" / "force_lomo.png", dpi=150, bbox_inches="tight")
    print("\nSaved results/force_lomo.csv and figures/force_lomo.png")


if __name__ == "__main__":
    main()

