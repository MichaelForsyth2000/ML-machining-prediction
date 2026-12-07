"""Do 90% intervals warn you when a model extrapolates? (Part 3, step E3)

For the best model in each experiment (Hybrid (trees) for new materials,
Hybrid (ANN) for new cutting conditions), 90% intervals are calibrated three
ways (see extrapolation.py) and checked on the extrapolation test sets:

- coverage:   share of test cuts whose true (Oxley) force falls inside the
              interval. Should stay near 90% at every distance.
- half-width: interval size as +/- % of the prediction.

Needs data/processed/jc_forces.csv. Takes about 30 seconds.
Writes results/extrapolation_intervals.csv and figures/extrapolation_intervals.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.extrapolation import CALIBRATIONS, interval_experiment

TESTS = REPO_ROOT / "data" / "processed" / "jc_forces.csv"
BINS = {"materials": [0, 1.5, 2.5, 3.5, 10], "conditions": [0, 0.3, 1, 2, 5]}
TITLES = {"materials": "New materials (Hybrid, trees)",
          "conditions": "New cutting conditions (Hybrid, ANN)"}


def main():
    tests = pd.read_csv(TESTS)
    materials = tests.drop_duplicates("material").reset_index(drop=True)
    results = interval_experiment(tests, materials)
    results.to_csv(REPO_ROOT / "results" / "extrapolation_intervals.csv", index=False)

    summaries = {}
    for experiment, bins in BINS.items():
        part = results[results["experiment"] == experiment].copy()
        part["distance band"] = pd.cut(part["distance"], bins, include_lowest=True)
        summary = part.groupby(["force", "calibration", "distance band"], observed=True).agg(
            coverage=("covered", "mean"), half_width_pct=("half_width_pct", "median"))
        summaries[experiment] = summary
        print(f"\n{TITLES[experiment]}: coverage (target 0.90) and median half-width (± %)")
        print(summary.unstack("calibration").round(2).to_string())

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for col, (experiment, summary) in enumerate(summaries.items()):
        for calibration in CALIBRATIONS:
            for force, style in [("Fc", "-"), ("Ff", "--")]:
                s = summary.loc[(force, calibration)]
                x = [interval.mid for interval in s.index]
                label = f"{calibration}, {force}"
                axes[0, col].plot(x, s["coverage"], style, marker="o", label=label,
                                  color=f"C{CALIBRATIONS.index(calibration)}")
                axes[1, col].plot(x, s["half_width_pct"], style, marker="o", label=label,
                                  color=f"C{CALIBRATIONS.index(calibration)}")
        axes[0, col].axhline(0.9, color="k", lw=1, ls=":")
        axes[0, col].set_ylim(0, 1.02)
        axes[0, col].set_title(TITLES[experiment])
        axes[0, col].set_ylabel("Coverage (target 90%)")
        axes[1, col].set_ylabel("Median half-width (± %)")
        axes[1, col].set_xlabel("Distance from training data (scaled)")
        for ax in axes[:, col]:
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, ncol=3, loc="lower left")
    fig.suptitle("90% intervals out of distribution: fixed widths become overconfident")
    fig.savefig(REPO_ROOT / "figures" / "extrapolation_intervals.png", dpi=150)


if __name__ == "__main__":
    main()
