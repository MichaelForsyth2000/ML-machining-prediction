"""Do 90% intervals built from a handful of real tests really cover 90%? (Part 2, D5b)

Same set-up as scripts/run_eth_few_tests.py: pretend only n real tests exist
for a material, but now each model also gives a 90% conformal interval,
sized from leave-one-out errors on those n tests. We then check, on all the
other tests of that material:

- coverage:   the share of measured forces that fall inside the interval
              (should be about 90%)
- half-width: how wide the interval is, as +/- % of the prediction
              (narrower is more useful, but only if coverage holds)

A 90% interval needs at least 9 tests, so n starts at 10.
Takes about a minute. Writes results/eth_intervals.csv and
figures/eth_intervals.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.force_models import FEW_TEST_MODELS, conformal_interval, fit_hybrid

PROCESSED = REPO_ROOT / "data" / "processed"
N_TESTS = [10, 20, 40]
REPEATS = 20

# Measured in the ETH paper (Klippel et al. 2024), as in run_eth_few_tests.py
PROPERTIES = {
    "Ti6Al4V": {"conductivity_W_mK": 7.44, "hardness_HV": 312},
    "Ck45": {"conductivity_W_mK": 50.7, "hardness_HV": 184},
}


def draw_training_tests(tests, n, rng):
    """Pick n tests at random, with at least three different feeds and speeds,
    so every leave-one-out refit still has two of each."""
    while True:
        chosen = rng.choice(tests.index, size=n, replace=False)
        if tests.loc[chosen, "h_mm"].nunique() >= 3 and tests.loc[chosen, "vc_m_min"].nunique() >= 3:
            return chosen


def main():
    synthetic = pd.read_csv(PROCESSED / "synthetic_forces.csv")
    residual_models = {force: fit_hybrid(synthetic, force) for force in ["Fc", "Ff"]}

    eth = pd.read_csv(PROCESSED / "eth_tests.csv")
    eth = eth[eth["usable"]].rename(columns={"f_mm": "h_mm"})

    rng = np.random.default_rng(0)
    rows = []
    for material, props in PROPERTIES.items():
        tests = eth[eth["material"] == material].assign(**props).reset_index(drop=True)
        for n in N_TESTS:
            for repeat in range(REPEATS):
                chosen = draw_training_tests(tests, n, rng)
                train, test = tests.loc[chosen], tests.drop(index=chosen)
                for force, residual_model in residual_models.items():
                    measured = test[f"{force}_N_mm"].to_numpy()
                    intervals = conformal_interval(train, test, residual_model, force)
                    for model, (center, lower, upper) in intervals.items():
                        rows.append({
                            "material": material, "force": force, "n_tests": n,
                            "repeat": repeat, "model": model,
                            "coverage": np.mean((measured >= lower) & (measured <= upper)),
                            "half_width_pct": 100 * np.median((upper - lower) / (2 * center)),
                        })

    results = pd.DataFrame(rows)
    results.to_csv(REPO_ROOT / "results" / "eth_intervals.csv", index=False)

    summary = results.groupby(["material", "force", "model", "n_tests"])[
        ["coverage", "half_width_pct"]].mean()
    print("Average coverage (target 0.90) and half-width (+/- %), by number of real tests:")
    print(summary.unstack().round(2).to_string())

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for row, material in enumerate(PROPERTIES):
        for col, force in enumerate(["Fc", "Ff"]):
            ax = axes[row, col]
            for model in FEW_TEST_MODELS:
                part = summary.loc[(material, force, model)]
                label = f"{model} (coverage {part['coverage'].mean():.0%})"
                ax.plot(part.index, part["half_width_pct"], marker="o", label=label)
            ax.set_xscale("log")
            ax.set_xticks(N_TESTS, labels=N_TESTS)
            ax.set_xticks([], minor=True)
            ax.set_ylim(bottom=0)
            ax.set_title(f"{material}, {force}")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            if col == 0:
                ax.set_ylabel("90% interval half-width (± %)")
            if row == 1:
                ax.set_xlabel("Number of real tests used")
    fig.suptitle(f"Conformal 90% intervals on real ETH forces (mean of {REPEATS} random draws)")
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "figures" / "eth_intervals.png", dpi=150)


if __name__ == "__main__":
    main()