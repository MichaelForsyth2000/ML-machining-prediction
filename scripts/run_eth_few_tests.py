"""How many real tests does a new material need? (Part 2, step D5)

For each real ETH material, pretend only n tests have been run (n = 3 to 80),
fit each model on those, and score it on all the other tests of that material.
Each n is repeated with 50 random draws, because which tests you happen to
pick matters a lot when n is small.

The hybrid's residual model is trained once, on the 30 synthetic materials
only. It never sees any real data except the n tests used to refit Kienzle.

Needs data/processed/eth_tests.csv (scripts/prepare_eth.py) and
data/processed/synthetic_forces.csv (scripts/make_synthetic_forces.py).
Writes results/eth_few_tests.csv and figures/eth_few_tests.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.force_models import FEW_TEST_MODELS, few_test_predictions, fit_hybrid

PROCESSED = REPO_ROOT / "data" / "processed"
N_TESTS = [3, 5, 10, 20, 40, 80]
REPEATS = 50

# Material properties measured in the ETH paper (Klippel et al. 2024):
# thermal conductivity (W/mK) and average Vickers hardness (HV10)
PROPERTIES = {
    "Ti6Al4V": {"conductivity_W_mK": 7.44, "hardness_HV": 312},
    "Ck45": {"conductivity_W_mK": 50.7, "hardness_HV": 184},
}


def draw_training_tests(tests, n, rng):
    """Pick n tests at random, with at least two different feeds (Kienzle needs two)."""
    while True:
        chosen = rng.choice(tests.index, size=n, replace=False)
        if tests.loc[chosen, "h_mm"].nunique() >= 2 and tests.loc[chosen, "vc_m_min"].nunique() >= 2:
            return chosen


def main():
    synthetic = pd.read_csv(PROCESSED / "synthetic_forces.csv")
    residual_models = {force: fit_hybrid(synthetic, force) for force in ["Fc", "Ff"]}

    eth = pd.read_csv(PROCESSED / "eth_tests.csv")
    eth = eth[eth["usable"]].rename(columns={"f_mm": "h_mm"})  # orthogonal cutting: h = feed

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
                    predictions = few_test_predictions(train, test, residual_model, force)
                    for model, predicted in predictions.items():
                        error = 100 * np.mean(np.abs(predicted - measured) / measured)
                        rows.append({"material": material, "force": force, "n_tests": n,
                                     "repeat": repeat, "model": model, "error_pct": error})

    results = pd.DataFrame(rows)
    results.to_csv(REPO_ROOT / "results" / "eth_few_tests.csv", index=False)

    medians = results.groupby(["material", "force", "model", "n_tests"])["error_pct"].median()
    print("Median % error on the untested conditions, by number of real tests used:")
    print(medians.unstack().round(1).to_string())

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for row, material in enumerate(PROPERTIES):
        for col, force in enumerate(["Fc", "Ff"]):
            ax = axes[row, col]
            for model in FEW_TEST_MODELS:
                errors = results[(results["material"] == material) & (results["force"] == force)
                                 & (results["model"] == model)].groupby("n_tests")["error_pct"]
                q25, q50, q75 = errors.quantile(0.25), errors.median(), errors.quantile(0.75)
                line, = ax.plot(q50.index, q50, marker="o", label=model)
                ax.fill_between(q50.index, q25, q75, color=line.get_color(), alpha=0.15)
                if model == "Kienzle":
                    top = 2 * q75.max()  # zoom in: very few tests can go far off the chart
            ax.set_xscale("log")
            ax.set_xticks(N_TESTS, labels=N_TESTS)
            ax.set_xticks([], minor=True)
            ax.set_ylim(0, top)
            ax.set_title(f"{material}, {force}")
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel("Error on untested conditions (%)")
            if row == 1:
                ax.set_xlabel("Number of real tests used")
    axes[0, 0].legend()
    fig.suptitle("Real ETH forces: line = median of 50 random draws, band = middle 50%")
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "figures" / "eth_few_tests.png", dpi=150)


if __name__ == "__main__":
    main()
