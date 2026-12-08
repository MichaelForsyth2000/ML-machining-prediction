"""Do the inferred constants predict tests they never saw? (Part 4, step F4a)

The cutting conditions (feed/speed pairs) are split into 4 groups. Each
group in turn is held out: the MCMC is run on the other three, and the
held-out tests are predicted with 90% posterior predictive intervals. If the
uncertainty is honest, about 90% of the held-out measurements fall inside.
Whole conditions are held out (not single tests), so repeats of the same
feed and speed can't leak into training.

Compared with Part 3's starting point: Oxley with the tensile-test
constants and no edge force.

Needs the surrogates (train_surrogate.py). Takes about 4-5 minutes.
Writes results/jc_validation.csv and figures/jc_validation.png.
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ml_machining.data import REPO_ROOT
from ml_machining.inverse import (FORCES, JC_PARAMS, calibration_tests, cutting_conditions,
                                  make_log_posterior, posterior_predict, run_mcmc,
                                  surrogate_forces)
from ml_machining.oxley import ETH_MATERIALS

PROCESSED = REPO_ROOT / "data" / "processed"


def main():
    all_tests = calibration_tests(pd.read_csv(PROCESSED / "eth_tests.csv"))
    rows = []
    for name in ETH_MATERIALS:
        tests = all_tests[all_tests["material"] == name].reset_index(drop=True)
        surrogate = joblib.load(PROCESSED / f"surrogate_{name}.joblib")
        group = tests.groupby(["f_mm", "vc_m_min"]).ngroup()          # one id per condition
        for fold, (train, test) in enumerate(GroupKFold(4).split(tests, groups=group)):
            train_tests, held_out = tests.iloc[train], tests.iloc[test]
            print(f"{name}, fold {fold + 1}/4: {len(held_out)} held-out tests", flush=True)

            # Part 3 baseline: tensile constants, sharp tool
            baseline = surrogate_forces(surrogate, np.ones((1, len(JC_PARAMS))),
                                        cutting_conditions(held_out))[0]
            key = list(zip(*cutting_conditions(held_out)[["f_mm", "vc_m_min"]].to_numpy().T))
            baseline = baseline[[key.index(k) for k in zip(held_out["f_mm"],
                                                           held_out["vc_m_min"])]]
            for j, force in enumerate(FORCES):
                rows += [{"material": name, "model": "tensile constants", "force": force,
                          "test": t, "measured": m, "predicted": p, "low_90": np.nan,
                          "high_90": np.nan}
                         for t, m, p in zip(held_out["test"], held_out[f"{force}_N_mm"],
                                            baseline[:, j])]

            for with_edge in [False, True]:
                model = "with edge" if with_edge else "no edge"
                chain = run_mcmc(make_log_posterior(surrogate, train_tests, with_edge),
                                 with_edge, n_steps=8000, burn_in=3000)
                draws = posterior_predict(surrogate, chain, held_out)
                low, mid, high = np.percentile(draws, [5, 50, 95], axis=0)
                for j, force in enumerate(FORCES):
                    rows += [{"material": name, "model": model, "force": force, "test": t,
                              "measured": m, "predicted": p, "low_90": lo, "high_90": hi}
                             for t, m, p, lo, hi in zip(held_out["test"],
                                                        held_out[f"{force}_N_mm"], mid[:, j],
                                                        low[:, j], high[:, j])]

    results = pd.DataFrame(rows)
    results["error_pct"] = 100 * (results["predicted"] / results["measured"] - 1)
    results["inside_90"] = results["measured"].between(results["low_90"], results["high_90"])
    results["width_pct"] = 100 * (results["high_90"] - results["low_90"]) / results["predicted"]
    results.to_csv(REPO_ROOT / "results" / "jc_validation.csv", index=False)

    summary = results.groupby(["material", "force", "model"], sort=False).agg(
        median_abs_error_pct=("error_pct", lambda e: np.median(np.abs(e))),
        median_signed_error_pct=("error_pct", "median"),
        coverage_90=("inside_90", "mean"),
        median_width_pct=("width_pct", "median"))
    summary.loc[summary.index.get_level_values("model") == "tensile constants",
                ["coverage_90", "median_width_pct"]] = np.nan
    print("\nHeld-out tests (whole conditions held out, 4 folds):")
    print(summary.round(2).to_string())

    # Measured vs predicted, with-edge model with 90% intervals; grey = tensile baseline
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for i, name in enumerate(ETH_MATERIALS):
        for j, force in enumerate(FORCES):
            ax = axes[i, j]
            part = results[(results["material"] == name) & (results["force"] == force)]
            base = part[part["model"] == "tensile constants"]
            edge = part[part["model"] == "with edge"]
            ax.scatter(base["measured"], base["predicted"], s=12, color="grey",
                       label="tensile constants, sharp tool")
            ax.errorbar(edge["measured"], edge["predicted"], fmt="o", ms=4, color="C0",
                        yerr=[edge["predicted"] - edge["low_90"],
                              edge["high_90"] - edge["predicted"]],
                        elinewidth=0.8, label="posterior, with edge (90% interval)")
            top = 1.05 * part[["measured", "high_90", "predicted"]].max().max()
            ax.plot([0, top], [0, top], "k--", lw=1)
            ax.set_xlim(0, top)
            ax.set_ylim(0, top)
            cover = edge["inside_90"].mean()
            ax.set_title(f"{name}, {force}: {100 * cover:.0f}% inside the 90% intervals")
            ax.set_xlabel("Measured (N/mm)")
            ax.set_ylabel("Predicted (N/mm)")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Held-out ETH tests: predictions from conditions the MCMC never saw")
    fig.savefig(REPO_ROOT / "figures" / "jc_validation.png", dpi=150)


if __name__ == "__main__":
    main()
