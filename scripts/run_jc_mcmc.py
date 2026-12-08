"""Infer Johnson-Cook constants from the ETH forces with MCMC (Part 4, step F3).

1. Recovery check: make fake "measurements" by running Oxley itself with
   known constants plus a known edge force, add noise, and check the sampler
   finds the truth inside its 90% intervals. If it can't do this, the real
   results mean nothing.
2. The real ETH forces, for both materials, with two likelihoods:
   - "no edge":   all of Oxley's error must be explained by the constants
   - "with edge": adds the force from the rounded cutting edge (coefficient x
                  measured edge radius), which Oxley's sharp tool leaves out

Needs data/processed/eth_tests.csv and the surrogates from
scripts/train_surrogate.py, plus: python3 -m pip install -e ".[bayes]"
Takes about 3 minutes. Writes results/jc_posterior.csv,
results/jc_recovery.csv, figures/jc_corner_<material>.png and
figures/jc_posterior.png. Samples go to data/processed/ (gitignored).
"""

import corner
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.inverse import (JC_PARAMS, PRIOR_SD, calibration_tests, cutting_conditions,
                                  make_log_posterior, predict_forces, run_mcmc, summarise)
from ml_machining.oxley import ETH_MATERIALS

PROCESSED = REPO_ROOT / "data" / "processed"
TRUTH = {"A": 1.08, "B": 0.95, "n": 1.10, "C": 1.0, "m": 1.25}   # factors on tensile values
TRUE_EDGE = {"Fc": 1.0, "Ff": 2.0}                                # N/mm per um of edge radius
TRUE_NOISE = {"Fc": 0.05, "Ff": 0.08}


def recovery_check(tests):
    """Fake Ti6Al4V data from Oxley with known constants, then infer them back."""
    material = ETH_MATERIALS["Ti6Al4V"]
    truth = {p: material[p] * TRUTH[p] for p in JC_PARAMS}
    conditions = cutting_conditions(tests)
    exact = predict_forces({**material, **truth}, conditions)    # real Oxley, not the surrogate
    key = list(zip(conditions["f_mm"], conditions["vc_m_min"]))
    which = [key.index(k) for k in zip(tests["f_mm"], tests["vc_m_min"])]
    rng = np.random.default_rng(1)
    fake = tests.copy()
    for j, force in enumerate(["Fc", "Ff"]):
        noise = np.exp(TRUE_NOISE[force] * rng.standard_normal(len(tests)))
        edge = TRUE_EDGE[force] * tests["edge_radius_um"].to_numpy()
        fake[f"{force}_N_mm"] = (exact[which, j] + edge) * noise

    surrogate = joblib.load(PROCESSED / "surrogate_Ti6Al4V.joblib")
    chain = run_mcmc(make_log_posterior(surrogate, fake, with_edge=True), with_edge=True)
    table = summarise(chain, material)
    true_values = {**truth, "edge_Fc": TRUE_EDGE["Fc"], "edge_Ff": TRUE_EDGE["Ff"],
                   "sigma_Fc": TRUE_NOISE["Fc"], "sigma_Ff": TRUE_NOISE["Ff"]}
    table["truth"] = table["param"].map(true_values)
    table["inside_90"] = table["truth"].between(table["low_90"], table["high_90"])
    print("Recovery check (fake Ti6Al4V data from Oxley with known constants):")
    print(table.round(3).to_string(index=False))
    print(f"{table['inside_90'].sum()} of {len(table)} true values inside the 90% intervals\n")
    table.to_csv(REPO_ROOT / "results" / "jc_recovery.csv", index=False)


def main():
    all_tests = calibration_tests(pd.read_csv(PROCESSED / "eth_tests.csv"))
    recovery_check(all_tests[all_tests["material"] == "Ti6Al4V"])

    summaries = []
    for name, material in ETH_MATERIALS.items():
        tests = all_tests[all_tests["material"] == name]
        surrogate = joblib.load(PROCESSED / f"surrogate_{name}.joblib")
        for with_edge in [False, True]:
            model = "with edge" if with_edge else "no edge"
            chain = run_mcmc(make_log_posterior(surrogate, tests, with_edge), with_edge)
            chain.to_csv(PROCESSED / f"jc_chain_{name}_{model.replace(' ', '_')}.csv",
                         index=False)
            table = summarise(chain, material).assign(material=name, model=model)
            summaries.append(table)
            print(f"{name}, {model}: {len(tests)} tests, acceptance "
                  f"{chain.attrs['acceptance']:.2f}, chain = {chain.attrs['chain_over_tau']:.0f}"
                  " autocorrelation times (want > 50)")
            print(table.drop(columns=["material", "model"]).round(3).to_string(index=False), "\n")

            if with_edge:
                # Corner plot: every pair of parameters; orange lines at the tensile values
                columns = JC_PARAMS + ["edge_Fc", "edge_Ff"]
                values = chain[columns].to_numpy() * np.r_[[material[p] for p in JC_PARAMS], 1, 1]
                fig = corner.corner(values, labels=columns, quantiles=[0.05, 0.5, 0.95],
                                    truths=[material[p] for p in JC_PARAMS] + [None, None],
                                    truth_color="C1", show_titles=True, title_fmt=".3g")
                fig.suptitle(f"{name}: posterior (orange lines = tensile-test values)",
                             y=1.02)
                fig.savefig(REPO_ROOT / "figures" / f"jc_corner_{name}.png", dpi=110,
                            bbox_inches="tight")
                plt.close(fig)

    table = pd.concat(summaries, ignore_index=True)
    table.to_csv(REPO_ROOT / "results" / "jc_posterior.csv", index=False)

    # Prior vs posterior 90% intervals for each constant, as factors on the tensile value
    fig, axes = plt.subplots(1, len(JC_PARAMS), figsize=(15, 3.8), sharey=True,
                             layout="constrained")
    labels = []
    for k, param in enumerate(JC_PARAMS):
        ax = axes[k]
        prior = np.exp(1.645 * PRIOR_SD[param])
        rows = table[table["param"] == param].reset_index(drop=True)
        ax.errorbar(1, 0, xerr=[[1 - 1 / prior], [prior - 1]], fmt="o", color="grey", capsize=3)
        for i, r in rows.iterrows():
            centre = r["median"] / r["tensile"]
            ax.errorbar(centre, i + 1, capsize=3, fmt="o", color=f"C{i}",
                        xerr=[[centre - r["low_90"] / r["tensile"]],
                              [r["high_90"] / r["tensile"] - centre]])
        if k == 0:
            labels = ["prior"] + [f"{r.material}, {r.model}" for r in rows.itertuples()]
        ax.axvline(1, color="k", lw=0.5)
        ax.set_title(param)
        ax.set_xlabel("factor on tensile/literature value")
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    fig.suptitle("Johnson-Cook constants: prior vs posterior (median and 90% interval)")
    fig.savefig(REPO_ROOT / "figures" / "jc_posterior.png", dpi=150)


if __name__ == "__main__":
    main()
