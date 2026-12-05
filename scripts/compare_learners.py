"""Trees or a neural network? Same leave-one-material-out test, two learners.

Runs scripts/run_force_lomo.py's comparison twice: once with gradient-boosted
trees, once with a small neural network (ANN) as the machine-learning part of
both "Pure ML" and "Hybrid". Kienzle has no learning, so it is the same in both.

Needs data/processed/synthetic_forces.csv. Takes about 2-3 minutes.
Writes results/force_learners.csv.
"""

import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.force_models import LEARNERS, lomo_predictions, percent_errors

TESTS = REPO_ROOT / "data" / "processed" / "synthetic_forces.csv"


def main():
    tests = pd.read_csv(TESTS)
    tables = []
    for learner in LEARNERS:
        for force in ["Fc", "Ff"]:
            errors = percent_errors(lomo_predictions(tests, force, learner))
            tables.append(errors.reset_index().assign(learner=learner, force=force))
            print(f"done: {learner}, {force}")

    results = pd.concat(tables).melt(id_vars=["material", "learner", "force"],
                                     var_name="model", value_name="error_pct")
    results = results[~((results["model"] == "Kienzle") & (results["learner"] == "ANN"))]
    results.loc[results["model"] == "Kienzle", "learner"] = "none"
    results.to_csv(REPO_ROOT / "results" / "force_learners.csv", index=False)

    summary = results.groupby(["force", "model", "learner"])["error_pct"].agg(["mean", "median", "max"])
    print("\n% error on the held-out material (30 materials):")
    print(summary.round(1).to_string())


if __name__ == "__main__":
    main()

