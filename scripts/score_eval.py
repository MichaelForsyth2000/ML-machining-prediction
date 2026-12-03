"""Score every saved evaluation run (no API calls, free to rerun).

Writes results/eval_scores.csv (one row per model and question) and
results/eval_summary.csv (pass rates per model), and prints the summary.
"""

import json

import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.evaluation import score_answer

EVALS = REPO_ROOT / "evals"
RESULTS = REPO_ROOT / "results"


def main():
    questions = pd.read_csv(EVALS / "questions.csv", dtype=str, keep_default_na=False)
    reference = pd.read_csv(EVALS / "reference.csv")
    by_id = {q["id"]: q for q in questions.to_dict("records")}

    rows = []
    for path in sorted((EVALS / "runs").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            run = json.loads(line)
            q = by_id[run["id"]]
            checks = score_answer(q, run, reference)
            rows.append({"model": run["model"], "id": int(q["id"]),
                         "category": q["category"], **checks,
                         "passed": all(checks.values())})

    scores = pd.DataFrame(rows).sort_values(["model", "id"])
    scores.to_csv(RESULTS / "eval_scores.csv", index=False)

    # Pass rate of each check, ignoring questions where it doesn't apply
    check_cols = [c for c in scores.columns if c not in ["model", "id", "category"]]
    scores[check_cols] = scores[check_cols].astype(float)  # True/False/blank -> 1/0/NaN
    summary = scores.groupby("model")[check_cols].mean().T
    by_category = scores.pivot_table(index="category", columns="model",
                                     values="passed", aggfunc="mean")
    summary = pd.concat([summary, by_category.add_prefix("category: ", axis=0)])
    summary.to_csv(RESULTS / "eval_summary.csv")

    print((summary * 100).round(0).to_string())
    failures = scores[scores["passed"] == 0]
    print(f"\n{len(failures)} failed answers:")
    print(failures.to_string(index=False))


if __name__ == "__main__":
    main()

