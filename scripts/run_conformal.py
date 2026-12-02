"""Measure conformal interval coverage on unseen tools, for each baseline model."""

from pathlib import Path

import pandas as pd

from ml_machining.conformal import coverage_table, loto_intervals
from ml_machining.models import get_models

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "hmotp_features.csv"
RESULTS_DIR = REPO_ROOT / "results"


def main():
    table = pd.read_csv(FEATURES_PATH)
    rows = []
    for model_name, (model, columns) in get_models(table).items():
        print(f"Running {model_name}")
        intervals = loto_intervals(table, model, columns)
        intervals.to_csv(RESULTS_DIR / f"conformal_{model_name.replace(' ', '_').lower()}.csv", index=False)
        for row in coverage_table(intervals):
            rows.append({"model": model_name, **row})

    results = pd.DataFrame(rows).round(3)
    results.to_csv(RESULTS_DIR / "conformal_coverage.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

    