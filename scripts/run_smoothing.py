"""Compare leave-one-tool-out RMSE before and after monotonic smoothing."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import root_mean_squared_error

from ml_machining.models import loto_predictions, smooth_by_tool

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "hmotp_features.csv"
RESULTS_DIR = REPO_ROOT / "results"
MODELS = ["Cut number only", "Ridge", "Random forest"]


def main():
    preds = loto_predictions(pd.read_csv(FEATURES_PATH))
    rows = []
    for name in MODELS:
        smoothed = smooth_by_tool(preds, name)
        rows.append({
            "model": name,
            "rmse_raw": root_mean_squared_error(preds["wear_mean"], preds[name]),
            "rmse_smoothed": root_mean_squared_error(preds["wear_mean"], smoothed),
        })
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "smoothing.csv", index=False)
    print("Leave-one-tool-out RMSE (µm), raw vs smoothed:")
    print(results.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
    