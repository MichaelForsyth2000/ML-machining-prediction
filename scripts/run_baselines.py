"""Compare baseline models under a random split and leave-one-tool-out."""

from pathlib import Path

import pandas as pd

from ml_machining.models import evaluate

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "hmotp_features.csv"
RESULTS_DIR = REPO_ROOT / "results"


def main():
    table = pd.read_csv(FEATURES_PATH)
    results = evaluate(table)

    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "baselines.csv", index=False)

    pd.set_option("display.width", 120)
    print("RMSE (µm) by model and validation scheme:")
    print(results.pivot(index="model", columns="split", values="rmse").round(1))

    print("\nLeave-one-tool-out RMSE (µm) for each held-out tool:")
    loto = results[results["split"] == "Leave-one-tool-out"]
    print(loto.set_index("model")[["rmse_T01", "rmse_T02", "rmse_T03"]].round(1))


if __name__ == "__main__":
    main()