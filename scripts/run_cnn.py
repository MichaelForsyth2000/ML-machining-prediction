"""Leave-one-tool-out evaluation of the 1D CNN on raw signals."""

from pathlib import Path

import numpy as np
import pandas as pd

from ml_machining.cnn import predict_cnn, standardise, train_cnn

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"


def main():
    signals = np.load(PROCESSED / "hmotp_signals.npy")
    index = pd.read_csv(PROCESSED / "hmotp_index.csv")
    wear = index["wear_mean"].to_numpy()

    preds = index.copy()
    preds["cnn"] = np.nan
    for tool in sorted(index["tool"].unique()):
        test = (index["tool"] == tool).to_numpy()
        print(f"Held-out tool {tool}: training on the other two")
        train_x, test_x = standardise(signals[~test], signals[test])
        model = train_cnn(train_x, wear[~test])
        preds.loc[test, "cnn"] = predict_cnn(model, test_x)
        error = preds.loc[test, "cnn"] - preds.loc[test, "wear_mean"]
        print(f"  {tool} RMSE: {np.sqrt(np.mean(error**2)):.1f} µm")

    rmse = np.sqrt(np.mean((preds["cnn"] - preds["wear_mean"]) ** 2))
    print(f"CNN leave-one-tool-out RMSE: {rmse:.1f} µm")
    preds.to_csv(RESULTS_DIR / "cnn_loto_predictions.csv", index=False)


if __name__ == "__main__":
    main()
    