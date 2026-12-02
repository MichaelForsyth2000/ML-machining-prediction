"""Plot CNN leave-one-tool-out predictions against measured wear and two baselines."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ml_machining.models import loto_predictions

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "hmotp_features.csv"
CNN_PATH = REPO_ROOT / "results" / "cnn_loto_predictions.csv"
FIG_PATH = REPO_ROOT / "figures" / "cnn_loto_predictions.png"


def main():
    baselines = loto_predictions(pd.read_csv(FEATURES_PATH))
    cnn = pd.read_csv(CNN_PATH)[["tool", "cut", "cnn"]]
    preds = baselines.merge(cnn, on=["tool", "cut"])

    tools = sorted(preds["tool"].unique())
    fig, axes = plt.subplots(1, len(tools), figsize=(14, 4), sharey=True)
    for ax, tool in zip(axes, tools):
        d = preds[preds["tool"] == tool]
        ax.plot(d["cut"], d["wear_mean"], "k-", linewidth=2, label="Measured")
        ax.plot(d["cut"], d["Cut number only"], "--", color="grey", label="Cut number only")
        ax.plot(d["cut"], d["Ridge"], linewidth=1, alpha=0.6, label="Ridge (98 features)")
        ax.plot(d["cut"], d["cnn"], linewidth=1.5, color="tab:red", label="1D CNN (raw signals)")
        ax.set_title(f"{tool} held out")
        ax.set_xlabel("Cut number")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Flank wear (µm)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150)
    print(f"Saved {FIG_PATH}")


if __name__ == "__main__":
    main()
    