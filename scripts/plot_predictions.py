"""Plot leave-one-tool-out predictions against measured wear for each tool."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ml_machining.models import loto_predictions

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "hmotp_features.csv"
FIG_DIR = REPO_ROOT / "figures"
MODELS = ["Cut number only", "Ridge", "Random forest"]


def main():
    preds = loto_predictions(pd.read_csv(FEATURES_PATH))
    tools = sorted(preds["tool"].unique())
    fig, axes = plt.subplots(1, len(tools), figsize=(14, 4), sharey=True)
    for ax, tool in zip(axes, tools):
        d = preds[preds["tool"] == tool]
        ax.plot(d["cut"], d["wear_mean"], "k-", linewidth=2, label="Measured")
        for name in MODELS:
            ax.plot(d["cut"], d[name], linewidth=1, label=name)
        ax.set_title(f"{tool} held out")
        ax.set_xlabel("Cut number")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Flank wear (µm)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "loto_predictions.png", dpi=150)
    print(f"Saved {FIG_DIR / 'loto_predictions.png'}")


if __name__ == "__main__":
    main()
    