"""Bar chart of RMSE for each model under random split vs leave-one-tool-out."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = REPO_ROOT / "results" / "baselines.csv"
FIG_PATH = REPO_ROOT / "figures" / "headline_random_vs_loto.png"
SPLITS = ["Random 5-fold", "Leave-one-tool-out"]
MODELS = ["Cut number only", "Ridge", "Random forest"]


def main():
    results = pd.read_csv(RESULTS_PATH)
    grid = results.pivot(index="model", columns="split", values="rmse").loc[MODELS, SPLITS]

    x = np.arange(len(MODELS))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, split in enumerate(SPLITS):
        bars = ax.bar(x + (i - 0.5) * width, grid[split], width, label=split)
        ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.set_xticks(x, MODELS)
    ax.set_ylabel("RMSE (µm)")
    ax.set_ylim(0, grid.to_numpy().max() * 1.15)
    ax.set_title("Random splits flatter sensor models; an unseen tool exposes them")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150)
    print(f"Saved {FIG_PATH}")


if __name__ == "__main__":
    main()
