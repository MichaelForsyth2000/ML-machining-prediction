"""Plot Ridge's 90% conformal intervals on each held-out tool, for both calibrations."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
INTERVALS_PATH = REPO_ROOT / "results" / "conformal_ridge.csv"
FIG_PATH = REPO_ROOT / "figures" / "conformal_ridge.png"
STYLES = {"random": ("tab:orange", "Calibrated on random split"),
          "tool": ("tab:blue", "Calibrated on unseen tool")}


def main():
    intervals = pd.read_csv(INTERVALS_PATH)
    tools = sorted(intervals["tool"].unique())
    fig, axes = plt.subplots(1, len(tools), figsize=(14, 4), sharey=True)
    for ax, tool in zip(axes, tools):
        d = intervals[intervals["tool"] == tool]
        for name in ["tool", "random"]:
            color, label = STYLES[name]
            inside = d["wear_mean"].between(d[f"lower_{name}"], d[f"upper_{name}"]).mean()
            ax.fill_between(d["cut"], d[f"lower_{name}"], d[f"upper_{name}"],
                            color=color, alpha=0.25, label=f"{label} ({inside:.0%} covered)")
        ax.plot(d["cut"], d["pred"], color="tab:blue", linewidth=1, label="Ridge prediction")
        ax.plot(d["cut"], d["wear_mean"], "k-", linewidth=2, label="Measured")
        ax.set_title(f"{tool} held out")
        ax.set_xlabel("Cut number")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("Flank wear (µm)")
    fig.suptitle("90% conformal intervals: only tool-based calibration keeps its promise")
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150)
    print(f"Saved {FIG_PATH}")


if __name__ == "__main__":
    main()

    