"""Plot an overview of the HMoTP data: wear curves and one cut's raw signals."""

from pathlib import Path

import matplotlib.pyplot as plt

from ml_machining.data import load_cut, load_index

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"


def plot_wear_curves(index):
    """Mean flank wear against cut number, one line per tool."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for tool, group in index.groupby("tool"):
        ax.plot(group["cut"], group["wear_mean"], marker="o", markersize=3, label=tool)
    ax.set_xlabel("Cut number")
    ax.set_ylabel("Mean flank wear (µm)")
    ax.set_title("HMoTP tool wear progression")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cut_signals(signals, title):
    """One stacked subplot per signal channel."""
    fig, axes = plt.subplots(len(signals.columns), 1, sharex=True, figsize=(8, 10))
    for ax, column in zip(axes, signals.columns):
        ax.plot(signals[column], linewidth=0.5)
        ax.set_ylabel(column)
    axes[0].set_title(title)
    axes[-1].set_xlabel("Sample number")
    fig.tight_layout()
    return fig

def plot_fresh_vs_worn(tool, channel, fresh_cut=5, worn_cut=95, n_samples=500):
    """Overlay the first few hundred samples of an early and a late cut."""
    fig, ax = plt.subplots(figsize=(8, 3))
    for cut in (fresh_cut, worn_cut):
        signal = load_cut(tool, cut)[channel].iloc[:n_samples]
        ax.plot(signal.to_numpy(), linewidth=0.8, label=f"cut {cut}")
    ax.set_xlabel("Sample number")
    ax.set_ylabel(channel)
    ax.set_title(f"Tool {tool}, {channel}: fresh vs worn")
    ax.legend()
    fig.tight_layout()
    return fig

def main():
    FIG_DIR.mkdir(exist_ok=True)

    fig = plot_wear_curves(load_index())
    fig.savefig(FIG_DIR / "wear_curves.png", dpi=150)

    fig = plot_cut_signals(load_cut("T01", 50), "Tool T01, cut 50: raw signals")
    fig.savefig(FIG_DIR / "signals_T01_cut050.png", dpi=150)

    for channel in ["F_x", "A_y"]:
        fig = plot_fresh_vs_worn("T01", channel)
        fig.savefig(FIG_DIR / f"fresh_vs_worn_T01_{channel}.png", dpi=150)
        
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
