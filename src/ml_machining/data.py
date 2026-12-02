"""Load the HMoTP high-speed milling dataset."""

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "raw" / "HMoTP 2024"

TOOLS = ["T01", "T02", "T03"]


def load_wear(tool, data_dir=DATA_DIR):
    """Return the measured flank wear for one tool, one row per cut."""
    wear = pd.read_csv(Path(data_dir) / f"ToolWear{tool}.csv")
    wear.columns = ["flute1", "flute2", "wear_mean"]
    wear.index = pd.RangeIndex(1, len(wear) + 1, name="cut")
    return wear

def load_cut(tool, cut, data_dir=DATA_DIR):
    """Return the 7 signal channels (forces, moment, vibration) for one cut."""
    path = Path(data_dir) / f"CuttingSignals{tool}" / f"{tool}_{cut:03d}.csv"
    return pd.read_csv(path)

def load_index(data_dir=DATA_DIR):
    """Return one row per cut for all tools: tool, cut and mean wear."""
    frames = []
    for tool in TOOLS:
        wear = load_wear(tool, data_dir).reset_index()
        wear["tool"] = tool
        frames.append(wear[["tool", "cut", "wear_mean"]])
    return pd.concat(frames, ignore_index=True)