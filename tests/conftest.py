"""Shared test fixtures: a tiny fake HMoTP dataset with the real folder layout."""

import numpy as np
import pandas as pd
import pytest

from ml_machining.data import TOOLS

CHANNELS = ["F_x", "F_y", "F_z", "M_z", "A_x", "A_y", "A_z"]
N_CUTS = 3
N_SAMPLES = 2048


@pytest.fixture
def fake_data_dir(tmp_path):
    """Write fake wear and signal CSVs into a temporary folder and return its path."""
    rng = np.random.default_rng(0)
    for tool in TOOLS:
        wear = np.linspace(50, 150, N_CUTS)
        pd.DataFrame({"Flute1": wear - 5, "Flute2": wear + 5, "Mean": wear}).to_csv(
            tmp_path / f"ToolWear{tool}.csv", index=False
        )
        signal_dir = tmp_path / f"CuttingSignals{tool}"
        signal_dir.mkdir()
        for cut in range(1, N_CUTS + 1):
            signals = pd.DataFrame(rng.normal(size=(N_SAMPLES, len(CHANNELS))), columns=CHANNELS)
            signals.to_csv(signal_dir / f"{tool}_{cut:03d}.csv", index=False)
    return tmp_path