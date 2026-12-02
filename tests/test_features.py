"""Tests for feature extraction, using signals with known answers."""

import numpy as np
import pandas as pd
import pytest

from ml_machining.data import load_index
from ml_machining.features import build_feature_table, cut_features, freq_features, time_features

FREQ = 0.125  # cycles per sample: one cycle every 8 samples
SINE = np.sin(2 * np.pi * FREQ * np.arange(2048))


def test_time_features_of_sine():
    f = time_features(SINE)
    assert f["mean"] == pytest.approx(0, abs=1e-9)
    assert f["rms"] == pytest.approx(1 / np.sqrt(2))
    assert f["peak"] == pytest.approx(1)
    assert f["crest"] == pytest.approx(np.sqrt(2))


def test_freq_features_of_sine():
    f = freq_features(SINE)
    assert f["dominant_freq"] == pytest.approx(FREQ)
    assert f["band3"] > 0.99  # 0.125 lies in band 3 (0.1 to 0.25)
    bands = [f[f"band{i}"] for i in range(1, 5)]
    assert sum(bands) == pytest.approx(1, abs=1e-6)


def test_cut_features_gives_14_per_channel():
    signals = pd.DataFrame({"F_x": SINE, "A_y": SINE})
    features = cut_features(signals)
    assert len(features) == 2 * 14
    assert "F_x_rms" in features


def test_build_feature_table_shape(fake_data_dir):
    table = build_feature_table(load_index(fake_data_dir), fake_data_dir)
    assert table.shape == (9, 3 + 7 * 14)
    