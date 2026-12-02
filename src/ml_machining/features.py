"""Hand-crafted features summarising each cut's signals."""

import numpy as np
import pandas as pd
from scipy import signal, stats

from ml_machining.data import DATA_DIR, load_cut

# Frequency bands in cycles per sample (0.5 is the Nyquist limit).
BANDS = [(0.0, 0.05), (0.05, 0.1), (0.1, 0.25), (0.25, 0.5)]


def time_features(x):
    """Summary statistics for one signal channel."""
    x = np.asarray(x, dtype=float)
    rms = np.sqrt(np.mean(x**2))
    peak = np.max(np.abs(x))
    return {
        "mean": x.mean(),
        "std": x.std(),
        "rms": rms,
        "peak": peak,
        "p2p": x.max() - x.min(),
        "crest": peak / rms,
        "skew": stats.skew(x),
        "kurtosis": stats.kurtosis(x),
    }


def freq_features(x):
    """Spectral summary of one channel, with frequency in cycles per sample."""
    x = np.asarray(x, dtype=float)
    freqs, psd = signal.welch(x - x.mean(), fs=1.0, nperseg=1024)
    total = psd.sum()
    features = {
        "centroid": np.sum(freqs * psd) / total,
        "dominant_freq": freqs[np.argmax(psd)],
    }
    for i, (low, high) in enumerate(BANDS, start=1):
        in_band = (freqs >= low) & (freqs < high)
        features[f"band{i}"] = psd[in_band].sum() / total
    return features


def cut_features(signals):
    """Time and frequency features for every channel of one cut, as one flat dict."""
    features = {}
    for channel in signals.columns:
        both = {**time_features(signals[channel]), **freq_features(signals[channel])}
        for name, value in both.items():
            features[f"{channel}_{name}"] = value
    return features


def build_feature_table(index, data_dir=DATA_DIR):
    """One row per cut: tool, cut, wear and all features."""
    rows = []
    for row in index.itertuples(index=False):
        signals = load_cut(row.tool, row.cut, data_dir)
        features = cut_features(signals)
        rows.append({"tool": row.tool, "cut": row.cut, "wear_mean": row.wear_mean, **features})
    return pd.DataFrame(rows)