"""Tests for the monotonic smoothing used on wear predictions."""

import numpy as np

from ml_machining.models import smooth_monotonic


def test_smoothed_wear_never_decreases():
    rng = np.random.default_rng(0)
    noisy = np.linspace(0, 100, 50) + rng.normal(0, 10, 50)
    smoothed = smooth_monotonic(noisy)
    assert len(smoothed) == len(noisy)
    assert np.all(np.diff(smoothed) >= 0)


def test_single_spike_is_removed():
    pred = np.array([1, 1, 1, 10, 1, 1, 1], dtype=float)
    assert np.allclose(smooth_monotonic(pred), 1)
    