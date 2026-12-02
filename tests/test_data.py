"""Tests for the data loaders, run on the fake dataset."""

from ml_machining.data import load_cut, load_index, load_wear


def test_load_wear_columns_and_index(fake_data_dir):
    wear = load_wear("T01", fake_data_dir)
    assert list(wear.columns) == ["flute1", "flute2", "wear_mean"]
    assert wear.index[0] == 1
    assert wear.index.name == "cut"


def test_load_cut_has_seven_channels(fake_data_dir):
    signals = load_cut("T02", 3, fake_data_dir)
    assert signals.shape == (2048, 7)


def test_load_index_one_row_per_cut(fake_data_dir):
    index = load_index(fake_data_dir)
    assert len(index) == 3 * 3
    assert list(index.columns) == ["tool", "cut", "wear_mean"]
    assert set(index["tool"]) == {"T01", "T02", "T03"}
    