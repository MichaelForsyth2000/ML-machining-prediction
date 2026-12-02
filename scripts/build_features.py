"""Compute hand-crafted features for every HMoTP cut and save them to CSV."""

import time
from pathlib import Path

from ml_machining.data import load_index
from ml_machining.features import build_feature_table

OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "hmotp_features.csv"


def main():
    start = time.perf_counter()
    table = build_feature_table(load_index())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    elapsed = time.perf_counter() - start
    print(f"Saved {table.shape[0]} cuts x {table.shape[1]} columns to {OUT_PATH}")
    print(f"Took {elapsed:.0f} s")


if __name__ == "__main__":
    main()
    