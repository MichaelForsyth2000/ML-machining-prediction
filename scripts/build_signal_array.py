"""Save every cut's raw signals as one float32 array, for fast CNN training."""

from pathlib import Path

import numpy as np

from ml_machining.data import load_cut, load_index

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "processed"
N_SAMPLES = 32000  # each file has 32,001 rows; keep a round number


def main():
    index = load_index()
    signals = np.empty((len(index), 7, N_SAMPLES), dtype=np.float32)
    for i, row in enumerate(index.itertuples(index=False)):
        cut = load_cut(row.tool, row.cut)
        signals[i] = cut.to_numpy(dtype=np.float32)[:N_SAMPLES].T
        if row.cut % 25 == 0:
            print(f"Loaded {row.tool} cut {row.cut}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "hmotp_signals.npy", signals)
    index.to_csv(OUT_DIR / "hmotp_index.csv", index=False)
    print(f"Saved {signals.shape} ({signals.nbytes / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
    