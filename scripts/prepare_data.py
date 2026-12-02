"""Check that the HMoTP milling dataset is in place.

The data is not included in this repository. Download the
"HMoTP 2024" folder from the authors' Google Drive:
https://drive.google.com/drive/folders/1eBhTSXMd8jVITfQoJifC50fE_NIFqb89
and place it at data/raw/HMoTP 2024/.

Dataset: Wang et al., doi:10.17632/6j9gdnfffj.1 (CC BY 4.0).
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw" / "HMoTP 2024"

TOOLS = ["T01", "T02", "T03"]
N_CUTS = 100
DRIVE_URL = "https://drive.google.com/drive/folders/1eBhTSXMd8jVITfQoJifC50fE_NIFqb89"


def check_dataset(data_dir):
    """Return a list of missing files or folders (empty if complete)."""
    problems = []
    for tool in TOOLS:
        wear_file = data_dir / f"ToolWear{tool}.csv"
        if not wear_file.exists():
            problems.append(f"missing {wear_file.name}")

        signal_dir = data_dir / f"CuttingSignals{tool}"
        n_found = len(list(signal_dir.glob(f"{tool}_*.csv")))
        if n_found != N_CUTS:
            problems.append(f"{signal_dir.name}: found {n_found} of {N_CUTS} files")
    return problems


def main():
    problems = check_dataset(DATA_DIR)
    if problems:
        print("HMoTP data is incomplete:")
        for p in problems:
            print(f"  - {p}")
        print(f"Download it from {DRIVE_URL}")
        print(f"and place it at {DATA_DIR}")
        sys.exit(1)
    print(f"HMoTP data OK: {len(TOOLS)} tools x {N_CUTS} cuts in {DATA_DIR}")


if __name__ == "__main__":
    main()