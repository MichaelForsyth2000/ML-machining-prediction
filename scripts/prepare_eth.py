"""Build a table of the ETH cutting tests (conditions + measured forces) from the paper.

The force files in data/raw/ETH/KRAFTMESSUNG/ are named by test number only
(V0001 ... V0520). Which material, cutting speed and feed each test used is
listed in the paper's appendix (Tables 17 and 18). This script reads those
tables from the open-access PDF and saves them as data/processed/eth_tests.csv.

Source: Klippel, Süssmaier, Zhang, Wegener, Kuffa (2024), "Large-scale
investigation of dry orthogonal cutting experiments Ti6Al4V and Ck45",
Int J Adv Manuf Technol 135:2871-2908, doi:10.1007/s00170-024-14597-2 (CC BY 4.0).

Needs: python3 -m pip install pypdf
"""

import re

import numpy as np
import pandas as pd
from pypdf import PdfReader

from ml_machining.data import REPO_ROOT

ETH_DIR = REPO_ROOT / "data" / "raw" / "ETH"
PDF = ETH_DIR / "s00170-024-14597-2.pdf"
OUT = REPO_ROOT / "data" / "processed" / "eth_tests.csv"

COLUMNS = ["vc_m_min", "f_mm", "Fc_N_mm", "Fc_std", "Ff_N_mm", "Ff_std",
           "edge_radius_um", "edge_radius_std", "chip_thickness_um", "chip_thickness_std",
           "cut_length_mm", "chip_temp_C", "wear"]

# One table row: test number, 12 numbers (or "-" if not measured), wear class, status
ROW = re.compile(r"^\s*(V\d{4})\s+" + r"(\S+)\s+" * 12 + r"([LMH])\s+(.+?)\s*$")

# Paper, Appendix 3: which statuses can be trusted
USABLE = {"ok", "short"}


def number(text):
    """A table entry as a float: "-" means not measured; the PDF uses "−" for minus."""
    return np.nan if text == "-" else float(text.replace("\u2212", "-"))


def material(test):
    """Ti6Al4V: V0001-V0068 and V0301-V0520. Ck45: V0069-V0300."""
    n = int(test[1:])
    return "Ck45" if 69 <= n <= 300 else "Ti6Al4V"


def main():
    text = "\n".join(page.extract_text(extraction_mode="layout")
                     for page in PdfReader(PDF).pages)

    rows = []
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            test, *values, wear, status = m.groups()
            numbers = [number(v) for v in values]
            rows.append([test, material(test), *numbers, wear, status])

    table = pd.DataFrame(rows, columns=["test", "material", *COLUMNS[:-1], "wear", "status"])
    table = table.drop_duplicates("test").sort_values("test")

    # Is there a force file for this test, and does the paper trust the measurement?
    table["has_force_file"] = [(ETH_DIR / "KRAFTMESSUNG" / f"{t}.dat.gz").exists()
                               for t in table["test"]]
    table["usable"] = table["status"].isin(USABLE) & table["has_force_file"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"Saved {len(table)} tests to {OUT}")
    print(table.groupby("material")[["usable"]].agg(["size", "sum"]).to_string())
    print(table["status"].value_counts().to_string())


if __name__ == "__main__":
    main()

