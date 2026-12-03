"""Ask the wear API about every cut and save the correct answers for the evaluation."""

import pandas as pd

from ml_machining.assistant import list_cuts, predict_wear
from ml_machining.data import REPO_ROOT, TOOLS
from ml_machining.evaluation import verdict

OUT = REPO_ROOT / "evals" / "reference.csv"


def main():
    rows = []
    for tool in TOOLS:
        info = list_cuts(tool)
        for cut in range(info["first_cut"], info["latest_cut"] + 1):
            result = predict_wear(tool, cut)
            if "error" in result:
                raise SystemExit(result["error"])
            rows.append({
                "tool": tool,
                "cut": cut,
                "wear_um": result["wear_um"],
                "lower_um": result["lower_um"],
                "upper_um": result["upper_um"],
                "verdict": verdict(result["lower_um"], result["upper_um"]),
                "is_latest": cut == info["latest_cut"],
            })
        print(f"{tool}: {info['n_cuts']} cuts done")

    table = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT, index=False)
    print(f"Saved {len(table)} rows to {OUT}")
    print(table["verdict"].value_counts().to_string())
    print(table[table["verdict"] != "within"].to_string(index=False))


if __name__ == "__main__":
    main()

