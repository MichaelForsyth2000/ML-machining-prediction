"""Generate the Part 3 materials and their Oxley forces (about 2 minutes).

80 materials described by Johnson-Cook constants and thermal properties,
spread from typical values to unusual ones, with 40 random cuts each.
Saves data/processed/jc_forces.csv.
"""

from ml_machining.data import REPO_ROOT
from ml_machining.extrapolation import make_jc_materials, simulate_jc_forces

OUT = REPO_ROOT / "data" / "processed" / "jc_forces.csv"


def main():
    materials = make_jc_materials(80, seed=0)
    tests = simulate_jc_forces(materials, tests_per_material=40, seed=1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tests.to_csv(OUT, index=False)
    print(f"Saved {len(tests)} cuts on {tests['material'].nunique()} materials to {OUT}")
    print(f"({80 * 40 - len(tests)} cuts dropped where Oxley found no solution)")


if __name__ == "__main__":
    main()
