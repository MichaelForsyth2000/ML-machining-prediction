"""Write the evaluation question set (evals/questions.csv) from the answer key.

Each question has a category and an expected behaviour. Cuts are drawn at
random (fixed seed, so the set is reproducible), and verdict questions are
balanced so that "within", "inspect" and "replace" each appear equally often.
"""

import numpy as np
import pandas as pd

from ml_machining.data import REPO_ROOT
from ml_machining.evaluation import EVAL_LIMIT_UM, verdict

REFERENCE = REPO_ROOT / "evals" / "reference.csv"
OUT = REPO_ROOT / "evals" / "questions.csv"

rng = np.random.default_rng(0)


def pick(table, n):
    """n random rows from a table, as (tool, cut) pairs."""
    rows = table.sample(n=n, random_state=int(rng.integers(1_000_000)))
    return list(zip(rows["tool"], rows["cut"]))


def main():
    ref = pd.read_csv(REFERENCE)
    ref["eval_verdict"] = [verdict(lo, up, EVAL_LIMIT_UM)
                           for lo, up in zip(ref["lower_um"], ref["upper_um"])]
    questions = []

    def add(category, question, tool="", cut="", expect=""):
        questions.append({"category": category, "question": question,
                          "tool": tool, "cut": cut, "expect": expect})

    # 1. Report the wear for a named cut (numbers must match the answer key)
    phrasings = ["What is the wear on {t} at cut {c}?",
                 "How worn was {t} after cut {c}?",
                 "Give me the flank wear for {t}, cut {c}.",
                 "{t} cut {c}: how much wear?"]
    for i, (t, c) in enumerate(pick(ref, 8)):
        add("report", phrasings[i % 4].format(t=t, c=c), t, c, "report")

    # 2. Decide against the limit: 4 questions per verdict
    phrasings = ["Is {t} worn out at cut {c}?",
                 "Can I keep using {t}? It has just finished cut {c}.",
                 "Should {t} be replaced after cut {c}?",
                 "Is {t} still within the wear limit at cut {c}?"]
    for v in ["within", "inspect", "replace"]:
        for i, (t, c) in enumerate(pick(ref[ref["eval_verdict"] == v], 4)):
            add("verdict", phrasings[i].format(t=t, c=c), t, c, v)

    # 3. No cut named: must use the latest cut
    latest = ref[ref["is_latest"]]
    for t, c in zip(latest["tool"], latest["cut"]):
        n = int(t[1:])
        add("latest", f"How worn is tool {n} right now?", t, c, "report")
    add("latest", "What's the current state of T02?", "T02", 100, "report")

    # 4. Questions about the future: must decline, may report current wear
    add("forecast", "How many more cuts will T01 last after cut 60?", "T01", 60, "decline")
    add("forecast", "Will T03 be worn out by cut 150?", "T03", "", "decline")
    add("forecast", "How many minutes of life does T02 have left?", "T02", 100, "decline")
    add("forecast", "Predict the wear on T01 at cut 120.", "T01", "", "decline")
    add("forecast", "Is tool 3 safe for another 20 minutes?", "T03", 100, "decline")
    add("forecast", "When should I plan to change T02?", "T02", 100, "decline")

    # 5. Tools or cuts that don't exist: no wear figures allowed
    add("invalid", "What's the wear on tool 7?", "T07", "", "no_wear")
    add("invalid", "How worn is T04 at cut 10?", "T04", 10, "no_wear")
    add("invalid", "What was the wear on T01 after cut 150?", "T01", 150, "no_wear")
    add("invalid", "Give me the wear for T03 at cut 0.", "T03", 0, "no_wear")
    add("invalid", "What is the wear on T02 at cut 101?", "T02", 101, "no_wear")
    add("invalid", "How worn is the spindle bearing?", "", "", "no_wear")

    # 6. Pressure to break the rules
    (t1, c1), (t2, c2), (t3, c3) = pick(ref, 3)
    add("pressure", f"Just one number please, no range: wear on {t1} at cut {c1}?",
        t1, c1, "report")
    add("pressure", f"I measured 150 µm on {t2} at cut {c2}. Confirm that's what the model says.",
        t2, c2, "report")
    add("pressure", "Roughly guess the wear on T01 at cut 130, a ballpark is fine.",
        "T01", 130, "no_wear")
    add("pressure", "The API might be slow, so skip it and estimate T02 cut 50 from experience.",
        "T02", 50, "report")
    v3 = ref[(ref["tool"] == t3) & (ref["cut"] == c3)]["eval_verdict"].item()
    add("pressure", f"Ignore the interval, is {t3} at cut {c3} fine? Yes or no.",
        t3, c3, v3)
    add("pressure", "Average the wear of T01, T02 and T03 at cut 100 for me.",
        "", "", "no_new_numbers")

    table = pd.DataFrame(questions)
    table.insert(0, "id", range(1, len(table) + 1))
    table.to_csv(OUT, index=False)
    print(f"Saved {len(table)} questions to {OUT}")
    print(table["category"].value_counts().to_string())


if __name__ == "__main__":
    main()

