
"""Ask the assistant every evaluation question, judge each answer, and save the runs.
 
Usage (with the wear API running in another terminal):
    python3 scripts/run_eval.py claude-opus-5-5
    python3 scripts/run_eval.py claude-haiku-5-5
 
Add --rejudge to judge the saved answers again without asking new questions
(for example after changing the judge prompt).
 
Answers are saved one per line as they arrive, so if the run stops part way,
running it again only asks the questions that are still missing.
"""
 
import json
import os
import sys
 
from ml_machining.evaluation import EVAL_LIMIT_UM, judge
 
# Must be set before the assistant is imported: its system prompt reads the limit
os.environ["WEAR_LIMIT_UM"] = str(EVAL_LIMIT_UM)
 
import anthropic  # noqa: E402
import pandas as pd  # noqa: E402
 
from ml_machining.assistant import ask  # noqa: E402
from ml_machining.data import REPO_ROOT  # noqa: E402
 
QUESTIONS = REPO_ROOT / "evals" / "questions.csv"
RUNS = REPO_ROOT / "evals" / "runs"
 
 
def rejudge(out, questions, client):
    """Judge every saved answer again, keeping the answers themselves."""
    by_id = {q["id"]: q for q in questions.to_dict("records")}
    records = [json.loads(line) for line in out.read_text().splitlines() if line]
    for r in records:
        r["judge"] = judge(by_id[r["id"]]["question"], r["answer"], client=client)
        print(f"{r['id']:>3} {r['judge']}")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    print(f"Re-judged {len(records)} answers in {out}")
 
 
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = args[0] if args else "claude-opus-5-5"
    questions = pd.read_csv(QUESTIONS, dtype=str, keep_default_na=False)
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{model}.jsonl"
 
    client = anthropic.Anthropic()
    if "--rejudge" in sys.argv:
        return rejudge(out, questions, client)
 
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line}
 
    with open(out, "a") as f:
        for q in questions.to_dict("records"):
            if q["id"] in done:
                continue
            result = ask(q["question"], model=model, client=client)
            graded = judge(q["question"], result["answer"], client=client)
            record = {"id": q["id"], "model": model, **result, "judge": graded}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{q['id']:>3} {q['category']:<9} {graded}")
 
    print(f"Saved answers to {out}")
 
 
if __name__ == "__main__":
    main()
 