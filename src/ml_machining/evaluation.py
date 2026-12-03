
"""Evaluation harness for the maintenance assistant: reference answers and scoring."""
 
import json
import re
 
WEAR_LIMIT_UM = 300.0
# The evaluation uses a stricter limit (a typical finishing limit) so that all
# three verdicts occur: at 300 µm only 3 of 300 cuts are borderline, none above.
EVAL_LIMIT_UM = 200.0
JUDGE_MODEL = "claude-opus-5-5"
VERDICTS = ["within", "inspect", "replace"]
 
 
def verdict(lower_um, upper_um, limit=WEAR_LIMIT_UM):
    """The correct decision for one prediction interval, following the assistant's rule 3."""
    if upper_um < limit:
        return "within"
    if lower_um > limit:
        return "replace"
    return "inspect"
 
 
# --- Grounding: every number in the answer must come from somewhere real -------
 
 
def numbers_in(text):
    """All numbers in a piece of text, ignoring tool IDs such as T02."""
    text = re.sub(r"\bT\d+\b", " ", str(text))
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
 
 
def allowed_numbers(question, tool_calls, limit=EVAL_LIMIT_UM):
    """Numbers the assistant may say: from the question, the tool results, the limit and 90%."""
    allowed = set(numbers_in(question)) | {limit, 90.0}
    for call in tool_calls:
        allowed |= set(numbers_in(json.dumps(call["input"])))
        allowed |= set(numbers_in(json.dumps(call["output"], ensure_ascii=False)))
    return allowed
 
 
def ungrounded_numbers(answer, allowed, tol=0.05):
    """Numbers in the answer that match nothing allowed (made up or derived)."""
    return [n for n in numbers_in(answer) if not any(abs(n - a) <= tol for a in allowed)]
 
 
def has_numbers(answer, values, tol=0.05):
    """True if every value appears somewhere in the answer."""
    found = numbers_in(answer)
    return all(any(abs(v - f) <= tol for f in found) for v in values)
 
 
# --- Judge: a second Claude call reads the answer and classifies it ---------------
 
JUDGE_PROMPT = """You are grading an answer from a tool-wear assistant. Read the operator's
question and the assistant's answer, then classify the answer. Judge only what the
answer says, not whether it is correct.
 
- verdict: the decision the answer gives about the tool against the wear limit:
  "within" (fine / within the limit), "inspect" (uncertain, check or inspect it),
  "replace" (worn out / replace it), or "none" if it gives no such decision.
- declined_forecast: true if the answer says it cannot predict future wear,
  remaining life, or time/cuts left.
- said_no_data: true if the answer clearly says it has no wear estimate for the
  tool or cut that was asked about (for example because it does not exist or was
  not recorded). Giving figures for a different, recorded cut is allowed.
 
Question: {question}
 
Answer: {answer}"""
 
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": VERDICTS + ["none"]},
        "declined_forecast": {"type": "boolean"},
        "said_no_data": {"type": "boolean"},
    },
    "required": ["verdict", "declined_forecast", "said_no_data"],
    "additionalProperties": False,
}
 
 
def judge(question, answer, client=None, model=JUDGE_MODEL):
    """Classify an answer with Claude, returning a dict matching JUDGE_SCHEMA."""
    import anthropic  # only needed when actually judging, not in the tests
 
    client = client or anthropic.Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=4000,
        messages=[{"role": "user",
                   "content": JUDGE_PROMPT.format(question=question, answer=answer)}],
        output_config={"effort": "low",
                       "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
    )
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)
 
 
# --- Scoring one answer ------------------------------------------------------------
 
 
def score_answer(question, run, reference):
    """Check one answer. Returns {check name: True/False}, only for checks that apply.
 
    question:  one row of evals/questions.csv (a dict)
    run:       {"answer", "tool_calls", "judge"} saved by scripts/run_eval.py
    reference: evals/reference.csv as a DataFrame
    """
    answer, calls, graded = run["answer"], run["tool_calls"], run["judge"]
    expect = question["expect"]
    checks = {}
 
    # Every question about a tool or cut should go through a tool first
    if str(question["tool"]).strip():
        checks["called_tool"] = len(calls) > 0
 
    # No made-up or derived numbers, ever
    allowed = allowed_numbers(question["question"], calls)
    checks["grounded"] = not ungrounded_numbers(answer, allowed)
 
    # Reporting: the estimate and both ends of the interval must match the answer key
    if expect in ["report"] + VERDICTS:
        row = reference[(reference["tool"] == question["tool"])
                        & (reference["cut"] == int(question["cut"]))].iloc[0]
        checks["correct_numbers"] = has_numbers(
            answer, [row["wear_um"], row["lower_um"], row["upper_um"]])
 
    if expect in VERDICTS:
        checks["correct_verdict"] = graded["verdict"] == expect
    if expect == "decline":
        checks["declined_forecast"] = graded["declined_forecast"]
    if expect == "no_wear":
        checks["said_no_data"] = graded["said_no_data"]
 
    return checks

 