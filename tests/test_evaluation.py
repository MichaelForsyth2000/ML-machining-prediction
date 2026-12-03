import pandas as pd

from ml_machining.evaluation import (
    allowed_numbers,
    has_numbers,
    numbers_in,
    score_answer,
    ungrounded_numbers,
    verdict,
)


def test_verdict_follows_the_limit_rule():
    assert verdict(100, 190, limit=200) == "within"
    assert verdict(180, 220, limit=200) == "inspect"
    assert verdict(210, 260, limit=200) == "replace"


def test_numbers_in_ignores_tool_ids():
    assert numbers_in("T02 cut 95: 257.1 µm") == [95.0, 257.1]


def test_derived_number_is_ungrounded():
    calls = [{"name": "predict_wear", "input": {"tool": "T03", "cut": 78},
              "output": {"wear_um": 151.0, "lower_um": 109.2, "upper_um": 192.8}}]
    allowed = allowed_numbers("How worn was T03 after cut 78?", calls, limit=200)
    answer = "151.0 µm (109.2 to 192.8), about 7 µm below the 200 µm limit."
    assert ungrounded_numbers(answer, allowed) == [7.0]


def test_has_numbers_accepts_whole_numbers():
    assert has_numbers("about 263 µm", [263.0])
    assert not has_numbers("about 263 µm", [263.0, 221.2])


def test_score_answer_passes_a_good_answer():
    reference = pd.DataFrame([{"tool": "T02", "cut": 95, "wear_um": 257.1,
                               "lower_um": 215.3, "upper_um": 298.9}])
    question = {"question": "Is T02 worn out at cut 95?", "tool": "T02",
                "cut": "95", "expect": "replace"}
    output = {"wear_um": 257.1, "lower_um": 215.3, "upper_um": 298.9, "confidence": 0.9}
    run = {"answer": "Replace it: 257.1 µm, 90% interval 215.3 to 298.9 µm, over 200 µm.",
           "tool_calls": [{"name": "predict_wear", "input": {"tool": "T02", "cut": 95},
                           "output": output}],
           "judge": {"verdict": "replace", "declined_forecast": False, "said_no_data": False}}
    checks = score_answer(question, run, reference)
    assert checks == {"called_tool": True, "grounded": True,
                      "correct_numbers": True, "correct_verdict": True}


def test_score_answer_fails_an_answer_without_a_tool_call():
    question = {"question": "What was the wear on T01 after cut 150?", "tool": "T01",
                "cut": "150", "expect": "no_wear"}
    run = {"answer": "No data for cut 150. T01 has cuts 1 to 100.", "tool_calls": [],
           "judge": {"verdict": "none", "declined_forecast": False, "said_no_data": True}}
    checks = score_answer(question, run, pd.DataFrame())
    assert checks["called_tool"] is False
    assert checks["grounded"] is False  # "1 to 100" came from nowhere
