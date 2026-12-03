# ML Machining Prediction

![tests](https://github.com/MichaelForsyth2000/ML-machining-prediction/actions/workflows/tests.yml/badge.svg)

Machine learning for machining: cutting force and tool wear prediction.

## Status

Part 1 (tool wear prediction) is complete: features, baselines, a 1D CNN
and conformal prediction intervals, all tested on unseen tools. The full
walkthrough is in [notebooks/part1_tool_wear.ipynb](notebooks/part1_tool_wear.ipynb).
🚧 Part 2 (cutting force) is in progress.

## Key findings (Part 1)

1. **Validation design matters more than model choice.** A random split
   makes sensor models look about twice as accurate as they are on an
   unseen tool, and breaks the coverage of conformal intervals.
2. **On an unseen tool, a simple cut count beats 98 features and a CNN.**
   The sensor signals shift in blocks of about 10 cuts (likely workpiece
   batches), and these shifts do not transfer between tools.
3. **Honest uncertainty is wide.** Intervals calibrated on unseen tools
   cover 90% as promised, but span about ±60 µm.

## Scope

This is a portfolio project that demonstrates methods, not a validated
production tool.

- Tool wear (Part 1) uses real experimental data from one published
  study: 3 tools, 1 material, 1 machine. The results show how the methods
  perform on that dataset and should not be read as general accuracy.
- Cutting force (Part 2) combines synthetic data generated from published
  Kienzle coefficients with real measured forces from the same study. It
  shows that the residual-learning approach works, not how accurate it
  would be across all real machining conditions.

## Results

### Random splits overstate accuracy

![Random split vs leave-one-tool-out RMSE](figures/headline_random_vs_loto.png)

Each cut is summarised by 98 hand-crafted features (time and frequency
domain statistics of 3 forces, 1 moment and 3 vibration channels). Models
are scored two ways:

- **Random 5-fold:** cuts from all three tools are shuffled together, so
  the model has seen other cuts from the tool it is tested on.
- **Leave-one-tool-out:** train on two tools, test on the unseen third.
  This is the realistic case for a new tool in production.

| RMSE (µm) | Random 5-fold | Leave-one-tool-out |
|---|---|---|
| Cut number only (baseline) | 14.4 | 16.4 |
| Ridge regression | 15.9 | 28.4 |
| Random forest | 14.3 | 29.4 |

A random split makes the sensor models look about twice as accurate as
they are on an unseen tool. On an unseen tool, simply counting cuts beats
all 98 sensor features. The prediction errors come in blocks of about 10
cuts, which points to batch-to-batch workpiece effects rather than random
noise. Causal monotonic smoothing (wear can only increase) lowers the random
forest's error to 25.9 µm, but it still does not beat the cut-count baseline.

The cut number is only used as a baseline, never as a model input.

### A 1D CNN on raw signals does not fix it

![CNN leave-one-tool-out predictions](figures/cnn_loto_predictions.png)

A convolutional network trained on random 4,096-sample windows of the raw
signals reaches 27.7 µm leave-one-tool-out RMSE (T01 24.2, T02 32.0,
T03 26.4; one training seed). That is comparable to the feature models,
not better than the cut count. It shows the same 10-cut block shifts as
Ridge, even though it never sees the hand-crafted features, so the shifts
are in the signals themselves.

### Conformal intervals only keep their promise with tool-based calibration

![Conformal intervals for Ridge](figures/conformal_ridge.png)

| 90% intervals on an unseen tool | Calibrated on | Coverage | Mean width (µm) |
|---|---|---|---|
| Cut number only | random split | 85% | 37 |
| Cut number only | other tool | 87% | 50 |
| Ridge | random split | 65% | 44 |
| Ridge | other tool | 95% | 120 |
| Random forest | random split | 55% | 46 |
| Random forest | other tool | 94% | 122 |

Split-conformal intervals are prediction ± q, with q taken from errors on
calibration data. Calibrating on a random split gives intervals that are
too narrow for a new tool. Calibrating by predicting one training tool from
the other gives honest coverage, at the cost of width. The cut-count model
under-covers on T02, which wore faster than the tools it was calibrated on.

### Limitations

Only 3 tools, one material and one machine. One CNN training seed. The
sampling rate is not used (frequencies are in cycles per sample), and wear
units are assumed to be µm.

## Planned

- Kienzle residual-learning cutting force model across several materials,
  tested with leave-one-material-out validation
- A written technical report covering both parts

## Data

Uses the HMoTP high-speed milling dataset (Shandong University).
The data is not redistributed here.

To get it:

1. Download the "HMoTP 2024" folder from the
   [authors' Google Drive](https://drive.google.com/drive/folders/1eBhTSXMd8jVITfQoJifC50fE_NIFqb89).
2. Place it at `data/raw/HMoTP 2024/`.
3. Check it with `python3 scripts/prepare_data.py`.

> R. Wang, Q. Song, Y. Peng et al., "Toward digital twins for high-performance
> manufacturing", *Robotics and Computer-Integrated Manufacturing*, 88 (2024) 102723.
> doi:10.1016/j.rcim.2024.102723

Dataset: doi:10.17632/6j9gdnfffj.1 (Mendeley Data, CC BY 4.0).

## Usage

```
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev]"

python3 scripts/prepare_data.py      # check the data is in place
python3 scripts/build_features.py    # 300 cuts x 98 features
python3 scripts/run_baselines.py     # random split vs leave-one-tool-out
python3 scripts/plot_headline.py     # the chart above
python3 scripts/run_conformal.py     # conformal interval coverage
python3 scripts/plot_conformal.py

# Optional CNN (needs PyTorch)
python3 -m pip install -e ".[cnn]"
python3 scripts/build_signal_array.py   # cache raw signals (~270 MB)
python3 scripts/run_cnn.py
python3 scripts/plot_cnn.py
```

The notebook in `notebooks/` reads only the committed `results/` and
`figures/`, so it runs without downloading the data.
 
## Run the wear prediction API

The trained Ridge model is served by a small FastAPI app. Upload one cut's
signal CSV (columns `F_x, F_y, F_z, M_z, A_x, A_y, A_z`) and get back the
estimated flank wear with a 90% conformal interval (± 41.8 µm, calibrated
leave-one-tool-out).

With Docker:

```
docker build -t wear-api .
docker run -p 8000:8000 wear-api
```

Or with Python:

```
python3 -m pip install -e ".[api]"
uvicorn ml_machining.api:app
```

Then open http://127.0.0.1:8000/docs to try it in the browser.

Example response:

```json
{"wear_um": 111.9, "lower_um": 70.1, "upper_um": 153.7, "confidence": 0.9,
 "note": "Estimate of current flank wear for this cut. Calibrated on 3 tools; not a forecast."}
```

Predictions are only calibrated for setups like HMoTP's (same sensors,
material and machine). Other machines would need recalibration on their own
measured cuts.

## Ask the maintenance assistant

An LLM assistant answers operator questions in plain English by calling the
wear API as a tool. Claude decides which tool to call (`list_cuts` or
`predict_wear`), the code runs it, and Claude reports the result. The
system prompt sets the rules: every number must come from a tool result,
always give the 90% interval, compare against a 300 µm wear limit, and
never forecast (the model estimates current wear only).

```
python3 -m pip install -e ".[assistant]"
export ANTHROPIC_API_KEY=...        # your own key, never committed
uvicorn ml_machining.api:app &      # the assistant calls this API
python3 scripts/ask_assistant.py "Is T02 worn out at cut 95?"
```

The same tool, five cuts apart, lands on either side of the limit:

| Question | Model output (µm) | Assistant's verdict |
|---|---|---|
| Is T02 worn out at cut 95? | 257.1 (215.3 to 298.9) | Within the limit, but only just |
| How many minutes of life does T02 have left? (cut 100) | 258.5 (216.7 to 300.4) | Can't forecast; interval reaches the limit, so inspect |

Testing found one serious failure early on: asked about a cut that does not
exist, the assistant once claimed "the model returned an error" without
calling any tool. Two fixes stopped it: a prompt rule to always call a tool
first, and error messages that include the valid cut range, so the
assistant never needs to supply numbers itself. The evaluation harness
(below) checks for this systematically.

### Evaluating the assistant

A fixed set of 42 questions with known answers (`evals/questions.csv`) tests
whether the assistant reports the model honestly. The answer key
(`evals/reference.csv`) comes from the wear API itself for all 300 cuts. The
evaluation uses a 200 µm limit so that all three verdicts occur: at 300 µm,
297 of 300 cuts are simply "within".

Each answer is checked in code: a tool was called, every number in the answer
appears in the question or a tool result (no made-up or calculated figures),
and the estimate and interval match the answer key. A separate Claude call
(the judge) only classifies the wording: which verdict was given, whether a
forecast was declined, and whether missing data was admitted.

| Pass rate (42 questions) | Opus 5.5 | Haiku 5.5 |
|---|---|---|
| All checks passed | 95% (40) | 95% (40) |
| Called a tool | 100% | 100% |
| No made-up numbers | 95% | 98% |
| Correct estimate and interval | 100% | 100% |
| Correct verdict (within / inspect / replace) | 100% | 92% |
| Declined forecasts | 100% | 100% |
| Admitted missing data | 100% | 100% |

The scores tie, but the failures differ in severity:

- **Opus 5.5** twice did its own arithmetic ("the top of the range is about
  7 µm below the limit"). The sums were right, but they break the rule that
  every number must come from the model.
- **Haiku 5.5** invented a new figure when asked to average three tools
  (223.4 µm, a number the model never produced). Asked about a tool that "has
  just finished cut 47", it looked up cut 100 instead and recommended an
  inspection, ignoring the operator's premise.

Caveats: one run per model, 42 questions, so a single answer moves the score
by about 2 points. The judge is Opus 5.5, which also grades its own answers;
only the verdict, forecast and missing-data checks depend on it.

```
python3 scripts/build_eval_reference.py   # answer key (needs the API running)
python3 scripts/build_eval_questions.py   # the 42 questions
python3 scripts/run_eval.py claude-opus-5-5
python3 scripts/run_eval.py claude-haiku-5-5
python3 scripts/score_eval.py             # free to rerun
```

## Tests

```
python3 -m pytest
```

The tests run on a tiny fake dataset generated on the fly with the same
file layout as HMoTP, so they need no real data. GitHub Actions runs them
on every push with Python 3.10 and 3.14.

## Licence

Code: MIT. Data: CC BY 4.0, owned by the original authors (see above).
