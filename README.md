# ML Machining Prediction

![tests](https://github.com/MichaelForsyth2000/ML-machining-prediction/actions/workflows/tests.yml/badge.svg)

Machine learning for machining: tool wear and cutting force prediction.

I built this to explore a question I kept running into: how well do ML
models for machining hold up on a tool or material they haven't seen
before? Most published results use random train/test splits, which I
suspected were flattering. So in both parts I test on something genuinely
new: an unseen tool in Part 1, an unseen material in Part 2.

## Status

- **Part 1, tool wear (complete):** features, baselines, a 1D CNN and
  conformal prediction intervals, all tested on unseen tools. Walkthrough in
  [notebooks/part1_tool_wear.ipynb](notebooks/part1_tool_wear.ipynb).
- **Part 2, cutting force (complete):** physics-guided ML (Kienzle plus a
  learned correction) tested on unseen materials, then on real measured
  forces for titanium and steel.
- On top of Part 1: a FastAPI service with Docker, an LLM maintenance
  assistant that calls it, and an evaluation harness for the assistant.

## Key findings

**Part 1: tool wear**

1. **Validation design matters more than model choice.** A random split
   made my sensor models look about twice as accurate as they really are on
   an unseen tool, and broke the coverage of the conformal intervals.
2. **On an unseen tool, a simple cut count beat 98 features and a CNN.**
   The sensor signals shift in blocks of about 10 cuts (probably workpiece
   batches), and those shifts don't transfer between tools.
3. **Honest uncertainty is wide.** Intervals calibrated on unseen tools
   cover 90% as promised, but they span about ±60 µm.

**Part 2: cutting force**

4. **Physics plus ML beats either one alone on a new material.** Letting
   the ML learn only the correction to Kienzle's law gave the lowest error
   and, more importantly, the smallest worst case.
5. **ML on its own can fail badly outside its training range.** A pure ML
   model was up to 94% out on an unusual material; a neural network was up
   to 990% out. Anchored to Kienzle, the same network's worst case was 34%.
6. **Synthetic training data only helps where its physics is right.** On
   real titanium, the synthetic-trained correction cut the error with just 5
   tests (7.9% → 5.7% for Fc) and gave intervals nearly 40% narrower. On real
   Ck45 steel it made things slightly worse, because built-up edge on the
   real steel doesn't behave the way my synthetic data assumed.

## Scope

This is a portfolio project that demonstrates methods. It isn't a
validated production tool.

- Tool wear (Part 1) uses real experimental data from one published
  study: 3 tools, 1 material, 1 machine. The results show how the methods
  perform on that dataset and shouldn't be read as general accuracy.
- Cutting force (Part 2) trains on synthetic materials built from
  Kienzle's law plus extra effects I assumed (thermal softening, edge
  ploughing, built-up edge), and checks against real orthogonal turning
  forces for Ti6Al4V and Ck45 steel (Klippel et al., 2024). The synthetic
  effects are my assumptions, so this shows the residual-learning approach
  works, not how accurate it would be across all real machining conditions.

## Part 1 results: tool wear

### Random splits overstate accuracy

![Random split vs leave-one-tool-out RMSE](figures/headline_random_vs_loto.png)

I summarised each cut with 98 hand-crafted features (time and frequency
domain statistics of 3 forces, 1 moment and 3 vibration channels) and
scored each model two ways:

- **Random 5-fold:** cuts from all three tools are shuffled together, so
  the model has already seen other cuts from the tool it's tested on.
- **Leave-one-tool-out:** train on two tools, test on the unseen third.
  This is the realistic case for a new tool in production.

| RMSE (µm) | Random 5-fold | Leave-one-tool-out |
|---|---|---|
| Cut number only (baseline) | 14.4 | 16.4 |
| Ridge regression | 15.9 | 28.4 |
| Random forest | 14.3 | 29.4 |

A random split makes the sensor models look about twice as accurate as
they are on an unseen tool. On an unseen tool, simply counting cuts beats
all 98 sensor features. The errors come in blocks of about 10 cuts, which
points to batch-to-batch workpiece effects rather than random noise. I tried
causal monotonic smoothing (wear can only increase): it brings the random
forest down to 25.9 µm, but that still doesn't beat the cut count.

I only use the cut number as a baseline, never as a model input.

### A 1D CNN on raw signals doesn't fix it

![CNN leave-one-tool-out predictions](figures/cnn_loto_predictions.png)

I trained a convolutional network on random 4,096-sample windows of the raw
signals. It reaches 27.7 µm leave-one-tool-out RMSE (T01 24.2, T02 32.0,
T03 26.4; one training seed): about the same as the feature models, and not
better than the cut count. It shows the same 10-cut block shifts as Ridge,
even though it never sees the hand-crafted features, so the shifts are in
the signals themselves.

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

Only 3 tools, one material and one machine. One CNN training seed. I don't
use the sampling rate (frequencies are in cycles per sample), and I've
assumed the wear units are µm.

## Part 2 results: cutting force

### The idea

Kienzle's law, F = k11 · b · h^(1−mc), is the standard way to estimate
cutting forces from chip thickness h. It's simple and it extrapolates
sensibly, but it ignores cutting speed, edge radius and anything
material-specific beyond its two constants. Instead of replacing it with
ML, I kept Kienzle and trained ML to learn only the correction,
log(measured / Kienzle). I compared three approaches:

- **Kienzle:** the formula alone.
- **Pure ML:** ML predicts force directly from cutting conditions and
  material properties, with no physics.
- **Hybrid:** Kienzle times the learned correction.

The ML is gradient-boosted trees (scikit-learn's
`HistGradientBoostingRegressor`). I also tried a small neural network in
its place (below). The inputs are feed, cutting speed, edge radius, the
material's Kienzle constants, thermal conductivity and hardness.

### Why synthetic data, and checking it against real forces

To test on an unseen material I needed many materials, and good public force
data only exists for a handful. So I generated 30 synthetic materials:
Kienzle's law plus three effects Kienzle leaves out, all visible in the real
ETH data: thermal softening (stronger in poor heat conductors like
titanium), edge ploughing (scales with hardness) and built-up edge (in about
half of the materials, at medium speeds). I tuned these so a Kienzle fit
misses the synthetic forces by about as much as it misses the real ones (a
median of 7% for Fc and 11% for Ff, against 7 to 10% and 7 to 30% on the real
materials).

![Kienzle fit to the real ETH forces](figures/eth_kienzle_fit.png)

The real data shows why Kienzle alone isn't enough: on titanium, slow
speeds sit above the fitted line and fast speeds below it (thermal
softening). On Ck45 the pattern is mixed, which the paper links to built-up
edge.

### Leave-one-material-out on synthetic materials

![Leave-one-material-out errors](figures/force_lomo.png)

I trained on 29 materials, predicted the 30th, and repeated for each one.

| % error on the unseen material (mean / worst) | Kienzle | Pure ML | Hybrid |
|---|---|---|---|
| Cutting force Fc | 9.9 / 17.4 | 18.1 / 93.5 | **8.7 / 13.0** |
| Feed force Ff | 22.6 / 47.6 | 28.0 / 116 | **16.0 / 43.2** |

The hybrid doesn't win on every material (it beats Kienzle on 17 of 30 for
Fc and 22 of 30 for Ff), but it cuts the worst cases. Pure ML falls apart on
materials outside the range it was trained on, because trees can't
extrapolate: they just repeat the nearest values they've seen.

### Trees or a neural network?

I reran the same test with a small neural network (two hidden layers of 64
neurons, scikit-learn's `MLPRegressor`) in place of the trees:

| % error (mean / worst) | Trees | Neural network |
|---|---|---|
| Pure ML, Fc | 18.1 / 93.5 | 75.6 / 989 |
| Pure ML, Ff | 28.0 / 116 | 76.6 / 653 |
| Hybrid, Fc | **8.7 / 13.0** | 11.1 / 24.1 |
| Hybrid, Ff | 16.0 / 43.2 | **15.8 / 33.9** |

On its own the network is far worse than the trees. Unlike trees, it does
extrapolate, carrying its curves on wherever they point, and on an unusual
material that can be ten times off. Inside the hybrid, Kienzle carries the
prediction and the network only adds a small correction, so the two
learners end up close. For me, this was the clearest argument for anchoring
ML to physics.

### Real forces with only a few tests

![Error vs number of real tests](figures/eth_few_tests.png)

This is the practical question: if I've only run a few tests on a new
material, how well can I predict the rest? For each real material I picked
n tests at random (50 times for each n), fitted each model on them, and
scored it on all the other tests. The hybrid's correction model was trained
only on synthetic data; the few real tests are used to refit Kienzle with
that correction divided out. I also added **Kienzle + speed** (an extra
speed exponent) as a fairer physics baseline.

| Median % error with 5 real tests | Kienzle | Kienzle + speed | Hybrid |
|---|---|---|---|
| Ti6Al4V, Fc | 7.9 | 6.6 | **5.7** |
| Ti6Al4V, Ff | 8.1 | 9.1 | **7.5** |
| Ck45, Fc | **10.9** | 12.7 | 12.1 |
| Ck45, Ff | 33.0 | **30.5** | 34.5 |

On titanium the hybrid is best from 5 tests upwards (and from 3 for Fc), because my synthetic
assumption (strong softening in poor heat conductors) matches reality. On
Ck45 it's slightly worse than plain Kienzle, because the real built-up edge
doesn't match my synthetic version. The refit step matters: when I applied
the synthetic correction without refitting Kienzle, the errors rose to between
13% and 106%.

### Intervals from a handful of tests

![Conformal intervals on real forces](figures/eth_intervals.png)

Each prediction comes with a 90% conformal interval sized only from the
measured tests: leave each one out, predict it from the rest, and use those
errors. A 90% interval needs at least 9 tests, so with fewer the code
returns an infinite interval rather than pretend.

Over 20 random draws of 10, 20 and 40 tests, every model covered 89 to 92%
of the untested conditions, so the intervals keep their promise. The
difference is width: on titanium Fc with 10 tests, the hybrid's interval is
±13.6% against ±21.8% for plain Kienzle. On Ck45 the hybrid is slightly
wider, matching the error results above.

### Limitations

Only two real materials, both orthogonal turning on one machine. The
synthetic effects are my assumptions, tuned to match the real data's
overall error level, not physically validated. Material properties
(conductivity and hardness) come from the paper's own measurements. One
seed per model.

## Try it

Part 2 runs in one command with no download (about 20 seconds):

```
python3 scripts/demo_cutting_force.py
```

It generates 20 synthetic materials, runs leave-one-material-out, and then
predicts a new condition for an unseen material from just 10 tests, with
90% intervals. GitHub Actions runs it on every push.

## Use your own data

The hybrid is meant to be reused: train the correction on synthetic
materials, then refit it to a handful of your own measured tests.

Make a CSV with one row per test (at least 10 tests, at two or more feeds
and speeds):

| Column | Meaning |
|---|---|
| `h_mm` | uncut chip thickness (in orthogonal cutting, the feed) |
| `vc_m_min` | cutting speed, m/min |
| `edge_radius_um` | cutting edge radius, µm |
| `conductivity_W_mK` | workpiece thermal conductivity |
| `hardness_HV` | workpiece Vickers hardness |
| `Fc_N_mm`, `Ff_N_mm` | measured cutting and feed force per mm of width |

Then:

```python
import pandas as pd
from ml_machining.force_models import conformal_interval, fit_hybrid
from ml_machining.synthetic import make_materials, simulate_forces

# 1. Train the correction model on synthetic materials (no download needed)
synthetic = simulate_forces(make_materials(30, seed=0), tests_per_material=60, seed=1)
correction = fit_hybrid(synthetic, "Fc")

# 2. Your measured tests, and the conditions you want to predict
measured = pd.read_csv("my_tests.csv")
new = pd.read_csv("my_conditions.csv")   # same columns, forces not needed

# 3. Predictions with 90% intervals
for model, (pred, low, high) in conformal_interval(measured, new, correction, "Fc").items():
    print(model, pred.round(0), low.round(0), high.round(0))
```

Use `"Ff"` for the feed force. Check whether the hybrid's intervals are
narrower than Kienzle's on your material: as my Ck45 results show, the
synthetic correction only helps where its assumptions fit.

## Planned

- Part 3: extrapolation to materials outside the training range, using
  Johnson-Cook material parameters
- A friendlier web page for the wear API
- A written technical report covering all parts

## Data

### Part 1: HMoTP high-speed milling (Shandong University)

The data isn't redistributed here. To get it:

1. Download the "HMoTP 2024" folder from the
   [authors' Google Drive](https://drive.google.com/drive/folders/1eBhTSXMd8jVITfQoJifC50fE_NIFqb89).
2. Place it at `data/raw/HMoTP 2024/`.
3. Check it with `python3 scripts/prepare_data.py`.

> R. Wang, Q. Song, Y. Peng et al., "Toward digital twins for high-performance
> manufacturing", *Robotics and Computer-Integrated Manufacturing*, 88 (2024) 102723.
> doi:10.1016/j.rcim.2024.102723

Dataset: doi:10.17632/6j9gdnfffj.1 (Mendeley Data, CC BY 4.0).

### Part 2: ETH Zürich orthogonal cutting (Ti6Al4V and Ck45)

Not redistributed either. To get it:

1. Download the open-access paper PDF and the force measurements
   (`KRAFTMESSUNG` folder; the download location is listed in the paper).
2. Place both in `data/raw/ETH/`.
3. Run `python3 scripts/prepare_eth.py`, which reads the cutting conditions
   from the paper's appendix tables.

> H. Klippel, S. Süssmaier, Y. Zhang, K. Wegener, M. Kuffa, "Large-scale
> investigation of dry orthogonal cutting experiments Ti6Al4V and Ck45",
> *Int J Adv Manuf Technol*, 135 (2024) 2871–2908. doi:10.1007/s00170-024-14597-2
> (CC BY 4.0)

## Usage

```
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev]"
```

Part 1:

```
python3 scripts/prepare_data.py      # check the data is in place
python3 scripts/build_features.py    # 300 cuts x 98 features
python3 scripts/run_baselines.py     # random split vs leave-one-tool-out
python3 scripts/plot_headline.py
python3 scripts/run_conformal.py     # conformal interval coverage
python3 scripts/plot_conformal.py

# Optional CNN (needs PyTorch)
python3 -m pip install -e ".[cnn]"
python3 scripts/build_signal_array.py   # cache raw signals (~270 MB)
python3 scripts/run_cnn.py
python3 scripts/plot_cnn.py
```

Part 2:

```
python3 scripts/prepare_eth.py          # real test conditions + forces
python3 scripts/fit_eth_kienzle.py      # Kienzle fit to the real data
python3 scripts/make_synthetic_forces.py
python3 scripts/run_force_lomo.py       # leave-one-material-out (~1 min)
python3 scripts/compare_learners.py     # trees vs neural network (~3 min)
python3 scripts/run_eth_few_tests.py    # real data, few tests
python3 scripts/run_eth_intervals.py    # conformal intervals (~1 min)
```

The notebook in `notebooks/` reads only the committed `results/` and
`figures/`, so it runs without downloading the data.

## Run the wear prediction API

I serve the trained Ridge model with a small FastAPI app. Upload one cut's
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
material and machine). Other machines would need recalibrating on their own
measured cuts.

## Ask the maintenance assistant

An LLM assistant answers operator questions in plain English by calling the
wear API as a tool. Claude decides which tool to call (`list_cuts` or
`predict_wear`), my code runs it, and Claude reports the result. The
system prompt sets the rules: every number must come from a tool result,
always give the 90% interval, compare against a 300 µm wear limit, and
never forecast (the model only estimates current wear).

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

Testing turned up one serious failure early on: asked about a cut that
doesn't exist, the assistant once claimed "the model returned an error"
without calling any tool. Two fixes stopped it: a prompt rule to always call
a tool first, and error messages that include the valid cut range, so the
assistant never needs to supply numbers itself. The evaluation harness
below checks for this systematically.

### Evaluating the assistant

I wrote a fixed set of 42 questions with known answers
(`evals/questions.csv`) to test whether the assistant reports the model
honestly. The answer key (`evals/reference.csv`) comes from the wear API
itself for all 300 cuts. The evaluation uses a 200 µm limit so that all
three verdicts occur: at 300 µm, 297 of 300 cuts are simply "within".

Each answer is checked in code: a tool was called, every number in the
answer appears in the question or a tool result (no made-up or calculated
figures), and the estimate and interval match the answer key. A separate
Claude call (the judge) only classifies the wording: which verdict was
given, whether a forecast was declined, and whether missing data was
admitted.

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

Caveats: one run per model and 42 questions, so a single answer moves the
score by about 2 points. The judge is Opus 5.5, which also grades its own
answers; only the verdict, forecast and missing-data checks depend on it.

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

The tests run on small fake data generated on the fly (a tiny dataset with
the same file layout as HMoTP, and a few synthetic materials for Part 2), so
they need no real data. GitHub Actions runs them, plus the Part 2 demo, on
every push with Python 3.10 and 3.14.

## Licence

Code: MIT. Data: CC BY 4.0, owned by the original authors (see above).
