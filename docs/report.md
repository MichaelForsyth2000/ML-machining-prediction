# Machine learning for machining: how far can you trust it?

**Michael Forsyth**, December 2026

This is the full write-up behind the
[ML-machining-prediction](https://github.com/MichaelForsyth2000/ML-machining-prediction)
repository. The [README](../README.md) is the short version, and the wear
model can be tried in your browser on the [live wear check page](https://michaelforsyth2000.github.io/ML-machining-prediction/wear-check/). This report has
every result, the reasoning behind each decision, what went wrong along the
way, and the references.

## Contents

1. [Summary](#1-summary)
2. [Motivation](#2-motivation)
3. [Scope](#3-scope)
4. [Part 1: tool wear](#4-part-1-tool-wear)
5. [Wear API, web page and model card](#5-wear-api-web-page-and-model-card)
6. [LLM maintenance assistant and its evaluation](#6-llm-maintenance-assistant-and-its-evaluation)
7. [Part 2: cutting force](#7-part-2-cutting-force)
8. [Part 3: extrapolation](#8-part-3-extrapolation)
9. [Part 4: material constants from cutting forces](#9-part-4-material-constants-from-cutting-forces)
10. [Design decisions](#10-design-decisions)
11. [What went wrong and what I learned](#11-what-went-wrong-and-what-i-learned)
12. [What this means on the shop floor](#12-what-this-means-on-the-shop-floor)
13. [Limitations and future work](#13-limitations-and-future-work)
14. [Data and reproducing the results](#14-data-and-reproducing-the-results)
15. [References](#15-references)

## 1. Summary

I built four connected studies of machine learning for machining, each
asking the same question: does the model still work on something it hasn't
seen?

- **Tool wear (Part 1).** On a public high-speed milling dataset (3 tools,
  300 cuts), a random train/test split made sensor-based models look about
  twice as accurate as they are on a new tool (RMSE 14 to 16 µm against 28 to
  29 µm). On an unseen tool, simply counting cuts beat 98 hand-crafted
  features and a 1D CNN. Conformal intervals only kept their 90% promise
  when calibrated tool by tool, and then they were about ±60 µm wide.
- **Deployment.** I served the wear model as a FastAPI service in Docker,
  with an upload page that shows the estimate, its interval and a plain
  verdict (within, inspect or replace). An LLM assistant answers operator
  questions by calling the API. I evaluated it on 42 questions with known
  answers: Opus 5.5 and Haiku 5.5 each passed 40, and every failure involved
  a number the model itself never produced.
- **Cutting force (Part 2).** Learning only the correction to Kienzle's
  force law beat both Kienzle alone and pure ML on unseen synthetic
  materials (mean error 8.7% vs 9.9% and 18.1% for Fc), and kept the worst
  case small: a pure neural network was up to 990% out. On real titanium
  forces, the synthetic-trained correction cut the error from 7.9% to 5.7%
  with only 5 tests. On real steel it didn't help, because my synthetic
  built-up edge didn't match the real one.
- **Extrapolation (Part 3).** Using Oxley's machining theory (checked first
  against the real forces) to generate data for unusual materials, every ML
  model got worse with distance from its training data. For new cutting
  conditions, physics plus a neural network held 8.6% error outside the
  training region against 32% for trees. A convex hull is a useless test of
  "inside the training data" in 8 dimensions, so I used distance instead.
  Intervals whose width grows with that distance restored coverage from
  22 to 46% to 80 to 91%.

- **Material constants from forces (Part 4).** I turned Oxley's theory
  around and used Bayesian inference (MCMC) to find which Johnson-Cook
  constants are consistent with the real ETH forces, with uncertainty. The
  forces only pin down about two combinations of the five constants, so
  tensile-test priors do the rest. Oxley's sharp-tool assumption had to be
  fixed with an edge ploughing force first: without it the feed-force
  scatter was 69% and the constants were bent to hide the error. With it,
  held-out tests were predicted to 2.6 to 2.9% (cutting force) and 2.8 to
  8.6% (feed force), and the 90% intervals covered 85 to 90% of them. The
  data want titanium's thermal softening exponent at about 0.39, half the
  literature value, which I can't yet explain.

The thread through all four: how you validate matters more than which
model you pick, physics anchors stop ML failing badly, and an honest
uncertainty estimate has to be calibrated the same way the model will be
used.

## 2. Motivation

Papers on ML for machining often report excellent accuracy, but usually
from a random split of one dataset, where the model has already seen other
cuts from the same tool or material. In a factory, the model meets a new
tool, a new batch of material or a new alloy. I wanted to measure how much
of the published accuracy survives that, and what helps when it doesn't:
physics-based models, uncertainty estimates, or both.

I also wanted to show the whole path from a model to something usable: a
service with an interface, an assistant that explains the result in plain
English, and tests that check the assistant tells the truth.

## 3. Scope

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
- Extrapolation (Part 3) is judged against Oxley's theory, not against
  measurements. I checked Oxley against the real ETH forces first, so I
  know where it can be trusted (cutting force at normal speeds) and where
  it can't.
- Material constants (Part 4) are inferred from the real ETH forces, but
  through Oxley's model, so they are "the constants that make Oxley match
  the forces", not independent material measurements. Only Ti6Al4V has
  enough tests (88 at 36 feed/speed conditions) to say much; Ck45 has 20
  tests at 7 conditions.


## 4. Part 1: tool wear

### Data

The HMoTP dataset (Wang et al., 2024) records 3 end mills, each cutting
titanium alloy for 100 cuts. Each cut has 32,001 samples of three forces,
the spindle moment and three vibration channels, and the flank wear of both
flutes was measured after every cut. I use the mean of the two flutes as the
target. Wear follows the classic three-stage curve: fast initial wear, a
long steady stretch, then acceleration. T02 accelerates from about cut 78
and ends at 266 µm, against about 210 µm for the other two.

![Wear curves](../figures/wear_curves.png)

### Random splits overstate accuracy

![Random split vs leave-one-tool-out RMSE](../figures/headline_random_vs_loto.png)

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

![CNN leave-one-tool-out predictions](../figures/cnn_loto_predictions.png)

I trained a convolutional network on random 4,096-sample windows of the raw
signals. It reaches 27.7 µm leave-one-tool-out RMSE (T01 24.2, T02 32.0,
T03 26.4; one training seed): about the same as the feature models, and not
better than the cut count. It shows the same 10-cut block shifts as Ridge,
even though it never sees the hand-crafted features, so the shifts are in
the signals themselves.

### Conformal intervals only keep their promise with tool-based calibration

![Conformal intervals for Ridge](../figures/conformal_ridge.png)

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

## 5. Wear API, web page and model card

### The service

I serve the trained Ridge model with a small FastAPI app. Upload one cut's
signal CSV (columns `F_x, F_y, F_z, M_z, A_x, A_y, A_z`) and get back the
estimated flank wear with a 90% conformal interval (± 41.8 µm).

```json
{"wear_um": 111.9, "lower_um": 70.1, "upper_um": 153.7, "confidence": 0.9,
 "note": "Estimate of current flank wear for this cut. Calibrated on 3 tools; not a forecast."}
```

Run it with `docker build -t wear-api .` and `docker run -p 8000:8000 wear-api`,
or without Docker with `python3 -m pip install -e ".[api]"` and
`uvicorn ml_machining.api:app`, then open http://127.0.0.1:8000/.

The app rejects files with missing channels or fewer than 1,024 samples
with a clear error message, rather than returning a number it can't stand
behind. The Docker image gives the same result as running it locally
(111.9 µm for T01 cut 50).

### The upload page

![The upload page showing T02 cut 100](../figures/api_page.png)

Opening the service in a browser shows a simple page: pick or drag a cut's
CSV, set your wear limit, and see the estimate on a gauge with its interval
and a verdict:

- **Within the limit:** the whole interval is below the limit.
- **Inspect:** the interval straddles the limit, so the model can't say which
  side the tool is on.
- **Replace:** even the low end of the interval is over the limit.

The screenshot shows T02 cut 100. The estimate is 258.5 µm, but the interval
reaches 300.4 µm, just over the 300 µm limit, so the page says to inspect
rather than giving a false "fine". The page calls the same `/predict`
endpoint as the assistant, and it's plain HTML and JavaScript inside the
Python package, so it needs no extra libraries and works offline and in
Docker. Developers can use the interactive docs at `/docs`.

### A free public version

To let anyone try it without installing anything, I also publish the page
on GitHub Pages: [live wear check page](https://michaelforsyth2000.github.io/ML-machining-prediction/wear-check/). A free static host can't
run Python, so `scripts/build_web_demo.py` builds a version of the same page
that does the work in the browser: a JavaScript port of the 98 features
(including Welch's method, matching SciPy's windowing, overlap and
detrending) and the Ridge model exported as plain numbers. A test checks
that the JavaScript gives the same features and the same prediction as the
Python API, and another fails if the published page is out of date with the
model. On three real cuts the two match to the last digit (31.9, 133.2 and
258.5 µm). As a bonus, the visitor's file never leaves their computer.

I first tried Hugging Face Spaces, but hosting a Docker app there now needs
a paid plan, and a static page needs no server at all.

### Model card: tool wear model

| | |
|---|---|
| **Model** | Ridge regression (scikit-learn, α = 1, features standardised) on 98 hand-crafted time and frequency features of one cut's signals |
| **Output** | Current mean flank wear of the end mill (µm), with a 90% conformal interval of ± 41.8 µm |
| **Training data** | HMoTP high-speed milling dataset (Wang et al., 2024): 3 tools, 100 cuts each, one material, one machine, one set of sensors |
| **Intended use** | Demonstrating condition monitoring on data like HMoTP's; a decision aid that tells you when to inspect a tool |
| **Not for** | Forecasting remaining life (the model knows nothing about time); other machines, sensors, tools or materials without recalibration; replacing a physical inspection |
| **Accuracy on an unseen tool** | Leave-one-tool-out RMSE 28.4 µm (T01 20.3, T02 27.5, T03 35.4). A plain cut count does better (16.4 µm), but needs a known cut history |
| **Interval** | ± 41.8 µm is the 90% quantile of the leave-one-tool-out errors over all three tools. In a stricter nested test (calibrating on the training tools only), Ridge intervals covered 95% of an unseen tool's cuts but were about ± 60 µm wide |
| **Known weaknesses** | Errors come in blocks of about 10 cuts, probably workpiece batches, which shift the signals. Occasional single-cut spikes. Only 3 tools behind every number |
| **Version** | `models/wear_model.joblib`, trained by `scripts/train_service_model.py` |

The model card format follows Mitchell et al. (2019).


## 6. LLM maintenance assistant and its evaluation

### How it works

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

## 7. Part 2: cutting force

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

![Kienzle fit to the real ETH forces](../figures/eth_kienzle_fit.png)

The real data shows why Kienzle alone isn't enough: on titanium, slow
speeds sit above the fitted line and fast speeds below it (thermal
softening). On Ck45 the pattern is mixed, which the paper links to built-up
edge.

### Leave-one-material-out on synthetic materials

![Leave-one-material-out errors](../figures/force_lomo.png)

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

![Error vs number of real tests](../figures/eth_few_tests.png)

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

![Conformal intervals on real forces](../figures/eth_intervals.png)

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

## 8. Part 3: extrapolation

### Why this part

Parts 1 and 2 test on a new tool or material, but one that is still
broadly similar to the training data. In practice the question an engineer
asks is "can I trust this model on a material or cut nobody has tried?". To
test that properly I needed forces for materials well outside the training
range, which no dataset has. So I used a physics model to generate them.

### Oxley's theory, checked against real forces

![Oxley vs the real ETH forces](../figures/oxley_vs_eth.png)

Oxley's predictive machining theory (with the Johnson-Cook extension by
Lalwani et al., 2009) predicts cutting forces from first principles. It
takes the material's Johnson-Cook constants (how its strength changes with
strain, strain rate and temperature), its thermal properties and the
cutting conditions, and solves for the chip geometry and temperatures where
the stresses balance. It never sees a measured force.

The ETH paper measured the Johnson-Cook constants for both its materials,
so before trusting Oxley I compared it with every real test:

| Median error of Oxley vs measured | Fc | Ff |
|---|---|---|
| Ti6Al4V, feed above 0.1 mm | −9% | −47% |
| Ck45, feed above 0.1 mm, 60 m/min and faster | −7% | −15% |
| Ck45, feed above 0.1 mm, below 60 m/min | +49% | +88% |

Oxley gets titanium's cutting force right with no fitting at all. It misses
about half of titanium's feed force because it assumes a perfectly sharp
tool, and the real edges had a radius of about 38 µm (the ploughing force is
missing). On Ck45 it's good at normal speeds and far too high at low speed,
where built-up edge forms and Oxley is known to struggle with strongly
work-hardening steels. For 25 Ck45 tests at the lowest feeds and speeds it
found no solution at all. So I treat Oxley as a trustworthy stand-in for
cutting force at normal speeds, and nothing more.

### The set-up

I generated 80 materials by spreading the Johnson-Cook constants and thermal
properties around typical values, from ordinary to deliberately unusual,
and computed Oxley's forces for 40 random cuts on each (about 3,150 cuts).
I compared five models:

- **Merchant:** a textbook shear-plane model using the material's
  Johnson-Cook strength and a rough temperature estimate. Physics only.
- **Trees** and **ANN:** pure ML, as in Part 2.
- **Hybrid (trees)** and **Hybrid (ANN):** Merchant plus ML learning the
  correction.

Then two experiments: train on central materials and test on materials
further and further away; and train on a central region of feeds and speeds
and test on cuts outside it.

### How I measured "how far outside"

My first idea was a convex hull: the smallest convex shape around the
training data, with inside meaning interpolation and outside meaning
extrapolation. It works well in a few dimensions, but each material here is
described by 8 numbers, and in 8 dimensions a hull around a few dozen points
is almost empty. I checked this with random data: 30 training points, and
new points drawn from the same distribution. The share of new points inside
the hull was 68% in 2D, 31% in 4D and 0% in 8D. So in material space, every
test material looks like extrapolation, even ones right next to a training
material.

So I used both measures where each makes sense:

- **Materials (8 properties):** the distance to the nearest training
  material, with each property scaled by its spread so that MPa and W/mK are
  comparable. The hull is only reported as a label.
- **Cutting conditions (feed and speed, thousands of cuts):** the convex
  hull, which is meaningful in 2D, plus the same kind of distance.

I left insert geometry out. Oxley models rake angle, but not the edge
radius, and the Oxley check above showed that missing edge effects are
exactly where it's wrong, so adding them would mean inventing physics.

![Material space, A and B only](../figures/extrapolation_material_space.png)

This picture shows the trap. Looking only at the two strength constants,
16 of the 48 test materials sit inside the training hull and look safe, yet
some have large errors: they're unusual in a property the plot can't show.
Using all 8 properties, only 1 is inside.

### Results

![Error vs distance from the training data](../figures/extrapolation.png)

**New materials** (median % error on Fc, by distance to the nearest
training material):

| Distance | 0 to 1.5 | 1.5 to 2.5 | 2.5 to 3.5 | over 3.5 |
|---|---|---|---|---|
| Merchant | 33 | 27 | 30 | 30 |
| Trees | 4.4 | 5.5 | 8.7 | 25 |
| ANN | 11 | 25 | 66 | 308 |
| Hybrid (trees) | **2.5** | **4.1** | **7.6** | **25** |
| Hybrid (ANN) | 6.1 | 7.2 | 15 | 36 |

Every ML model gets steadily worse with distance; physics alone stays flat
but is never good. The pure neural network extrapolates wildly, as in
Part 2. Here the hybrid with trees is best, but only narrowly ahead of pure
trees: Merchant's simple temperature estimate misses how differently
unusual materials heat up, so the physics part doesn't carry as much of the
extrapolation as I hoped.

![Cutting conditions: training region and errors](../figures/extrapolation_hull.png)

**New cutting conditions** (median % error, cuts inside vs outside the
training hull):

| | Merchant | Trees | ANN | Hybrid (trees) | Hybrid (ANN) |
|---|---|---|---|---|---|
| Fc, inside | 22 | 3.4 | 5.7 | 2.5 | 3.6 |
| Fc, outside | 27 | 32 | 81 | 18 | **8.6** |
| Ff, inside | 41 | 5.1 | 7.6 | 5.0 | 3.9 |
| Ff, outside | 59 | 34 | 68 | 40 | **11** |

Here physics plus a neural network is the clear winner. The physics
handles how force scales with feed and speed, and the network adds a smooth
correction that carries on sensibly beyond the training data. Trees can't
do that: they stop changing at the edge of what they've seen. The largest
remaining errors are at very low speeds.

### Do the intervals warn you?

![Interval coverage and width vs distance](../figures/extrapolation_intervals.png)

I sized 90% conformal intervals for the best model in each experiment in
three ways:

- **Random:** calibrated on a random split of the training data, the usual
  default.
- **Grouped:** calibrated by holding out whole materials, or whole quarters
  of the feed and speed region, as in Part 1's tool-based calibration.
- **Distance:** grouped, but with a width that grows with distance from the
  training data. How fast it grows is learned from the calibration errors.

| Coverage of the furthest cases (target 90%) | Random | Grouped | Distance |
|---|---|---|---|
| New materials, Fc | 22% | 44% | **80%** |
| New cutting conditions, Fc | 46% | 57% | **91%** |

The random-split intervals still look tidy far from the data (about ±10 to
14%) but miss most of the time. The distance-scaled ones widen to about ±45%
there, which is the honest answer, and are narrower than the fixed ones
close to the training data (about ±10%). For far-out materials the feed
force still only reaches 70% coverage, so even this doesn't fully fix it.

### Limitations

The "truth" is Oxley, which is itself a simplified model, so these results
show how the models extrapolate relative to Oxley, not to real cutting. The
synthetic materials are random combinations of properties, some of which
may not correspond to a real alloy. One random split of materials and one
seed per model. The thermal softening exponent m for the two ETH materials
comes from the literature, because the paper didn't measure it.

## 9. Part 4: material constants from cutting forces

### Why this part

Part 3 ran Oxley's theory forwards: Johnson-Cook constants in, forces out.
In practice the question is often the other way round. You have forces
from a few test cuts and want the material model that explains them, for
example to set up a cutting simulation. Fitting the constants gives one set
of numbers but says nothing about how sure you can be of each one. So I
used Bayesian inference: start from what the tensile tests say (the
prior), see how the forces change that (the posterior), and get an
uncertainty on every constant and every prediction.

### What can the forces see?

![How each constant moves Oxley's forces](../figures/jc_sensitivity.png)

Before running any statistics, I scaled each of the five Johnson-Cook
constants (A, B, n, C, m) by 0.8 to 1.2, one at a time, and re-ran Oxley
at every feed and speed I would calibrate on. I only used tests where Part 3
showed Oxley is reasonable: feeds above 0.1 mm, and for Ck45 speeds of 60
m/min and above. That left 88 titanium tests at 36 feed/speed conditions,
and 7 conditions for Ck45.

- For titanium, the cutting force depends mainly on A and m, and the feed
  force on A (in the opposite direction) and n. C barely matters.
- Of the five singular values of the sensitivity matrix, two are large
  (3.6 and 2.4) and three are tiny (0.07 to 0.21). The forces really only
  determine **two combinations** of the five constants.
- B and m trade off strongly (correlation −0.87 for titanium), as do A and
  B for Ck45 (−0.86).

A least-squares fit would still return five confident-looking numbers.
This is the main reason to go Bayesian: where the forces say nothing, the
posterior should simply stay at the prior, and it should say so.

### A fast stand-in for Oxley

The MCMC needs the forces for hundreds of thousands of candidate sets of
constants. At about 30 ms per Oxley call and 36 conditions, that would take over a
week.
So I trained a small neural network (two layers of 64 tanh units) on 4,000
Oxley runs per material, spread over the constants and conditions with a
Latin hypercube. On runs it never saw, its median error was 0.3% (Fc) and
0.7% (Ff) for titanium, and 0.8% and 1.2% for Ck45. That's far smaller than
Oxley's own error against reality. It is also smooth, whereas Oxley's grid
solver moves in small steps that would make the sampler jitter.

![Surrogate vs Oxley](../figures/surrogate_check.png)

### The model

- **Prior:** each constant as a factor on its tensile-test value,
  log-normal, about ±10% for A, B, n and C (measured by ETH). The paper
  didn't measure m, so it got ±30% around the literature value.
- **Likelihood:** log(measured force) = log(predicted force) + noise, with
  the noise level for Fc and Ff also inferred.
- **Sampler:** emcee's ensemble sampler (Goodman and Weare, 2010), 32
  walkers × 20,000 steps. It copes well with correlated parameters, and
  the runs I checked were 86 to 174 autocorrelation times long (50 is the
  usual minimum).

First, a **recovery check**. I made fake titanium forces with the real
Oxley model, using known constants and a known edge force, and added noise.
The sampler found 8 of the 9 true values inside its 90% intervals, which
is about what 90% intervals should do. The feed-force edge coefficient came
out at 1.98 against a true 2.0.

### Oxley's missing feed force, done properly

With no correction, the constants have to explain all of Oxley's error.
For titanium, the feed-force scatter came out at **69%**. The constants
simply can't make up for Oxley missing half the feed force.

My first fix was a percentage bias on each force. It looked like it
converged, but titanium's m ended up squashed against the bottom of its
allowed range, with a very narrow interval. A posterior stuck against a
limit means the model is wrong somewhere. The missing force comes from the
rounded cutting edge ploughing the surface (Albrecht, 1960), and that adds
a roughly fixed amount per µm of edge radius, whatever the feed. A
percentage can't copy that, so the sampler bent m to fake the trend.

So I replaced the bias with a **ploughing force**: a coefficient (N/mm per
µm) times the edge radius ETH measured before each test, one coefficient
for Fc and one for Ff. This is the same idea as Kennedy and O'Hagan's
(2001) model discrepancy, but with a physical form instead of a free one.

| Scatter (sigma) | No correction | With edge force |
|---|---|---|
| Ti6Al4V, Fc | 10% | **3.8%** |
| Ti6Al4V, Ff | 69% | **14.7%** |
| Ck45, Fc | 8.3% | **3.7%** |
| Ck45, Ff | 10.7% | **3.0%** |

### What the forces say about the constants

![Prior vs posterior](../figures/jc_posterior.png)

| With edge force | Tensile / literature | Posterior median (90% interval) |
|---|---|---|
| Ti6Al4V A (MPa) | 867 | 1081 (947–1192) |
| Ti6Al4V B (MPa) | 344 | 292 (251–340) |
| Ti6Al4V n | 0.361 | 0.284 (0.248–0.323) |
| Ti6Al4V m | 0.8 | **0.39 (0.35–0.45)** |
| Ti6Al4V edge force Fc / Ff (N/mm per µm) | | 1.98 / 2.55 |
| Ck45 A (MPa) | 392 | 430 (373–495) |
| Ck45 m | 1.0 | 0.93 (0.75–1.17) |
| Ck45 edge force Fc / Ff (N/mm per µm) | | 0.89 / 2.20 |

- **Ck45 agrees with its tensile tests.** Every constant stays within its
  prior, so the cutting forces and the tensile tests tell the same story,
  within what 7 conditions can show.
- **Titanium wants much stronger thermal softening.** m comes out at about
  0.39, half the literature value of 0.8 and well outside the prior, with A
  about 25% higher to compensate (the two trade off strongly in the corner
  plot below). C stays at its prior, as F1 predicted.
- **The edge forces are the right size.** At a typical 38 µm edge, 2.55
  N/mm per µm is about 97 N/mm of extra feed force, which is roughly the
  gap Part 3 found.

![Titanium posterior, every pair of parameters](../figures/jc_corner_Ti6Al4V.png)

I can't yet say whether titanium's low m is real or whether m is covering
for Oxley's temperature model, which is empirical and was fitted to
steels. I planned to check it against ETH's measured chip temperatures, but
those turned out to be rough estimates from the tempering colours on steel
chips, so there are none for titanium. It stays an open question.

### Does it predict tests it hasn't seen?

![Held-out tests](../figures/jc_validation.png)

I split the feed/speed conditions into four groups, ran the MCMC on three,
and predicted the fourth with 90% posterior predictive intervals. These
include both the uncertainty in the constants and the scatter of a single
test. I held out whole conditions so repeats at the same feed and speed
couldn't leak between training and testing.

| Held-out tests | Median error, tensile constants (Part 3) | Median error, with edge force | 90% coverage | Median interval width |
|---|---|---|---|---|
| Ti6Al4V, Fc | 10.5% | **2.6%** | 89% | 13% |
| Ti6Al4V, Ff | 47.2% | **8.6%** | 88% | 52% |
| Ck45, Fc | 8.4% | **2.9%** | 85% | 15% |
| Ck45, Ff | 13.1% | **2.8%** | 90% | 11% |

The intervals are honest: 85 to 90% coverage, and Ck45's 85% comes from
just 20 tests. The comparison without the edge force shows why coverage
has to be read alongside width. For titanium's feed force it covered 95% of
tests, but only because its intervals were about 280% wide. That's honest,
but useless.

### Limitations

The constants are "the values that make Oxley match these forces", not
independent material measurements. Any error in Oxley's thermal model ends
up in m and A. Only the feeds and speeds where Oxley works were used, so
the posterior says nothing about low feeds or low-speed steel. Ck45 rests
on 7 conditions. The edge force is linear in edge radius and doesn't
depend on feed or speed, which is the simplest form that worked. One MCMC
run per model, although every chain passed the convergence check.

## 10. Design decisions

The main choices I made, why, and what I decided against.

### Across the project

- **Test on something new, every time.** Leave-one-tool-out in Part 1,
  leave-one-material-out in Part 2, deliberate extrapolation in Part 3. A
  model is only useful if it works on the next tool or material, and random
  splits hide exactly that.
- **Intervals, not just predictions.** I used conformal prediction because
  it wraps any model and promises coverage without assuming a distribution.
  The promise only holds if calibration data looks like the test data, so I
  always calibrate the same way I test (by tool, by material, by distance).
- **Real, documented data where possible.** I rejected a large simulated
  milling database and a force dataset without cutting conditions. Synthetic
  data is only used where no real data could answer the question, and the
  README says so each time.
- **Data is downloaded, never committed.** The datasets aren't mine to
  redistribute and are large. The tests run on small fake data generated on
  the fly, so CI needs no downloads.

### Part 1: tool wear

- **Cut number as a baseline only, never as an input.** It has a 0.99 rank
  correlation with wear, so as an input it would make every model look good
  while saying nothing about what the sensors show. As a baseline it sets
  the bar the sensor models have to beat.
- **Hand-crafted features first, then a CNN.** 98 time and frequency
  features are interpretable and standard in condition monitoring. The CNN
  on raw signals checks whether the features were the limitation. It
  wasn't: the CNN showed the same 10-cut shifts.
- **Ridge and random forest.** With 300 cuts, a simple linear and a simple
  non-linear model are the right baselines. Anything bigger would overfit.
- **Random windows for the CNN.** Training on random 4,096-sample windows
  turns 200 training cuts into many examples; predicting the mean of 8
  windows steadies the output.
- **Causal smoothing.** Wear can only increase, so I tried a running
  monotonic smoother. It only uses past cuts, so it could run live.

### Wear API and assistant

- **Serve Ridge, not the forest or CNN.** Its accuracy on unseen tools was
  similar, and it's small, fast and needs no GPU. The ±41.8 µm interval comes
  from leave-one-tool-out errors.
- **FastAPI and Docker.** Standard tools, automatic interactive docs, and
  the same result on any machine.
- **A plain web page, served by the API itself.** HTML and JavaScript
  stored in the Python package, with no frontend framework, so it works
  offline and in Docker with nothing extra to install. It calls the same
  `/predict` endpoint as everything else, and the verdict compares the whole
  interval with the limit, not just the estimate.
- **A static, in-browser copy for the public demo.** Free to host forever,
  nothing to keep running, and no uploaded data to look after. The cost is a
  second implementation of the features, so a test pins it to the Python.
- **The LLM never produces numbers.** It calls the API and reports what
  comes back. It declines forecasts, because the model estimates current
  wear only and knows nothing about time.
- **Code checks the numbers; an LLM judge only checks the wording.** Number
  checks are exact and free in code. Only "which verdict was given?" needs a
  judge. I used a 200 µm limit in the evaluation so that all three verdicts
  actually occur.

### Part 2: cutting force

- **Kienzle as the physics.** It's the industry-standard force model: two
  constants per material, and it scales sensibly with chip thickness.
- **Learn the correction, in log space.** The ML predicts
  log(measured / Kienzle), so it only learns what Kienzle misses, and
  corrections are multiplicative ("10% low at high speed") rather than
  fixed amounts in newtons.
- **Synthetic materials for the leave-one-material-out test.** Two real
  materials can't test generalisation to a third. I tuned the synthetic
  effects so Kienzle misses them by about as much as it misses the real
  data, and say clearly that they're assumptions.
- **ETH data for the real check.** It has hundreds of tests per material,
  documented conditions, measured edge radii and measured material
  constants, under an open licence.
- **Refit Kienzle on the real tests.** The synthetic data supplies the
  shape of the correction; a few real tests set the level. Applying the
  synthetic correction directly gave 13 to 106% errors.
- **A fair physics competitor.** I added Kienzle with a speed term, so the
  hybrid had to beat improved physics, not just the basic formula.
- **Trees, then a neural network.** Trees were the default for mixed inputs
  and small data. I tested a network to see whether the choice mattered;
  alone it was much worse, inside the hybrid it was similar.
- **No interval with fewer than 9 tests.** A 90% conformal interval needs
  at least 9 calibration points, so the code returns an infinite interval
  rather than a falsely confident one.

### Part 3: extrapolation

- **Oxley as the truth, checked first.** It's the only way to get forces for
  materials nobody has tested. Checking it against real forces first showed
  where its results mean something.
- **Merchant as the hybrid's physics, not Oxley.** If the hybrid's physics
  were the same model as the truth, the ML would have nothing to learn.
  Merchant is simpler and different, like real physics compared with a real
  process.
- **Distance for materials, convex hull for cutting conditions.** The hull
  is empty in 8 dimensions but meaningful in 2 (see above).
- **No insert geometry.** Oxley has no edge radius, and inventing one would
  test my assumptions, not the models.
- **Intervals that widen with distance.** A fixed width is calibrated for
  the average case. Scaling it by distance from the training data is a
  simple, transparent fix that I could check directly.

### Part 4: material constants from forces

- **Bayesian, not a best fit.** The sensitivity check showed the forces
  only see about two combinations of five constants. A least-squares fit
  would still return five confident-looking numbers; the posterior shows
  which ones the data actually moved and which just stayed at the prior.
- **Tensile-test priors.** ETH measured A, B, n and C, so ignoring them
  would throw information away. m wasn't measured, so it got a wide prior.
- **A neural surrogate for the MCMC.** Running Oxley inside the sampler
  would take over a week. The surrogate takes seconds, is within about 1%
  of Oxley, and is smooth where Oxley steps.
- **Recovery check before real data.** Fake forces from Oxley with known
  constants and a known edge force. If the method couldn't find those, the
  real results would mean nothing.
- **Edge force as physics, not a fudge factor.** The measured edge radius
  is in the data and ploughing is a known mechanism, so a force per µm of
  radius explains Oxley's error instead of hiding it in the constants.
- **Whole conditions held out.** Otherwise repeats at the same feed and
  speed would leak between training and testing.

## 11. What went wrong and what I learned

Not everything worked first time. These are the moments that changed how I
approached the rest of the project.

- **My first explanation for the tool-wear errors was wrong.** I assumed
  each unseen tool was simply offset from the others, so a per-tool
  correction would fix it. Plotting the predictions cut by cut showed
  something else: the errors jump in blocks of about 10 cuts, at the same
  cut numbers for every tool. The CNN, which never sees my features, shows
  the same jumps, so the shift is in the signals themselves, most likely
  workpiece batches. Lesson: plot the errors before deciding what's causing
  them.
- **I expected the sensor features to beat a cut count. They didn't.**
  Under a random split they matched it; on an unseen tool they were almost
  twice as bad. That made the validation design the headline of Part 1,
  not the model.
- **The default way of calibrating intervals broke silently.** Random-split
  calibration gave tidy intervals that covered only 55 to 65% of a new tool's
  cuts. Nothing in the code warns you. I only caught it because I measured
  coverage under the same split I used for testing.
- **A neural network on its own extrapolated wildly.** On an unusual
  synthetic material it was 990% out, where trees were "only" 94% out.
  Putting the same network inside a physics model brought its worst case
  down to 34%. That changed how I'd use neural networks in engineering:
  as a correction to physics, not a replacement for it.
- **Reusing a synthetic correction directly on real data failed.**
  Errors of 13 to 106%. The fix was to treat the synthetic model as the
  *shape* of the correction and refit the Kienzle constants on a few real
  tests.
- **My synthetic physics was only right for one of two real materials.**
  The softening assumption matched titanium; the built-up edge assumption
  didn't match Ck45. I report both, because the failure is the honest limit
  of synthetic training data.
- **The convex hull idea didn't survive 8 dimensions.** I liked it as a
  test of "inside the training data", but a quick experiment showed that
  in 8D almost no new point falls inside, even when drawn from the same
  distribution. Testing an idea on random data before building on it saved
  me from a misleading Part 3.
- **The LLM assistant once made up a failure.** Asked about a cut that
  doesn't exist, it said the model had returned an error, without calling
  any tool. A prompt rule and better error messages fixed it, and the
  episode became a category in the evaluation harness. In the final
  evaluation, every failure was still about numbers: one model did its own
  subtraction, the other invented an average.
- **I trusted Oxley only after checking it.** Comparing it with the real
  forces showed it is good for cutting force at normal speeds, misses half
  of titanium's feed force (no edge radius) and is badly wrong for steel at
  low speeds. Without that check, Part 3's "truth" would have been
  unexamined.
- **A posterior stuck against a limit was the model telling me it was
  wrong.** My first fix for Oxley's missing feed force was a percentage
  bias. The MCMC seemed to converge, but titanium's m sat exactly at the
  bottom of its allowed range with a suspiciously narrow interval. The
  missing force is a fixed amount per µm of edge radius, not a percentage,
  so the sampler bent m to fake the trend. A ploughing force instead cut
  the feed-force scatter from 28% to 15% and freed m. Lesson: a tight
  posterior isn't a good one if it's pressed against a wall.
- **A check I planned couldn't be done, and that was worth knowing.** I
  wanted to test titanium's low m against ETH's chip temperatures. Reading
  the paper properly showed they are rough estimates from tempering colours,
  in °C, between 200 and 360 °C, and for steel only. I'd also labelled
  them as kelvin in Part 2. I dropped the check and fixed the label.

## 12. What this means on the shop floor

The numbers matter because they map onto decisions.

- **When to change a tool.** Changing too early throws away usable tool
  life and adds changeover time. Changing too late risks the surface finish
  and, in titanium aerospace parts, scrapping an expensive workpiece. A
  single wear estimate hides that trade-off; an interval turns it into a
  three-way rule (carry on, inspect, replace). With a ± 42 µm interval and a
  300 µm limit, the model asks for an inspection from about 258 µm of
  estimated wear. That margin is the price of honest uncertainty, and
  narrowing it means calibrating on your own machine's tools.
- **Validation is a cost question too.** A model validated on a random
  split would have promised an RMSE of about 16 µm and delivered 28 µm on
  a new tool. A maintenance schedule built on the first number would change
  tools too late.
- **Fewer trial cuts for a new material.** On real titanium, the hybrid
  fitted on 5 tests predicted the cutting force more accurately (5.7% median
  error) than plain Kienzle fitted on 80 tests (6.8%), and its intervals
  were narrower. Trial cuts cost material, machine
  time and an engineer's time, so needing fewer of them is a real saving,
  provided the synthetic physics suits the material.
- **Knowing when not to trust the model.** Part 3 shows that the distance
  from a new material to the training data predicts how wrong the model
  will be. Checking that distance before using a model on a new alloy is
  cheap, and widening the interval with distance turns "the model doesn't
  know" into a number a planner can act on.

## 13. Limitations and future work

**Limitations.** Every part has a small evidence base: 3 tools in Part 1,
2 real materials in Parts 2 and 4, and a physics model as the truth in
Part 3.
Most results come from one seed or one random split. The synthetic effects
in Part 2 are my assumptions. I assumed the HMoTP wear units are µm and
didn't use the sampling rate. The assistant evaluation has 42 questions and
one run per model, so one answer moves a score by about 2 points, and the
judge (Opus 5.5) also grades its own answers on the wording checks.

**What I'd do next:**

- Repeat Part 1 on a second wear dataset, ideally a different machine, to
  see whether the 10-cut batch effect is specific to HMoTP.
- Features relative to each tool's first cuts, to cancel tool and batch
  offsets.
- Add Part 4's edge ploughing term to the Part 3 physics, so the
  extrapolation study covers edge radius too.
- Explain titanium's low m: measure chip or tool temperatures with a
  pyrometer or IR camera, or use a model with a better thermal description,
  and see whether m moves back towards 0.8.
- Several seeds and splits for every result, with spread reported.
- Host the full API (not just the page) so other programs can call it; the
  assistant stays local, because it needs an API key.


## 14. Data and reproducing the results

### Getting the data

#### Part 1: HMoTP high-speed milling (Shandong University)

The data isn't redistributed here. To get it:

1. Download the "HMoTP 2024" folder from the
   [authors' Google Drive](https://drive.google.com/drive/folders/1eBhTSXMd8jVITfQoJifC50fE_NIFqb89).
2. Place it at `data/raw/HMoTP 2024/`.
3. Check it with `python3 scripts/prepare_data.py`.

> R. Wang, Q. Song, Y. Peng et al., "Toward digital twins for high-performance
> manufacturing", *Robotics and Computer-Integrated Manufacturing*, 88 (2024) 102723.
> doi:10.1016/j.rcim.2024.102723

Dataset: doi:10.17632/6j9gdnfffj.1 (Mendeley Data, CC BY 4.0).

#### Part 2: ETH Zürich orthogonal cutting (Ti6Al4V and Ck45)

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

### Running everything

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

Part 3 (Oxley's check needs the ETH data; the rest doesn't):

```
python3 scripts/validate_oxley.py              # Oxley vs real ETH forces
python3 scripts/make_jc_forces.py              # 80 materials (~2 min)
python3 scripts/run_extrapolation.py           # new materials and conditions
python3 scripts/plot_material_space.py
python3 scripts/run_extrapolation_intervals.py # intervals out of distribution
```

Part 4 (needs the ETH data, plus `python3 -m pip install -e ".[bayes]"`):

```
python3 scripts/check_jc_sensitivity.py  # which constants the forces can see (~1 min)
python3 scripts/train_surrogate.py       # neural surrogate of Oxley (~5 min)
python3 scripts/run_jc_mcmc.py           # recovery check + MCMC (~3 min)
python3 scripts/validate_jc.py           # held-out conditions (~5 min)
```

The notebook in `notebooks/` reads only the committed `results/` and
`figures/`, so it runs without downloading the data.

### Try it without downloading anything

Part 2 runs in one command with no download (about 20 seconds):

```
python3 scripts/demo_cutting_force.py
```

It generates 20 synthetic materials, runs leave-one-material-out, and then
predicts a new condition for an unseen material from just 10 tests, with
90% intervals. GitHub Actions runs it on every push.

### Use your own data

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

### Tests

```
python3 -m pytest
```

The tests run on small fake data generated on the fly (a tiny dataset with
the same file layout as HMoTP, a few synthetic materials for Part 2,
quick Oxley checks for Part 3, and a known formula standing in for Oxley
so the Part 4 MCMC can be checked against a known answer), so they need no real data. GitHub Actions runs them, plus the Part 2 demo, on
every push with Python 3.10 and 3.14.

## 15. References

**Data**

1. R. Wang, Q. Song, Y. Peng et al., "Toward digital twins for
   high-performance manufacturing", *Robotics and
   Computer-Integrated Manufacturing*, 88 (2024) 102723.
   doi:10.1016/j.rcim.2024.102723. Dataset: doi:10.17632/6j9gdnfffj.1
   (Mendeley Data, CC BY 4.0).
2. H. Klippel, S. Süssmaier, Y. Zhang, K. Wegener, M. Kuffa, "Large-scale
   investigation of dry orthogonal cutting experiments Ti6Al4V and Ck45",
   *International Journal of Advanced Manufacturing Technology*, 135 (2024)
   2871–2908. doi:10.1007/s00170-024-14597-2 (CC BY 4.0).

**Machining physics**

3. O. Kienzle, "Die Bestimmung von Kräften und Leistungen an spanenden
   Werkzeugen und Werkzeugmaschinen", *VDI-Z*, 94 (1952) 299–305.
4. M. E. Merchant, "Mechanics of the metal cutting process. I. Orthogonal
   cutting and a type 2 chip", *Journal of Applied Physics*, 16 (1945)
   267–275.
5. P. L. B. Oxley, *Mechanics of Machining: An Analytical Approach to
   Assessing Machinability*, Ellis Horwood, 1989.
6. D. I. Lalwani, N. K. Mehta, P. K. Jain, "Extension of Oxley's predictive
   machining theory for Johnson and Cook flow stress model", *Journal of
   Materials Processing Technology*, 209 (2009) 5305–5312.
7. G. R. Johnson, W. H. Cook, "A constitutive model and data for metals
   subjected to large strains, high strain rates and high temperatures",
   *Proceedings of the 7th International Symposium on Ballistics*, The
   Hague, 1983, 541–547.
8. W.-S. Lee, C.-F. Lin, "High-temperature deformation behaviour of Ti6Al4V
   alloy evaluated by high strain-rate compression tests", *Journal of
   Materials Processing Technology*, 75 (1998) 127–136.
9. S. P. F. C. Jaspers, J. H. Dautzenberg, "Material behaviour in
   conditions similar to metal cutting: flow stress in the primary shear
   zone", *Journal of Materials Processing Technology*, 122 (2002) 322–330.

**Machine learning and uncertainty**

10. V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random
    World*, Springer, 2005.
11. J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, L. Wasserman,
    "Distribution-free predictive inference for regression", *Journal of
    the American Statistical Association*, 113 (2018) 1094–1111.
12. A. N. Angelopoulos, S. Bates, "Conformal prediction: a gentle
    introduction", *Foundations and Trends in Machine Learning*, 16 (2023)
    494–591.
13. R. Balestriero, J. Pesenti, Y. LeCun, "Learning in high dimension always
    amounts to extrapolation", arXiv:2110.09485, 2021.
14. J. Willard, X. Jia, S. Xu, M. Steinbach, V. Kumar, "Integrating
    scientific knowledge with machine learning for engineering and
    environmental systems", *ACM Computing Surveys*, 55 (2022) article 66.
15. F. Pedregosa et al., "Scikit-learn: machine learning in Python",
    *Journal of Machine Learning Research*, 12 (2011) 2825–2830.
16. G. Ke et al., "LightGBM: a highly efficient gradient boosting decision
    tree", *Advances in Neural Information Processing Systems*, 30 (2017).
17. A. Paszke et al., "PyTorch: an imperative style, high-performance deep
    learning library", *Advances in Neural Information Processing Systems*,
    32 (2019).

**Evaluation and reporting**

18. M. Mitchell et al., "Model cards for model reporting", *Proceedings of
    the Conference on Fairness, Accountability, and Transparency* (FAT*
    '19), 2019, 220–229.
19. L. Zheng et al., "Judging LLM-as-a-judge with MT-Bench and Chatbot
    Arena", *Advances in Neural Information Processing Systems*, 36 (2023).

**Bayesian calibration (Part 4)**

20. P. Albrecht, "New developments in the theory of the metal-cutting
    process. Part I: the ploughing process in metal cutting", *Journal of
    Engineering for Industry*, 82 (1960) 348–357.
21. M. C. Kennedy, A. O'Hagan, "Bayesian calibration of computer models",
    *Journal of the Royal Statistical Society: Series B*, 63 (2001) 425–464.
22. J. Goodman, J. Weare, "Ensemble samplers with affine invariance",
    *Communications in Applied Mathematics and Computational Science*, 5
    (2010) 65–80.
23. D. Foreman-Mackey, D. W. Hogg, D. Lang, J. Goodman, "emcee: the MCMC
    hammer", *Publications of the Astronomical Society of the Pacific*, 125
    (2013) 306–312.
24. M. D. McKay, R. J. Beckman, W. J. Conover, "A comparison of three
    methods for selecting values of input variables in the analysis of
    output from a computer code", *Technometrics*, 21 (1979) 239–245.
