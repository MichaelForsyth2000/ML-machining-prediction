# ML Machining Prediction

![tests](https://github.com/MichaelForsyth2000/ML-machining-prediction/actions/workflows/tests.yml/badge.svg)

Machine learning for machining (tool wear and cutting force), tested on
tools, materials and cutting conditions the models haven't seen.

**Try it:** [live wear check page](https://michaelforsyth2000.github.io/ML-machining-prediction/wear-check/). Upload one cut's signals and
see the estimated tool wear, with nothing to install.

**Full write-up:** [docs/report.md](docs/report.md) has every result, the
reasoning behind each decision, what went wrong, and the references.

## In 30 seconds

- **A random train/test split made my tool-wear models look twice as
  accurate as they are.** On an unseen tool, the error doubled (RMSE about
  15 µm → 28 µm), and a simple cut count beat 98 sensor features and a CNN.
- **Physics plus ML beat either one alone.** Learning only the correction to
  Kienzle's cutting-force law gave the lowest error on unseen materials and
  stopped the worst cases: a neural network on its own was up to 990% out.
  On real titanium, 5 test cuts were enough to beat plain Kienzle fitted on
  80.
- **Honest uncertainty, measured.** Conformal intervals only kept their 90%
  promise when calibrated the way the model is used: by tool, by material,
  or growing with distance from the training data (22–46% → 80–91% coverage
  on the furthest cases).
- **Material constants with error bars.** Bayesian inference (MCMC) on
  real titanium and steel forces, through Oxley's theory and a neural
  surrogate of it. Adding the cutting edge's ploughing force cut the
  held-out error from 47% to 8.6% on titanium's feed force, with 90%
  intervals that covered 85 to 90% of unseen tests.
- **From model to tool.** A FastAPI service in Docker with an upload page,
  plus an LLM maintenance assistant that calls it, evaluated on 42 questions
  with known answers (40/42 for both Opus 5.5 and Haiku 5.5).

**Skills shown:** Python, scikit-learn, PyTorch, signal processing,
physics-informed ML (Kienzle, Merchant, Oxley with Johnson-Cook), Bayesian
inference and MCMC (emcee), surrogate modelling, conformal prediction, out-of-distribution testing, FastAPI, Docker, pytest and GitHub
Actions, LLM tool use with the Claude API, LLM evaluation.

![Random split vs leave-one-tool-out RMSE](figures/headline_random_vs_loto.png)

## What's in here

| Part | Question | Data | Headline |
|---|---|---|---|
| 1. Tool wear | Does a wear model work on a new tool? | HMoTP milling, 3 tools, 300 cuts (real) | Validation design matters more than the model |
| Wear API + assistant | Can an operator use it safely? | Part 1 model | Upload page, verdicts, LLM that never invents numbers |
| 2. Cutting force | Does physics + ML work on a new material? | 30 synthetic materials + real Ti6Al4V and Ck45 forces | Hybrid wins where its physics is right |
| 3. Extrapolation | How far outside the training data can you trust it? | 80 materials, forces from Oxley's theory | Error grows with distance; intervals must too |
| 4. Material constants | Which Johnson-Cook constants do real forces support? | Real Ti6Al4V and Ck45 forces via Oxley | Forces pin down 2 of 5 constants; fix the physics before trusting the fit |

The Part 1 walkthrough is in
[notebooks/part1_tool_wear.ipynb](notebooks/part1_tool_wear.ipynb).

## Key results

**Tool wear on an unseen tool** (RMSE, µm):

| | Random 5-fold | Leave-one-tool-out |
|---|---|---|
| Cut number only (baseline) | 14.4 | **16.4** |
| Ridge regression (98 features) | 15.9 | 28.4 |
| Random forest | 14.3 | 29.4 |
| 1D CNN on raw signals | | 27.7 |

**Cutting force on an unseen material** (synthetic, mean / worst % error on Fc):

| Kienzle | Pure ML (trees) | Pure ML (neural network) | Hybrid |
|---|---|---|---|
| 9.9 / 17.4 | 18.1 / 93.5 | 75.6 / 989 | **8.7 / 13.0** |

**Extrapolating to new cutting conditions** (median % error on Fc,
inside / outside the training region):

| Merchant | Trees | Neural network | Hybrid (trees) | Hybrid (neural network) |
|---|---|---|---|---|
| 22 / 27 | 3.4 / 32 | 5.7 / 81 | 2.5 / 18 | 3.6 / **8.6** |

![Error vs distance from the training data](figures/extrapolation.png)

**Inferring Johnson-Cook constants from real forces** (held-out feed and
speed conditions, median % error / 90% interval coverage):

| | Fc, Ti6Al4V | Ff, Ti6Al4V | Fc, Ck45 | Ff, Ck45 |
|---|---|---|---|---|
| Tensile-test constants, sharp tool | 10.5 / – | 47.2 / – | 8.4 / – | 13.1 / – |
| Posterior, with edge ploughing force | **2.6 / 89%** | **8.6 / 88%** | **2.9 / 85%** | **2.8 / 90%** |

![Prior vs posterior for each constant](figures/jc_posterior.png)

## Wear check page

**[Open the live page](https://michaelforsyth2000.github.io/ML-machining-prediction/wear-check/)**

![The upload page showing T02 cut 100](figures/api_page.png)

Upload one cut's signals and get the estimated flank wear, its 90%
interval and a verdict: within the limit, inspect, or replace. Here the
estimate is 258.5 µm but the interval reaches just past the 300 µm limit, so
the page says to inspect rather than giving a false all-clear.

The live version runs entirely in your browser: a JavaScript copy of the
feature code and the model's coefficients, tested to give exactly the same
answers as the Python API. Your file is never uploaded. A sample cut can be
downloaded from the dataset authors' Google Drive (linked on the page).

## Quick start

```
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev,api]"
```

Run the Part 2 demo (no download, about 20 seconds):

```
python3 scripts/demo_cutting_force.py
```

Start the wear API and open http://127.0.0.1:8000/:

```
uvicorn ml_machining.api:app
# or: docker build -t wear-api . && docker run -p 8000:8000 wear-api
```

Run the tests (fake data, no download needed):

```
python3 -m pytest
```

Every other script, the maintenance assistant and the evaluation harness
are covered in [section 14 of the report](docs/report.md#14-data-and-reproducing-the-results).

## Data

The datasets aren't redistributed here. The scripts expect them in
`data/raw/`; see the report for download steps.

- **HMoTP high-speed milling:** R. Wang, Q. Song, Y. Peng et al., *Robotics
  and Computer-Integrated Manufacturing*, 88 (2024) 102723.
  doi:10.1016/j.rcim.2024.102723. Dataset doi:10.17632/6j9gdnfffj.1
  (CC BY 4.0).
- **ETH Zürich orthogonal cutting, Ti6Al4V and Ck45:** H. Klippel et al.,
  *Int J Adv Manuf Technol*, 135 (2024) 2871–2908.
  doi:10.1007/s00170-024-14597-2 (CC BY 4.0).

## Scope

This is a portfolio project that demonstrates methods, not a validated
production tool. Part 1 uses 3 tools from one study, Part 2 trains on
synthetic materials built on my own assumptions, Part 3 is judged
against a physics model rather than measurements, and Part 4's constants
are only as good as Oxley's model. The report says where
each result can and can't be trusted.

## Licence

Code: MIT. Data: CC BY 4.0, owned by the original authors.
