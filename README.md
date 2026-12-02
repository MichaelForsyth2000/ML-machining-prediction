# ML Machining Prediction

![tests](https://github.com/MichaelForsyth2000/ML-machining-prediction/actions/workflows/tests.yml/badge.svg)

Machine learning for machining: cutting force and tool wear prediction.

## Status

🚧 Work in progress. Part 1 (tool wear) has data loading, feature
extraction and baseline models with honest validation. The CNN, conformal
intervals and Part 2 (cutting force) are still to come.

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

## Results so far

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

## Planned

- 1D convolutional neural network (PyTorch) on the raw signals, compared
  against the feature-based models
- Conformal prediction intervals for wear estimates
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
