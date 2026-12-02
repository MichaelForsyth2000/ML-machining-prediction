# ML Machining Prediction

Machine learning for machining: cutting force and tool wear prediction.

## Status

🚧 Work in progress.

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

## Planned

- Tool wear prediction from milling force and vibration signals
- Random split vs leave-one-tool-out validation
- 1D convolutional neural network (PyTorch) compared against a feature-based baseline
- Conformal prediction intervals for wear estimates
- Kienzle residual-learning cutting force model across several materials,
  tested with leave-one-material-out validation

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

## Licence

Code: MIT. Data: CC BY 4.0, owned by the original authors (see above).