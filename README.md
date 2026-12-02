# ML Machining Prediction

Machine learning for machining: cutting force and tool wear prediction.

## Status

🚧 Work in progress.

## Planned

- Tool wear prediction from milling force and vibration signals
- Random split vs leave-one-tool-out validation
- 1D convolutional neural network (PyTorch) compared against a feature-based baseline
- Conformal prediction intervals for wear estimates

## Data

Uses the HMoTP high-speed milling dataset (Shandong University).
The data is not redistributed here; a download script will be provided.

> R. Wang, Q. Song, Y. Peng et al., "Toward digital twins for high-performance
> manufacturing", *Robotics and Computer-Integrated Manufacturing*, 88 (2024) 102723.
> doi:10.1016/j.rcim.2024.102723

## Licence

Code: MIT. Data: see the original authors' terms.