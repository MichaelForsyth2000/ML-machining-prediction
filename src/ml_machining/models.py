"""Models and validation schemes for tool wear prediction."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

META_COLUMNS = ["tool", "cut", "wear_mean"]


def feature_columns(table):
    """All sensor feature columns, excluding tool, cut number and the target."""
    return [c for c in table.columns if c not in META_COLUMNS]


def get_models(table):
    """Each model with the columns it is allowed to use."""
    sensors = feature_columns(table)
    return {
        "Cut number only": (LinearRegression(), ["cut"]),
        "Ridge": (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), sensors),
        "Random forest": (RandomForestRegressor(n_estimators=300, random_state=0), sensors),
    }


def get_splitters():
    """The two validation schemes being compared."""
    return {
        "Random 5-fold": KFold(n_splits=5, shuffle=True, random_state=0),
        "Leave-one-tool-out": LeaveOneGroupOut(),
    }


def evaluate(table):
    """Cross-validated errors for every model under every split, overall and per tool."""
    y = table["wear_mean"].to_numpy()
    groups = table["tool"].to_numpy()
    results = []
    for split_name, splitter in get_splitters().items():
        use_groups = groups if isinstance(splitter, LeaveOneGroupOut) else None
        for model_name, (model, columns) in get_models(table).items():
            X = table[columns].to_numpy()
            pred = cross_val_predict(model, X, y, cv=splitter, groups=use_groups)
            row = {
                "split": split_name,
                "model": model_name,
                "rmse": root_mean_squared_error(y, pred),
                "mae": mean_absolute_error(y, pred),
            }
            for tool in np.unique(groups):
                mask = groups == tool
                row[f"rmse_{tool}"] = root_mean_squared_error(y[mask], pred[mask])
            results.append(row)
    return pd.DataFrame(results)

def loto_predictions(table):
    """Leave-one-tool-out predictions from every model, one row per cut."""
    y = table["wear_mean"].to_numpy()
    groups = table["tool"].to_numpy()
    out = table[["tool", "cut", "wear_mean"]].copy()
    for model_name, (model, columns) in get_models(table).items():
        X = table[columns].to_numpy()
        out[model_name] = cross_val_predict(model, X, y, cv=LeaveOneGroupOut(), groups=groups)
    return out

def smooth_monotonic(pred, window=5):
    """Rolling median of the last `window` predictions, then never decreasing."""
    rolling = pd.Series(pred).rolling(window, min_periods=1).median()
    return np.maximum.accumulate(rolling.to_numpy())


def smooth_by_tool(preds, column, window=5):
    """Apply smooth_monotonic to one prediction column, separately for each tool in cut order."""
    smoothed = pd.Series(index=preds.index, dtype=float)
    for _, d in preds.sort_values("cut").groupby("tool"):
        smoothed.loc[d.index] = smooth_monotonic(d[column].to_numpy(), window)
    return smoothed
