"""Split-conformal prediction intervals, calibrated by random split or by tool."""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict

CALIBRATIONS = ["random", "tool"]


def conformal_quantile(residuals, alpha=0.1):
    """Error size that (1 - alpha) of calibration errors stay under, with the small-sample correction."""
    n = len(residuals)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.quantile(np.abs(residuals), level, method="higher")


def loto_intervals(table, model, columns, alpha=0.1):
    """For each held-out tool: predict it, and build intervals from two kinds of calibration error."""
    y = table["wear_mean"].to_numpy()
    X = table[columns].to_numpy()
    groups = table["tool"].to_numpy()
    out = table[["tool", "cut", "wear_mean"]].copy()

    for tool in np.unique(groups):
        test = groups == tool
        train = ~test
        fitted = clone(model).fit(X[train], y[train])
        pred = fitted.predict(X[test])
        out.loc[test, "pred"] = pred

        for name in CALIBRATIONS:
            if name == "random":
                cv, cal_groups = KFold(5, shuffle=True, random_state=0), None
            else:
                cv, cal_groups = LeaveOneGroupOut(), groups[train]
            cal_pred = cross_val_predict(clone(model), X[train], y[train], cv=cv, groups=cal_groups)
            q = conformal_quantile(y[train] - cal_pred, alpha)
            out.loc[test, f"lower_{name}"] = pred - q
            out.loc[test, f"upper_{name}"] = pred + q
    return out


def coverage_table(intervals):
    """Fraction of cuts whose true wear lies inside the interval, and the mean width."""
    rows = []
    for name in CALIBRATIONS:
        lower, upper = intervals[f"lower_{name}"], intervals[f"upper_{name}"]
        inside = intervals["wear_mean"].between(lower, upper)
        row = {"calibration": name, "coverage": inside.mean(), "width": (upper - lower).mean()}
        for tool, hit in inside.groupby(intervals["tool"]):
            row[f"coverage_{tool}"] = hit.mean()
        rows.append(row)
    return rows

