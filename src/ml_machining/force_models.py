"""Three ways to predict cutting forces on a material the model has never seen.

1. Kienzle:  the physics formula alone, using the material's handbook constants.
2. Pure ML:  a gradient-boosted tree model that learns force directly from
             cutting conditions and material properties, with no physics.
3. Hybrid:   Kienzle first, then the same kind of ML model learns only the
             correction (the "residual") that Kienzle misses.

All three are scored with leave-one-material-out: train on every material
except one, predict the one left out, repeat for each material.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import LeaveOneGroupOut

from ml_machining.kienzle import kienzle_force
from ml_machining.synthetic import CONDITION_FEATURES, MATERIAL_FEATURES

# Which handbook constants go with which force
KIENZLE_COLUMNS = {"Fc": ("k11_c", "mc_c"), "Ff": ("k11_f", "mc_f")}
MODELS = ["Kienzle", "Pure ML", "Hybrid"]


def features(tests):
    """Model inputs: cutting conditions plus material properties (logs for h and speed)."""
    X = tests[CONDITION_FEATURES + MATERIAL_FEATURES].copy()
    X["h_mm"] = np.log(X["h_mm"])
    X["vc_m_min"] = np.log(X["vc_m_min"])
    return X.to_numpy()


def kienzle_baseline(tests, force):
    """Force from the Kienzle formula with each material's handbook constants."""
    k11, mc = KIENZLE_COLUMNS[force]
    return kienzle_force(tests["h_mm"], tests[k11], tests[mc]).to_numpy()


def make_tree():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)


def fit_hybrid(tests, force):
    """Train the residual model: it learns log(measured / Kienzle)."""
    target = np.log(tests[f"{force}_N_mm"].to_numpy() / kienzle_baseline(tests, force))
    return make_tree().fit(features(tests), target)


def predict_hybrid(model, tests, force):
    """Kienzle times the learned correction."""
    return kienzle_baseline(tests, force) * np.exp(model.predict(features(tests)))


def lomo_predictions(tests, force):
    """Predictions of all three models for every test, each made with its material held out."""
    X = features(tests)
    y = tests[f"{force}_N_mm"].to_numpy()
    out = pd.DataFrame({"material": tests["material"], "measured": y})
    out["Kienzle"] = kienzle_baseline(tests, force)
    out["Pure ML"] = np.nan
    out["Hybrid"] = np.nan

    for train, test in LeaveOneGroupOut().split(X, y, tests["material"]):
        pure = make_tree().fit(X[train], np.log(y[train]))
        out.loc[out.index[test], "Pure ML"] = np.exp(pure.predict(X[test]))
        hybrid = fit_hybrid(tests.iloc[train], force)
        out.loc[out.index[test], "Hybrid"] = predict_hybrid(hybrid, tests.iloc[test], force)
    return out


def percent_errors(predictions):
    """Mean absolute % error of each model, per held-out material."""
    errors = {m: (predictions[m] - predictions["measured"]).abs() / predictions["measured"]
              for m in MODELS}
    table = pd.DataFrame(errors).assign(material=predictions["material"])
    return 100 * table.groupby("material")[MODELS].mean()

