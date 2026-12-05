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
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_machining.kienzle import fit_kienzle, kienzle_force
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


def make_ann():
    """A small neural network (multilayer perceptron): two hidden layers of 64 neurons.

    Unlike trees, a network needs its inputs on similar scales, so a
    StandardScaler comes first. early_stopping holds back 10% of the training
    data and stops when the error on it stops improving, to limit overfitting.
    """
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=2000,
                     early_stopping=True, random_state=0),
    )


LEARNERS = {"trees": make_tree, "ANN": make_ann}


def fit_hybrid(tests, force, learner="trees"):
    """Train the residual model: it learns log(measured / Kienzle)."""
    target = np.log(tests[f"{force}_N_mm"].to_numpy() / kienzle_baseline(tests, force))
    return LEARNERS[learner]().fit(features(tests), target)


def predict_hybrid(model, tests, force):
    """Kienzle times the learned correction."""
    return kienzle_baseline(tests, force) * np.exp(model.predict(features(tests)))


def lomo_predictions(tests, force, learner="trees"):
    """Predictions of all three models for every test, each made with its material held out."""
    X = features(tests)
    y = tests[f"{force}_N_mm"].to_numpy()
    out = pd.DataFrame({"material": tests["material"], "measured": y})
    out["Kienzle"] = kienzle_baseline(tests, force)
    out["Pure ML"] = np.nan
    out["Hybrid"] = np.nan

    for train, test in LeaveOneGroupOut().split(X, y, tests["material"]):
        pure = LEARNERS[learner]().fit(X[train], np.log(y[train]))
        out.loc[out.index[test], "Pure ML"] = np.exp(pure.predict(X[test]))
        hybrid = fit_hybrid(tests.iloc[train], force, learner)
        out.loc[out.index[test], "Hybrid"] = predict_hybrid(hybrid, tests.iloc[test], force)
    return out


def percent_errors(predictions):
    """Mean absolute % error of each model, per held-out material."""
    errors = {m: (predictions[m] - predictions["measured"]).abs() / predictions["measured"]
              for m in MODELS}
    table = pd.DataFrame(errors).assign(material=predictions["material"])
    return 100 * table.groupby("material")[MODELS].mean()



# --- Using the synthetic residual model on a real material ---------------------

FEW_TEST_MODELS = ["Kienzle", "Kienzle + speed", "Hybrid"]


def fit_kienzle_constants(tests):
    """Fit k11 and mc for both forces from a handful of measured tests."""
    constants = {}
    for force, (k11, mc) in KIENZLE_COLUMNS.items():
        constants[k11], constants[mc] = fit_kienzle(tests["h_mm"], tests[f"{force}_N_mm"])
    return constants


def fit_speed_law(tests, force):
    """Kienzle with a speed term: log F = a + b log h + c log vc, fitted by least squares."""
    A = np.column_stack([np.ones(len(tests)), np.log(tests["h_mm"]), np.log(tests["vc_m_min"])])
    coefs, *_ = np.linalg.lstsq(A, np.log(tests[f"{force}_N_mm"]), rcond=None)
    return coefs


def predict_speed_law(coefs, tests):
    A = np.column_stack([np.ones(len(tests)), np.log(tests["h_mm"]), np.log(tests["vc_m_min"])])
    return np.exp(A @ coefs)


def few_test_predictions(train, test, residual_model, force):
    """Predict `test` from only the measured tests in `train` (same material).

    Kienzle:          k11 and mc fitted to the training tests.
    Kienzle + speed:  the same plus a speed exponent (a simple physics upgrade).
    Hybrid:           the residual model trained on synthetic materials supplies
                      the shape of the correction (how force changes with speed
                      and edge radius); Kienzle is then refitted to the training
                      tests with that correction divided out, so the real data
                      sets the overall level.
    """
    constants = fit_kienzle_constants(train)
    train, test = train.assign(**constants), test.assign(**constants)
    k11, mc = KIENZLE_COLUMNS[force]
    measured = train[f"{force}_N_mm"]

    correction_train = np.exp(residual_model.predict(features(train)))
    correction_test = np.exp(residual_model.predict(features(test)))
    k11_h, mc_h = fit_kienzle(train["h_mm"], measured / correction_train)

    return {
        "Kienzle": kienzle_force(test["h_mm"], constants[k11], constants[mc]),
        "Kienzle + speed": predict_speed_law(fit_speed_law(train, force), test),
        "Hybrid": kienzle_force(test["h_mm"], k11_h, mc_h) * correction_test,
    }


# --- Conformal intervals from a handful of tests -------------------------------


def conformal_interval(train, test, residual_model, force, coverage=0.9):
    """Predictions with 90% intervals, sized from the training tests alone.

    Each training test is left out in turn, the models are refitted on the
    rest and the left-out test is predicted (leave-one-out). The errors, as
    log(measured / predicted), show how far off each model is on a test it
    has not seen. The interval is the prediction times exp(+/- q), where q
    is the conformal quantile of those errors.

    With n tests the quantile is the ceil((n + 1) * coverage)-th smallest
    error. For 90% that needs at least 9 tests: with fewer, no finite
    interval can promise 90%, and q is infinite.
    """
    n = len(train)
    loo_errors = {model: [] for model in FEW_TEST_MODELS}
    for i in range(n):
        rest, left_out = train.drop(index=train.index[i]), train.iloc[[i]]
        predicted = few_test_predictions(rest, left_out, residual_model, force)
        measured = left_out[f"{force}_N_mm"].to_numpy()
        for model in FEW_TEST_MODELS:
            loo_errors[model].append(abs(np.log(measured / predicted[model]))[0])

    rank = int(np.ceil((n + 1) * coverage))
    predictions = few_test_predictions(train, test, residual_model, force)
    intervals = {}
    for model, center in predictions.items():
        q = np.sort(loo_errors[model])[rank - 1] if rank <= n else np.inf
        intervals[model] = (center, center * np.exp(-q), center * np.exp(q))
    return intervals
