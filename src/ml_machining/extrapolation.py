"""Part 3: how far outside its training materials can a force model be trusted?

Materials are described by their Johnson-Cook flow stress constants and
thermal properties. Oxley's theory (oxley.py) supplies the "true" forces, so
we can generate as many materials as we like, including ones well outside
the range the models are trained on.

Two ways to say how far a test material is from the training materials:

- distance: Euclidean distance to the nearest training material, after
  scaling each property by the training materials' spread (a z-score), so
  that MPa and W/mK are comparable. 0 means "same as a training material".
- convex hull: whether the material lies inside the smallest convex shape
  that encloses all training materials. Inside means interpolation, outside
  means extrapolation. In 8 dimensions almost everything is outside, which
  is why the distance is the main measure and the hull is only a label.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from ml_machining.force_models import LEARNERS
from ml_machining.oxley import oxley_forces

# What describes a material (rho_cp = density x specific heat, MJ/m^3K)
MATERIAL_FEATURES = ["A", "B", "n", "C", "m", "k", "rho_cp", "T_melt"]

# Typical value and spread of each property, roughly spanning published
# Johnson-Cook sets for steels, titanium, nickel and aluminium alloys.
# "log" properties vary by a factor rather than by an amount.
PROPERTY_RANGES = {
    #          centre   spread  log?   limits
    "A":      (500,     0.45,   True,  (100, 2000)),
    "B":      (500,     0.45,   True,  (100, 2000)),
    "n":      (0.30,    0.10,   False, (0.05, 0.8)),
    "C":      (0.015,   0.008,  False, (0.002, 0.06)),
    "m":      (1.0,     0.20,   False, (0.5, 1.8)),
    "k":      (25,      0.80,   True,  (4, 250)),
    "rho_cp": (3.5,     0.50,   False, (2.0, 5.5)),
    "T_melt": (1700,    150,    False, (900, 2200)),
}


def make_jc_materials(n, seed=0, max_radius=3.5):
    """Invent n materials, spread from the centre of property space outwards.

    Each material is a random direction times a radius drawn evenly between 0
    and max_radius (in units of each property's spread), so there are
    materials at every distance from typical values to unusual ones.
    """
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(n, len(PROPERTY_RANGES)))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = rng.uniform(0, max_radius, n)
    z = direction * radius[:, None]

    materials = pd.DataFrame({"material": [f"J{i:02d}" for i in range(n)], "radius": radius})
    for i, (name, (centre, spread, is_log, (low, high))) in enumerate(PROPERTY_RANGES.items()):
        value = centre * np.exp(spread * z[:, i]) if is_log else centre + spread * z[:, i]
        materials[name] = np.clip(value, low, high)
    return materials


def as_oxley_material(row):
    """Convert one material row to the dict oxley_forces() expects."""
    cp = 500.0  # any split of rho_cp into rho and cp gives the same Oxley result
    return {"A": row["A"], "B": row["B"], "n": row["n"], "C": row["C"], "m": row["m"],
            "eps_dot_ref": 1.0, "T_melt": row["T_melt"], "T_room": 293.0,
            "rho": row["rho_cp"] * 1e6 / cp, "cp": cp, "k": row["k"]}


def simulate_jc_forces(materials, tests_per_material=40, seed=1):
    """Oxley forces for random cutting conditions on each material (rake 0 deg).

    Feeds 0.02-0.5 mm and speeds 15-800 m/min: wider than the ETH tests, so
    there is room to test extrapolation in the cutting conditions too.
    Cuts where Oxley finds no consistent solution are dropped.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for material in materials.to_dict("records"):
        oxley_material = as_oxley_material(material)
        h = np.exp(rng.uniform(np.log(0.02), np.log(0.5), tests_per_material))
        vc = np.exp(rng.uniform(np.log(15), np.log(800), tests_per_material))
        for h_i, vc_i in zip(h, vc):
            forces = oxley_forces(oxley_material, h_i, vc_i)
            rows.append({"material": material["material"], "h_mm": h_i, "vc_m_min": vc_i,
                         "Fc_N_mm": forces["Fc"], "Ff_N_mm": forces["Ff"]})
    tests = pd.DataFrame(rows).dropna()
    return tests.merge(materials, on="material")


# --- Distance from the training materials -------------------------------------


def scaled(materials, reference):
    """Material properties as z-scores relative to the reference (training) materials.
    log-ranged properties are logged first."""
    def prepare(df):
        X = df[MATERIAL_FEATURES].astype(float).copy()
        for name, (_, _, is_log, _) in PROPERTY_RANGES.items():
            if is_log:
                X[name] = np.log(X[name])
        return X.to_numpy()
    ref = prepare(reference)
    return (prepare(materials) - ref.mean(axis=0)) / ref.std(axis=0)


def nearest_distance(materials, training):
    """Distance from each material to its nearest training material (z-score units)."""
    X, T = scaled(materials, training), scaled(training, training)
    return np.sqrt(((X[:, None, :] - T[None, :, :]) ** 2).sum(-1)).min(axis=1)


def condition_distance(tests, training_tests):
    """Distance from each cut to the nearest training cut in (log feed, log speed),
    scaled by the training cuts' spread."""
    def prepare(df):
        return np.log(df[["h_mm", "vc_m_min"]].to_numpy(dtype=float))
    ref = prepare(training_tests)
    mean, std = ref.mean(axis=0), ref.std(axis=0)
    X, T = (prepare(tests) - mean) / std, (ref - mean) / std
    return np.sqrt(((X[:, None, :] - T[None, :, :]) ** 2).sum(-1)).min(axis=1)


def in_convex_hull(points, hull_points):
    """True for each point that is a weighted average of the hull points.

    A point is inside the convex hull if it can be written as
    sum(w_i * x_i) with all w_i >= 0 and sum(w_i) = 1. That is a linear
    programme: we only ask whether any such weights exist.
    """
    hull_points = np.asarray(hull_points, dtype=float)
    A_eq = np.vstack([hull_points.T, np.ones(len(hull_points))])
    inside = []
    for p in np.asarray(points, dtype=float):
        result = linprog(np.zeros(len(hull_points)), A_eq=A_eq, b_eq=np.r_[p, 1],
                         bounds=(0, None), method="highs")
        inside.append(result.status == 0)
    return np.array(inside)


# --- Models -------------------------------------------------------------------

FORCES = ["Fc", "Ff"]
MODELS = ["Merchant", "Trees", "ANN", "Hybrid (trees)", "Hybrid (ANN)"]
FRICTION_ANGLE = np.radians(30)   # a typical value; the hybrid learns the rest


def merchant_forces(tests):
    """A simple physics estimate: Merchant's shear-plane model with Johnson-Cook strength.

    Shear angle from Merchant's minimum-energy rule, phi = 45 deg - (friction
    - rake)/2, with a fixed typical friction angle. The shear-plane flow stress
    comes from Johnson-Cook at that strain, a strain rate of 10,000/s and the
    temperature the shear work would raise the chip to if 80% of it stayed in
    the chip (iterated, because hotter means softer means less work). Much
    simpler than Oxley: no tool-chip contact zone and no speed-dependent heat
    flow, which is what the hybrid's ML has to learn.
    """
    rake = np.radians(tests["rake_deg"]) if "rake_deg" in tests else 0.0
    phi = np.pi / 4 - (FRICTION_ANGLE - rake) / 2
    gamma = np.cos(rake) / (np.sin(phi) * np.cos(phi - rake))      # shear strain
    strain = gamma / np.sqrt(3)
    T = np.full(len(tests), 293.0)
    for _ in range(10):
        T_star = np.clip((T - 293) / (tests["T_melt"] - 293), 0, 0.95)
        flow = ((tests["A"] + tests["B"] * strain ** tests["n"])
                * (1 + tests["C"] * np.log(1e4)) * (1 - T_star ** tests["m"]))
        k_shear = flow / np.sqrt(3)                                   # MPa
        T = 293 + 0.8 * k_shear * gamma / tests["rho_cp"]              # MPa / (MJ/m^3K) = K
    R = k_shear * tests["h_mm"] / (np.sin(phi) * np.cos(phi + FRICTION_ANGLE - rake))
    return {"Fc": np.asarray(R * np.cos(FRICTION_ANGLE - rake)),
            "Ff": np.asarray(R * np.sin(FRICTION_ANGLE - rake))}


def features(tests):
    X = tests[["h_mm", "vc_m_min", *MATERIAL_FEATURES]].astype(float).copy()
    for name in ["h_mm", "vc_m_min", "A", "B", "k"]:
        X[name] = np.log(X[name])
    return X.to_numpy()


def extrapolation_predictions(train, test):
    """Train every model on `train`, predict `test`. Returns one row per test cut."""
    X_train, X_test = features(train), features(test)
    prior_train, prior_test = merchant_forces(train), merchant_forces(test)
    out = test[["material", "h_mm", "vc_m_min"]].copy()
    for force in FORCES:
        y = train[f"{force}_N_mm"].to_numpy()
        out[f"{force}_measured"] = test[f"{force}_N_mm"].to_numpy()
        out[f"{force}_Merchant"] = prior_test[force]
        for learner, label in [("trees", "Trees"), ("ANN", "ANN")]:
            pure = LEARNERS[learner]().fit(X_train, np.log(y))
            out[f"{force}_{label}"] = np.exp(pure.predict(X_test))
            hybrid = LEARNERS[learner]().fit(X_train, np.log(y / prior_train[force]))
            out[f"{force}_Hybrid ({label.lower() if label == 'Trees' else label})"] = (
                prior_test[force] * np.exp(hybrid.predict(X_test)))
    return out


def material_errors(predictions):
    """Mean absolute % error per test material, model and force."""
    rows = []
    for force in FORCES:
        for model in MODELS:
            err = (100 * (predictions[f"{force}_{model}"] / predictions[f"{force}_measured"] - 1).abs())
            for material, e in err.groupby(predictions["material"]):
                rows.append({"material": material, "force": force, "model": model,
                             "error_pct": e.mean()})
    return pd.DataFrame(rows)


# --- The two experiments ------------------------------------------------------

TRAIN_RADIUS = 1.75                   # materials this close to typical are "central"
TRAIN_FEED_MM = (0.05, 0.2)           # training region for the cutting conditions
TRAIN_SPEED_M_MIN = (40, 250)


def split_materials(materials, seed=0):
    """Training materials: 75% of the central ones. Test: everything else, so
    the test set runs from interpolation (the other central 25%) to far-out."""
    central = materials[materials["radius"] < TRAIN_RADIUS]
    train = central.sample(frac=0.75, random_state=seed)
    return train, materials[~materials["material"].isin(train["material"])]


def material_experiment(tests, materials):
    """Train on central materials, test on the rest. One row per test material,
    model and force, with its distance and whether it is inside the hull."""
    train_m, test_m = split_materials(materials)
    train = tests[tests["material"].isin(train_m["material"])]
    test = tests[tests["material"].isin(test_m["material"])]
    errors = material_errors(extrapolation_predictions(train, test))
    where = pd.DataFrame({
        "material": test_m["material"].to_numpy(),
        "distance": nearest_distance(test_m, train_m),
        "inside_hull": in_convex_hull(scaled(test_m, train_m), scaled(train_m, train_m)),
    })
    return errors.merge(where, on="material")


def condition_experiment(tests, materials, seed=0):
    """Same training materials, but only cuts inside a central box of feed and
    speed. Test on cuts outside the box, plus 20% of the box held back.
    One row per test cut, with errors for every model and force."""
    train_m, _ = split_materials(materials)
    cuts = tests[tests["material"].isin(train_m["material"])].reset_index(drop=True)
    in_box = (cuts["h_mm"].between(*TRAIN_FEED_MM)
              & cuts["vc_m_min"].between(*TRAIN_SPEED_M_MIN))
    held_back = in_box & (np.random.default_rng(seed).random(len(cuts)) < 0.2)
    train, test = cuts[in_box & ~held_back], cuts[~in_box | held_back]

    predictions = extrapolation_predictions(train, test)
    log_conditions = lambda df: np.log(df[["h_mm", "vc_m_min"]].to_numpy(dtype=float))
    predictions["distance"] = condition_distance(test, train)
    predictions["inside_hull"] = in_convex_hull(log_conditions(test), log_conditions(train))
    for force in FORCES:
        for model in MODELS:
            predictions[f"{force}_{model}_error_pct"] = 100 * (
                predictions[f"{force}_{model}"] / predictions[f"{force}_measured"] - 1).abs()
    return predictions, train
