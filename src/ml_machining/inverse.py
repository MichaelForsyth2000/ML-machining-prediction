"""Inferring Johnson-Cook constants from measured cutting forces (Part 4).

Part 3 ran Oxley's theory forwards: Johnson-Cook (JC) constants in, forces
out. Part 4 runs it backwards: given the forces measured at ETH, which JC
constants are consistent with them, and how sure can we be?

Step F1 (this file, so far) answers two groundwork questions:
- which ETH tests to learn from: only where Oxley was reasonable in Part 3
- which constants the forces can actually see: if changing a constant
  barely moves the forces, or two constants move them in the same way,
  the data cannot pin them down, however clever the statistics.
"""

import numpy as np
import pandas as pd

from ml_machining.oxley import ETH_RAKE_DEG, oxley_forces

JC_PARAMS = ["A", "B", "n", "C", "m"]
FORCES = ["Fc", "Ff"]


def calibration_tests(tests):
    """The usable ETH tests where Oxley's theory is close enough to learn from.

    Part 3 (step E1) found Oxley far off at feeds of 0.1 mm and below (the
    edge radius ploughs and Oxley assumes a sharp tool) and for Ck45 below
    60 m/min (built-up edge, tiny shear angles). Those tests are left out.
    """
    measured = tests[["Fc_N_mm", "Ff_N_mm", "edge_radius_um"]].notna().all(axis=1)
    keep = tests["usable"] & measured & (tests["f_mm"] > 0.1)
    keep &= (tests["material"] != "Ck45") | (tests["vc_m_min"] >= 60)
    return tests[keep].reset_index(drop=True)


def cutting_conditions(tests):
    """The distinct (feed, speed) pairs. Oxley ignores the edge radius, so
    repeated tests at the same feed and speed get the same prediction."""
    return (tests[["f_mm", "vc_m_min"]].drop_duplicates()
            .sort_values(["f_mm", "vc_m_min"]).reset_index(drop=True))


def predict_forces(material, conditions):
    """Oxley's Fc and Ff (N/mm) for each cutting condition: array (n_conditions, 2)."""
    out = [oxley_forces(material, c.f_mm, c.vc_m_min, ETH_RAKE_DEG)
           for c in conditions.itertuples()]
    return np.array([[r["Fc"], r["Ff"]] for r in out])


def sweep(material, conditions, param, factors):
    """Oxley's forces as one JC constant is scaled by each factor, all others
    kept: array (n_factors, n_conditions, 2)."""
    return np.stack([predict_forces({**material, param: material[param] * f}, conditions)
                     for f in factors])


def elasticity(factors, forces):
    """% change in force per % change in the constant, for each condition and force.

    Fitted as the slope of log(force) against log(factor) across the whole
    sweep, not from two nearby points: Oxley solves on a grid, so its output
    moves in small steps and a two-point derivative would mostly measure those.
    """
    x = np.log(factors)
    y = np.log(forces).reshape(len(factors), -1)
    ok = np.isfinite(y)
    slopes = np.full(y.shape[1], np.nan)
    for j in range(y.shape[1]):
        if ok[:, j].sum() >= 3:
            slopes[j] = np.polyfit(x[ok[:, j]], y[ok[:, j], j], 1)[0]
    return slopes.reshape(forces.shape[1:])


def identifiability(jacobian):
    """How well the constants can be told apart, assuming every log-force is
    measured with the same error.

    jacobian: elasticities, one row per (condition, force), one column per
    constant. Returns the singular values (small = a combination of constants
    the forces barely see) and the correlation between the constants' estimates
    (near +-1 = two constants trade off against each other).
    """
    J = jacobian[np.isfinite(jacobian).all(axis=1)]
    singular = np.linalg.svd(J, compute_uv=False)
    cov = np.linalg.pinv(J.T @ J)
    sd = np.sqrt(np.diag(cov))
    return singular, cov / np.outer(sd, sd)


# ---------------------------------------------------------------------------
# Step F2: a fast, smooth surrogate of Oxley's theory
# ---------------------------------------------------------------------------
# MCMC needs the forces for tens of thousands of candidate sets of constants.
# Oxley takes ~30 ms per cut, so 36 conditions x 50,000 steps would take about
# 15 hours. A small neural network trained on a few thousand Oxley runs gives
# the same answer in microseconds, and it is smooth, where Oxley moves in
# small grid steps that would make the MCMC jitter.

# Each constant is described by its factor on the tensile-test value. The
# surrogate is trained over this box, which must comfortably cover the
# priors used in F3: A, B and n come from tensile tests; C was measured at
# low strain rates only and m is from the literature, so both get wider ranges.
FACTOR_RANGES = {"A": (0.6, 1.4), "B": (0.6, 1.4), "n": (0.6, 1.4),
                 "C": (0.5, 2.0), "m": (0.4, 2.0)}


def condition_box(conditions):
    """The (log feed, log speed) ranges covered by a set of cutting conditions."""
    return {"log_f": tuple(np.log(conditions["f_mm"]).agg(["min", "max"])),
            "log_vc": tuple(np.log(conditions["vc_m_min"]).agg(["min", "max"]))}


def sample_design(box, n_runs, seed=0):
    """Latin hypercube over the 5 constant factors and the 2 cutting conditions.

    A Latin hypercube spreads points evenly along every axis, so a few
    thousand runs cover the 7-dimensional box far better than random draws.
    """
    from scipy.stats import qmc

    ranges = [FACTOR_RANGES[p] for p in JC_PARAMS] + [box["log_f"], box["log_vc"]]
    low, high = np.array(ranges).T
    unit = qmc.LatinHypercube(d=len(ranges), seed=seed).random(n_runs)
    design = pd.DataFrame(low + unit * (high - low), columns=JC_PARAMS + ["log_f", "log_vc"])
    design["f_mm"] = np.exp(design.pop("log_f"))
    design["vc_m_min"] = np.exp(design.pop("log_vc"))
    return design


def run_design(material, design):
    """Oxley's Fc and Ff for every row of a design (factors + conditions).
    Rows where Oxley finds no solution are dropped."""
    forces = []
    for row in design.itertuples():
        constants = {p: material[p] * getattr(row, p) for p in JC_PARAMS}
        r = oxley_forces({**material, **constants}, row.f_mm, row.vc_m_min, ETH_RAKE_DEG)
        forces.append((r["Fc"], r["Ff"]))
    runs = design.assign(Fc=[f[0] for f in forces], Ff=[f[1] for f in forces])
    return runs.dropna().reset_index(drop=True)


def surrogate_inputs(factors, f_mm, vc_m_min):
    """Network inputs: log of each factor plus log feed and log speed.
    factors: (n, 5); f_mm and vc_m_min: (n,)."""
    return np.column_stack([np.log(factors), np.log(f_mm), np.log(vc_m_min)])


def fit_surrogate(runs, seed=0):
    """A small neural network mapping (constants, conditions) to log Fc and log Ff.

    tanh units keep the output smooth, which the MCMC sampler needs. Logs
    make the error relative (1% of a small force counts the same as 1% of a
    large one), matching the relative errors used in the likelihood later.
    """
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = surrogate_inputs(runs[JC_PARAMS].to_numpy(), runs["f_mm"], runs["vc_m_min"])
    y = np.log(runs[FORCES].to_numpy())
    net = MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", alpha=1e-4,
                       learning_rate_init=3e-3, max_iter=4000, tol=1e-7,
                       n_iter_no_change=50, random_state=seed)
    y_scaler = StandardScaler().fit(y)
    model = make_pipeline(StandardScaler(), net).fit(X, y_scaler.transform(y))
    return {"model": model, "y_scaler": y_scaler}


def surrogate_predict(surrogate, factors, f_mm, vc_m_min):
    """Predicted Fc and Ff (N/mm), one row of factors per (feed, speed): (n, 2)."""
    X = surrogate_inputs(factors, f_mm, vc_m_min)
    log_forces = surrogate["y_scaler"].inverse_transform(surrogate["model"].predict(X))
    return np.exp(log_forces)


def surrogate_forces(surrogate, factors, conditions):
    """Predicted Fc and Ff (N/mm) for each set of factors at every condition.

    factors: (k, 5) array, one row per candidate set of constants.
    Returns (k, n_conditions, 2). All k x n_conditions cases go through the
    network in one call, which is what makes the MCMC fast.
    """
    factors = np.atleast_2d(factors)
    k, n = len(factors), len(conditions)
    forces = surrogate_predict(surrogate, np.repeat(factors, n, axis=0),
                               np.tile(conditions["f_mm"].to_numpy(), k),
                               np.tile(conditions["vc_m_min"].to_numpy(), k))
    return forces.reshape(k, n, 2)


# ---------------------------------------------------------------------------
# Step F3: Bayesian calibration with MCMC
# ---------------------------------------------------------------------------
# Everything is sampled on a log scale: log(factor on the tensile value) for
# each constant, the edge-force coefficients (optional, not logged), log noise.

# Prior spread (standard deviation of the log factor): about +-10% for the
# constants the ETH tensile tests measured, +-30% for m, which the paper did
# not fit (literature value).
PRIOR_SD = {"A": 0.1, "B": 0.1, "n": 0.1, "C": 0.1, "m": 0.3}

# Oxley assumes a perfectly sharp tool. A real edge (ETH measured its radius
# before every test, ~10-60 um) also ploughs and rubs the surface, adding a
# force that grows with the edge radius but hardly with the feed (Albrecht
# 1960). In the "with edge" model that force is
#     F_edge = coefficient x edge radius     (N/mm per um, separately for Fc, Ff)
# with a flat prior between 0 and EDGE_MAX, instead of being forced into the
# Johnson-Cook constants. (A first try with a % bias factor pushed m to the
# edge of its range: a % error cannot copy a fixed extra force.)
EDGE_MAX = 10.0
LOG_SIGMA_RANGE = (np.log(0.01), np.log(1.0))   # 1% to 100% relative scatter


def parameter_names(with_edge):
    edge = ["edge_Fc", "edge_Ff"] if with_edge else []
    return JC_PARAMS + edge + ["sigma_Fc", "sigma_Ff"]


def make_log_posterior(surrogate, tests, with_edge):
    """log(prior x likelihood) for a batch of parameter vectors (one per row).

    Columns: 5 log factors on the tensile constants, then (with_edge) the two
    edge coefficients, then log sigma for Fc and Ff. Likelihood:
        log(measured) = log(Oxley surrogate + edge coefficient x edge radius) + noise
    with noise ~ Normal(0, sigma) separately for Fc and Ff. Working in logs
    makes the noise relative (sigma = 0.1 means about 10% scatter).
    """
    conditions = cutting_conditions(tests)
    key = list(zip(conditions["f_mm"], conditions["vc_m_min"]))
    which = np.array([key.index(k) for k in zip(tests["f_mm"], tests["vc_m_min"])])
    log_measured = np.log(tests[["Fc_N_mm", "Ff_N_mm"]].to_numpy())
    radius = tests["edge_radius_um"].to_numpy()[:, None]           # (n_tests, 1)
    prior_sd = np.array([PRIOR_SD[p] for p in JC_PARAMS])
    low, high = np.log(np.array([FACTOR_RANGES[p] for p in JC_PARAMS])).T

    def log_posterior(theta):
        theta = np.atleast_2d(theta)
        log_factors, log_sigma = theta[:, :5], theta[:, -2:]
        edge = theta[:, 5:7] if with_edge else np.zeros((len(theta), 2))
        log_p = -0.5 * np.sum((log_factors / prior_sd) ** 2, axis=1)

        # Outside the surrogate's box, negative edge forces or silly noise: impossible
        inside = (np.all((log_factors > low) & (log_factors < high), axis=1)
                  & np.all((edge >= 0) & (edge < EDGE_MAX), axis=1)
                  & np.all((log_sigma > LOG_SIGMA_RANGE[0]) & (log_sigma < LOG_SIGMA_RANGE[1]),
                           axis=1))
        out = np.full(len(theta), -np.inf)
        if inside.any():
            oxley = surrogate_forces(surrogate, np.exp(log_factors[inside]), conditions)
            predicted = oxley[:, which, :] + edge[inside, None, :] * radius[None]
            residual = log_measured[None] - np.log(predicted)
            sigma = np.exp(log_sigma[inside])
            log_like = (-0.5 * np.sum((residual / sigma[:, None, :]) ** 2, axis=(1, 2))
                        - len(tests) * np.sum(log_sigma[inside], axis=1))
            out[inside] = log_p[inside] + log_like
        return out

    return log_posterior


def run_mcmc(log_posterior, with_edge, n_walkers=32, n_steps=20000, burn_in=5000, seed=0):
    """Sample the posterior with emcee's affine-invariant ensemble sampler.

    32 walkers move together; each proposes a jump along the line to another
    walker, which copes well with the strong correlations found in F1.
    Returns the samples after burn-in in natural units: constant factors,
    edge coefficients (N/mm per um) and sigma (relative scatter).
    """
    import emcee

    names = parameter_names(with_edge)
    rng = np.random.default_rng(seed)
    start = np.zeros((n_walkers, len(names)))
    start[:, -2:] = np.log(0.1)                                  # start at 10% scatter
    if with_edge:
        start[:, 5:7] = 0.5
    start += 0.01 * rng.standard_normal(start.shape)
    sampler = emcee.EnsembleSampler(n_walkers, len(names), log_posterior, vectorize=True)
    sampler.random_state = np.random.RandomState(seed).get_state()   # repeatable runs
    sampler.run_mcmc(start, n_steps, progress=False)
    samples = sampler.get_chain(discard=burn_in, flat=True)
    logged = [not name.startswith("edge") for name in names]
    samples[:, logged] = np.exp(samples[:, logged])
    chain = pd.DataFrame(samples, columns=names)
    chain.attrs["acceptance"] = float(np.mean(sampler.acceptance_fraction))
    # Autocorrelation time: how many steps until a walker "forgets" where it
    # was. emcee advises a chain at least 50 times longer than this.
    tau = sampler.get_autocorr_time(discard=burn_in, tol=0)
    chain.attrs["autocorr_steps"] = float(np.max(tau))
    chain.attrs["chain_over_tau"] = float((n_steps - burn_in) / np.max(tau))
    return chain


def summarise(chain, material):
    """Posterior median and 90% interval for each parameter, the tensile-test
    value it started from, and how much the forces narrowed it down
    (posterior / prior spread: 1 = learned nothing, 0.2 = five times tighter)."""
    rows = []
    for name in chain.columns:
        q5, q50, q95 = np.percentile(chain[name], [5, 50, 95])
        row = {"param": name, "median": q50, "low_90": q5, "high_90": q95}
        if name in JC_PARAMS:
            row.update(tensile=material[name], median=q50 * material[name],
                       low_90=q5 * material[name], high_90=q95 * material[name],
                       narrowing=np.std(np.log(chain[name])) / PRIOR_SD[name])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step F4: checking the posterior on tests it has not seen
# ---------------------------------------------------------------------------

def posterior_predict(surrogate, chain, tests, n_draws=2000, seed=0):
    """Posterior predictive forces for each test: (n_draws, n_tests, 2).

    Each draw takes one sample of the parameters (constants, edge
    coefficients, scatter), predicts the forces, and adds that sample's
    scatter. So the spread includes both "which constants?" and "how noisy
    is a single test?", which is what a new measurement would show.
    """
    rng = np.random.default_rng(seed)
    draws = chain.sample(n_draws, replace=len(chain) < n_draws, random_state=seed)
    conditions = cutting_conditions(tests)
    key = list(zip(conditions["f_mm"], conditions["vc_m_min"]))
    which = [key.index(k) for k in zip(tests["f_mm"], tests["vc_m_min"])]
    forces = surrogate_forces(surrogate, draws[JC_PARAMS].to_numpy(), conditions)[:, which, :]
    if "edge_Fc" in draws:
        edge = draws[["edge_Fc", "edge_Ff"]].to_numpy()
        forces = forces + edge[:, None, :] * tests["edge_radius_um"].to_numpy()[None, :, None]
    sigma = draws[["sigma_Fc", "sigma_Ff"]].to_numpy()[:, None, :]
    return forces * np.exp(sigma * rng.standard_normal(forces.shape))
