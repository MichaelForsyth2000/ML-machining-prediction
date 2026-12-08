"""Oxley's predictive machining theory for orthogonal cutting.
 
Given a material's Johnson-Cook flow stress and thermal properties, plus the
cutting conditions, Oxley's model predicts the cutting and feed forces from
first principles: no force measurements are used. It treats the cut as two
plastic zones, the primary shear zone (where the chip forms) and the
secondary zone (where the chip slides along the tool's rake face), and finds
the chip geometry that makes the stresses in both agree.
 
Three unknowns are solved for, as in Oxley (1989) and Lalwani et al. (2009):
 
- shear angle phi:  the shear stress at the tool-chip interface (from the
                    force balance) must equal the chip's flow stress there
- constant C:       the normal stress at the cutting edge must agree between
                    the two zones
- delta:            the secondary zone's relative thickness, chosen to give
                    the lowest cutting force (Oxley's minimum-work assumption)
 
Temperatures come from Oxley's empirical heat-flow formulas, so the flow
stress softens as the cut heats up. Simplifications: a perfectly sharp tool
(no edge radius, so no ploughing), constant thermal properties and no tool
wear. Forces are per mm of cut width.
 
References:
P.L.B. Oxley, The Mechanics of Machining, Ellis Horwood (1989).
D.I. Lalwani, N.K. Mehta, P.K. Jain, "Extension of Oxley's predictive
machining theory for Johnson and Cook flow stress model", J. Mater. Process.
Technol. 209 (2009) 5305-5312.
"""
 
import numpy as np
 
ETA = 0.9   # share of the shear-zone temperature rise reached at the shear plane
PSI = 0.7   # share of the peak interface temperature rise used as its average
 
# Search grids for the three unknowns. Array axes: [delta, C, phi]
PHI = np.radians(np.linspace(5, 45, 400))[None, None, :]
C_VALUES = np.linspace(2, 10, 33)[None, :, None]
DELTA_VALUES = np.linspace(0.005, 0.2, 40)[:, None, None]
 
NO_SOLUTION = {"Fc": np.nan, "Ff": np.nan, "phi_deg": np.nan, "C": np.nan,
               "delta": np.nan, "T_int_K": np.nan, "T_shear_K": np.nan}
 
 
def flow_stress(material, strain, strain_rate, T):
    """Johnson-Cook flow stress in MPa."""
    m = material
    hardening = m["A"] + m["B"] * strain ** m["n"]
    rate = 1 + m["C"] * np.log(np.maximum(strain_rate / m["eps_dot_ref"], 1.0))
    T_star = np.clip((T - m["T_room"]) / (m["T_melt"] - m["T_room"]), 0, 0.999)
    return hardening * rate * (1 - T_star ** m["m"])
 
 
def oxley_forces(material, h_mm, v_m_min, rake_deg=0.0):
    """Predicted cutting force Fc and feed force Ff (N per mm of width) for one cut.
 
    material: dict with Johnson-Cook A, B (MPa), n, C, m, eps_dot_ref (1/s),
    T_melt and T_room (K), density rho (kg/m^3), specific heat cp (J/kgK) and
    thermal conductivity k (W/mK).
    Also returns the shear angle (degrees), the solved C and delta, and the
    tool-chip interface and shear-plane temperatures (K). All NaN if no consistent solution exists.
    """
    m = material
    rake = np.radians(rake_deg)
    phi, C, delta = PHI, C_VALUES, DELTA_VALUES
    v = v_m_min / 60                                   # cutting speed, m/s
    t1 = h_mm / 1000                                   # uncut chip thickness, m
    heat = m["rho"] * m["cp"] * t1 * 1e-3              # J/K per m of cut, per mm of width
 
    with np.errstate(all="ignore"):
        # --- Primary shear zone (depends on phi and C, not delta) ---
        l_ab = h_mm / np.sin(phi)                      # shear plane length, mm
        v_s = v * np.cos(rake) / np.cos(phi - rake)    # shear velocity, m/s
        strain_ab = np.cos(rake) / (2 * np.sin(phi) * np.cos(phi - rake)) / np.sqrt(3)
        rate_ab = C * v_s / (l_ab / 1000) / np.sqrt(3)
 
        # Share of the shear-plane heat that flows into the workpiece (Oxley's fit)
        R_T = m["rho"] * m["cp"] * v * t1 / m["k"]
        x = np.maximum(R_T * np.tan(phi), 0.04)
        beta = np.clip(np.where(x <= 10, 0.5 - 0.35 * np.log10(x),
                                0.3 - 0.15 * np.log10(x)), 0, 1)
 
        # Shear-plane temperature and flow stress depend on each other: iterate
        T_ab = np.full(np.broadcast_shapes(phi.shape, C.shape), float(m["T_room"]))
        for _ in range(15):
            k_ab = flow_stress(m, strain_ab, rate_ab, T_ab) / np.sqrt(3)
            F_s = k_ab * l_ab                          # shear force, N per mm width
            dT_sz = (1 - beta) * F_s * (v_s / v) / heat
            T_ab = m["T_room"] + ETA * dT_sz
 
        hardening = m["B"] * strain_ab ** m["n"]
        n_eq = m["n"] * hardening / (m["A"] + hardening)   # local strain-hardening index
 
        # --- Forces from the force balance ---
        tan_theta = 1 + 2 * (np.pi / 4 - phi) - C * n_eq
        theta = np.arctan(tan_theta)
        lam = theta - phi + rake                       # friction angle
        R = F_s / np.cos(theta)
        Fc = R * np.cos(lam - rake)
        Ff = R * np.sin(lam - rake)
        F_fric, N = R * np.sin(lam), R * np.cos(lam)
 
        # --- Secondary zone at the tool-chip interface (depends on delta too) ---
        t2 = h_mm * np.cos(phi - rake) / np.sin(phi)   # chip thickness, mm
        contact = (h_mm * np.sin(theta) / (np.cos(lam) * np.sin(phi))
                   * (1 + C * n_eq / (3 * tan_theta)))  # contact length, mm
        tau_int = F_fric / contact                     # interface shear stress, MPa
        edge_mismatch = np.abs(k_ab * (1 + np.pi / 2 - 2 * rake - 2 * C * n_eq) - N / contact)
 
        dT_chip = F_fric * np.sin(phi) / np.cos(phi - rake) / heat
        ratio = np.maximum(R_T * t2 / contact, 1e-6)
        dT_max = dT_chip * 10 ** (0.06 - 0.195 * delta * np.sqrt(ratio) + 0.5 * np.log10(ratio))
        T_int = m["T_room"] + dT_sz + PSI * dT_max
 
        v_chip = v * np.sin(phi) / np.cos(phi - rake)
        strain_int = 2 * strain_ab + contact / (np.sqrt(3) * delta * t2)
        rate_int = v_chip / (delta * t2 / 1000) / np.sqrt(3)
        k_chip = flow_stress(m, strain_int, rate_int, T_int) / np.sqrt(3)
 
        valid = (tan_theta > 0) & (np.cos(lam) > 0) & (contact > 0)
        gap = np.where(valid, tau_int - k_chip, np.nan)
 
    # --- 1. For each (delta, C): phi where the interface stresses balance ---
    shape = gap.shape
    crosses = np.sign(gap[..., :-1]) * np.sign(gap[..., 1:]) < 0
    found = crosses.any(axis=-1)
    if not found.any():
        return dict(NO_SOLUTION)
    j = crosses.argmax(axis=-1)[..., None]             # first crossing along phi
    g0 = np.take_along_axis(gap, j, -1)
    w = g0 / (g0 - np.take_along_axis(gap, j + 1, -1)) # linear interpolation weight
 
    def at_root(a):
        a = np.broadcast_to(a, shape)
        a0, a1 = np.take_along_axis(a, j, -1), np.take_along_axis(a, j + 1, -1)
        return (a0 + w * (a1 - a0))[..., 0]
 
    # --- 2. For each delta: the C whose edge stresses agree best ---
    mismatch = np.where(found, at_root(edge_mismatch), np.inf)
    best_C = mismatch.argmin(axis=1)                   # one per delta
    rows = np.arange(shape[0])
    ok = np.isfinite(mismatch[rows, best_C])
    Fc_d = np.where(ok, at_root(Fc)[rows, best_C], np.inf)
 
    # --- 3. The delta with the lowest cutting force ---
    d = int(Fc_d.argmin())
    c = best_C[d]
    return {"Fc": float(Fc_d[d]), "Ff": float(at_root(Ff)[d, c]),
            "phi_deg": float(np.degrees(at_root(phi)[d, c])),
            "C": float(C_VALUES.ravel()[c]), "delta": float(DELTA_VALUES.ravel()[d]),
            "T_int_K": float(at_root(T_int)[d, c]),
            "T_shear_K": float(at_root(T_ab)[d, c])}
 
 
# The two ETH materials (Klippel et al. 2024). A, B, n, C and the reference
# strain rate come from the paper's own tensile tests (Table 9); density,
# specific heat, conductivity and melting point from its Table 10. The paper
# does not fit the thermal softening exponent m, so it is taken from the
# literature: 0.8 for Ti6Al4V (Lee and Lin 1998), 1.0 for AISI 1045 / Ck45
# (Jaspers and Dautzenberg 2002).
ETH_MATERIALS = {
    "Ti6Al4V": {"A": 867, "B": 344, "n": 0.361, "C": 0.0145, "m": 0.8,
                "eps_dot_ref": 0.002, "T_melt": 1877, "T_room": 293,
                "rho": 4430, "cp": 553, "k": 7.44},
    "Ck45": {"A": 392, "B": 735, "n": 0.304, "C": 0.0108, "m": 1.0,
             "eps_dot_ref": 0.002, "T_melt": 1773, "T_room": 293,
             "rho": 7870, "cp": 486, "k": 50.7},
}
ETH_RAKE_DEG = 0.0   # Sandvik CCMW 09T304 inserts (paper Table 2)
 