"""Kienzle cutting force model: the classic empirical law for machining forces.

    F = k11 * b * h ** (1 - mc)

F   force in N (cutting force Fc or feed force Ff)
b   width of cut in mm
h   uncut chip thickness in mm (in orthogonal cutting, h equals the feed f)
k11 specific force for a 1 mm x 1 mm chip, N/mm^2 ("k c1.1"), a material constant
mc  how quickly specific force falls as the chip gets thicker, also a material constant
"""

import numpy as np


def kienzle_force(h_mm, k11, mc, b_mm=1.0):
    """Force predicted by the Kienzle law."""
    return k11 * b_mm * np.asarray(h_mm, dtype=float) ** (1 - mc)


def fit_kienzle(h_mm, force_per_mm):
    """Fit k11 and mc by a straight line in log-log space.

    log F = log k11 + (1 - mc) log h, so the slope gives mc and the
    intercept gives k11. Forces must be per mm of cut width.
    """
    slope, intercept = np.polyfit(np.log(h_mm), np.log(force_per_mm), 1)
    return float(np.exp(intercept)), float(1 - slope)

