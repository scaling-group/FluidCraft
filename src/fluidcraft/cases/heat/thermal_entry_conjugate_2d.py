"""CG: thermal entry of a plane channel with conducting walls.

The channel of H1 (:mod:`fluidcraft.cases.heat.thermal_entry_2d`: gap ``H = 2 b = 1``, mean speed 1,
``Re = U D_h / nu = 100``, fully developed parabolic flow), now between two
solid walls of thickness ``b / 2`` whose outer surfaces are held at ``T_w =
1``. The interface between wall and fluid is an immersed plane off the grid
lines; the outer surfaces are sides of the domain.

Exact solution, axial conduction included in fluid and wall (``eta = y / b``
from the mid-plane, ``xi = x / b``, ``tau = 1/2`` the wall thickness over
``b``): every decaying mode is ``Y(eta) exp(-mu xi)`` with

    fluid, 0 <= eta <= 1:        Y'' + (mu^2 + (3/2) Pe_b mu (1 - eta^2)) Y = 0,  Y'(0) = 0
    wall, 1 <= eta <= 1 + tau:   Y'' + mu^2 Y = 0,  Y(1 + tau) = 0:  Y = Y(1) sin(mu (1 + tau - eta)) / sin(mu tau)
    interface:                   Y continuous and  k_f Y'(1-) = k_s Y'(1+)

so ``mu`` is a root of ``Y'(1) sin(mu tau) + (k_s / k_f) mu cos(mu tau) Y(1) = 0``, found by shooting
(the RK4 of H1) and bisection. With the first two modes,

    T = 1 - (Y_1 e^{-mu_1 xi} + B Y_2 e^{-mu_2 xi}) / (1 + B),      B = -0.3,

is exact for every ``x >= 0`` when fluid and wall carry this profile at
``x = 0``, which is the inflow condition of the run.

:func:`modes` and :func:`exact_solution` give the exact solution; the tests check them.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from fluidcraft.cases.heat import thermal_entry_2d

H, U, B_HALF = thermal_entry_2d.H, thermal_entry_2d.U, thermal_entry_2d.B_HALF
TAU = 0.5
AMPLITUDE = -0.3


@functools.lru_cache(maxsize=None)
def modes(peclet: float, ratio: float, count: int = 2) -> tuple:
    """The first ``count`` decaying modes of fluid and wall together, by increasing ``mu``."""
    peb = peclet / 4.0

    def mismatch(mu, n):
        _, y, z = thermal_entry_2d._shoot(mu, peb, n)
        return z[-1] * math.sin(mu * TAU) + ratio * mu * math.cos(mu * TAU) * y[-1]

    out, lo = [], 0.05 / peb
    sign = math.copysign(1.0, mismatch(lo, 400))
    while len(out) < count:
        hi = lo * 1.01
        if math.copysign(1.0, mismatch(hi, 400)) == sign:
            lo = hi
            continue
        a, b, sa = lo, hi, math.copysign(1.0, mismatch(lo, thermal_entry_2d.SHOOT))
        if math.copysign(1.0, mismatch(hi, thermal_entry_2d.SHOOT)) == sa:      # the coarse shot saw a change the fine one does not
            lo, sign = hi, math.copysign(1.0, mismatch(hi, 400))
            continue
        for _ in range(200):
            mid = 0.5 * (a + b)
            if math.copysign(1.0, mismatch(mid, thermal_entry_2d.SHOOT)) == sa:
                a = mid
            else:
                b = mid
            if b - a < 1e-14 * b:
                break
        mu = 0.5 * (a + b)
        eta, y, z = thermal_entry_2d._shoot(mu, peb)
        yb = thermal_entry_2d._simpson(1.5 * (1.0 - eta * eta) * y, 1.0 / thermal_entry_2d.SHOOT)
        out.append({"mu": mu, "eta": eta, "y": y, "y1": float(y[-1]), "dy1": float(z[-1]), "yb": float(yb),
                    "interface_mismatch": abs(mismatch(mu, thermal_entry_2d.SHOOT)) / max(abs(z[-1]), abs(ratio * mu * y[-1]), 1e-300),
                    "wall_scale": float(y[-1]) / math.sin(mu * TAU)})
        lo, sign = hi, -sign
    return tuple(out)


def exact_solution(peclet: float, ratio: float) -> dict:
    m = modes(float(peclet), float(ratio), 2)
    amp, norm = AMPLITUDE, 1.0 + AMPLITUDE

    def shape(mode, eta):
        e = np.abs(eta)
        wall = mode["wall_scale"] * np.sin(mode["mu"] * (1.0 + TAU - np.minimum(e, 1.0 + TAU)))
        return np.where(e <= 1.0, np.interp(e, mode["eta"], mode["y"]), wall)

    def decay(x):
        xi = np.asarray(x) / B_HALF
        return np.exp(-m[0]["mu"] * xi), np.exp(-m[1]["mu"] * xi)

    def field(x, eta):
        e1, e2 = decay(x)
        return 1.0 - (shape(m[0], eta) * e1 + amp * shape(m[1], eta) * e2) / norm

    def combine(key, x):
        e1, e2 = decay(x)
        return (m[0][key] * e1 + amp * m[1][key] * e2) / norm

    return {"field": field, "modes": m,
            "interface": lambda x: 1.0 - combine("y1", x),
            "bulk": lambda x: 1.0 - combine("yb", x),
            "slope": lambda x: -combine("dy1", x),            # dT/d(eta) at the interface, fluid side
            "mu": [m[0]["mu"], m[1]["mu"]]}
