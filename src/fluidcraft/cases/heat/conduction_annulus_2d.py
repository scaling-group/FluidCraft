"""C1: conduction through an annulus of two layers.

The box of B13 and conduction_concentric_cylinders_2d (side 2.5), radii 0.5 and 1 about its centre, and the
interface at radius 0.75: solid inside it, fluid outside. With the
temperature 1 at the inner radius and 0 at the outer one the exact solution
is logarithmic in each layer,

    Q = 2 pi / (ln(Rm / R1) / k_s + ln(R2 / Rm) / k_f)          (heat per unit depth)
    T = 1 - Q ln(r / R1) / (2 pi k_s)   inside the interface,
    T = Q ln(R2 / r) / (2 pi k_f)       outside it.

The interface is the only immersed boundary of this case: the cells with
their centre inside the inner radius or outside the outer one are held at the
exact solution continued to them (the same formulas), so the two given
temperatures add no error of their own (the isothermal immersed walls of conduction_concentric_cylinders_2d
have a first-order term of their own). The heat
through the interface is the heat the inner held cells give off.

Criteria (written before stage 1 ran): L2 error of the temperature outside
the band and the heat through the interface of order at least 1.8 on the
last two pairs of grids, for each conductivity ratio 9, 90, 667, 900.
"""

from __future__ import annotations

import math

import numpy as np

from fluidcraft.ref import conjugate_heat, heat
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import heat_runs

BOX, R1, RM, R2 = 2.5, 0.5, 0.75, 1.0
KF = 1.0
OFFSET = (0.37, 0.19)


def heat_exact(ks: float) -> float:
    return 2.0 * math.pi / (math.log(RM / R1) / ks + math.log(R2 / RM) / KF)


def exact(r, ks: float) -> np.ndarray:
    q = heat_exact(ks)
    r = np.maximum(r, 1e-300)
    return np.where(r <= RM, 1.0 - q * np.log(r / R1) / (2.0 * math.pi * ks), q * np.log(R2 / r) / (2.0 * math.pi * KF))


def run_one(n: int, ratio: float, form: str, offset=OFFSET, tol: float = 1e-12) -> dict:
    grid = Grid((n, n), BOX / n)
    h = grid.h
    centre = (0.5 * BOX + offset[0] * h, 0.5 * BOX + offset[1] * h)
    ks = ratio * KF

    def sdf(points):
        dx, dy = np.asarray(points[0]) - centre[0], np.asarray(points[1]) - centre[1]
        r = np.hypot(dx, dy)
        rs = np.where(r > 0.0, r, 1.0)
        return r - RM, (dx / rs, dy / rs)

    centres = grid.centres()
    r = np.hypot(centres[0] - centre[0], centres[1] - centre[1])
    # the continued solution is only needed next to the two radii; further away it is cut off (pictures)
    truth = exact(np.clip(r, R1 - 2.0 * h, R2 + 2.0 * h), ks)
    held = (r <= R1) | (r >= R2)
    th = conjugate_heat.coefficients(grid, None, sdf, kf=KF, ks=ks, form=form, held=held, value=truth)
    t, iters, rel = heat.make_steady(grid, None, th, tol=tol, maxiter=500)()
    op = heat.make_operators(grid, None, th)
    rate = float(heat.heat_rate(op["residual"](t, None), th, grid, r <= R1))
    back = float(heat.heat_rate(op["residual"](t, None), th, grid, r >= R2))
    t = np.asarray(t)
    free = np.asarray(th.free)
    out = free & (np.abs(r - RM) > 1.5 * h)
    band = free & (np.abs(r - RM) <= 1.5 * h)
    q = heat_exact(ks)
    row = {"n": n, "h": h, "layer_cells": (RM - R1) / h, "ratio": ratio, "form": form, "offset": list(offset),
           "cg": int(iters), "residual": float(rel), "finite": bool(np.all(np.isfinite(t))),
           "l2_out": heat_runs.norms((t - truth)[out])["l2"], "linf_out": heat_runs.norms((t - truth)[out])["linf"],
           "linf_band": heat_runs.norms((t - truth)[band])["linf"],
           "heat": rate, "heat_exact": q, "heat_error": rate / q - 1.0, "balance": (rate + back) / q}
    return row
