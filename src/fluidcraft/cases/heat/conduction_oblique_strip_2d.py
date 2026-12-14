"""CP: a conducting strip across the box at an angle.

A unit box with a solid strip of thickness 0.2531 through its centre, the
tangent of the strip at 0, atan(1/4), atan(1/2) or 45 degrees to the x axis.
With ``s`` the signed coordinate across the strip and ``tau`` its tangent,
every temperature

    T = G tau . x + q R(s),     R(s) = s / k_s inside, sign(s) (w / 2 k_s + (|s| - w / 2) / k_f) outside

is an exact steady solution (the flux ``k G tau + q n`` has no divergence).
The outermost layer of cells is held at the exact values and the rest is one
linear solve from zero. Three fields: ``tangent`` (``G = 1, q = 0``:
conduction along the strip), ``normal`` (``G = 0, q = 1``: across it) and
``mixed`` (both, reported only).

Measured: the largest temperature error outside the band (more than 1.5 cells
from the interface) over the range of the exact field; for the tangent field
the heat flowing through vertical sections, turned into the thickness of the
better conductor that is missing per face of the strip, in cells; for the
normal field the mean normal temperature gradient in the fluid at least three
cells from the strip.

Criteria (written before any run), for each form of the face conductivity:
CP-1 angle 0: temperature errors of the tangent and the normal field at most
1e-10 and the missing thickness at most 1e-8 cells, every conductivity ratio,
offset and grid. CP-2 normal field at the three oblique angles: error of the
gradient at most 0.2 % on the grids with 16.2 and 32.4 cells across the
strip, and not larger on the finer one. CP-3 tangent field, oblique: missing
thickness at most 0.05 cells per face on those two grids. CP-4 tangent
field: temperature error at most 0.5 % of the range at 16.2 cells and falling
over the three grids. Errors below 1e-10 are rounding and count as equal in
the two monotone clauses. The ratio 0.1 and the coarsest grid are reported,
not judged.
"""

from __future__ import annotations

import math

import jax
import numpy as np

from fluidcraft.ref import conjugate_heat, heat
from fluidcraft.ref.grid import Grid

W = 0.2531
KF = 1.0
ANGLES = {"0": 0.0, "atan(1/4)": math.atan(0.25), "atan(1/2)": math.atan(0.5), "45": 0.25 * math.pi}
FIELDS = {"tangent": (1.0, 0.0), "normal": (0.0, 1.0), "mixed": (1.0, 1.0)}


def geometry(alpha: float, offset: float):
    """``(across, sdf, normal, tangent)`` of the strip whose mid-plane is ``offset`` from the box centre."""
    nx, ny = -math.sin(alpha), math.cos(alpha)

    def across(points):
        return nx * (np.asarray(points[0]) - 0.5) + ny * (np.asarray(points[1]) - 0.5) - offset

    def sdf(points):
        s = across(points)
        side = np.where(s >= 0.0, 1.0, -1.0)
        return np.abs(s) - 0.5 * W, (side * nx, side * ny)

    return across, sdf, (nx, ny), (ny, -nx)


def exact(points, across, tangent, ks: float, gradient: float, flux: float) -> np.ndarray:
    s = across(points)
    resistance = np.where(np.abs(s) <= 0.5 * W, s / ks,
                          np.sign(s) * (0.5 * W / ks + (np.abs(s) - 0.5 * W) / KF))
    along = tangent[0] * (np.asarray(points[0]) - 0.5) + tangent[1] * (np.asarray(points[1]) - 0.5)
    return gradient * along + flux * resistance


def run_one(n: int, angle: str, offset_cells: float, ratio: float, form: str, tol: float = 1e-13) -> dict:
    grid = Grid((n, n), 1.0 / n)
    h = grid.h
    across, sdf, normal, tangent = geometry(ANGLES[angle], offset_cells * h)
    ks = ratio * KF
    k_hi = max(KF, ks)
    centres = grid.centres()
    index = np.indices(grid.shape)
    frame = (index.min(axis=0) == 0) | (index.max(axis=0) == n - 1)
    th = conjugate_heat.coefficients(grid, None, sdf, kf=KF, ks=ks, form=form, held=frame)
    _, info = conjugate_heat.conductance(grid, sdf, KF, ks, form)
    solve = heat.make_steady(grid, None, th, tol=tol, maxiter=500)
    op = heat.make_operators(grid, None, th)
    dist = np.asarray(sdf(centres)[0])
    free = np.asarray(th.free)
    outside = free & (np.abs(dist) > 1.5 * h)
    row = {"n": n, "h": h, "angle": angle, "offset_cells": offset_cells, "ratio": ratio, "form": form,
           "strip_cells": W / h, "tol": tol, "cut_links": info["cut"],
           "moved": info["moved"], "dropped": info["dropped"],
           "kappa_max": float(max(np.asarray(k).max() for k in th.kappa)) / k_hi}
    lo, hi = n // 4, 3 * n // 4
    for name, (gradient, flux) in FIELDS.items():
        truth = exact(centres, across, tangent, ks, gradient, flux)
        t, iters, rel = solve(truth)
        t = np.asarray(t)
        spread = float(np.ptp(truth[free]))
        row[f"{name}_error"] = float(np.max(np.abs(t - truth)[outside])) / spread
        row[f"{name}_cg"] = int(iters)
        row[f"{name}_residual"] = float(rel)
        row[f"{name}_finite"] = bool(np.all(np.isfinite(t)))
        if name == "tangent":
            # heat through the vertical sections of the middle half, over the rows of unknowns
            fx = np.asarray(op["conduction_flux"](jax.numpy.asarray(t))[0])
            flow = h * fx[lo:hi, 1:n - 1].sum(axis=1)
            length = (n - 2) * h
            in_solid = W / abs(normal[1])
            reference = -gradient * tangent[0] * (KF * (length - in_solid) + ks * in_solid)
            row["flow"] = float(flow.mean())
            row["flow_exact"] = float(reference)
            row["flow_spread"] = float(np.ptp(flow))
            row["lost_cells"] = float((reference - flow.mean()) / (-gradient * tangent[0] * k_hi)
                                      * abs(normal[1]) / 2.0 / h)
        if name == "normal":
            gx = (t[2:, 1:-1] - t[:-2, 1:-1]) / (2.0 * h)
            gy = (t[1:-1, 2:] - t[1:-1, :-2]) / (2.0 * h)
            far = (dist[1:-1, 1:-1] > 3.0 * h) & free[2:, 1:-1] & free[:-2, 1:-1] & free[1:-1, 2:] & free[1:-1, :-2]
            far[[0, -1], :] = False
            far[:, [0, -1]] = False
            row["gradient_error"] = float(KF * (gx * normal[0] + gy * normal[1])[far].mean() / flux - 1.0)
    return row
