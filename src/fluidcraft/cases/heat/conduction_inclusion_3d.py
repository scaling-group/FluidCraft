"""C3: a sphere in a uniform temperature gradient, three dimensions.

The case CI (:mod:`fluidcraft.cases.heat.conduction_inclusion_2d`) in 3D: a unit cube with a solid sphere of
radius 0.25 near its centre and the far gradient ``G`` along x. Exact steady
solution, with ``r`` from the sphere's centre and ``x`` along the gradient:

    inside:   T = C x,                     C = 3 k_f G / (2 k_f + k_s)
    outside:  T = G x + B x / r^3,         B = G R^3 (k_f - k_s) / (2 k_f + k_s)

The outermost layer of cells is held at the exact values; one linear solve
from zero. The 3D path uses nothing beyond the conjugate constructor: the
steady solve and the implicit step are those of the temperature equation.

Criteria (written before any run), for conductivity ratios 9 and 667: at
D/h = 32 the error of the gradient inside at most 1 % and the L2 error of the
temperature outside the band at most 1e-3 (units ``G R``); both fall over
D/h = 16, 32, 64. Orders are reported. Also recorded, as part of the solver
count CS: the iterations of the steady solve and of one implicit step at
Fourier numbers 1 and 20 of the better conductor (hard condition: converged
to 1e-10 within 200 iterations).
"""

from __future__ import annotations


import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import conjugate_heat, heat
from fluidcraft.ref.grid import Grid

RADIUS = 0.25
KF = 1.0
G = 1.0
POSITION = (0.37, 0.19, 0.28)
FOURIER = (1.0, 20.0)
TOL = 1e-10
MAXITER = 200


def geometry(centre):
    def polar(points):
        d = [np.asarray(points[k]) - centre[k] for k in range(3)]
        r = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        return d, r, np.where(r > 0.0, r, 1.0)

    def sdf(points):
        d, r, rs = polar(points)
        return r - RADIUS, tuple(c / rs for c in d)

    return polar, sdf


def exact(points, polar, ks: float) -> np.ndarray:
    d, r, rs = polar(points)
    inside = 3.0 * KF * G / (2.0 * KF + ks)
    dipole = G * RADIUS**3 * (KF - ks) / (2.0 * KF + ks)
    return np.where(r < RADIUS, inside * d[0], G * d[0] + dipole * d[0] / rs**3)


def run_one(n: int, ratio: float, form: str) -> dict:
    grid = Grid((n, n, n), 1.0 / n)
    h = grid.h
    centre = tuple(0.5 + p * h for p in POSITION)
    polar, sdf = geometry(centre)
    ks = ratio * KF
    centres = grid.centres()
    index = np.indices(grid.shape)
    frame = (index.min(axis=0) == 0) | (index.max(axis=0) == n - 1)
    truth = exact(centres, polar, ks)
    th = conjugate_heat.coefficients(grid, None, sdf, kf=KF, ks=ks, form=form, held=frame, value=truth)
    _, info = conjugate_heat.conductance(grid, sdf, KF, ks, form)
    t, iters, rel = heat.make_steady(grid, None, th, tol=TOL, maxiter=MAXITER)()
    t = np.asarray(t)
    dist = np.asarray(sdf(centres)[0])
    free = np.asarray(th.free)
    outside = free & (dist > 1.5 * h)
    inside = free & (dist < -1.5 * h)
    diff = t - truth
    c_exact = 3.0 * KF * G / (2.0 * KF + ks)
    slope = float(np.polyfit((centres[0] - centre[0])[inside], t[inside], 1)[0])
    row = {"n": n, "h": h, "diameter_cells": 2.0 * RADIUS / h, "ratio": ratio, "form": form,
           "cg": int(iters), "residual": float(rel), "finite": bool(np.all(np.isfinite(t))),
           "l2_out": float(np.sqrt(np.mean(diff[outside] ** 2))) / (G * RADIUS),
           "linf_out": float(np.max(np.abs(diff[outside]))) / (G * RADIUS),
           "inside_gradient": slope, "inside_exact": c_exact, "inside_error": slope / c_exact - 1.0,
           "cut_links": info["cut"], "moved": info["moved"], "dropped": info["dropped"], "steps": []}
    start = jnp.where(th.held, th.value, 0.0)
    for fourier in FOURIER:
        dt = fourier * h * h / max(KF, ks)
        step = heat.make_step(grid, None, th, dt, tol=TOL, maxiter=MAXITER)
        out, its = jax.jit(lambda x: step(x, None, None))(start)
        row["steps"].append({"fourier": fourier, "cg": [int(v) for v in np.asarray(its)],
                             "finite": bool(np.all(np.isfinite(np.asarray(out))))})
    row["cg_max"] = max([row["cg"]] + [max(s["cg"]) for s in row["steps"]])
    row["converged"] = bool(row["residual"] <= TOL and row["cg_max"] < MAXITER)
    return row
