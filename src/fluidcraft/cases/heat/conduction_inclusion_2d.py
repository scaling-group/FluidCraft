"""CI: a circular inclusion in a uniform temperature gradient.

A unit box with a solid circle of radius 0.25 near its centre and the far
gradient ``G`` along x. Exact steady solution, with ``r, theta`` about the
circle's centre:

    inside:   T = C r cos(theta),                        C = 2 k_f G / (k_f + k_s)
    outside:  T = G r cos(theta) + B cos(theta) / r,     B = G R^2 (k_f - k_s) / (k_f + k_s)

The interface carries a normal flux and a tangential gradient at once. The
outermost layer of cells is held at the exact values; the rest is one linear
solve from zero.

Measured: the temperature error outside the band (fluid cells more than 1.5
cells from the interface) in units of ``G R``; the gradient inside (least
squares over the solid cells more than 1.5 cells from the interface) against
``C``; how uniform the gradient inside is.

Criteria (written before any run), for each form of the face conductivity and
each conductivity ratio 9, 90, 667, 900: CI-1 error of the inside gradient at
most 1 % at D/h = 32 and 0.5 % at 64, falling over the four grids, and its
spread over five positions of the centre at D/h = 32 at most 0.5 %; CI-2
outside error at D/h = 32 at most 1e-3 (L2) and 5e-3 (maximum), the L2 error
falling over the four grids. Orders and CI-3 (uniformity) are reported. The
ratio 0.1 is reported, not judged.
"""

from __future__ import annotations


import numpy as np

from fluidcraft.ref import conjugate_heat, heat
from fluidcraft.ref.grid import Grid

RADIUS = 0.25
KF = 1.0
G = 1.0
POSITIONS = ((0.37, 0.19), (0.0, 0.0), (0.5, 0.5), (0.25, 0.4), (0.13, 0.77))


def geometry(centre):
    def polar(points):
        dx, dy = np.asarray(points[0]) - centre[0], np.asarray(points[1]) - centre[1]
        r = np.hypot(dx, dy)
        return dx, dy, r, np.where(r > 0.0, r, 1.0)

    def sdf(points):
        dx, dy, r, rs = polar(points)
        return r - RADIUS, (dx / rs, dy / rs)

    return polar, sdf


def exact(points, polar, ks: float) -> np.ndarray:
    dx, _, r, rs = polar(points)
    inside = 2.0 * KF * G / (KF + ks)
    dipole = G * RADIUS**2 * (KF - ks) / (KF + ks)
    return np.where(r < RADIUS, inside * dx, G * dx + dipole * dx / rs**2)


def run_one(n: int, position, ratio: float, form: str, tol: float = 1e-12) -> dict:
    grid = Grid((n, n), 1.0 / n)
    h = grid.h
    centre = (0.5 + position[0] * h, 0.5 + position[1] * h)
    polar, sdf = geometry(centre)
    ks = ratio * KF
    centres = grid.centres()
    index = np.indices(grid.shape)
    frame = (index.min(axis=0) == 0) | (index.max(axis=0) == n - 1)
    truth = exact(centres, polar, ks)
    th = conjugate_heat.coefficients(grid, None, sdf, kf=KF, ks=ks, form=form, held=frame, value=truth)
    _, info = conjugate_heat.conductance(grid, sdf, KF, ks, form)
    t, iters, rel = heat.make_steady(grid, None, th, tol=tol, maxiter=500)()
    t = np.asarray(t)
    dist = np.asarray(sdf(centres)[0])
    free = np.asarray(th.free)
    outside = free & (dist > 1.5 * h)
    inside = free & (dist < -1.5 * h)
    diff = t - truth
    c_exact = 2.0 * KF * G / (KF + ks)
    slope = float(np.polyfit((centres[0] - centre[0])[inside], t[inside], 1)[0])
    # the gradient cell by cell, on the solid cells whose four neighbours are also well inside
    deep = dist < -2.5 * h
    gx = (np.roll(t, -1, axis=0) - np.roll(t, 1, axis=0)) / (2.0 * h)
    gy = (np.roll(t, -1, axis=1) - np.roll(t, 1, axis=1)) / (2.0 * h)
    row = {"n": n, "h": h, "diameter_cells": 2.0 * RADIUS / h, "position": list(position), "ratio": ratio,
           "form": form, "tol": tol, "cg": int(iters), "residual": float(rel),
           "finite": bool(np.all(np.isfinite(t))),
           "l2_out": float(np.sqrt(np.mean(diff[outside] ** 2))) / (G * RADIUS),
           "linf_out": float(np.max(np.abs(diff[outside]))) / (G * RADIUS),
           "linf_in": float(np.max(np.abs(diff[inside]))) / (G * RADIUS),
           "inside_gradient": slope, "inside_exact": c_exact, "inside_error": slope / c_exact - 1.0,
           "inside_std": float(np.std(gx[deep])) / c_exact, "inside_cross": float(np.max(np.abs(gy[deep]))) / c_exact,
           "cut_links": info["cut"], "moved": info["moved"], "dropped": info["dropped"]}
    return row
