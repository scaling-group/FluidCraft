"""C0: a slab of two layers.

A solid layer ``0 < y < a`` under a fluid layer ``a < y < 1``, periodic in x,
the temperature given on both sides (0 below, 1 above).

(a) ``steady``: one linear solve. Exact: a constant flux ``1 / (a / k_s +
    (1 - a) / k_f)`` and a temperature linear in each layer. Eleven sub-cell
    positions of the interface, four conductivity ratios.
(b) ``step``: both layers start at 0 and the upper side jumps to 1 at
    ``t = 0``. Exact: the steady field minus a series over the eigenfunctions
    of the two-layer problem,

        phi = sin(b1 y) sin(b2 (1 - a))  below,   sin(b1 a) sin(b2 (1 - y))  above,
        b_i = sqrt(lambda c_i / k_i),
        k_s b1 cos(b1 a) sin(b2 (1 - a)) + k_f b2 cos(b2 (1 - a)) sin(b1 a) = 0,

    with the weights of the capacity. The grid and the step are refined
    together (``dt = h / 4``), and the error is taken at two times against
    the series. The solid has 0.8 times the heat capacity of the fluid.

Criteria (written before stage 1 ran): (a) relative error of the flux and
temperature error outside the band at most 1e-10; (b) time order at least
1.8. How (b) is read (fixed before any run): the order of the error against
the series under the joint refinement, on the last two pairs of grids, at
both times, for every conductivity ratio; the order of the time integration
alone (differences between halved steps on the finest grid) is reported.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import conjugate_heat, heat
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import heat_runs

KF, CF = 1.0, 1.0
CS = 0.8                     # heat capacity of the solid over that of the fluid in the step response
BASE = 0.375                 # the interface at (BASE n + position) cells
TIMES = (0.0625, 0.25)       # multiples of every step used


def slab(a: float):
    def sdf(points):
        y = np.asarray(points[1])
        return y - a, (np.zeros_like(y), np.ones_like(y))
    return sdf


def setup(n: int, position: float, ratio: float, form: str, cs: float = 1.0, upper: float = 1.0):
    grid = Grid.bounded((8, n), 1.0 / n, periodic=(True, False))
    a = (BASE * n + position) / n
    bc = (None, (heat.Side("dirichlet", 0.0), heat.Side("dirichlet", upper)))
    th = conjugate_heat.coefficients(grid, bc, slab(a), kf=KF, ks=ratio * KF, cf=CF, cs=cs, form=form)
    return grid, bc, th, a


def steady_profile(y, a: float, ks: float):
    flux = 1.0 / (a / ks + (1.0 - a) / KF)
    return np.where(y <= a, flux * y / ks, flux * (a / ks + (y - a) / KF)), flux


def run_steady(n: int, position: float, ratio: float, form: str) -> dict:
    grid, bc, th, a = setup(n, position, ratio, form)
    t, iters, rel = heat.solve_steady(grid, bc, th, tol=1e-13)
    op = heat.make_operators(grid, bc, th)
    into = heat.boundary_heat(grid, bc, th, op["conduction_flux"](t))
    y = grid.centres()[1]
    truth, flux = steady_profile(y, a, ratio * KF)
    out = np.asarray(th.free) & (np.abs(y - a) > 1.5 * grid.h)
    measured = float(into[(1, 1)]) / grid.lengths[0]
    return {"n": n, "position": position, "ratio": ratio, "form": form, "interface": a,
            "flux": measured, "flux_exact": flux, "flux_error": measured / flux - 1.0,
            "balance": (float(into[(1, 1)]) + float(into[(1, 0)])) / grid.lengths[0] / flux,
            "linf_out": float(np.max(np.abs(np.asarray(t) - truth)[out])), "cg": int(iters), "residual": float(rel)}


# ----------------------------------------------------------------------------- the step response


def _characteristic(lam, a, ks, cs):
    b1, b2 = np.sqrt(lam * cs / ks), np.sqrt(lam * CF / KF)
    return ks * b1 * np.cos(b1 * a) * np.sin(b2 * (1.0 - a)) + KF * b2 * np.cos(b2 * (1.0 - a)) * np.sin(b1 * a)


def eigenvalues(a: float, ks: float, cs: float, lam_max: float) -> list:
    """The roots of the characteristic equation in ``(0, lam_max]``, by a scan in ``sqrt(lambda)`` and bisection."""
    top = math.sqrt(lam_max)
    fastest = max(math.sqrt(cs / ks) * a, math.sqrt(CF / KF) * (1.0 - a))
    count = max(int(400 * top * fastest / math.pi), 4000)
    s = np.linspace(1e-6, top, count)
    f = _characteristic(s * s, a, ks, cs)
    roots = []
    for k in np.nonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]:
        lo, hi = s[k], s[k + 1]
        flo = f[k]
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            fm = float(_characteristic(mid * mid, a, ks, cs))
            if (fm > 0.0) == (flo > 0.0):
                lo, flo = mid, fm
            else:
                hi = mid
        roots.append((0.5 * (lo + hi)) ** 2)
    return roots


def _mode(y, lam, a, ks, cs):
    b1, b2 = math.sqrt(lam * cs / ks), math.sqrt(lam * CF / KF)
    return np.where(y <= a, np.sin(b1 * y) * math.sin(b2 * (1.0 - a)), math.sin(b1 * a) * np.sin(b2 * (1.0 - y)))


def step_response(y, time: float, a: float, ks: float, cs: float) -> np.ndarray:
    """The temperature at ``time`` after the upper side jumped from 0 to 1 (both layers at 0 before)."""
    x, w = np.polynomial.legendre.leggauss(400)
    lower = (0.5 * a * (x + 1.0), 0.5 * a * w, cs)
    upper = (a + 0.5 * (1.0 - a) * (x + 1.0), 0.5 * (1.0 - a) * w, CF)
    out = steady_profile(np.asarray(y, dtype=np.float64), a, ks)[0].copy()
    for lam in eigenvalues(a, ks, cs, 40.0 / time):
        top, bottom = 0.0, 0.0
        for points, weights, cap in (lower, upper):
            phi = _mode(points, lam, a, ks, cs)
            top += cap * np.sum(weights * steady_profile(points, a, ks)[0] * phi)
            bottom += cap * np.sum(weights * phi * phi)
        out -= top / bottom * math.exp(-lam * time) * _mode(np.asarray(y, dtype=np.float64), lam, a, ks, cs)
    return out


def march(n: int, ratio: float, form: str, steps_per_unit: float, position: float = 0.3, times=TIMES):
    """The numerical step response at ``times``: ``(grid, a, [T at each time], largest CG count)``."""
    grid, bc, th, a = setup(n, position, ratio, form, cs=CS)
    dt = 1.0 / steps_per_unit
    step = heat.make_step(grid, bc, th, dt, tol=1e-12, maxiter=300)
    t = jnp.zeros(grid.shape)
    now, fields, worst = 0.0, [], 0
    for target in times:
        count = (target - now) / dt
        if abs(count - round(count)) > 1e-9:
            raise ValueError(f"the step {dt} does not divide the time {target}")
        loop = heat_runs.march(step, int(round(count)), mask=th.free)
        t, _, _, _, iters = loop(t, None, None, now, dt)
        now = target
        worst = max(worst, int(iters))
        fields.append(np.asarray(t))
    return grid, a, fields, worst
