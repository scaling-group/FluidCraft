"""HA: new extrema of the transported temperature, the measurement that picks the convection scheme.

A uniform velocity (1, 0.5) carries a
circular step (1 inside, 0 outside) and a Gaussian once around a periodic unit
box (two time units), without conduction, with the explicit Heun step of
:mod:`fluidcraft.ref.heat`. Recorded per scheme, Courant number and grid: the
largest overshoot ``max T - 1`` and undershoot ``-min T`` seen at the end of
any step, the error norms at the end, and for the Gaussian the observed order.

The rule, written before any run: the default scheme of the temperature is,
among the schemes whose over- and undershoot on the step at a Courant number
of 0.25 stay below 1e-3 of the jump on every grid, the one with the smallest
L1 error of the Gaussian on the finest grid.

An earlier run picked the limited QUICK with the bound ``beta = 3`` at a Courant
number of 0.25 and showed that 0.5 needs ``beta = 1``: the bound follows the
Courant number, ``beta = 1 / C - 1`` (:func:`fluidcraft.ref.heat.limiter_bound`).
:func:`run_one` is one such transport; the tests run it.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import heat
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import heat_runs

VELOCITY = (1.0, 0.5)
T_END = 2.0
RADIUS = 0.15
WIDTH = 0.08


def initial(grid: Grid, shape: str) -> np.ndarray:
    x, y = grid.centres()
    r = np.hypot(x - 0.5, y - 0.5)
    if shape == "step":
        return (r < RADIUS).astype(np.float64)
    if shape == "gauss":
        return np.exp(-0.5 * (r / WIDTH) ** 2)
    raise ValueError(shape)


def run_one(n: int, courant: float, scheme: str, shape: str) -> dict:
    """One transport: ``courant`` is ``dt / h`` times the larger velocity component."""
    grid = Grid.periodic_box(n, 2, length=1.0)
    steps = int(np.ceil(T_END / (courant * grid.h / max(VELOCITY))))
    dt = T_END / steps
    th = heat.coefficients(grid, kf=0.0)
    step = heat.make_step(grid, None, th, dt, scheme, conduction="explicit")
    u = tuple(jnp.full(grid.shape, v) for v in VELOCITY)
    t0 = initial(grid, shape)
    t, _, lo, hi, _ = heat_runs.march(step, steps)(jnp.asarray(t0), u, u, 0.0, dt)
    t = np.asarray(t)
    row = {"n": n, "courant": courant, "courant_sum": dt * sum(VELOCITY) / grid.h, "scheme": scheme,
           "shape": shape, "steps": steps, "dt": dt,
           "overshoot": float(hi) - 1.0, "undershoot": -float(lo),
           "overshoot_end": float(t.max()) - 1.0, "undershoot_end": -float(t.min()),
           "mean_drift": float(t.mean() - t0.mean()), "finite": bool(np.all(np.isfinite(t))),
           **heat_runs.norms(t - t0)}
    return row
