"""NM: a manufactured solution of the coupled flow and temperature.

Periodic box [0, 2 pi]^2, the exact fields

    u = e(t) (sin x cos y, -cos x sin y),   e(t) = cos t       (discretely divergence-free on the MAC faces)
    theta = cos(x + y - t)

with ``nu = 0.01`` (0.05 until an earlier run, see below), ``kappa = 0.07`` and the buoyancy ``a = c theta e_y``,
``c = 1`` (gravity ``(0, -1)``, ``beta = 1``). The sources are the residuals
of the continuous equations at the exact fields:

    momentum:     s = (e' + 2 nu e) (sin x cos y, -cos x sin y) - c theta e_y
                  (the convection of this velocity is a gradient and goes into the pressure);
    temperature:  S = sin(phi) (1 - u - v) + 2 kappa cos(phi),   phi = x + y - t.

The momentum source enters the force of both Heun stages at the stage times
``t`` and ``t + dt``; the temperature source through ``source_time``. The
buoyancy itself is the discrete one of :func:`fluidcraft.ref.buoyancy.face_force`
(face mean of the cell temperatures), with ``a(T)`` in the first and ``a(Y)``
in the second stage.

Parts:

* ``space``: N = 32, 64, 128, 256, ``dt = 1 / ceil(5 / h)`` (about 0.2 h), to
  t = 1; L2 errors of u and theta against the exact fields; momentum
  convection QUICK and central, temperature QUICK (judged), the limited
  temperature scheme reported.
* ``time``: N = 128, dt = 0.02 halved four times, to t = 1; the orders of the
  self-convergence (differences of consecutive step sizes). This is the order
  of the coupled time integration on its own. The same with the force of the
  second stage lagged (``a(T^n)`` in both stages), reported only: expected
  first order.

Criteria (written before any run): space, the last two orders >= 1.8 for u
and theta with both momentum schemes; time, the last two orders >= 1.8 for u
and theta.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import buoyancy, heat
from fluidcraft.ref.bdim import measure
from fluidcraft.ref.boundary import make_bounded_immersed_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import heat_runs

# nu was 0.05 in an earlier run: with dt about 0.2 h the explicit viscous limit h^2 / (4 nu) of Heun was exceeded at
# N = 256 (1.6 times) and at dt = 0.02 on N = 128 (1.7 times), and those runs were not finite; 0.01 keeps every
# step of both parts within 0.33 of that limit. The criteria are unchanged.
NU, KAPPA, COUPLING = 0.01, 0.07, 1.0
T_END = 1.0


def exact(grid: Grid, t: float):
    xu, yu = grid.faces(0)
    xv, yv = grid.faces(1)
    xc, yc = grid.centres()
    e = math.cos(t)
    u = (e * np.sin(xu) * np.cos(yu), -e * np.cos(xv) * np.sin(yv))
    return u, np.cos(xc + yc - t)


def no_body(points):
    return (np.full_like(points[0], 1e3), (np.ones_like(points[0]), np.zeros_like(points[0])))


def at_rest(points):
    return (np.zeros_like(points[0]), np.zeros_like(points[0]))


def build(n: int, dt: float, momentum: str = "quick", scheme: str = "quick", lagged: bool = False,
          tol: float = 1e-12):
    grid = Grid.periodic_box(n, 2)
    imm = measure(grid, no_body, at_rest, 1.0)
    flow = make_bounded_immersed_step(grid, NU, dt, (None, None), convection=momentum, tol=tol)
    xu, yu = (jnp.asarray(a) for a in grid.faces(0))
    xv, yv = (jnp.asarray(a) for a in grid.faces(1))
    xc, yc = (jnp.asarray(a) for a in grid.centres())

    def momentum_source(t):
        g = -jnp.sin(t) + 2.0 * NU * jnp.cos(t)
        return (g * jnp.sin(xu) * jnp.cos(yu),
                -g * jnp.cos(xv) * jnp.sin(yv) - COUPLING * jnp.cos(xv + yv - t))

    def heat_source(t):
        phase = xc + yc - t
        e = jnp.cos(t)
        uc, vc = e * jnp.sin(xc) * jnp.cos(yc), -e * jnp.cos(xc) * jnp.sin(yc)
        return jnp.sin(phase) * (1.0 - uc - vc) + 2.0 * KAPPA * jnp.cos(phase)

    th = heat.coefficients(grid, None, kf=KAPPA)
    stages = heat.make_stages(grid, None, th, dt, scheme, conduction="implicit", tol=tol, maxiter=400,
                              source_time=heat_source, courant=dt / grid.h)
    force = buoyancy.face_force(grid, (0.0, -1.0), beta=COUPLING)
    if not lagged:
        step = buoyancy.make_step(flow, stages, force, source=momentum_source, dt=dt)
    else:
        first, second, hold = stages["first"], stages["second"], stages["hold"]

        def step(u, phi, t, imm_, precond="mg", time=0.0):
            _, carry = first(t, u, time)
            a = force(hold(t))
            a0 = tuple(x + s for x, s in zip(a, momentum_source(time)))
            a1 = tuple(x + s for x, s in zip(a, momentum_source(time + dt)))
            u_next, phi_next, st = flow(u, phi, imm_, precond, force=(a0, a1))
            t_next, iters = second(carry, st["u1"])
            return u_next, phi_next, t_next, {"flow": st, "heat_iterations": iters}
    return grid, imm, step


def run(n: int, steps: int, momentum: str = "quick", scheme: str = "quick", lagged: bool = False) -> dict:
    dt = T_END / steps
    grid, imm, step = build(n, dt, momentum, scheme, lagged)
    u0, t0 = exact(grid, 0.0)

    def body(carry, k):
        u, phi, t, worst = carry
        u, phi, t, info = step(u, phi, t, imm, "mg", k * dt)
        worst = jnp.maximum(worst, jnp.maximum(info["flow"]["iterations"].max(),
                                               info["heat_iterations"].max()).astype(jnp.int32))
        return (u, phi, t, worst), None

    march = jax.jit(lambda c: jax.lax.scan(body, c, jnp.arange(steps, dtype=jnp.float64))[0])
    start = (tuple(jnp.asarray(a) for a in u0), jnp.zeros(grid.shape), jnp.asarray(t0), jnp.zeros((), jnp.int32))
    u, phi, t, worst = march(start)
    ue, te = exact(grid, T_END)
    eu = np.concatenate([(np.asarray(a) - b).ravel() for a, b in zip(u, ue)])
    return {"n": n, "steps": steps, "dt": dt, "momentum": momentum, "scheme": scheme, "lagged": lagged,
            "u": heat_runs.norms(eu), "theta": heat_runs.norms(np.asarray(t) - te), "cg_max": int(worst),
            "finite": bool(np.all(np.isfinite(eu)) and np.all(np.isfinite(np.asarray(t)))),
            "fields": (u, t)}
