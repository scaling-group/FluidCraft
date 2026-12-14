"""The problem of the tool ``gradient``: the channel of the differentiability tests (``tests/suite/test_adjoint.py``).

A channel of height 1 and length 2 (48 x 24 cells, h = 1/24) with a parabolic inflow scaled by the inflow amplitude
``a``, a convective outflow and no-slip walls; a cylinder of radius ``R`` at (0.5, 0.5) that heaves with amplitude
``A`` at frequency 1 and rotates at rate ``Om`` (prescribed motion, :mod:`fluidcraft.ref.prescribed_rigid`), on the
bounded projection-BDIM step of the reference layer with the default convection scheme, nu = 0.01, dt = h / 4.
The objective is the kinetic energy in the window 0.7 < x < 1.6, 0.2 < y < 0.8 behind the cylinder, averaged
over the steps, plus its value after the last step. The gradient is reverse mode through every step, with the
Poisson solves differentiated implicitly (:func:`fluidcraft.ref.adjoint.solve_weighted_diff`) and the steps
checkpointed (:func:`fluidcraft.ref.adjoint.rollout`).
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from ..ref import adjoint, boundary, ops
from ..ref.boundary import Side
from ..ref.grid import Grid
from ..ref.prescribed_rigid import PrescribedBody, make_prescribed_step

PROBLEM = ("window kinetic energy behind a heaving, rotating cylinder in a channel (48 x 24 cells, nu 0.01), "
           "mean over the steps plus the final value; JAX reference layer, float64")
NX, NY = 48, 24
H = 1.0 / NY
NU = 0.01
DT = 0.25 * H
NAMES = ("inflow", "radius", "heave", "rotation")
SCALE = (1.0, 0.1, 0.1, 10.0)           # a large change of each parameter (as tests/suite/test_adjoint.py)
STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)  # central-difference steps, in units of SCALE
FD_THRESHOLD = 1e-6                     # best relative difference over STEPS: the bar of tests/suite/test_adjoint.py
TOL = 1e-12                             # CG tolerance of the forward and adjoint solves


def _grid():
    return Grid.bounded((NX, NY), H, align=8)


def _bc():
    return ((Side("inflow", lambda q: (4.0 * q[1] * (1.0 - q[1]), np.zeros_like(q[1]))),
             Side("outflow", speed=2.0 / 3.0)), (Side("wall"), Side("wall")))


def _disc(radius):
    def sdf(points, xc):
        dx, dy = points[0] - xc[0], points[1] - xc[1]
        r = jnp.sqrt(dx * dx + dy * dy + 1e-300)
        return r - radius, (dx / r, dy / r)
    return sdf


def _body(p):
    amp, om = p[2], p[3]
    w = 2.0 * math.pi
    return PrescribedBody(_disc(p[1]),
                          position=lambda t: (jnp.asarray(0.5), 0.5 + amp * jnp.sin(w * t)),
                          velocity=lambda t: jnp.stack([0.0 * t, amp * w * jnp.cos(w * t), om + 0.0 * t]))


def objective(p, nsteps: int):
    """The objective of parameters ``p = (a, R, A, Om)`` over ``nsteps`` steps."""
    grid = _grid()
    step = make_prescribed_step(grid, NU, DT, _bc(), _body(p), inflow_factor=lambda t: p[0], tol=TOL,
                                poisson=adjoint.solve_weighted_diff)
    x, y = grid.centres()
    win = jnp.asarray(((x > 0.7) & (x < 1.6) & (y > 0.2) & (y < 0.8)).astype(np.float64))
    yf = grid.faces(0)[1]
    u0 = boundary.make_fill(grid, _bc())((jnp.asarray(4.0 * yf * (1.0 - yf)), jnp.zeros(grid.shape)))

    def energy(u):
        return 0.5 * H * H * ops.fixed_sum(win * (u[0] ** 2 + u[1] ** 2))

    def body(carry, k):
        u, phi = carry
        u, phi, _ = step(u, phi, k * DT)
        return (u, phi), energy(u)

    (u, _), e = adjoint.rollout(body, (u0, jnp.zeros(u0[0].shape)), nsteps)
    return jnp.mean(e) + energy(u)


@functools.lru_cache(maxsize=8)
def _compiled(nsteps: int):
    return jax.jit(jax.value_and_grad(functools.partial(objective, nsteps=nsteps)))


def value(p, nsteps: int) -> float:
    """The objective (through the compiled value-and-gradient function: one compilation serves both)."""
    return value_and_grad(p, nsteps)[0]


def value_and_grad(p, nsteps: int):
    """``(value, gradient)`` with the gradient as a numpy array in the order of NAMES."""
    v, g = _compiled(int(nsteps))(jnp.asarray(p, dtype=jnp.float64))
    return float(v), np.asarray(g)
