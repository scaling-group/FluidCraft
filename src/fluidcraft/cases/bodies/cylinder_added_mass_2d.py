"""B14: a free cylinder pushed from rest by a constant force inside a concentric outer wall.

At the impulsive start the fluid acts only through its added mass, so the
initial acceleration is a = F / (m + m_a), with m = rho_s pi R^2 and, for a
concentric outer cylinder of radius R_o (potential flow),
m_a = rho_f pi R^2 (R_o^2 + R^2) / (R_o^2 - R^2). The viscosity is small enough
that it does not act within the first steps, so the acceleration must also stay
at that value over the next steps (the BDIM band, mixed again every step, lets
it drift by O(h)). An explicit (lagged-force) coupling at m_a > m diverges.
:func:`simulate` runs the cylinder; the geometry (:func:`body_sdf`, :func:`wall_sdf`) and
:func:`expected_acceleration` are shared with the tests and checks.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import bdim
from fluidcraft.ref.free_body import RigidBody, Walls, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import field_snapshots

BOX = 5.0
CENTRE = (2.5, 2.5)
R, R_OUT = 0.5, 2.0
NU = 1e-4
FORCE = 1.0


def body_sdf(points, xc):
    dx, dy = points[0] - xc[0], points[1] - xc[1]
    r = jnp.hypot(dx, dy)
    rs = jnp.where(r > 0.0, r, 1.0)
    return r - R, (dx / rs, dy / rs)


def wall_sdf(points):
    dx, dy = points[0] - CENTRE[0], points[1] - CENTRE[1]
    r = jnp.hypot(dx, dy)
    rs = jnp.where(r > 0.0, r, 1.0)
    return R_OUT - r, (-dx / rs, -dy / rs)


def wall_velocity(points):
    return tuple(jnp.zeros_like(points[0]) for _ in points)


def added_mass() -> float:
    return math.pi * R**2 * (R_OUT**2 + R**2) / (R_OUT**2 - R**2)


def expected_acceleration(density_ratio: float) -> float:
    return FORCE / (density_ratio * math.pi * R**2 + added_mass())


HF_SWITCH = {"hf": "c0", "hf_c1": "c1"}


def _shifted(sdf, shift):
    """``sdf`` with ``shift`` added to the distance (a negative shift grows the body)."""
    def shifted(*args):
        d, n = sdf(*args)
        return d + shift, n
    return shifted


def simulate(n: int, density_ratio: float, dt: float, nsteps: int, mode: str = "schur",
             scheme: str = "bdim", snapshot: str | None = None, wall_shift: bool = False,
             **options):
    """Velocity history of the cylinder, shape (nsteps, 3): (V_x, V_y, Omega).

    ``options`` go to :func:`make_coupled_step` (``corrector``, ``immerse``,
    ``eps_cells``); ``scheme="hf"`` uses the history-free band with the
    wall-consistent momentum closure (C0 prototype), ``"hf_c1"`` the same with
    the smooth switch. ``snapshot`` names the final state in the field archive
    (:mod:`fluidcraft.cases.common.field_snapshots`). ``wall_shift`` shifts the signed distance of
    the cylinder and of the outer wall by the mean BDIM wall offset at
    ``sigma = nu dt / h^2`` (:func:`fluidcraft.ref.bdim.wall_offset_cells`).
    """
    grid = Grid((n, n), BOX / n)
    cylinder, outer = body_sdf, wall_sdf
    if wall_shift:
        shift = bdim.wall_offset_cells(NU * dt / grid.h**2, options.get("eps_cells", 1.0)) * grid.h
        cylinder, outer = _shifted(body_sdf, shift), _shifted(wall_sdf, shift)
    if scheme in HF_SWITCH:
        options = dict(options, **bdim.history_free(options.get("eps_cells", 1.0) * grid.h,
                                                    HF_SWITCH[scheme]))
    elif scheme != "bdim":
        raise ValueError(f"unknown scheme {scheme!r}")
    body = RigidBody(cylinder, density_ratio, (FORCE, 0.0, 0.0))
    step = make_coupled_step(grid, NU, dt, body, Walls(outer, wall_velocity), mode=mode,
                             **options)
    zeros = jnp.zeros(grid.shape)
    state = ((zeros, zeros), zeros, (jnp.asarray(CENTRE[0]), jnp.asarray(CENTRE[1])),
             jnp.zeros(3), jnp.zeros(3))

    def body_fn(carry, _):
        carry = step(carry)
        return carry, carry[3]

    final, qs = jax.jit(lambda st: jax.lax.scan(body_fn, st, None, length=nsteps))(state)
    if snapshot is not None and field_snapshots.enabled():
        u, phi, xc = final[0], final[1], final[2]
        points = grid.centres()
        sdf = np.minimum(np.asarray(body_sdf(points, xc)[0]), np.asarray(wall_sdf(points)[0]))
        field_snapshots.save("B14", snapshot, grid, u, p=phi, sdf=sdf, time=nsteps * dt, scheme=scheme,
                    density_ratio=density_ratio, steps=nsteps)
    return np.asarray(qs)


