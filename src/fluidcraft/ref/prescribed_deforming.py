"""A body whose shape and surface motion are given functions of time: a deforming, possibly closed, cavity.

The step is :func:`fluidcraft.ref.boundary.make_bounded_immersed_step` with ``outflow="balance"``,
called with the immersion of the body measured at the end of the step, as for the prescribed rigid
body of :mod:`fluidcraft.ref.prescribed_rigid`. Both Heun stages take the geometry of ``t_n + dt``, and one
geometry means one multigrid hierarchy per step.

Shapes. A *part* is a function ``part(points, t) -> (d, normal, velocity)``: the signed distance
(``d > 0`` in the fluid), its gradient (the unit normal into the fluid) and the velocity of the
body there, each a tuple of arrays over ``points``. Parts combine by :func:`union` (the fluid of
either: the largest ``d``) and :func:`intersect` (the fluid of both: the smallest ``d``); the normal
and the velocity follow the part that gives the result, the first one on ties, so every face takes
the velocity of the surface it is nearest to in the sense of the combined distance. :func:`solid`
turns a part whose positive side is a solid's inside into a fluid part (``-d``, ``-n``). The
distances of a union or intersection are exact on the fluid side of every surface away from the
seams and an approximation inside the solid; BDIM only needs them within its half width.

Divergence. A deforming body has ``div b != 0``: the divergence source of the projection is
``sigma = (1 - mu0) D b`` at the cell centres (Gazzola et al. 2011; :func:`fluidcraft.ref.bdim.divergence_source`),
``mu0`` from the distance at the cell centre and ``b`` the face velocities of the immersion.

Gait. The second argument of a part is its gait state: the time, unless a control drives it. With
``control={"gait": rate}`` (:mod:`fluidcraft.ref.control`; ``rate`` a scalar) the step takes the
shape at the gait state ``t + dt * rate`` and the surface velocity times ``rate`` (:func:`rated`): the
same motion played faster, slower, stopped or backwards, as a policy sets it step by step. The
caller carries the gait state on (``stages["t1"]``).

Compatibility. The projection's Neumann problem on the live cells is solvable only when the sum of
its right-hand side over the live cells is zero (:func:`fluidcraft.ref.boundary.live_excess`). With a
deforming body that sum is the net flux out through the domain sides plus the volume the body pushes
out; ``outflow="balance"`` takes it up on the outflow faces next to live cells, in proportion to
their mu0. :func:`compatibility` reports the parts.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp

from . import boundary as bd
from . import ops
from .control import take
from .bdim import Immersion, immersion
from .bdim import divergence_source
from .grid import Grid
from .poisson import dead_cells

Part = Callable  # (points, t) -> (d, normal, velocity)


def _select(parts, points, t, larger: bool):
    best = None
    for part in parts:
        d, n, b = part(points, t)
        d = jnp.asarray(d)
        n = tuple(jnp.asarray(c) for c in n)
        b = tuple(jnp.asarray(c) + jnp.zeros_like(d) for c in b)
        if best is None:
            best = (d, n, b)
            continue
        take = d > best[0] if larger else d < best[0]
        best = (jnp.where(take, d, best[0]),
                tuple(jnp.where(take, a, c) for a, c in zip(n, best[1])),
                tuple(jnp.where(take, a, c) for a, c in zip(b, best[2])))
    return best


def union(*parts) -> Part:
    """The fluid of any of ``parts``: the largest distance; normal and velocity of the part that gives it."""
    return lambda points, t: _select(parts, points, t, True)


def intersect(*parts) -> Part:
    """The fluid of all of ``parts``: the smallest distance; normal and velocity of the part that gives it."""
    return lambda points, t: _select(parts, points, t, False)


def solid(part) -> Part:
    """A part whose positive side is a solid's inside, as a fluid part (the fluid is outside the solid)."""
    def out(points, t):
        d, n, b = part(points, t)
        return -jnp.asarray(d), tuple(-jnp.asarray(c) for c in n), b
    return out


def rated(body: Part, rate) -> Part:
    """``body`` with its gait state run at ``rate`` (a scalar): the shape at the gait state, the surface velocity
    times ``rate`` (the gait control)."""
    def out(points, z):
        d, n, b = body(points, z)
        return d, n, tuple(rate * jnp.asarray(c) for c in b)
    return out


def measure(grid: Grid, body: Part, t, eps_cells: float = 1.0, rate=None) -> Immersion:
    """The BDIM data of ``body`` at time (gait state) ``t`` on every face of ``grid``, with the divergence source;
    with ``rate``, of :func:`rated` ``(body, rate)``."""
    if rate is not None:
        body = rated(body, rate)
    distance, normal, velocity = [], [], []
    for d in range(grid.ndim):
        points = tuple(jnp.asarray(p) for p in grid.faces(d))
        dist, n, b = body(points, t)
        distance.append(dist)
        normal.append(n)
        velocity.append(b[d])
    eps = eps_cells * grid.h
    centres = tuple(jnp.asarray(p) for p in grid.centres())
    sigma = divergence_source(tuple(velocity), body(centres, t)[0], eps, grid.h)
    return immersion(distance, normal, velocity, eps, sigma)


def compatibility(u, imm: Immersion, grid: Grid) -> dict:
    """The volume balance of a (mixed, corrected) field ``u`` on the live cells of ``imm``.

    ``excess`` is the sum of the projection's right-hand side over the live cells (times the cell
    volume), ``side`` the net flux out of the live region through the domain sides, ``body`` =
    ``excess - side``: the volume per unit time the immersed body pushes out of its dead cells, less
    its divergence source.
    """
    mu = bd.poisson_weights(imm, grid)
    live = jnp.logical_not(dead_cells(mu))
    excess = bd.live_excess(u, grid, live, imm.sigma)
    side = bd.net_outflux(u, grid, live)
    # the same balance from the faces: the flux out of the live region through every face between a live and
    # a dead cell (domain sides included), less the divergence source; minus the sides' share it is the wall's
    area, vol = grid.h ** (grid.ndim - 1), grid.h ** grid.ndim
    total = 0.0
    for d in range(grid.ndim):
        below = jnp.roll(live, 1, axis=d)                 # the cell on the lower side of the d-face
        out = jnp.where(below & ~live, u[d], 0.0) - jnp.where(~below & live, u[d], 0.0)
        total = total + area * ops.fixed_sum(out)
    wall = total - side - vol * ops.fixed_sum(jnp.where(live, imm.sigma, 0.0))
    return {"excess": excess, "side": side, "body": excess - side, "wall": wall}


def make_deforming_step(grid: Grid, nu: float, dt: float, bc, body: Part, eps_cells: float = 1.0,
                        convection=None, tol: float = 1e-10, maxiter: int = 500, outflow: str = "balance",
                        prescribed: str = "kept", compatible: bool = False):
    """``step(u, phi, t, precond="mg", control=None) -> (u_next, phi_next, stages)`` from ``t`` to ``t + dt``.

    The bounded step of :func:`fluidcraft.ref.boundary.make_bounded_immersed_step` with the immersion of
    ``body`` at ``t + dt`` (``stages["imm"]``). ``control={"gait": rate}``: ``t`` is the gait state, the
    immersion that of :func:`rated` ``(body, rate)`` at ``t + dt * rate`` (``stages["t1"]``, the next gait
    state; ``t + dt`` without the control). ``outflow`` defaults to ``"balance"``, the only mode
    that keeps the Neumann problem compatible while the body changes the live volume; the others are
    there for comparison (criterion L1-W). ``compatible`` (the CG's projection of the live constant)
    stays off in the LV case: it would hide an incompatibility instead of removing it.
    """
    step0 = bd.make_bounded_immersed_step(grid, nu, dt, bc, convection=convection, tol=tol, maxiter=maxiter,
                                          outflow=outflow, prescribed=prescribed, compatible=compatible)

    def step(u, phi, t, precond="mg", control=None):
        ctl = take(control, ("gait",), "deforming step")
        if "gait" in ctl:
            rate = jnp.asarray(ctl["gait"], dtype=jnp.float64)
            if rate.shape != ():
                raise ValueError(f"deforming step: the gait of a part is a scalar rate, got shape {rate.shape}")
            t1 = t + dt * rate
            imm = measure(grid, body, t1, eps_cells, rate)
        else:
            t1 = t + dt
            imm = measure(grid, body, t1, eps_cells)
        u2, phi2, out = step0(u, phi, imm, precond)
        out = dict(out)
        out["imm"] = imm
        out["t1"] = t1
        return u2, phi2, out

    step.controls = {"gait": ()}
    return step
