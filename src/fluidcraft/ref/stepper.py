"""Heun (SSP-RK2) time stepping with a full projection in every stage.

There is no viscous-pressure splitting: each stage projects the whole
predicted velocity, so there is no splitting error and no pressure boundary
layer. Diffusion is explicit.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import ops
from .bdim import Immersion, mix
from .poisson import solve_periodic, solve_weighted


def project(w, h: float, poisson=solve_periodic):
    """Return ``(w - G phi, phi)`` with ``D G phi = D w``, so ``D(w - G phi) = 0``."""
    phi = poisson(ops.divergence(w, h), h)
    g = ops.gradient(phi, h)
    return tuple(wd - gd for wd, gd in zip(w, g)), phi


def make_rhs(h: float, nu: float, convection=None):
    """``R(u) = -N(u) + nu L u``, the momentum right-hand side without pressure.

    ``convection``: ``None`` (the default scheme, ``ops.DEFAULT_CONVECTION``), a name of
    ``ops.CONVECTION`` or an operator ``convection(u, h)`` (:func:`fluidcraft.ref.ops.convection`). The
    makers of this module take only ``h``: their stencils wrap, which is right on a periodic grid.
    A grid with bounded directions resolves through :func:`fluidcraft.ref.boundary.convection_for`.
    """
    convection = ops.convection(convection)

    def rhs(u):
        n = convection(u, h)
        return tuple(-nd + nu * ops.laplacian(ud, h) for nd, ud in zip(n, u))

    return rhs


def make_step(h: float, nu: float, dt: float, convection=None,
              poisson=solve_periodic):
    """One Heun step: ``u1 = P(u + dt R(u))``, ``u_next = P((u + u1 + dt R(u1)) / 2)``."""
    rhs = make_rhs(h, nu, convection)

    def step(u):
        r0 = rhs(u)
        u1, _ = project(tuple(ud + dt * rd for ud, rd in zip(u, r0)), h, poisson)
        r1 = rhs(u1)
        w = tuple(0.5 * (ud + u1d + dt * r1d) for ud, u1d, r1d in zip(u, u1, r1))
        u_next, _ = project(w, h, poisson)
        return u_next

    return step


def make_pressure(h: float, nu: float, convection=None,
                  poisson=solve_periodic):
    """Instantaneous pressure of a divergence-free field, from ``D G p = D R(u)``.

    It costs one extra Poisson solve. The projection potentials of the stages
    are only first-order accurate as a pressure (Sanderse & Koren 2012); this
    one has the spatial order of the operators and no time error.
    """
    rhs = make_rhs(h, nu, convection)

    def pressure(u):
        return poisson(ops.divergence(rhs(u), h), h)

    return pressure


def advance(u0, step, nsteps: int):
    """Apply ``step`` ``nsteps`` times in a compiled loop."""
    return jax.lax.fori_loop(0, nsteps, lambda _, u: step(u), u0)


def roundoff_as_zero(rhs, w, sigma, h: float):
    """``rhs = D w - sigma`` set to zero when its largest entry is below one rounding unit of its largest term.

    A term of ``D w - sigma`` is at most ``2 max|w_d| / h`` per direction plus
    ``max|sigma|``. A right-hand side below ``eps`` times their sum holds no
    information the arithmetic can resolve: ``w`` is divergence-free to working
    precision and the projection's right-hand side is zero. Without this, the
    CG's relative target ``tol |rhs|`` asks for ten more digits of round-off,
    whose part along the live constant the CG cannot remove: the V-cycle
    amplifies that direction and the iterates overflow to NaN (an exact plane
    Couette flow under the history-free step on CPU, where XLA rounds two reads
    of one fused field differently, so ``D w`` is 1e-17 instead of 0).
    Every other right-hand side is returned unchanged, bit for bit (an exactly
    zero one keeps its signs of zero).
    """
    eps = jnp.finfo(rhs.dtype).eps
    terms = sum(2.0 * jnp.max(jnp.abs(wd)) for wd in w) / h + jnp.max(jnp.abs(sigma))
    return jnp.where(jnp.max(jnp.abs(rhs)) <= eps * terms, 0.0 * rhs, rhs)


def project_weighted(w, imm: Immersion, h: float, phi0=None, tol: float = 1e-10,
                     maxiter: int = 500, compatible: bool = False, poisson=None):
    """``u = w - mu0 G phi`` with ``D(mu0 G phi) = D w - sigma``, so ``D u = sigma`` on live cells.

    The correction vanishes where ``mu0 = 0``, so the body velocity set by the
    mixing survives inside the body. A right-hand side at round-off level is
    taken as zero (:func:`roundoff_as_zero`). Returns ``(u, phi, cg_iterations)``.
    ``poisson`` (default None: :func:`fluidcraft.ref.poisson.solve_weighted`) is a solver with the
    signature of ``solve_weighted``; :func:`fluidcraft.ref.adjoint.solve_weighted_diff` is the
    differentiable one (same forward arithmetic).
    """
    solve = solve_weighted if poisson is None else poisson
    rhs = roundoff_as_zero(ops.divergence(w, h) - imm.sigma, w, imm.sigma, h)
    phi, iters, _ = solve(rhs, imm.mu0, h, x0=phi0, tol=tol, maxiter=maxiter, compatible=compatible)
    g = ops.gradient(phi, h)
    return tuple(wd - m * gd for wd, m, gd in zip(w, imm.mu0, g)), phi, iters


CORRECTORS = ("remix", "once")


def corrector_input(u, u1, r1, dt: float, imm: Immersion, h: float, immerse=mix,
                    corrector: str = "once"):
    """The immersed field the second Heun stage projects, and the unmixed Heun average ``w``.

    * ``"once"`` (default, as WaterLily) immerses only the new forward-Euler
      candidate ``u + dt R(u1)`` and averages it with ``u1``: every branch is
      mixed once. B14's added mass at the first step is second order.
    * ``"remix"`` immerses ``w = (u + u1 + dt R(u1)) / 2``; ``u1`` is already
      immersed, so the band of ``u1`` is mixed a second time and the added
      mass is first order.
    """
    w = tuple(0.5 * (a + b + dt * c) for a, b, c in zip(u, u1, r1))
    if corrector == "remix":
        return immerse(w, imm, h), w
    if corrector == "once":
        g = immerse(tuple(a + dt * c for a, c in zip(u, r1)), imm, h)
        return tuple(0.5 * (a + b) for a, b in zip(u1, g)), w
    raise ValueError(f"unknown corrector {corrector!r}")


def make_immersed_step(h: float, nu: float, dt: float, convection=None,
                       tol: float = 1e-10, maxiter: int = 500, immerse=mix,
                       corrector: str = "once", closure=None, compatible: bool = False, poisson=None):
    """Heun step with BDIM immersion and the ``mu0``-weighted projection in each stage.

    ``step(u, phi, imm) -> (u_next, phi_next, impulse, cg_iterations)``.

    ``immerse(f, imm, h)`` is the immersion slot (``bdim.mix`` by default) and
    ``corrector`` the form of the second stage (:func:`corrector_input`).
    ``closure(u, imm, h)``, if given, is the field the momentum right-hand side
    reads instead of ``u`` (``bdim.ghost``: wall-consistent band values).
    ``phi`` is the first-stage projection potential, used as a warm start.
    ``impulse = I1 / 2 + I2``, with ``I_k = u_k - f_k`` at stage ``k``, is the
    velocity change that mixing and projection apply over the whole step, so
    ``rho h^n sum(impulse) / dt`` is the force the immersed boundaries exert on
    the field (the body feels minus that).

    ``step(u, phi, imm, force=(a0, a1))`` adds the face accelerations ``a0``
    to ``R(u)`` and ``a1`` to ``R(u1)`` (a body force);
    ``force=None`` (default) is the step without it.

    ``compatible`` (default False: unchanged) is passed to :func:`fluidcraft.ref.poisson.solve_weighted`: the CG
    projects the live constant out at every iteration (the bounded step has the same option).

    ``poisson`` (default None: :func:`fluidcraft.ref.poisson.solve_weighted`) is the Poisson solver of
    both projections (:func:`project_weighted`).
    """
    if corrector not in CORRECTORS:
        raise ValueError(f"unknown corrector {corrector!r}")
    base_rhs = make_rhs(h, nu, convection)

    def rhs(u, imm):
        return base_rhs(u if closure is None else closure(u, imm, h))

    def step(u, phi, imm, force=None):
        r0 = rhs(u, imm)
        if force is not None:
            r0 = tuple(rd + ad for rd, ad in zip(r0, force[0]))
        f1 = tuple(ud + dt * rd for ud, rd in zip(u, r0))
        u1, phi1, it1 = project_weighted(immerse(f1, imm, h), imm, h, phi, tol, maxiter, compatible, poisson)
        r1 = rhs(u1, imm)
        if force is not None:
            r1 = tuple(rd + ad for rd, ad in zip(r1, force[1]))
        mixed, w = corrector_input(u, u1, r1, dt, imm, h, immerse, corrector)
        u2, phi2, it2 = project_weighted(mixed, imm, h, 0.5 * phi1, tol, maxiter, compatible, poisson)
        impulse = tuple(0.5 * (a - b) + (c - e) for a, b, c, e in zip(u1, f1, u2, w))
        return u2, 2.0 * phi2, impulse, it1 + it2

    return step
