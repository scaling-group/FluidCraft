"""Boussinesq buoyancy: the temperature drives the momentum (reference layer).

    du/dt = R(u) - grad p + a(T),   a = -beta (T - T_ref) g

The force lives on the faces: on the ``d``-faces ``a_d = -beta g_d (mean of the
two adjacent cell temperatures - T_ref)``. One coupled step is Heun on the
pair (u, T), with the implicit conduction partner of :mod:`fluidcraft.ref.heat`:

1. the first temperature stage ``Y`` from ``T`` and ``u`` (``heat.make_stages``);
2. the momentum step with ``force = (a(T), a(Y))``: ``a(T)`` joins ``R(u)``
   in the first stage, ``a(Y)`` joins ``R(u1)`` in the second
   (``boundary.make_bounded_immersed_step``);
3. the second temperature stage with the first-stage velocity ``u1``.

``Y`` and ``u1`` are both first-stage values at ``t + dt``, so the force of
the second stage reads the state of the same stage as the rest of the
right-hand side: second order, and a steady state stays a fixed point.
"""

from __future__ import annotations

import jax.numpy as jnp

from .grid import Grid


def face_force(grid: Grid, gravity, beta: float = 1.0, t_ref: float = 0.0):
    """``force(T) -> (a_0, ..., a_{n-1})``: ``-beta g_d (face mean of T - t_ref)`` on the ``d``-faces.

    ``gravity`` is the vector ``g`` (one entry per direction); directions with
    ``g_d = 0`` get zero. The face mean of the lower ``d``-face of cell ``i``
    is ``(T[i - e_d] + T[i]) / 2``. Faces on domain boundaries and in ghost
    layers get a value too; the momentum step adds it only on the faces it
    advances.
    """
    if len(gravity) != grid.ndim:
        raise ValueError("gravity needs one entry per direction")
    gravity = tuple(float(g) for g in gravity)

    def force(t):
        out = []
        for d, g in enumerate(gravity):
            if g == 0.0:
                out.append(jnp.zeros_like(t))
            else:
                out.append(-beta * g * (0.5 * (jnp.roll(t, 1, axis=d) + t) - t_ref))
        return tuple(out)

    return force


def make_step(flow, stages: dict, force, source=None, dt: float | None = None):
    """One coupled step ``step(u, phi, T, imm, precond="mg", time=0.0) -> (u, phi, T, info)``.

    ``flow`` is a step of :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`
    (``flow(u, phi, imm, precond, force=...) -> (u, phi, stages)``), ``stages``
    the dict of :func:`fluidcraft.ref.heat.make_stages` for the same ``dt`` (``control``: the temperature's,
    ``{"source": q}``, :mod:`fluidcraft.ref.control`),
    ``force`` a function of the temperature (:func:`face_force`).
    ``source(time)``, if given, is a further face acceleration added to the
    force at the stage times ``time`` and ``time + dt`` (a manufactured
    solution); it needs ``dt``. ``info`` holds the stages of the flow step
    (``flow``), the temperature CG counts (``heat_iterations``) and ``Y``.
    """
    if source is not None and dt is None:
        raise ValueError("a time-dependent source needs dt")
    first, second, hold = stages["first"], stages["second"], stages["hold"]

    def step(u, phi, t, imm, precond="mg", time=0.0, control=None):
        y, carry = first(t, u, time, control)
        a0, a1 = force(hold(t)), force(y)
        if source is not None:
            a0 = tuple(a + s for a, s in zip(a0, source(time)))
            a1 = tuple(a + s for a, s in zip(a1, source(time + dt)))
        u_next, phi_next, st = flow(u, phi, imm, precond, force=(a0, a1))
        t_next, iters = second(carry, st["u1"])
        return u_next, phi_next, t_next, {"flow": st, "heat_iterations": iters, "y": y}

    return step
