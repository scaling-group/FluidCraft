"""A rigid body whose motion is prescribed: position and velocity are given functions of time.

The step is :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`, called
with the immersion of the body measured at the end of the step. Nothing in
that step changes; this module only measures the moving geometry inside the
compiled loop and accounts for the momentum the body exchanges with the field.

Time level of the geometry. A step from ``t_n`` to ``t_n + dt`` immerses both
Heun stages with the body at its position and velocity of ``t_n + dt``, the
state both stages are candidates for (WaterLily measures the body at
``t + dt`` before its momentum step in the same way). One geometry per step
also means one multigrid hierarchy per step. The free rigid body of
:mod:`fluidcraft.ref.free_body` differs: its first stage keeps the geometry of
``t_n`` because the position of ``t_n + dt`` is part of the unknown there.

Force on the body. The generalized impulse ``Q`` the immersion gives the
field over a step (mixing plus the pressure part, as in
:func:`fluidcraft.ref.free_body.make_coupled_step`) acts on the whole field, the
fluid outside the body and the field inside it, which moves with the body.
With ``M`` the inertia of the field inside the body (per unit fluid density)

    F_hydro = -Q / dt + M (q(t_n + dt) - q(t_n)) / dt

is the force the fluid exerts on the body, centred at the middle of the step
(the lagged-force expression of the explicit mode of the coupled step).
``out["mass"]`` is the discrete ``M_jk = <e_j, (1 - mu0) e_k>``; a benchmark
that knows the exact volume may use that instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax.numpy as jnp

from . import ops
from .control import take, vector
from .bdim import immersion, ramp, wall_offset_cells
from .boundary import make_bounded_immersed_step, poisson_weights
from .free_body import rigid_modes
from .grid import Grid


@dataclass(frozen=True)
class PrescribedBody:
    """A rigid body with a prescribed motion.

    ``sdf(points, xc) -> (d, normal)`` with ``d > 0`` in the fluid, as for
    :class:`fluidcraft.ref.free_body.RigidBody` (without ``orientation`` the shape
    carries no orientation, so a rotation only shows in the surface velocity:
    bodies of revolution).
    ``position(t) -> xc`` (one entry per direction) and ``velocity(t) -> q``,
    the generalized velocity ``(V, Omega)`` about ``xc``: 3 entries in 2D,
    6 in 3D. Both are traced inside the compiled step, so they are written
    with ``jax.numpy`` and must be consistent, ``d xc / dt = V``.

    ``orientation(t) -> angle`` (optional, default ``None``) turns the shape
    with the body: the step then calls ``sdf(points, xc, angle)``, which
    evaluates the shape in the body frame (in 2D ``angle`` is the
    counter-clockwise rotation from the shape's reference pose, in radians,
    and ``d angle / dt`` must be ``Omega``). The impulse and the inertia of the
    field inside the body are unchanged: rotations stay about ``xc``.
    """

    sdf: Callable
    position: Callable
    velocity: Callable
    orientation: Callable | None = None


def make_prescribed_step(grid: Grid, nu: float, dt: float, bc, body: PrescribedBody,
                         eps_cells: float = 1.0, wall_shift: bool = False,
                         own_margin: float | None = None, ownership: str = "mask", **options):
    """Heun step of the bounded domain with one body in prescribed motion.

    ``step(u, phi, t, precond="mg", control=None) -> (u_next, phi_next, out)`` advances from ``t`` to
    ``t + dt``. ``control`` (default ``None``: the motion of ``body``) sets the motion of this step from outside
    (:mod:`fluidcraft.ref.control`): ``position``, ``velocity`` and ``orientation`` at ``t + dt`` replace
    ``body.position(t + dt)``, ``body.velocity(t + dt)`` and ``body.orientation(t + dt)`` (each given or not;
    keeping them consistent, ``d xc / dt = V``, is the caller's part), and ``inflow`` scales the inflow sides
    over the step. ``options`` go to :func:`make_bounded_immersed_step`
    (``tol``, ``maxiter``, ``corrector``, ``immerse``, ``closure``,
    ``convection``). ``out`` holds

    * ``impulse``: the generalized impulse the body gives the field over the
      step (translations, then rotations about the centre of ``t + dt``);
    * ``mass``: the discrete inertia of the field inside the body,
      ``<e_j, (1 - mu0) e_k>`` (see the module text for the force);
    * ``pressure``: the step potentials as a pressure, ``(phi_1 / 2 + phi_2) / dt``;
    * ``iterations``: the CG iterations of the two projections.

    ``wall_shift`` adds the mean BDIM wall offset at ``sigma = nu dt / h^2``
    to the signed distance (:func:`fluidcraft.ref.bdim.wall_offset_cells`, as
    ``bdim.measure(..., wall_sigma)`` does for a body at rest). ``own_margin``
    (default four cells) bounds the faces and cells whose impulse counts as
    the body's, which keeps the ghost fill of the domain boundaries out of it;
    the body must stay farther than that from every boundary.

    ``ownership`` (default ``"mask"``: unchanged) is the form of that bound: ``"mask"`` counts the faces
    and cells with ``dist < own_margin``; ``"smooth"`` weights them by ``1 - ramp((dist - own_margin + h) / h)``,
    1 up to one cell inside the bound and 0 beyond it, twice continuously differentiable in the distance
    (:func:`fluidcraft.ref.bdim.ramp`). The impulse vanishes outside the band of the body, so while the band
    stays inside the bound both give the same force; with ``"smooth"`` the force is also a smooth function of
    the body's position and shape where a face crosses the bound, which a gradient with respect to shape or
    motion parameters needs (:mod:`fluidcraft.ref.adjoint`).
    """
    if ownership not in ("mask", "smooth"):
        raise ValueError(f"ownership must be mask or smooth, got {ownership!r}")
    h, n = grid.h, grid.ndim
    vol = h ** n
    margin = 4.0 * h if own_margin is None else float(own_margin)
    shift = wall_offset_cells(nu * dt / (h * h), eps_cells) * h if wall_shift else None
    inner = make_bounded_immersed_step(grid, nu, dt, bc, **options)
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(n)]
    centres = tuple(jnp.asarray(p) for p in grid.centres())
    sigma = jnp.zeros(grid.shape)

    def own(dist):
        if ownership == "mask":
            return (dist < margin).astype(sigma.dtype)
        return 1.0 - ramp((dist - margin + h) / h)

    def geometry(t, control=None):
        """Immersion, rigid modes and ownership masks of the body at time ``t`` (or at the pose of ``control``)."""
        ctl = take(control, ("position", "velocity", "orientation"), "prescribed geometry")
        if "position" in ctl:
            xc = tuple(vector(ctl["position"], n, "position", "prescribed step"))
        else:
            xc = tuple(jnp.asarray(c) for c in body.position(t))
        modes = rigid_modes(faces, xc)
        if "velocity" in ctl:
            q = vector(ctl["velocity"], len(modes), "velocity", "prescribed step")
        else:
            q = jnp.asarray(body.velocity(t))
        if body.orientation is None and "orientation" not in ctl:
            def shape(points):
                return body.sdf(points, xc)
        else:
            angle = jnp.asarray(ctl["orientation"] if "orientation" in ctl else body.orientation(t))

            def shape(points):
                return body.sdf(points, xc, angle)
        dist, normal, bvel, own_f = [], [], [], []
        for d in range(n):
            db, nb = shape(faces[d])
            own_f.append(own(db))
            dist.append(db if shift is None else db + shift)
            normal.append(tuple(nb))
            bvel.append(sum(q[k] * modes[k][d] for k in range(len(modes))))
        own_c = own(shape(centres)[0])
        imm = immersion(dist, normal, bvel, eps_cells * h, sigma)
        return imm, modes, own_f, own_c

    def impulse(mu, modes, own_f, own_c, f, mixed, phi):
        mix_part = jnp.stack([
            vol * sum(ops.fixed_sum(o * e_d * (a - b)) for o, e_d, a, b in zip(own_f, e, mixed, f))
            for e in modes])
        pres_part = jnp.stack([
            vol * ops.fixed_sum(own_c * phi * ops.divergence(tuple(m * c for m, c in zip(mu, e)), h))
            for e in modes])
        return mix_part + pres_part

    def step(u, phi, t, precond="mg", control=None):
        ctl = take(control, ("position", "velocity", "orientation", "inflow"), "prescribed step")
        motion = {k: v for k, v in ctl.items() if k != "inflow"}
        imm, modes, own_f, own_c = geometry(t + dt, motion or None)
        if "inflow" in ctl:
            u2, phi2, st = inner(u, phi, imm, precond, inflow=ctl["inflow"])
        else:
            u2, phi2, st = inner(u, phi, imm, precond)
        mu = poisson_weights(imm, grid)
        q = 0.5 * impulse(mu, modes, own_f, own_c, st["f1"], st["mixed1"], st["phi1"]) \
            + impulse(mu, modes, own_f, own_c, st["w"], st["mixed2"], st["phi2"])
        mass = jnp.stack([jnp.stack([
            vol * sum(ops.fixed_sum(a * (1.0 - m) * b) for a, m, b in zip(ej, imm.mu0, ek))
            for ek in modes]) for ej in modes])
        out = {"impulse": q, "mass": mass, "pressure": (0.5 * st["phi1"] + st["phi2"]) / dt,
               "iterations": st["iterations"]}
        return u2, phi2, out

    step.geometry = geometry
    step.shift = shift
    step.controls = {"position": (n,), "velocity": (3 if n == 2 else 6,), "orientation": (), "inflow": ()}
    return step


def hydrodynamic_force(impulse, q0, q1, mass, dt: float):
    """Force of the fluid on the body over a step, ``-Q / dt + M (q1 - q0) / dt`` (per unit density)."""
    return -impulse / dt + mass @ (q1 - q0) / dt
