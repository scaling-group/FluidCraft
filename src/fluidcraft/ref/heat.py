"""Temperature on the MAC grid: one conservative cell-centred equation (reference layer).

    C dT/dt = -c_f D(u T^) + D(kappa G T) + S

``T`` lives at the cell centres, ``kappa`` on the faces, ``C`` and ``S`` at
the centres; ``D`` and ``G`` are the divergence and gradient of
:mod:`fluidcraft.ref.ops`, ``u`` the face velocity of the existing steps and
``T^`` an upwind-biased face value. Bodies are not imposed by mixing: every
immersed condition is written into the coefficients (:class:`Thermal`), built
from the BDIM kernel weight ``mu0`` on the faces:

* given flux: ``kappa = k_f mu0`` (the weights of the pressure equation) and
  the source ``q n . grad_h mu0``;
* isothermal body: ``kappa = k_f / mu0`` and the cells with a face weight of
  zero held at the body temperature;
* (stage 2) conjugate interface: series conductivity and blended capacity.

The steps only read the coefficients. Convection is explicit (Heun, with the
two velocity fields of the momentum step); conduction is implicit by default
(an L-stable two-solve partner of Heun that keeps steady states) and may be
explicit where no coefficient is stiff. Everything is a gather.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from . import helmholtz, ops
from .bdim import kern0
from .control import take
from .grid import Grid

# ----------------------------------------------------------------------------- face values


def _median(a, b, c):
    return jnp.maximum(jnp.minimum(a, b), jnp.minimum(jnp.maximum(a, b), c))


def face_central(up, c, dn):
    return 0.5 * (c + dn)


def face_quick(up, c, dn):
    """Quadratic interpolation midway between ``c`` and ``dn`` through ``up``, ``c``, ``dn``."""
    return 0.125 * (6.0 * c + 3.0 * dn - up)


def face_upwind1(up, c, dn):
    return c


def make_face_quick_limited(beta: float = 9.0):
    """QUICK kept between ``c`` and ``median(c + beta (c - up), c, dn)``.

    ``beta = 9`` is the limiter of ``ops.CONVECTION["quick_limited"]`` (the
    bound ``10 c - 9 up``). The face value never leaves the interval between
    the upwind and the downwind cell, and it is the upwind value at a local
    extremum. In 1D with forward Euler the scheme is monotone for a Courant
    number up to ``1 / (1 + beta)``.
    """
    lo, hi = 1.0 + beta, beta

    def face(up, c, dn):
        return _median(face_quick(up, c, dn), c, _median(lo * c - hi * up, c, dn))

    return face


FACE = {
    "central": face_central,
    "quick": face_quick,
    "quick_limited": make_face_quick_limited(9.0),
    "upwind1": face_upwind1,
}


def limiter_bound(courant: float | None) -> float:
    """``beta = 1 / C - 1`` for the Courant bound ``C`` of a run, 1 where the bound is unknown.

    ``C`` is the largest ``|u_d| dt / h`` of any one direction that the step
    control of the run guarantees. Measured in ``tests.checks.heat_extrema_2d``: a step
    carried at ``C = 0.25`` stays within 1e-3 of its range with ``beta = 3``
    and not with 9; at ``C = 0.5`` with ``beta = 1`` and not with 3.
    """
    if courant is None:
        return 1.0
    return max(1.0 / float(courant) - 1.0, 0.0)


def face_scheme(scheme, courant: float | None = None):
    """A face function from its name or a callable.

    ``"limited"`` (the default of the temperature) is the limited QUICK with
    the bound of :func:`limiter_bound` for ``courant``; ``"quick_limited:<beta>"``
    fixes the bound; the names of ``FACE`` are the fixed schemes.
    """
    if callable(scheme):
        return scheme
    if scheme == "limited":
        return make_face_quick_limited(limiter_bound(courant))
    if scheme in FACE:
        return FACE[scheme]
    if isinstance(scheme, str) and scheme.startswith("quick_limited:"):
        return make_face_quick_limited(float(scheme.split(":", 1)[1]))
    raise ValueError(f"unknown face scheme {scheme!r}")


# ----------------------------------------------------------------------------- domain boundaries

KINDS = ("dirichlet", "flux", "outflow")


@dataclass(frozen=True)
class Side:
    """Temperature condition on one side of a bounded direction.

    * ``"dirichlet"``: the temperature ``value`` on the boundary (a wall at a
      given temperature, an inflow);
    * ``"flux"``: the heat flux ``value`` into the domain (0: adiabatic);
    * ``"outflow"``: zero normal gradient; convection carries the inner value out.

    ``value`` is a number or ``value(points) -> array`` at the boundary plane.
    ``where(points) -> bool array`` (dirichlet sides only; default ``None``:
    the whole side) marks the part of the side that carries the given
    temperature; the rest of it is adiabatic (an inlet beside a wall).
    """

    kind: str
    value: float | Callable = 0.0
    where: Callable | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown temperature boundary kind {self.kind!r}")
        if self.where is not None and self.kind != "dirichlet":
            raise ValueError("only a dirichlet side can be limited to a part of the side")


def _check(grid: Grid, bc) -> tuple:
    bc = (None,) * grid.ndim if bc is None else tuple(bc)
    if len(bc) != grid.ndim:
        raise ValueError("need one entry per direction")
    for d, sides in enumerate(bc):
        if grid.periodic[d] != (sides is None):
            raise ValueError(f"direction {d}: give (lower, upper) sides exactly for bounded directions")
    return bc


def _along(grid: Grid, d: int) -> np.ndarray:
    return np.arange(grid.shape[d]).reshape(tuple(-1 if e == d else 1 for e in range(grid.ndim)))


def _tangential_interior(grid: Grid, d: int) -> np.ndarray:
    """Cells (or d-faces) on interior cells in every bounded direction other than ``d``."""
    mask = np.ones(grid.shape, dtype=bool)
    for e in range(grid.ndim):
        if e != d and not grid.periodic[e]:
            i = _along(grid, e)
            mask = mask & (i >= grid.ghost[e]) & (i < grid.ghost[e] + grid.cells[e])
    return mask


def _plane_values(grid: Grid, d: int, s: int, value) -> np.ndarray:
    """``value`` on the boundary plane of side ``s`` of direction ``d``, broadcast along ``d``."""
    if not callable(value):
        return np.full(grid.shape, float(value))
    points = list(grid.centres())
    points[d] = np.full_like(points[d], grid.lengths[d] if s else 0.0)
    return np.broadcast_to(np.asarray(value(tuple(points)), dtype=np.float64), grid.shape).copy()


def side_part(grid: Grid, d: int, s: int, side: "Side") -> np.ndarray:
    """Where the condition of a dirichlet side holds, broadcast along ``d`` (all true without ``Side.where``)."""
    if side.where is None:
        return np.ones(grid.shape, dtype=bool)
    points = list(grid.centres())
    points[d] = np.full_like(points[d], grid.lengths[d] if s else 0.0)
    return np.broadcast_to(np.asarray(side.where(tuple(points)), dtype=bool), grid.shape).copy()


def boundary_faces(grid: Grid, d: int, s: int) -> np.ndarray:
    """The boundary ``d``-faces of side ``s`` over the interior cells."""
    return np.broadcast_to(_along(grid, d) == grid.boundary_index(d, s), grid.shape) \
        & _tangential_interior(grid, d)


def first_cells(grid: Grid, d: int, s: int) -> np.ndarray:
    """The interior cells next to side ``s`` of direction ``d``."""
    index = grid.ghost[d] + (grid.cells[d] - 1 if s else 0)
    return np.broadcast_to(_along(grid, d) == index, grid.shape) & _tangential_interior(grid, d)


def make_fill(grid: Grid, bc, kf: float = 1.0):
    """``fill(T) -> T`` with the ghost layers set from the side conditions.

    Layer ``j`` (1 next to the boundary; the first two are filled, no stencil
    reads deeper) mirrors the interior cell ``j`` deep:
    ``2 T_w - T`` (dirichlet), ``T + (2 j - 1) q h / k_f`` (flux); an outflow
    copies the last interior cell. The conduction reads only the first layer
    of a dirichlet side (its boundary faces carry the conductivity); the
    convection reads the ghost values as the far upwind cell of the faces
    near the boundary and, averaged with the inner cell, as the advected
    value on the boundary faces.
    """
    bc = _check(grid, bc)
    prepared = []
    for d, sides in enumerate(bc):
        if sides is None:
            continue
        g, n, i = grid.ghost[d], grid.cells[d], _along(grid, d)
        for s, side in enumerate(sides):
            v = _plane_values(grid, d, s, side.value)
            for j in range(1, min(g, 2) + 1):
                layer = g - j if s == 0 else g + n - 1 + j
                mask = jnp.asarray(np.broadcast_to(i == layer, grid.shape))
                if side.kind == "outflow":
                    shift, add, sign = j, 0.0, 1.0
                elif side.kind == "flux":
                    shift, add, sign = 2 * j - 1, (2 * j - 1) * grid.h / kf * v, 1.0
                else:
                    shift, add, sign = 2 * j - 1, 2.0 * v, -1.0
                roll = -shift if s == 0 else shift     # brings the inner value onto the ghost
                if side.kind == "dirichlet" and side.where is not None:
                    # the rest of the side is adiabatic: its ghost mirrors the inner cell
                    part = side_part(grid, d, s, side)
                    prepared.append((mask & jnp.asarray(~part), roll, d, 0.0, 1.0))
                    mask = mask & jnp.asarray(part)
                prepared.append((mask, roll, d, jnp.asarray(add) if isinstance(add, np.ndarray) else add, sign))

    def fill(t):
        for mask, roll, axis, add, sign in prepared:
            t = jnp.where(mask, add + sign * jnp.roll(t, roll, axis=axis), t)
        return t

    return fill


# ----------------------------------------------------------------------------- coefficients


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Thermal:
    """The coefficients of the temperature equation on one grid.

    ``kappa[d]`` is the conductivity on the ``d``-faces (zero on the faces
    that carry no conduction: ghost faces, the boundary faces of flux and
    outflow sides); ``cap`` the heat capacity per volume and ``source`` the
    heat source at the cell centres; ``held`` marks the cells with a given
    temperature ``value`` (inside an isothermal body), ``free`` the cells
    whose temperature is an unknown; ``cf`` is the heat capacity of the fluid
    (the factor of the convective flux) and ``kf`` its conductivity.
    """

    kappa: tuple
    cap: jax.Array
    source: jax.Array
    held: jax.Array
    value: jax.Array
    free: jax.Array
    cf: jax.Array
    kf: jax.Array

    def tree_flatten(self):
        return (self.kappa, self.cap, self.source, self.held, self.value, self.free, self.cf, self.kf), None

    @classmethod
    def tree_unflatten(cls, _, children):
        return cls(*children)


BODY_KINDS = ("isothermal", "flux")
FLOOR = 1e-4
CAP_FLOOR = 1e-3


@dataclass(frozen=True)
class Body:
    """An immersed body at rest: ``sdf(points) -> (distance, normal)``, positive in the fluid.

    ``kind = "isothermal"``: ``value`` is the body temperature;
    ``kind = "flux"``: ``value`` is the heat flux from the body into the fluid.
    """

    kind: str
    sdf: Callable
    value: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in BODY_KINDS:
            raise ValueError(f"unknown body kind {self.kind!r}")


def face_weights(grid: Grid, sdf, eps_cells: float = 1.0, floor: float = FLOOR) -> tuple:
    """``mu0 = kern0(distance / eps)`` on the faces of every direction, values up to ``floor`` set to zero."""
    out = []
    for d in range(grid.ndim):
        dist, _ = sdf(grid.faces(d))
        m = np.asarray(kern0(np.asarray(dist, dtype=np.float64) / (eps_cells * grid.h)), dtype=np.float64)
        out.append(np.where(m <= floor, 0.0, m))
    return tuple(out)


def coefficients(grid: Grid, bc=None, kf: float = 1.0, cf: float = 1.0, bodies=(),
                 eps_cells: float = 1.0, floor: float = FLOOR, source=None) -> Thermal:
    """The coefficients of a fluid with bodies at rest.

    Without bodies ``kappa = k_f`` on the faces between interior cells and on
    the boundary faces of dirichlet sides, ``cap = c_f``. Each body changes
    them through its face weights ``m = mu0`` (:func:`face_weights`):

    * ``"flux"``: ``kappa *= m`` (the fluid conducts through the open part of
      a face) and ``source += q sum_d n_d (m_d[i + e_d] - m_d[i]) / h``, the
      heat entering through the surface, whose area vector in a cell is the
      discrete gradient of the weights; cells with no open face are dead. The
      capacity of a cell is that of its fluid part, ``cap *= max(mean of its
      face weights, CAP_FLOOR)``: with the full capacity the cells deep in the
      band, whose faces are almost closed, would need ``1 / m`` times longer
      than the fluid to reach a steady state (a floor of 0.1 still left the
      cells the wall temperature is read from several times slower). The velocity of the steps is itself
      scaled by the same kernel
      in the band, so the convective Courant number of a band cell stays of
      the order of the grid's; the small floor only guards the division.
    * ``"isothermal"``: ``kappa /= m`` (a link that crosses the surface has
      only its fluid part as resistance) and every cell with a face weight
      of zero is held at the body temperature.

    Weights up to ``floor`` count as zero: the conductivity towards a held
    cell is then at most ``k_f / floor``, and the effective wall moves by at
    most ``floor`` cells. A flux side adds its heat ``q / h`` to the source of
    the cells next to it. ``source`` is a further heat source per volume.
    """
    bc = _check(grid, bc)
    h = grid.h
    weights = [w.astype(np.float64).copy() for w in grid.face_weights()]
    src = np.zeros(grid.shape) if source is None else np.array(source, dtype=np.float64)
    for d, sides in enumerate(bc):
        if sides is None:
            continue
        for s, side in enumerate(sides):
            if side.kind == "dirichlet":
                weights[d] = weights[d] + (boundary_faces(grid, d, s) & side_part(grid, d, s, side))
            elif side.kind == "flux":
                src = src + np.where(first_cells(grid, d, s), _plane_values(grid, d, s, side.value) / h, 0.0)
    kappa = [kf * w for w in weights]
    held = np.zeros(grid.shape, dtype=bool)
    dead = np.zeros(grid.shape, dtype=bool)
    value = np.zeros(grid.shape)
    cap = np.full(grid.shape, float(cf))
    for body in bodies:
        m = face_weights(grid, body.sdf, eps_cells, floor)
        upper = [np.roll(m[d], -1, axis=d) for d in range(grid.ndim)]
        if body.kind == "flux":
            _, normal = body.sdf(grid.centres())
            src = src + body.value * sum(np.asarray(normal[d]) * (upper[d] - m[d])
                                         for d in range(grid.ndim)) / h
            kappa = [k * md for k, md in zip(kappa, m)]
            open_part = sum(m[d] + upper[d] for d in range(grid.ndim)) / (2.0 * grid.ndim)
            cap = cap * np.maximum(open_part, CAP_FLOOR)
            closed = np.ones(grid.shape, dtype=bool)
            for d in range(grid.ndim):
                closed &= (m[d] == 0.0) & (upper[d] == 0.0)
            dead |= closed
        else:
            kappa = [k / np.where(md > 0.0, md, 1.0) for k, md in zip(kappa, m)]
            inside = np.zeros(grid.shape, dtype=bool)
            for d in range(grid.ndim):
                inside |= (m[d] == 0.0) | (upper[d] == 0.0)
            held |= inside
            value = np.where(inside, body.value, value)
    interior = grid.cell_mask()
    held = held & interior          # a ghost cell is never held: its value is the side condition
    free = interior & ~held & ~dead
    return Thermal(tuple(jnp.asarray(k) for k in kappa), jnp.asarray(cap),
                   jnp.asarray(np.where(free, src, 0.0)), jnp.asarray(held), jnp.asarray(value),
                   jnp.asarray(free), jnp.asarray(float(cf)), jnp.asarray(float(kf)))


# ----------------------------------------------------------------------------- operators


def make_operators(grid: Grid, bc, th: Thermal, scheme="limited", courant: float | None = None):
    """The discrete heat fluxes and rates of one grid, as a dict of pure functions.

    ``scheme`` and ``courant`` pick the face value of the convection (:func:`face_scheme`).

    * ``state(T)``: ``T`` with the held cells set and the ghost layers filled;
    * ``conduction_flux(T)[d]``, ``convection_flux(T, u)[d]``: heat flowing in
      ``+d`` through the lower ``d``-face, ``-kappa G T`` and ``c_f u T^``
      (``T^`` from the face scheme, upwind by the sign of ``u``; on the
      boundary faces the mean of the ghost and the inner cell);
    * ``conduct(T)``, ``explicit(T, u, source=None)``: ``D(kappa G T)`` and
      ``-c_f D(u T^) + S`` on the free cells, zero elsewhere (``u = None``:
      no convection; ``source`` in place of ``S``);
    * ``residual(T, u)``: ``D(kappa G T) - c_f D(u T^) + S`` on every cell:
      on a held cell, the rate at which its energy would change if it were
      not held.
    """
    bc = _check(grid, bc)
    h = grid.h
    face = face_scheme(scheme, courant)
    fill = make_fill(grid, bc, float(th.kf))
    edge = []
    for d in range(grid.ndim):
        mask = np.zeros(grid.shape, dtype=bool)
        if not grid.periodic[d]:
            mask = boundary_faces(grid, d, 0) | boundary_faces(grid, d, 1)
        edge.append(jnp.asarray(mask) if mask.any() else None)

    def state(t):
        return fill(jnp.where(th.held, th.value, t))

    def conduction_flux(t):
        g = ops.gradient(state(t), h)
        return tuple(-k * gd for k, gd in zip(th.kappa, g))

    def convection_flux(t, u):
        tf = state(t)
        out = []
        for d in range(grid.ndim):
            lo = jnp.roll(tf, 1, axis=d)                          # T[i - e_d], upwind of the face for u >= 0
            pos = face(jnp.roll(lo, 1, axis=d), lo, tf)
            neg = face(jnp.roll(tf, -1, axis=d), tf, lo)
            hat = jnp.where(u[d] >= 0.0, pos, neg)
            if edge[d] is not None:
                hat = jnp.where(edge[d], 0.5 * (lo + tf), hat)
            out.append(th.cf * u[d] * hat)
        return tuple(out)

    def conduct(t):
        return jnp.where(th.free, -ops.divergence(conduction_flux(t), h), 0.0)

    def explicit(t, u, source=None):
        s = th.source if source is None else source
        if u is None:
            return s
        return jnp.where(th.free, -ops.divergence(convection_flux(t, u), h), 0.0) + s

    def residual(t, u):
        r = -ops.divergence(conduction_flux(t), h) + th.source
        if u is not None:
            r = r - ops.divergence(convection_flux(t, u), h)
        return r

    return {"state": state, "fill": fill, "conduction_flux": conduction_flux,
            "convection_flux": convection_flux, "conduct": conduct, "explicit": explicit,
            "residual": residual}


def linear_parts(grid: Grid, th: Thermal, conduct):
    """``(mu, link, b0)`` with ``conduct(T) = D(mu G T) - link T + b0`` on the free cells.

    ``mu`` is ``kappa`` on the faces between two free cells and zero
    elsewhere; ``link`` collects the faces of a free cell that lead to a held
    cell or to a dirichlet boundary; ``b0`` is the part that does not depend
    on the free temperatures. ``link`` and ``b0`` are measured by applying the
    affine operator ``conduct`` (to zero and to one on the free cells), so
    they are the ghost fill and the held values of the operator itself.
    """
    h = grid.h
    free = th.free
    mu = tuple(jnp.where(free & jnp.roll(free, 1, axis=d), k, 0.0) for d, k in enumerate(th.kappa))
    zero = jnp.zeros(grid.shape, dtype=th.cap.dtype)
    one = jnp.where(free, 1.0, 0.0).astype(th.cap.dtype)
    b0 = conduct(zero)
    inner = ops.divergence(tuple(m * g for m, g in zip(mu, ops.gradient(one, h))), h)
    link = jnp.where(free, inner - (conduct(one) - b0), 0.0)
    return mu, link, b0


GAMMA = 1.0 - 1.0 / math.sqrt(2.0)


def explicit_limit(grid: Grid, th: Thermal) -> float:
    """Largest ``dt`` of the explicit conduction: ``dt max_i sum_faces kappa / (C h^2) <= 1`` on the free cells."""
    total = sum(np.asarray(k) + np.roll(np.asarray(k), -1, axis=d) for d, k in enumerate(th.kappa))
    rate = np.where(np.asarray(th.free), total / (np.asarray(th.cap) * grid.h**2), 0.0)
    worst = float(rate.max())
    return math.inf if worst == 0.0 else 1.0 / worst


def make_step(grid: Grid, bc, th: Thermal, dt: float, scheme="limited",
              conduction: str = "implicit", tol: float = 1e-10, maxiter: int = 200,
              precond="mg", source_time=None, courant: float | None = None, wrap_solver=None):
    """One step of the temperature, ``step(T, u0, u1, t=0.0) -> (T_next, iterations)``.

    ``scheme`` is the face value of the convection (:func:`face_scheme`); the
    default, ``"limited"``, takes its bound from ``courant``, the largest
    ``|u_d| dt / h`` the caller's step control guarantees (unknown: the
    tightest bound).

    ``u0`` and ``u1`` are the velocities at the start and at the end of the
    step (the state and the first-stage field of the Heun momentum step;
    ``None`` for no flow). ``source_time(t)``, if given, is a heat source
    added to the explicit part at the stage times ``t`` and ``t + dt``.
    ``control`` (default ``None``: unchanged; :mod:`fluidcraft.ref.control`) sets this step's heating:
    ``{"source": q}``, a heat source per volume (a scalar or a cell field) on the free cells, added to
    ``th.source`` over both stages, ``S + q`` (the CUDA step reads the same sum, ``Heat3D.set_source``).

    * ``conduction="implicit"`` (default): Heun for ``E = -c_f D(u T^) + S``
      with a stiffly accurate two-solve partner for ``I = D(kappa G T)``,
      ``gamma = 1 - 1/sqrt(2)``, both tableaux with the stage times (0, 1, 1):

          C Y  = C T + dt E(T, u0) + (1 - gamma) dt I(T) + gamma dt I(Y)
          C T' = C T + dt/2 (E(T, u0) + E(Y, u1)) + dt/2 I(T) + (1/2 - gamma) dt I(Y) + gamma dt I(T')

      Second order; in ``I`` the stability function is that of the two-stage
      SDIRK, ``(1 + (1 - 2 gamma) z) / (1 - gamma z)^2`` (L-stable); Heun
      where ``I = 0``; and because the explicit and the implicit stage times
      agree, a state with ``E + I = 0`` is a fixed point for any ``dt``.
      Both solves use the matrix
      ``C / (gamma dt) - L`` (:mod:`fluidcraft.ref.helmholtz`, built once here);
      ``iterations`` holds the two CG counts.
    * ``conduction="explicit"``: Heun on ``E + I``; refused where the step
      exceeds :func:`explicit_limit`. That limit is the one of the conduction
      alone (``I`` at the end of Heun's stability interval); with convection
      the caller keeps the step well inside it (the channel runs of
      ``fluidcraft.cases.heat.thermal_entry_2d`` at 0.9 of the limit and a Courant number of 0.25
      grew without bound, at half the limit they are stable).
    """
    stages = make_stages(grid, bc, th, dt, scheme, conduction, tol, maxiter, precond, source_time, courant,
                         wrap_solver)
    first, second = stages["first"], stages["second"]

    def step(t, u0, u1, time=0.0, control=None):
        _, carry = first(t, u0, time, control)
        return second(carry, u1)

    if "solve" in stages:
        step.solve = stages["solve"]
    step.controls = {"source": ()}
    return step


def make_stages(grid: Grid, bc, th: Thermal, dt: float, scheme="limited",
                conduction: str = "implicit", tol: float = 1e-10, maxiter: int = 200,
                precond="mg", source_time=None, courant: float | None = None, wrap_solver=None) -> dict:
    """The two stages of :func:`make_step` as separate functions (same arguments, same arithmetic).

    ``first(T, u0, time=0.0, control=None) -> (Y, carry)``: ``Y`` is the first-stage
    temperature (at ``time + dt``; the held cells and the other cells without
    an unknown keep the values of ``T``), ``carry`` what the second stage
    needs. ``second(carry, u1) -> (T_next, iterations)``. ``hold(T)`` sets the
    held cells. ``wrap_solver`` (default None: unchanged) is applied to the conduction solver once it is
    built (implicit conduction only); :func:`fluidcraft.ref.adjoint.differentiable_solver` gives it
    derivatives. ``make_step`` is ``second(first(T, u0, time)[1], u1)``; a
    coupled step (buoyancy, :mod:`fluidcraft.ref.buoyancy`) calls the momentum
    step between the two, with forces from ``hold(T)`` and ``Y``.
    """
    op = make_operators(grid, bc, th, scheme, courant)
    conduct, explicit = op["conduct"], op["explicit"]
    free, cap = th.free, th.cap

    def forcing(t, u, time, src=None):
        e = explicit(t, u, src)
        if source_time is not None:
            e = e + jnp.where(free, source_time(time), 0.0)
        return e

    def heating(control):
        """``S + q`` of the control's source ``q`` (``None`` without one)."""
        ctl = take(control, ("source",), "temperature step")
        if "source" not in ctl:
            return None
        q = jnp.asarray(ctl["source"])
        if q.shape not in ((), tuple(grid.shape)):
            raise ValueError(f"temperature step: control 'source' is a scalar or a field of shape {tuple(grid.shape)}, "
                             f"got {q.shape}")
        return th.source + jnp.where(free, q, 0.0)          # heats the free cells only, as source_time

    def hold(t):
        return jnp.where(th.held, th.value, t)

    if conduction == "explicit":
        limit = explicit_limit(grid, th)
        if dt > limit * (1.0 + 1e-12):
            raise ValueError(f"explicit conduction needs dt <= {limit:.3e}, got {dt:.3e}")

        def first(t, u0, time=0.0, control=None):
            src = heating(control)
            t = hold(t)
            r0 = (forcing(t, u0, time, src) + conduct(t)) / cap
            t1 = t + dt * r0
            return jnp.where(free, t1, t), (t, r0, t1, time, src)

        def second(carry, u1):
            t, r0, t1, time, src = carry
            r1 = (forcing(t1, u1, time + dt, src) + conduct(t1)) / cap
            return jnp.where(free, t + 0.5 * dt * (r0 + r1), t), jnp.zeros(2, dtype=jnp.int32)

        return {"first": first, "second": second, "hold": hold}
    if conduction != "implicit":
        raise ValueError(f"conduction must be implicit or explicit, got {conduction!r}")

    g = GAMMA
    mu, link, b0 = linear_parts(grid, th, conduct)
    solve = helmholtz.make_solver(mu, cap / (g * dt) + link, free, grid.h, periodic=grid.periodic,
                                  tol=tol, maxiter=maxiter, precond=precond)
    if wrap_solver is not None:
        solve = wrap_solver(solve)

    def first(t, u0, time=0.0, control=None):
        src = heating(control)
        t = hold(t)
        e0 = forcing(t, u0, time, src)
        i0 = conduct(t)
        y, it1, _ = solve((cap * t + dt * e0 + (1.0 - g) * dt * i0) / (g * dt) + b0, t)
        return jnp.where(free, y, t), (t, e0, i0, y, it1, time, src)

    def second(carry, u1):
        t, e0, i0, y, it1, time, src = carry
        e1 = forcing(y, u1, time + dt, src)
        i1 = conduct(y)
        rhs = (cap * t + 0.5 * dt * (e0 + e1) + dt * (0.5 * i0 + (0.5 - g) * i1)) / (g * dt) + b0
        out, it2, _ = solve(rhs, y)
        return jnp.where(free, out, t), jnp.stack([it1, it2]).astype(jnp.int32)

    return {"first": first, "second": second, "hold": hold, "solve": solve}


def solve_steady(grid: Grid, bc, th: Thermal, tol: float = 1e-10, maxiter: int = 500, precond="mg"):
    """Steady conduction ``D(kappa G T) + S = 0`` by one linear solve: ``(T, iterations, residual)``.

    Some cell of every connected set of free cells must be linked to a held
    cell or a dirichlet side, otherwise the temperature level is not defined.
    """
    op = make_operators(grid, bc, th)
    mu, link, b0 = linear_parts(grid, th, op["conduct"])
    solve = helmholtz.make_solver(mu, link, th.free, grid.h, periodic=grid.periodic, tol=tol,
                                  maxiter=maxiter, precond=precond)
    start = jnp.where(th.held, th.value, jnp.zeros(grid.shape))
    t, iters, rel = solve(b0 + th.source, start)
    return jnp.where(th.free, t, start), iters, rel


def make_steady(grid: Grid, bc, th: Thermal, tol: float = 1e-10, maxiter: int = 500, precond="mg"):
    """``solve(value=None, x0=None) -> (T, iterations, residual)``: steady conduction for several held values.

    The linear solve of :func:`solve_steady`, built and compiled once for the
    coefficients of ``th`` and used again for other temperatures of the held
    cells (``value``, an array on the grid; default: those of ``th``). Only
    the right-hand side depends on them.
    """
    op = make_operators(grid, bc, th)
    mu, link, _ = linear_parts(grid, th, op["conduct"])
    inner = jax.jit(helmholtz.make_solver(mu, link, th.free, grid.h, periodic=grid.periodic, tol=tol,
                                          maxiter=maxiter, precond=precond))
    zero = jnp.zeros(grid.shape, dtype=th.cap.dtype)

    def solve(value=None, x0=None):
        given = th.value if value is None else jnp.asarray(value, dtype=th.cap.dtype)
        held = Thermal(th.kappa, th.cap, th.source, th.held, given, th.free, th.cf, th.kf)
        b0 = make_operators(grid, bc, held)["conduct"](zero)
        start = jnp.where(th.held, given, zero if x0 is None else x0)
        t, iters, rel = inner(b0 + th.source, start)
        return jnp.where(th.free, t, start), iters, rel

    return solve


# ----------------------------------------------------------------------------- diagnostics


def heat_rate(residual, th: Thermal, grid: Grid, mask=None):
    """Heat a held region gives to the rest: ``-h^n sum residual`` over the held cells (of ``mask``).

    ``residual`` is the field of ``make_operators(...)["residual"]``. Faces
    between two held cells cancel in the sum, so this is the discrete flux
    (conduction and convection) through the faces between the held and the
    other cells: the heat the body must supply to stay at its temperature.
    """
    region = th.held if mask is None else th.held & jnp.asarray(mask)
    return -grid.h**grid.ndim * ops.fixed_sum(jnp.where(region, residual, 0.0))


def boundary_heat(grid: Grid, bc, th: Thermal, conduction_flux, convection_flux=None) -> dict:
    """Heat entering the domain through each bounded side, ``{(d, s): rate}`` (per unit depth in 2D).

    The fluxes are those of :func:`make_operators`; a flux side adds its
    prescribed heat. With :func:`heat_rate` of the held cells and the sources
    this closes the energy balance of the free cells.
    """
    bc = _check(grid, bc)
    area = grid.h ** (grid.ndim - 1)
    out = {}
    for d, sides in enumerate(bc):
        if sides is None:
            continue
        for s, side in enumerate(sides):
            mask = jnp.asarray(boundary_faces(grid, d, s))
            f = conduction_flux[d] if convection_flux is None else conduction_flux[d] + convection_flux[d]
            total = area * ops.fixed_sum(jnp.where(mask, f, 0.0)) * (-1.0 if s else 1.0)
            if side.kind == "flux":
                q = _plane_values(grid, d, s, side.value)
                total = total + area * ops.fixed_sum(jnp.where(jnp.asarray(first_cells(grid, d, s)), q, 0.0))
            out[(d, s)] = total
    return out


def sample(grid: Grid, t, points) -> np.ndarray:
    """Multilinear interpolation of the cell-centred field ``t`` at ``points`` (numpy, for reports).

    ``points`` is a tuple of coordinate arrays; periodic directions wrap.
    """
    t = np.asarray(t)
    index, weight = [], []
    for d in range(grid.ndim):
        x = np.asarray(points[d], dtype=np.float64) / grid.h - 0.5 + grid.ghost[d]
        i0 = np.floor(x).astype(np.int64)
        index.append(i0)
        weight.append(x - i0)
    out = np.zeros(np.shape(index[0]))
    for corner in np.ndindex(*(2,) * grid.ndim):
        w = np.ones_like(out)
        idx = []
        for d, c in enumerate(corner):
            w = w * (weight[d] if c else 1.0 - weight[d])
            i = index[d] + c
            idx.append(i % grid.shape[d] if grid.periodic[d] else np.clip(i, 0, grid.shape[d] - 1))
        out = out + w * t[tuple(idx)]
    return out
