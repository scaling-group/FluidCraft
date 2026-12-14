"""Domain boundaries for the MAC grid: ghost layers filled from per-side conditions.

A bounded direction of a :class:`~fluidcraft.ref.grid.Grid` stores its boundary
faces and at least one ghost layer per side, so the periodic stencils of
:mod:`fluidcraft.ref.ops` apply unchanged and only the ghost values carry the
boundary conditions. Everything here is a gather: masks, rolls and ``where``.

Conditions per side (``Side.kind``):

* ``"wall"``: no-slip. The normal velocity is the wall's (zero by default);
  the tangential ghost value is ``2 V - u_inner``, so the wall value is met
  at the boundary face to second order.
* ``"slip"``: free-slip. Zero normal velocity; tangential ghost ``= u_inner``
  (zero shear).
* ``"inflow"``: Dirichlet velocity from ``Side.velocity``; normal component
  on the boundary face, tangential components through ``2 V - u_inner``.
* ``"outflow"``: convective, ``du/dt + U_c du/dn = 0`` for the normal
  velocity on the boundary face (first-order upwind in ``n``, advanced with
  the interior by the same Runge-Kutta stages), zero normal gradient for the
  tangential components, and a uniform correction of the outflow faces so
  that the net boundary flux is exactly zero. With ``Side.backflow`` the
  tangential ghost value is ``-u_inner`` (zero tangential velocity at the
  boundary, the inflow's rule) wherever the normal velocity on the boundary
  face, averaged onto the tangential face, points into the domain: fluid
  that comes back in through the outlet enters without the tangential
  velocity of the cells next to it.

Why convective rather than zero-gradient: every non-periodic boundary then
prescribes the normal velocity before the projection, so the potential has a
homogeneous Neumann condition on all of them (zero face weights, exact DCT
solve for unit weights, one structure in the weighted multigrid) and the
exact flux balance keeps that Neumann problem compatible. A zero-gradient
outflow would need a Dirichlet potential at the outlet to stay consistent
with the projection, and it reflects the vortices of a shedding wake more
strongly than the convective condition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax.numpy as jnp
import numpy as np

from . import ops
from .bdim import Immersion, mix, with_body
from .control import inflow as control_inflow
from .grid import Grid
from .poisson import dead_cells, live_regions, make_preconditioner, region_sums, solve_weighted
from .stepper import CORRECTORS, corrector_input, make_rhs

KINDS = ("wall", "slip", "inflow", "outflow")
# Cells next to a bounded side that keep the central scheme under a wide convection stencil: the ghost
# layers beyond the first hold no flow values. With 3 the wide stencil (two cells either way) reads no
# ghost value at all. The band has the same depth at the low and at the high side for every component.
EDGE_CELLS = 3


@dataclass(frozen=True)
class Side:
    """Velocity condition on one side of a bounded direction.

    ``velocity(points) -> components`` gives the wall or inflow velocity
    (numpy, evaluated once at the boundary); ``speed`` is the convection speed
    ``U_c`` of an outflow; ``backflow`` (outflow only, default off): the
    tangential ghost values where the flow enters through the outlet are
    mirrored to zero instead of copied (module docstring).

    An inflow may give ``velocity`` as a tuple of such functions, the
    profiles of a velocity ``sum_k g_k(t) V_k`` whose shape changes in time:
    :func:`make_fill` then takes the factor as a vector with one entry per
    profile, and every inflow side must have the same number of profiles.
    """

    kind: str
    velocity: Callable | None = None
    speed: float | None = None
    backflow: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown boundary kind {self.kind!r}")
        if self.kind == "inflow" and self.velocity is None:
            raise ValueError("an inflow needs a velocity")
        if self.kind == "outflow" and not (self.speed and self.speed > 0.0):
            raise ValueError("an outflow needs a positive convection speed")
        if self.backflow and self.kind != "outflow":
            raise ValueError("backflow is an option of an outflow")


def _check(grid: Grid, bc) -> tuple:
    bc = tuple(bc)
    if len(bc) != grid.ndim:
        raise ValueError("need one entry per direction")
    for d, sides in enumerate(bc):
        if grid.periodic[d] != (sides is None):
            raise ValueError(f"direction {d}: give (lower, upper) sides exactly for bounded directions")
    return bc


def _along(grid: Grid, d: int) -> np.ndarray:
    return np.arange(grid.shape[d]).reshape(tuple(-1 if e == d else 1 for e in range(grid.ndim)))


def _side_velocity(grid: Grid, side: Side, d: int, s: int, component: int) -> np.ndarray:
    """Velocity component of the side condition at the positions of that component on the boundary plane."""
    points = list(grid.faces(component))
    points[d] = np.full_like(points[d], grid.lengths[d] if s else 0.0)
    if side.velocity is None:
        return np.zeros(grid.shape)
    if isinstance(side.velocity, tuple):     # profiles: stacked on a leading axis
        return np.stack([np.broadcast_to(np.asarray(v(tuple(points))[component], dtype=np.float64), grid.shape)
                         for v in side.velocity])
    return np.broadcast_to(np.asarray(side.velocity(tuple(points))[component], dtype=np.float64),
                           grid.shape).copy()


def make_fill(grid: Grid, bc):
    """``fill(u) -> u`` with the prescribed boundary faces and every ghost value set.

    Boundary faces of an outflow keep their value (it is an unknown); all other
    values outside the interior are set from the conditions or to zero, so
    nothing outside the domain can grow from step to step.

    ``fill(u, factor)`` with a scalar ``factor`` multiplies the velocities of
    the inflow sides by it (a time-dependent inflow, ``factor = g(t)``);
    without it the prescribed values are used as they are. On inflow sides
    given by a tuple of profiles (:class:`Side`) the factor is a vector with
    one entry per profile and is required.
    """
    bc = _check(grid, bc)
    ops_list = []   # (component, mask, kind, payload, on an inflow side)
    for d, sides in enumerate(bc):
        if sides is None:
            continue
        g, n = grid.ghost[d], grid.cells[d]
        i = _along(grid, d)
        for s, side in enumerate(sides):
            b = grid.boundary_index(d, s)
            # normal component: exterior faces to zero, boundary face from the condition
            outside = (i < b) if s == 0 else (i > b)
            inflow = side.kind == "inflow"
            ops_list.append((d, np.broadcast_to(outside, grid.shape), "zero", None, False))
            if side.kind != "outflow":
                value = np.zeros(grid.shape)
                if side.kind in ("wall", "inflow"):
                    value = _side_velocity(grid, side, d, s, d)
                ops_list.append((d, np.broadcast_to(i == b, grid.shape), "set", value, inflow))
            # tangential components: first ghost layer from the condition, deeper layers zero
            first = g - 1 if s == 0 else g + n
            deeper = (i < g - 1) if s == 0 else (i > g + n)
            for e in range(grid.ndim):
                if e == d:
                    continue
                ops_list.append((e, np.broadcast_to(deeper, grid.shape), "zero", None, False))
                mask = np.broadcast_to(i == first, grid.shape)
                shift = -1 if s == 0 else 1           # roll that brings the inner value onto the ghost
                if side.kind in ("wall", "inflow"):
                    ops_list.append((e, mask, "mirror", (shift, d, _side_velocity(grid, side, d, s, e)), inflow))
                elif side.kind == "outflow" and side.backflow:
                    ops_list.append((e, mask, "backflow", (shift, d, b, s, e), False))
                else:
                    ops_list.append((e, mask, "copy", (shift, d), False))
    prepared = []
    for comp, mask, kind, payload, inflow in ops_list:
        m = jnp.asarray(mask)
        if kind == "set":
            payload = jnp.asarray(payload)
        elif kind == "mirror":
            payload = (payload[0], payload[1], jnp.asarray(payload[2]))
        prepared.append((comp, m, kind, payload, inflow))

    def value(v, factor, scaled, ndim):
        if v.ndim > ndim:                    # profiles: sum_k factor_k V_k, in the order given
            if factor is None:
                raise ValueError("inflow sides given by profiles need a factor per profile")
            return sum(factor[k] * v[k] for k in range(v.shape[0]))
        return factor * v if scaled else v

    def fill(u, factor=None):
        u = list(u)
        for comp, m, kind, payload, inflow in prepared:
            scaled = inflow and factor is not None
            a = u[comp]
            if kind == "zero":
                a = jnp.where(m, 0.0, a)
            elif kind == "set":
                a = jnp.where(m, value(payload, factor, scaled, a.ndim), a)
            elif kind == "copy":
                shift, axis = payload
                a = jnp.where(m, jnp.roll(a, shift, axis=axis), a)
            elif kind == "backflow":
                shift, axis, b, s, e = payload
                un = jnp.take(u[axis], jnp.asarray([b]), axis=axis)        # the normal velocity on the boundary
                avg = 0.5 * (un + jnp.roll(un, 1, axis=e))                  # onto the tangential face
                inward = (avg > 0.0) if s == 0 else (avg < 0.0)
                inner = jnp.roll(a, shift, axis=axis)
                a = jnp.where(m, jnp.where(inward, -inner, inner), a)
            else:
                shift, axis, v = payload
                a = jnp.where(m, 2.0 * value(v, factor, scaled, a.ndim) - jnp.roll(a, shift, axis=axis), a)
            u[comp] = a
        return tuple(u)

    return fill


def unknown_faces(grid: Grid, bc) -> tuple[np.ndarray, ...]:
    """Faces whose velocity the momentum equation advances: the flux-carrying faces of the grid."""
    _check(grid, bc)
    return tuple(grid.face_mask(d) for d in range(grid.ndim))


def outflow_faces(grid: Grid, bc) -> list:
    """``[(d, side, mask, speed)]`` for every outflow side; ``mask`` marks its boundary faces."""
    bc = _check(grid, bc)
    out = []
    for d, sides in enumerate(bc):
        if sides is None:
            continue
        for s, side in enumerate(sides):
            if side.kind != "outflow":
                continue
            mask = np.broadcast_to(_along(grid, d) == grid.boundary_index(d, s), grid.shape)
            for e in range(grid.ndim):
                if e != d and not grid.periodic[e]:
                    i = _along(grid, e)
                    mask = mask & (i >= grid.ghost[e]) & (i < grid.ghost[e] + grid.cells[e])
            out.append((d, s, np.asarray(mask), float(side.speed)))
    return out


def boundary_faces(grid: Grid) -> list:
    """``[(d, side, mask)]`` for every bounded side: the boundary faces over the interior cells."""
    out = []
    for d in range(grid.ndim):
        if grid.periodic[d]:
            continue
        for s in (0, 1):
            mask = np.broadcast_to(_along(grid, d) == grid.boundary_index(d, s), grid.shape)
            for e in range(grid.ndim):
                if e != d and not grid.periodic[e]:
                    i = _along(grid, e)
                    mask = mask & (i >= grid.ghost[e]) & (i < grid.ghost[e] + grid.cells[e])
            out.append((d, s, np.asarray(mask)))
    return out


def inner_live(live, d: int, s: int):
    """On the boundary ``d``-faces of side ``s``: ``live`` of the interior cell next to the face.

    The lower boundary face has the index of its interior cell; the upper one
    (index ``g + n``) follows the cell ``g + n - 1``, one roll along ``d``.
    """
    return live if s == 0 else jnp.roll(live, 1, axis=d)


def net_outflux(u, grid: Grid, live=None):
    """Volume flux out of the domain through all boundary faces (per unit depth in 2D).

    ``live`` (default ``None``: every boundary face) is a cell mask, the cells
    with a pressure unknown; only the boundary faces next to a live cell then
    count, which is the net flux into the live region through the domain sides.
    """
    area = grid.h ** (grid.ndim - 1)
    total = 0.0
    for d, s, mask in boundary_faces(grid):
        sign = 1.0 if s else -1.0
        m = jnp.asarray(mask)
        if live is not None:
            m = m & inner_live(live, d, s)
        total = total + sign * area * ops.fixed_sum(jnp.where(m, u[d], 0.0))
    return total


def live_excess(u, grid: Grid, live, sigma):
    """``E = sum over the live cells of (D u - sigma) h^n``: the sum of the projection's right-hand side.

    The weighted Poisson problem of the live cells is solvable only when ``E = 0`` (one constant null
    vector per connected live region). The interior faces cancel in the sum, so ``E`` is the net flux out
    of the live region through the domain sides plus the volume a deforming body pushes out of its dead
    cells (minus its divergence source ``sigma``): for a body at rest or in rigid motion the second part
    is zero and ``E`` is :func:`net_outflux` with ``live``.
    """
    vol = grid.h ** grid.ndim
    return vol * ops.fixed_sum(jnp.where(live, ops.divergence(u, grid.h) - sigma, 0.0))


def make_outflow(grid: Grid, bc):
    """``(rate, correct)`` for the outflow sides.

    ``rate(u)`` is the convective time derivative ``-U_c du/dn`` of the normal
    velocity on the outflow faces (zero elsewhere); ``correct(u)`` shifts the
    outflow faces uniformly so that the net boundary flux vanishes.

    ``correct(u, live)`` with a cell mask ``live`` (the cells with a pressure
    unknown, ``~poisson.dead_cells(mu)``) takes both the net flux and the
    uniform shift over the boundary faces next to live cells only: a body
    that runs out through an outflow side has outflow faces over dead cells,
    and a share of the correction put there would leave the Neumann problem
    of the live cells incompatible.
    Without ``live`` the arithmetic is the one of every side face.

    ``correct(u, live, weight)`` with face weights ``weight[d]`` (the BDIM
    ``mu0`` of the outflow faces) takes the shift proportional to the weight
    of each outflow face next to a live cell instead of uniform: a face deep
    in a body's band, which the projection barely moves, gets little of it
    (off unless asked for).

    ``correct(u, live, weight, balance=sigma)`` takes the shares as with ``weight`` but removes the sum
    of the projection's right-hand side over the live cells, :func:`live_excess` with the divergence
    source ``sigma``, instead of the net boundary flux: the two differ by the volume a deforming body
    pushes out, which an open outflow side must take up (mode
    ``"balance"``, off unless asked for).

    ``correct(u, live, weight, regions=(labels, count))`` with the regions of the live cells
    (:func:`fluidcraft.ref.poisson.live_regions`) and more than one of them balances every region on its own: the net
    flux out of a region through the domain sides is removed over that region's outflow faces (in proportion to
    ``weight``, or uniformly without it). The Neumann problem needs a right-hand side that sums to zero over
    every region; the single correction above only makes the sum over all of them zero, which leaves every region
    with the difference between its own excess and its share of the total.
    A region without an outflow face is left as it is. With one region (or ``regions=None``) the arithmetic is the
    one above, unchanged.
    """
    outs = [(d, s, jnp.asarray(mask), speed, float(mask.sum())) for d, s, mask, speed
            in outflow_faces(grid, bc)]
    h, area = grid.h, grid.h ** (grid.ndim - 1)
    sides = boundary_faces(grid)

    def correct_regions(u, weight, regions):
        labels, count = np.asarray(regions[0]), int(regions[1])
        if labels.shape != tuple(grid.shape):
            raise ValueError("the region labels do not have the grid's shape")

        def plane_labels(d, s, mask):
            # per boundary face of the side: the region of the interior cell next to it (0: dead, or not a face)
            inner = labels if s == 0 else np.roll(labels, 1, axis=d)
            return jnp.asarray(np.take(np.where(mask, inner, 0), grid.boundary_index(d, s), axis=d))

        excess = jnp.zeros(count, dtype=u[0].dtype)
        for d, s, mask in sides:
            plane = jnp.take(u[d], grid.boundary_index(d, s), axis=d)
            sign = 1.0 if s else -1.0                             # outward normal along d
            excess = excess + sign * area * region_sums(plane, plane_labels(d, s, mask), count)
        chosen = []
        total = jnp.zeros(count, dtype=u[0].dtype)
        for d, s, mask, _, _ in outs:
            lab = plane_labels(d, s, np.asarray(mask))
            b = grid.boundary_index(d, s)
            w = jnp.ones(lab.shape, dtype=u[0].dtype) if weight is None else jnp.take(weight[d], b, axis=d)
            total = total + area * region_sums(w, lab, count)
            chosen.append((d, s, lab, w, b))
        # per face: u - sign excess w / total of the face's region (entry 0: no region; a region without outflow
        # faces has total 0 and no face to shift)
        pad = jnp.zeros(1, dtype=u[0].dtype)
        excess = jnp.concatenate([pad, excess])
        total = jnp.concatenate([pad + 1.0, jnp.where(total > 0.0, total, 1.0)])
        u = list(u)
        for d, s, lab, w, b in chosen:
            sign = 1.0 if s else -1.0
            shift = jnp.expand_dims(sign * jnp.take(excess, lab) * w / jnp.take(total, lab), d)
            on = jnp.expand_dims(lab > 0, d) & jnp.asarray(_along(grid, d) == b)
            u[d] = jnp.where(on, u[d] - shift, u[d])
        return tuple(u)

    def rate(u):
        r = [jnp.zeros_like(c) for c in u]
        for d, s, mask, speed, _ in outs:
            inner = jnp.roll(u[d], 1 if s else -1, axis=d)   # the neighbour inside the domain
            r[d] = r[d] + jnp.where(mask, -speed * (u[d] - inner) / h, 0.0)
        return tuple(r)

    def correct(u, live=None, weight=None, balance=None, regions=None):
        if not outs:
            return u
        if regions is not None and int(regions[1]) > 1:
            if balance is not None or live is None:
                raise NotImplementedError("the per-region correction serves the modes 'live' and 'weighted'")
            return correct_regions(u, weight, regions)
        if balance is not None:
            if live is None or weight is None:
                raise ValueError("the balance correction needs live and weight")
            excess = live_excess(u, grid, live, balance)
            share = [(d, s, jnp.where(mask & inner_live(live, d, s), weight[d], 0.0)) for d, s, mask, _, _ in outs]
            total = area * sum(ops.fixed_sum(w) for _, _, w in share)
            u = list(u)
            for d, s, w in share:
                sign = 1.0 if s else -1.0                         # outward normal along d
                u[d] = u[d] - sign * excess * w / total
            return tuple(u)
        if live is None:
            excess = net_outflux(u, grid)
            total_area = area * sum(count for *_, count in outs)
            u = list(u)
            for d, s, mask, _, _ in outs:
                sign = 1.0 if s else -1.0                         # outward normal along d
                u[d] = jnp.where(mask, u[d] - sign * excess / total_area, u[d])
            return tuple(u)
        excess = net_outflux(u, grid, live)
        chosen = [(d, s, mask & inner_live(live, d, s)) for d, s, mask, _, _ in outs]
        if weight is not None:
            share = [(d, s, jnp.where(m, weight[d], 0.0)) for d, s, m in chosen]
            total = area * sum(ops.fixed_sum(w) for _, _, w in share)
            u = list(u)
            for d, s, w in share:
                sign = 1.0 if s else -1.0                         # outward normal along d
                u[d] = u[d] - sign * excess * w / total
            return tuple(u)
        total_area = area * sum(ops.fixed_sum(jnp.where(m, 1.0, 0.0)) for _, _, m in chosen)
        u = list(u)
        for d, s, m in chosen:
            sign = 1.0 if s else -1.0                             # outward normal along d
            u[d] = jnp.where(m, u[d] - sign * excess / total_area, u[d])
        return tuple(u)

    return rate, correct


OUTFLOW_MODES = ("all", "live", "weighted", "balance")
PRESCRIBED_MODES = ("mixed", "kept")


def poisson_weights(imm: Immersion, grid: Grid):
    """BDIM ``mu0`` times the domain face weights (zero on boundary and ghost faces)."""
    return tuple(m * jnp.asarray(w, dtype=m.dtype) for m, w in zip(imm.mu0, grid.face_weights()))


def regions_of(imm: Immersion, grid: Grid):
    """``(labels, count)``: the connected regions of the live cells of a fixed body on ``grid``
    (:func:`fluidcraft.ref.poisson.live_regions` of :func:`poisson_weights`; host side). Pass it as ``regions`` to
    :func:`make_bounded_immersed_step` and :func:`make_bounded_pressure` when the body separates the fluid into
    several parts (parallel channels between fins)."""
    return live_regions(poisson_weights(imm, grid))


def homogeneous(bc) -> tuple:
    """The conditions of a velocity rate: prescribed velocities become zero.

    Walls and inflows prescribe the velocity, so its rate is zero there (an
    inflow becomes a wall at rest); slip and outflow sides keep their kind.
    """
    out = []
    for sides in bc:
        if sides is None:
            out.append(None)
            continue
        out.append(tuple(Side("wall") if s.kind in ("wall", "inflow") else s for s in sides))
    return tuple(out)


def edge_convection(grid: Grid, wide):
    """``wide`` with the central scheme within ``EDGE_CELLS`` cells of every bounded side of ``grid``.

    The edge band is made per direction and per component. A periodic direction contributes none,
    since the stencil wraps there. A bounded direction ``d`` (``g`` ghost layers, ``m`` interior cells)
    contributes, mirror-symmetric about the middle of the domain,

    * for the component ``d``, stored on the faces ``g .. g + m``: the faces ``i < g + EDGE_CELLS`` and
      ``i > g + m - EDGE_CELLS`` (the boundary face and ``EDGE_CELLS - 1`` faces inside, on either side);
    * for the other components, stored at the cell centres ``g .. g + m - 1`` along ``d``: the cells
      ``i < g + EDGE_CELLS`` and ``i >= g + m - EDGE_CELLS`` (``EDGE_CELLS`` cells on either side).

    In its band a component takes :func:`fluidcraft.ref.ops.convection_central`, elsewhere ``wide``. On an
    all-periodic grid there is no band and ``wide`` itself is returned. (An earlier version used
    one mask for all components, ``i < g + EDGE_CELLS`` or ``i > g + m - EDGE_CELLS``, which left the
    cell-centred components one cell short on the high side and broke the mirror symmetry of a
    symmetric flow.)
    """
    if all(grid.periodic):
        return wide
    edges = []
    for c in range(grid.ndim):
        edge = np.zeros(grid.shape, dtype=bool)
        for d in range(grid.ndim):
            if grid.periodic[d]:
                continue
            i, g, m = _along(grid, d), grid.ghost[d], grid.cells[d]
            high = (i > g + m - EDGE_CELLS) if c == d else (i >= g + m - EDGE_CELLS)
            edge |= (i < g + EDGE_CELLS) | high
        edges.append(jnp.asarray(edge))

    def convection(u, h: float):
        out = wide(u, h)
        central = ops.convection_central(u, h)
        return tuple(jnp.where(e, c, w) for e, c, w in zip(edges, central, out))

    return convection


def convection_for(grid: Grid, spec=None):
    """The convection operator of ``spec`` on ``grid``, for every layout the grid class supports.

    ``None``: the default scheme (``ops.DEFAULT_CONVECTION``); a name of ``ops.CONVECTION``:
    ``"central"`` is :func:`fluidcraft.ref.ops.convection_central` itself, any other name gets the edge
    treatment of :func:`edge_convection` in the bounded directions; an operator is returned as it is
    (it must not read beyond the first ghost layer of a bounded direction).
    """
    if callable(spec):
        return spec
    name = ops.convection_name(spec)
    if name == "central":
        return ops.convection_central
    return edge_convection(grid, ops.CONVECTION[name])


def _momentum_parts(grid: Grid, nu: float, bc, convection, closure):
    """``(fill, correct, rhs)`` shared by the bounded step and the bounded pressure.

    ``rhs(u, imm)`` fills the ghost layers, applies the momentum ``closure``
    (if any) and fills again, so the closure reads the boundary values and the
    stencils read the boundary values of the closed field; it is zero on the
    prescribed boundary faces and carries the convective rate on outflow faces.
    ``rhs(u, imm, factor)`` fills with the inflow factor of :func:`make_fill`.
    """
    h = grid.h
    fill = make_fill(grid, bc)
    rate, correct = make_outflow(grid, bc)
    fluid = make_rhs(h, nu, convection_for(grid, convection))
    unknown = tuple(jnp.asarray(m) for m in unknown_faces(grid, bc))

    def momentum_field(u, imm, factor=None):
        u = fill(u, factor)
        if closure is not None:
            u = fill(closure(u, imm, h), factor)
        return u

    def rhs(u, imm, factor=None):
        v = momentum_field(u, imm, factor)
        r = fluid(v)
        r = tuple(jnp.where(m, rd, 0.0) for m, rd in zip(unknown, r))
        return tuple(a + b for a, b in zip(r, rate(v)))

    return fill, correct, rhs


def make_bounded_immersed_step(grid: Grid, nu: float, dt: float, bc, convection=None,
                               tol: float = 1e-10, maxiter: int = 500, corrector: str = "once",
                               immerse=mix, closure=None, inflow_factor=None, outflow: str = "all",
                               prescribed: str = "mixed", compatible: bool = False, regions=None,
                               poisson=None):
    """Heun step with domain boundaries, an immersion slot and the weighted projection in each stage.

    ``step(u, phi, imm, precond="mg") -> (u_next, phi_next, stages)``. ``stages``
    is a dict with the predicted fields ``f1`` and ``w``, the immersed fields
    ``mixed1`` and ``mixed2``, the projected fields ``u1`` and ``u2``, the
    potentials ``phi1`` and ``phi2`` and the CG ``iterations`` of the two
    solves, from which forces and pressure follow. ``precond`` may be a preconditioner
    built once for a fixed geometry (:func:`fluidcraft.ref.poisson.make_preconditioner`).

    The structure and the slots follow :func:`fluidcraft.ref.stepper.make_immersed_step`:
    ``immerse(f, imm, h)`` is the immersion (``bdim.mix`` by default) and
    ``closure(u, imm, h)``, if given, the field the momentum right-hand side
    reads (``bdim.history_free(eps)`` gives both). ``f1 = u + dt R(u)``,
    ``u1 = P(immerse(f1))``, and the second stage of
    :func:`fluidcraft.ref.stepper.corrector_input`. With ``corrector="once"``
    (default, as WaterLily) ``u2 = P((u1 + immerse(u + dt R(u1))) / 2)``, so every
    branch is immersed once; ``"remix"`` is ``u2 = P(immerse(w))``. ``w`` is the
    unmixed Heun average ``(u + u1 + dt R(u1)) / 2`` in both cases, so
    ``mixed2 - w`` is the immersion part of the second-stage impulse.

    ``convection``: ``None`` (the default scheme), a name or an operator, resolved on this grid by
    :func:`convection_for`.

    Boundaries: ``R`` fills the ghost layers, applies the closure and fills
    again (the closure reads the boundary values, and the stencils read ghost
    values consistent with the closed field), is zero on the prescribed
    boundary faces and carries the convective rate on outflow faces. The
    immersion input is filled first, so a band near the domain boundary reads
    ghost values of the field it immerses. Before each projection the outflow
    faces are corrected so that the Neumann problem is compatible.

    Time-dependent inflow (off by default): with ``inflow_factor``, a scalar
    function ``g(t)``, the velocities of the inflow sides are ``g`` times the
    ``Side.velocity`` values and the step takes the time at its start,
    ``step(u, phi, imm, precond="mg", t=0.0)``. The first right-hand side
    reads the boundary values at ``t`` (those of ``u``); the predicted and
    the corrected fields and the second right-hand side take them at
    ``t + dt``. Without ``inflow_factor`` nothing changes.

    Body force (off by default): ``step(..., force=(a0, a1))`` adds the face
    accelerations ``a0`` to ``R(u)`` in the first stage and ``a1`` to
    ``R(u1)`` in the second, on the faces the momentum equation advances
    (:func:`unknown_faces`), so ``f1``, the corrected candidate and ``w``
    carry them. With ``force=None`` the
    step is the one without it.

    Inflow as a control (off by default): ``step(..., inflow=g)`` scales the velocities of the inflow sides in
    place of ``inflow_factor`` (a traced value is fine): a scalar ``g`` at ``t`` and at ``t + dt`` alike, a pair
    ``(g_start, g_end)`` as ``inflow_factor(t)`` and ``inflow_factor(t + dt)`` (:func:`fluidcraft.ref.control.inflow`).
    With ``inflow=None`` the step is the one without it.

    Outflow correction (``outflow``): ``"all"`` (default) spreads the missing
    flux over every face of the outflow sides; ``"live"`` takes the flux sum
    and the uniform shift over the outflow faces next to live cells only
    (:func:`make_outflow`), which a body running out through an outflow side
    needs. ``"weighted"`` takes the same
    faces with the shift in proportion to their ``mu0`` (test T-O1). ``"balance"`` takes the shares
    of ``"weighted"`` and removes the sum of the projection's right-hand side over the live cells
    (``imm.sigma`` included) instead of the net boundary flux, so the Neumann problem stays compatible
    when a deforming body changes the volume of the live region.

    Prescribed boundary faces (``prescribed``): ``"mixed"`` (default) lets the
    immersion act on every face, the prescribed boundary faces of walls and
    inflows included; ``"kept"`` fills the immersed field once more, so those
    faces keep the prescribed velocity (outflow faces and interior faces are the same in both).

    ``compatible`` (default False) is passed to :func:`fluidcraft.ref.poisson.solve_weighted`:
    the CG projects the live constant out at every iteration. Without it a
    stage-2 solve of the cold plate duct diverged (component along the
    constant 4.7e-15 of the right-hand side); with it the same solve takes 6
    iterations.

    ``regions`` (default None: the fluid is one region, the step above, unchanged): ``(labels, count)`` of
    :func:`regions_of` for a fixed body that separates the fluid into several regions (parallel channels). With
    more than one region the outflow correction balances every region on its own (:func:`make_outflow`; modes
    ``"live"`` and ``"weighted"``) and, with ``compatible``, the CG projects every region's constant out
    (:func:`fluidcraft.ref.poisson.solve_weighted`), so the Neumann problem is solvable region by region.

    ``poisson`` (default None: :func:`fluidcraft.ref.poisson.solve_weighted`) is the Poisson solver of both
    projections, with the signature of ``solve_weighted``; :func:`fluidcraft.ref.adjoint.solve_weighted_diff`
    is the differentiable one (same forward arithmetic).
    """
    if corrector not in CORRECTORS:
        raise ValueError(f"unknown corrector {corrector!r}")
    if outflow not in OUTFLOW_MODES:
        raise ValueError(f"outflow must be one of {OUTFLOW_MODES}, got {outflow!r}")
    if prescribed not in PRESCRIBED_MODES:
        raise ValueError(f"prescribed must be one of {PRESCRIBED_MODES}, got {prescribed!r}")
    bc = _check(grid, bc)
    h = grid.h
    several = regions is not None and int(regions[1]) > 1
    if several and outflow not in ("live", "weighted"):
        raise NotImplementedError("several regions need outflow='live' or 'weighted'")
    fill, correct, rhs = _momentum_parts(grid, nu, bc, convection, closure)
    solve = solve_weighted if poisson is None else poisson
    advanced = tuple(jnp.asarray(m) for m in unknown_faces(grid, bc))

    def forced(r, a):
        """``r + a`` on the faces the momentum equation advances (a body force, ``force=``)."""
        return tuple(rd + jnp.where(m, ad, 0.0) for rd, m, ad in zip(r, advanced, a))

    def immersed(f, imm, h_, factor=None):
        out = immerse(fill(f, factor), imm, h_)
        return out if prescribed == "mixed" else fill(out, factor)

    def project(field, imm, mu, live, phi0, precond):
        if several:
            mixed = correct(field, live, imm.mu0 if outflow == "weighted" else None, regions=regions)
        elif outflow == "all":
            mixed = correct(field)
        elif outflow == "live":
            mixed = correct(field, live)
        elif outflow == "balance":
            mixed = correct(field, live, imm.mu0, balance=imm.sigma)
        else:
            mixed = correct(field, live, imm.mu0)
        div = jnp.where(live, ops.divergence(mixed, h) - imm.sigma, 0.0)
        phi, iters, _ = solve(div, mu, h, x0=phi0, tol=tol, maxiter=maxiter,
                              precond=precond, periodic=grid.periodic, compatible=compatible,
                              regions=regions if several else None)
        g = ops.gradient(phi, h)
        return mixed, tuple(a - m * b for a, m, b in zip(mixed, mu, g)), phi, iters

    def advance(u, phi, imm, precond, now, new, force=None):
        """One step with the inflow factors ``now`` (at t) and ``new`` (at t + dt); ``None``: no factor."""
        mu = poisson_weights(imm, grid)
        live = jnp.logical_not(dead_cells(mu))
        approx = make_preconditioner(mu, h, precond, grid.periodic)
        r0 = rhs(u, imm, now)
        if force is not None:
            r0 = forced(r0, force[0])
        f1 = tuple(a + dt * b for a, b in zip(u, r0))
        mixed1, u1, phi1, it1 = project(immersed(f1, imm, h, new), imm, mu, live, phi, approx)
        r1 = rhs(u1, imm, new)
        if force is not None:
            r1 = forced(r1, force[1])
        field, w = corrector_input(u, u1, r1, dt, imm, h,
                                   lambda f, imm_, h_: immersed(f, imm_, h_, new), corrector)
        mixed2, u2, phi2, it2 = project(field, imm, mu, live, 0.5 * phi1, approx)
        out = {"f1": f1, "mixed1": mixed1, "u1": u1, "phi1": phi1,
               "w": w, "mixed2": mixed2, "u2": u2, "phi2": phi2,
               "iterations": jnp.stack([it1, it2])}
        return fill(u2, new), 2.0 * phi2, out

    if inflow_factor is None:
        def step(u, phi, imm, precond="mg", force=None, inflow=None):
            if inflow is None:
                return advance(u, phi, imm, precond, None, None, force)
            return advance(u, phi, imm, precond, *control_inflow(inflow, "bounded step"), force)
    else:
        def step(u, phi, imm, precond="mg", t=0.0, force=None, inflow=None):
            if inflow is not None:
                return advance(u, phi, imm, precond, *control_inflow(inflow, "bounded step"), force)
            return advance(u, phi, imm, precond, inflow_factor(t), inflow_factor(t + dt), force)

    return step


def make_bounded_pressure(grid: Grid, nu: float, bc, convection=None,
                          tol: float = 1e-10, maxiter: int = 500, immerse=mix, closure=None,
                          outflow: str = "all", compatible: bool = False):
    """Instantaneous pressure of an immersed flow in a bounded domain, from one extra Poisson solve.

    ``pressure(u, imm, precond="mg", p0=None) -> (p, iterations)``, the
    bounded counterpart of :func:`fluidcraft.ref.stepper.make_pressure` for bodies
    at rest or in uniform motion (``b`` constant in time):

        D(mu G p) = D(L(R_b(u)))   on the live cells,

    with ``mu`` the Poisson weights of the step, ``R_b`` the momentum
    right-hand side of :func:`make_bounded_immersed_step` (same closure, ghost
    fill and outflow rate) and ``L`` the linear part of the immersion slot,
    ``immerse(., b = 0)``: the rate of change of the immersed field, so
    ``L(R_b) - mu G p`` is divergence-free. The Neumann data are the ones the
    velocity conditions imply: the rate is zero on the prescribed boundary
    faces (walls, inflow), it is the convective rate on the outflow faces, and
    it is shifted there uniformly so that its net boundary flux vanishes,
    which keeps the Neumann problem compatible. The rate field is immersed
    with the homogeneous conditions of a rate (zero wall and inflow
    velocities). The step potentials ``(phi_1 / 2 + phi_2) / dt`` are the
    pressure the step applies, centred at the middle of the step; this one has
    no time error and belongs to the state ``u``.

    It leaves out the impulse with which the mixing pulls the band velocity
    towards the body in every step, ``immerse(u) - u``: wherever a body holds
    band velocity this pressure misses the band forcing, and where immersed
    walls carry the momentum balance (a channel between immersed walls) its
    pressure drop is off by tens of percent.

    ``outflow`` (not ``"balance"``) and ``compatible`` as in :func:`make_bounded_immersed_step`.
    """
    if outflow not in OUTFLOW_MODES:
        raise ValueError(f"outflow must be one of {OUTFLOW_MODES}, got {outflow!r}")
    bc = _check(grid, bc)
    if outflow == "balance":
        raise NotImplementedError("outflow='balance' is not an option of the instantaneous pressure")
    h = grid.h
    _, correct_all, rhs = _momentum_parts(grid, nu, bc, convection, closure)
    fill_rate = make_fill(grid, homogeneous(bc))
    def pressure(u, imm, precond="mg", p0=None):
        mu = poisson_weights(imm, grid)
        live = jnp.logical_not(dead_cells(mu))
        approx = make_preconditioner(mu, h, precond, grid.periodic)
        rest = with_body(imm, tuple(jnp.zeros_like(b) for b in imm.body))

        def correct(field):
            if outflow == "all":
                return correct_all(field)
            return correct_all(field, live) if outflow == "live" else correct_all(field, live, imm.mu0)

        r = correct(rhs(u, imm))
        rate = correct(immerse(fill_rate(r), rest, h))
        div = jnp.where(live, ops.divergence(rate, h), 0.0)
        p, iters, _ = solve_weighted(div, mu, h, x0=p0, tol=tol, maxiter=maxiter,
                                     precond=approx, periodic=grid.periodic, compatible=compatible)
        return p, iters

    return pressure
