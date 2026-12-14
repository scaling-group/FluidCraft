"""Rigid bodies hinged about fixed axes, coupled through one fluid: the Schur complement on their rotations.

The valve step for one or more leaflets, in 2D or 3D. It is
:func:`fluidcraft.ref.free_body.make_coupled_step` for a body with a :class:`~fluidcraft.ref.free_body.Mount` that
locks the translations, an oriented signed distance and a :class:`~fluidcraft.ref.free_body.AngleStop`, extended to
several bodies and to a hinge axis in any direction:

* body ``b`` turns about the axis ``a_b`` through ``h_b``; its only degree of freedom is the angle
  ``theta_b`` about that axis, its rigid mode is ``a_b x (x - h_b)`` (2D: ``e_z``), masked to the faces it
  owns and to the faces that carry flux;
* a face is owned by the nearest boundary: the walls first, then the bodies in order, a later one taking
  a face where it is strictly nearer (one body and walls: the ownership of ``make_coupled_step``);
* the pressure and the influence functions of all bodies share one batched CG per stage, and the small
  system has one row per body: ``(s - 1) M (q - q_n) / dt + Q / dt = T / rho_f`` with the mass matrix
  ``M_bc = <e_b, (1 - mu0) e_c>`` (diagonal: the owners are disjoint) and the impulses ``Q``;
* the stops of each body are one-sided constraints of that system: the free solution first, then the
  rows of every body that would pass a limit are replaced by the velocity that keeps it there and the
  others are solved with them, until no further body passes one (the rule of ``AngleStop`` per body).

One body in 2D gives the arithmetic of ``make_coupled_step(..., mount=Mount(0, 0, hinge, (False, False,
True)), stop=AngleStop(lower, upper), bc=bc)`` (checked by ``tests/suite/test_hinged.py``). The domain options
are those of :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`: ``outflow`` ("all", "live",
"weighted") and ``prescribed`` ("mixed", "kept"); the 3D core keeps the prescribed faces and weights the
outflow correction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import jax.numpy as jnp
import numpy as np

from . import ops
from .bdim import immersion, mix, with_body
from .boundary import OUTFLOW_MODES, PRESCRIBED_MODES, _check, _momentum_parts
from .control import inflow as control_inflow
from .control import take, vector
from .free_body import _dot, solvers
from .grid import Grid
from .poisson import dead_cells, solve_weighted_batched


@dataclass(frozen=True)
class Hinge:
    """A rigid body hinged about a fixed axis.

    ``sdf(points, angle) -> (d, normal)``: the body turned by ``angle`` about its axis, ``d > 0`` in the fluid.
    ``hinge``: a point of the axis; ``axis``: its unit direction (3D; ``None`` in 2D, the axis e_z).
    ``torque``: an external torque about the axis over rho_f (per unit depth in 2D). ``lower``, ``upper``:
    the stops of the angle (``None``: none on that side).
    """

    sdf: Callable
    hinge: tuple
    axis: tuple | None = None
    density_ratio: float = 1.0
    torque: float = 0.0
    lower: float | None = None
    upper: float | None = None


def rotation_mode(face_points, hinge, axis=None):
    """``a x (x - h)`` on the faces (``face_points[d]`` the points of the d-faces), unmasked."""
    n = len(face_points)
    rel = [tuple(face_points[d][e] - hinge[e] for e in range(n)) for d in range(n)]
    if n == 2:
        return (-rel[0][1], rel[1][0])
    a = tuple(float(v) for v in axis)
    comp = []
    for d in range(3):
        e1, e2 = (d + 1) % 3, (d + 2) % 3
        comp.append(a[e1] * rel[d][e2] - a[e2] * rel[d][e1])
    return tuple(comp)


def box_sdf(hinge, axis, c0, e0, hs):
    """A box hinged about the axis ``axis`` through ``hinge`` (3D), as :class:`Hinge` takes it: its centre is ``hinge +
    R c0`` and its axes ``R e0[i]`` with half sizes ``hs[i]``, R the turn by the angle about the axis (Rodrigues).
    The 3D core evaluates the same expression (rigid.cuh, body_sdf)."""
    a = [float(v) for v in axis]
    c0 = [float(v) for v in c0]
    e0 = [[float(v) for v in row] for row in e0]
    hs = [float(v) for v in hs]
    hinge = [float(v) for v in hinge]

    def turn(v, c, s):
        dot = a[0] * v[0] + a[1] * v[1] + a[2] * v[2]
        cr = (a[1] * v[2] - a[2] * v[1], a[2] * v[0] - a[0] * v[2], a[0] * v[1] - a[1] * v[0])
        return tuple((v[e] * c + cr[e] * s) + a[e] * (dot * (1.0 - c)) for e in range(3))

    def sdf(points, angle):
        c, s = jnp.cos(angle), jnp.sin(angle)
        r = turn(c0, c, s)
        cen = tuple(hinge[e] + r[e] for e in range(3))
        ax = [turn(e0[i], c, s) for i in range(3)]
        rel = [points[e] - cen[e] for e in range(3)]
        loc = [rel[0] * ax[i][0] + rel[1] * ax[i][1] + rel[2] * ax[i][2] for i in range(3)]
        q = [jnp.abs(loc[i]) - hs[i] for i in range(3)]
        o = [jnp.maximum(qi, 0.0) for qi in q]
        outside = jnp.sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2])
        qm = jnp.maximum(jnp.maximum(q[0], q[1]), q[2])
        d = outside + jnp.minimum(qm, 0.0)
        safe = jnp.where(outside > 0.0, outside, 1.0)
        k0 = (q[0] >= q[1]) & (q[0] >= q[2])
        k1 = jnp.logical_not(k0) & (q[1] >= q[2])
        k2 = jnp.logical_not(k0) & jnp.logical_not(k1)
        ks = (k0, k1, k2)
        nl = [jnp.where(outside > 0.0, o[i] / safe, jnp.where(ks[i], 1.0, 0.0)) * jnp.sign(loc[i]) for i in range(3)]
        return d, tuple(nl[0] * ax[0][e] + nl[1] * ax[1][e] + nl[2] * ax[2][e] for e in range(3))

    return sdf


def tube_sdf(radius, c0, axis):
    """``Walls`` of a fixed tube (fluid inside) of ``radius`` about the line through ``c0`` along the unit ``axis``:
    ``(sdf(points), velocity(points))``. The 3D core evaluates the same expression (rigid.cuh, body_sdf)."""
    a = [float(v) for v in axis]
    c = [float(v) for v in c0]
    radius = float(radius)

    def sdf(points):
        r = [points[e] - c[e] for e in range(3)]
        along = r[0] * a[0] + r[1] * a[1] + r[2] * a[2]
        p = [r[e] - along * a[e] for e in range(3)]
        q = jnp.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        qs = jnp.where(q > 0.0, q, 1.0)
        return radius - q, tuple(-(x / qs) for x in p)

    def velocity(points):
        return tuple(jnp.zeros_like(points[0]) for _ in range(3))

    return sdf, velocity


def _turn(a, v, c, s):
    """``v`` turned by the angle (cosine ``c``, sine ``s``) about the unit axis ``a`` (Rodrigues; rigid.cuh, turn)."""
    dot = a[0] * v[0] + a[1] * v[1] + a[2] * v[2]
    cr = (a[1] * v[2] - a[2] * v[1], a[2] * v[0] - a[0] * v[2], a[0] * v[1] - a[1] * v[0])
    return tuple((v[e] * c + cr[e] * s) + a[e] * (dot * (1.0 - c)) for e in range(3))


LEAFLET_PAR = 18


def leaflet_sdf(hinge, axis, c0, e0, par):
    """A curved leaflet hinged about the axis ``axis`` through ``hinge`` (3D), as :class:`Hinge` takes it; the 3D core
    evaluates the same expression (rigid.cuh, body_sdf, a hinged body of form 1).

    The leaflet's frame is that of :func:`box_sdf` (origin ``hinge + R c0``, axes ``R e0[i]``, R the turn by the angle);
    in it, with local coordinates ``l``, the leaflet is the intersection of

    * a cylindrical shell of mid radius ``Rc`` and half thickness ``th`` about the line along axis 0 through
      ``(0, 0, -Rc)``: the mid surface passes through the origin, convex towards +axis 2 (``|rho - Rc| - th``);
    * two half spaces ``n_i . l >= c_i`` (the distance outside is ``c_i - n_i . l``);
    * a cylinder of radius ``rb`` about the line through ``pb`` along the unit ``ub`` (the bore that clips the outline);
    * the slab ``|l_1| <= w`` (the span, along the hinge axis).

    ``par``: Rc, th, n1 (3), c1, n2 (3), c2, pb (3), ub (3), rb, w (18 numbers). The distance is the largest of the
    five terms (exact inside each face's region, a lower bound near edges) and the normal that of the largest (first
    wins ties: shell, half space 1, half space 2, bore, span).
    """
    a = [float(v) for v in axis]
    c0 = [float(v) for v in c0]
    e0 = [[float(v) for v in row] for row in e0]
    hinge = [float(v) for v in hinge]
    p = [float(v) for v in par]
    if len(p) != LEAFLET_PAR:
        raise ValueError(f"a leaflet takes {LEAFLET_PAR} parameters")
    rc, th = p[0], p[1]
    n1, c1, n2, c2 = p[2:5], p[5], p[6:9], p[9]
    pb, ub, rb, w_span = p[10:13], p[13:16], p[16], p[17]

    def sdf(points, angle):
        c, s = jnp.cos(angle), jnp.sin(angle)
        r = _turn(a, c0, c, s)
        cen = tuple(hinge[e] + r[e] for e in range(3))
        ax = [_turn(a, e0[i], c, s) for i in range(3)]
        rel = [points[e] - cen[e] for e in range(3)]
        loc = [rel[0] * ax[i][0] + rel[1] * ax[i][1] + rel[2] * ax[i][2] for i in range(3)]
        # the shell
        w = loc[2] + rc
        rho = jnp.sqrt(loc[1] * loc[1] + w * w)
        rs = jnp.where(rho > 0.0, rho, 1.0)
        sg = jnp.where(rho - rc > 0.0, 1.0, jnp.where(rho - rc < 0.0, -1.0, 0.0))
        d0 = jnp.abs(rho - rc) - th
        g0 = (0.0 * loc[0], sg * (loc[1] / rs), sg * (w / rs))
        # the half spaces
        d1 = c1 - (n1[0] * loc[0] + n1[1] * loc[1] + n1[2] * loc[2])
        d2 = c2 - (n2[0] * loc[0] + n2[1] * loc[1] + n2[2] * loc[2])
        # the bore
        v = [loc[i] - pb[i] for i in range(3)]
        along = v[0] * ub[0] + v[1] * ub[1] + v[2] * ub[2]
        pp = [v[i] - along * ub[i] for i in range(3)]
        q = jnp.sqrt(pp[0] * pp[0] + pp[1] * pp[1] + pp[2] * pp[2])
        qs = jnp.where(q > 0.0, q, 1.0)
        d3 = q - rb
        g3 = tuple(x / qs for x in pp)
        # the span
        d4 = jnp.abs(loc[1]) - w_span
        sg1 = jnp.where(loc[1] > 0.0, 1.0, jnp.where(loc[1] < 0.0, -1.0, 0.0))
        g4 = (0.0 * loc[0], sg1, 0.0 * loc[0])
        d, g = d0, g0
        for dk, gk in ((d1, tuple(-x + 0.0 * loc[0] for x in n1)), (d2, tuple(-x + 0.0 * loc[0] for x in n2)),
                       (d3, g3), (d4, g4)):
            o = dk > d
            g = tuple(jnp.where(o, x, y) for x, y in zip(gk, g))
            d = jnp.where(o, dk, d)
        return d, tuple(g[0] * ax[0][e] + g[1] * ax[1][e] + g[2] * ax[2][e] for e in range(3))

    return sdf


ROOT_PAR = 16


def root_sdf(axis, par):
    """``Walls`` of an aortic root with a valve housing (fluid inside): ``(sdf(points), velocity(points))``; the 3D core
    evaluates the same expression (rigid.cuh, body_sdf, fixed walls of form 1).

    With ``x`` the coordinate along the unit ``axis`` from the point ``o``, ``r`` the distance from that line and
    ``phi`` the angle about it from the unit ``ey`` (towards ``axis x ey``), the fluid is the union of

    * A, the inlet tube: ``x <= xa``, ``r <= ra``;
    * B, the housing's bore: ``r <= rin`` (all x);
    * C, the root after the housing: ``x >= xb``, ``r <= R(x, phi) = rD + hs b(x) c(phi)``, with the sinus bulge
      ``b = sin(pi (x - xb) / Hs)`` on ``xb <= x <= xb + Hs`` (0 elsewhere) and the three sinuses
      ``c = (L(delta) - rD) / (e + rho - rD)``, ``L = e cos(delta) + sqrt(rho^2 - e^2 sin^2(delta))`` the distance to a
      circle of radius ``rho`` centred at ``e`` from the axis, ``delta`` the angle from the nearest sinus centre
      ``phi0 + 2 pi k / 3``.

    The signed distance (> 0 in the fluid) is the largest of the three regions' (each the 2D box distance in
    (x, r), C's radial part divided by |grad (r - R)|), the normal that of the largest (first wins ties: A, B, C).
    ``par``: xa, xb, ra, rin, rD, hs, Hs, e, rho, phi0, o (3), ey (3) (16 numbers).
    """
    a = [float(v) for v in axis]
    p = [float(v) for v in par]
    if len(p) != ROOT_PAR:
        raise ValueError(f"a root takes {ROOT_PAR} parameters")
    xa, xb, ra, rin, rd, hs, hl, ee, rho_l, phi0 = p[:10]
    o, ey = p[10:13], p[13:16]
    ez = (a[1] * ey[2] - a[2] * ey[1], a[2] * ey[0] - a[0] * ey[2], a[0] * ey[1] - a[1] * ey[0])
    span = 2.0 * math.pi / 3.0
    k = ee + rho_l - rd

    def box2(px, qr):
        """The 2D box distance of (px, qr) (positive outside) and its gradient in (x, r)."""
        mx, mr = jnp.maximum(px, 0.0), jnp.maximum(qr, 0.0)
        out = jnp.sqrt(mx * mx + mr * mr)
        safe = jnp.where(out > 0.0, out, 1.0)
        inside = jnp.minimum(jnp.maximum(px, qr), 0.0)
        gx = jnp.where(out > 0.0, mx / safe, jnp.where(px >= qr, 1.0, 0.0))
        gr = jnp.where(out > 0.0, mr / safe, jnp.where(px >= qr, 0.0, 1.0))
        return out + inside, gx, gr

    def sdf(points):
        rel = [points[e] - o[e] for e in range(3)]
        x = rel[0] * a[0] + rel[1] * a[1] + rel[2] * a[2]
        yy = rel[0] * ey[0] + rel[1] * ey[1] + rel[2] * ey[2]
        zz = rel[0] * ez[0] + rel[1] * ez[1] + rel[2] * ez[2]
        r = jnp.sqrt(yy * yy + zz * zz)
        rs = jnp.where(r > 0.0, r, 1.0)
        er = (yy / rs, zz / rs)           # radial unit vector in (ey, ez)
        ep = (-zz / rs, yy / rs)          # azimuthal unit vector
        # A
        dA, gxA, grA = box2(x - xa, r - ra)
        sA, vA = -dA, (-gxA, -grA, 0.0 * x)
        # B
        sB, vB = rin - r, (0.0 * x, -1.0 + 0.0 * x, 0.0 * x)
        # C
        phi = jnp.arctan2(zz, yy)
        t = (phi - phi0) / span
        delta = phi - phi0 - span * jnp.floor(t + 0.5)
        sd, cd = jnp.sin(delta), jnp.cos(delta)
        root = jnp.sqrt(rho_l * rho_l - ee * ee * (sd * sd))
        lob = ee * cd + root
        cphi = jnp.maximum((lob - rd) / k, 0.0)
        dcphi = jnp.where((lob - rd) / k > 0.0, (-ee * sd - ee * ee * sd * cd / root) / k, 0.0)
        u = (x - xb) / hl
        inside = (u >= 0.0) & (u <= 1.0)
        bx = jnp.where(inside, jnp.sin(math.pi * u), 0.0)
        dbx = jnp.where(inside, (math.pi / hl) * jnp.cos(math.pi * u), 0.0)
        big_r = rd + hs * (bx * cphi)
        r_x = hs * (dbx * cphi)
        r_p = hs * (bx * dcphi) / rs
        gn = jnp.sqrt(1.0 + r_x * r_x + r_p * r_p)
        dC, gxC, grC = box2(xb - x, (r - big_r) / gn)
        # grad of (r - R) / gn in (x, r, phi): (-R_x, 1, -R_phi / r) / gn
        sC = -dC
        vC = (-(-gxC + grC * (-r_x / gn)), -(grC / gn), -(grC * (-r_p / gn)))
        s, v = sA, vA
        for sk, vk in ((sB, vB), (sC, vC)):
            o_ = sk > s
            v = tuple(jnp.where(o_, p_, q_) for p_, q_ in zip(vk, v))
            s = jnp.where(o_, sk, s)
        # (x, r, phi) components to the lab frame
        nrm = tuple(v[0] * a[e] + v[1] * (er[0] * ey[e] + er[1] * ez[e]) + v[2] * (ep[0] * ey[e] + ep[1] * ez[e])
                    for e in range(3))
        return s, nrm

    def velocity(points):
        return tuple(jnp.zeros_like(points[0]) for _ in range(3))

    return sdf, velocity


def initial_state(grid: Grid, angles, u=None):
    """``(u, phi, theta, omega, extra)`` at rest with the given angles."""
    nb = len(angles)
    zero = jnp.zeros(grid.shape)
    u = tuple(zero for _ in range(grid.ndim)) if u is None else u
    ext = {"k": jnp.asarray(0, dtype=jnp.int32), "t": jnp.asarray(0.0),
           "cg": jnp.zeros((2, 1 + nb), dtype=jnp.int32), "res": jnp.zeros((2, 1 + nb)),
           "torque": jnp.zeros(nb), "stop": jnp.zeros(nb), "stop_side": jnp.zeros(nb, dtype=jnp.int32)}
    return u, zero, jnp.asarray([float(a) for a in angles]), jnp.zeros(nb), ext


def make_hinged_step(grid: Grid, nu: float, dt: float, bodies, walls=None, bc=None, eps_cells: float = 1.0,
                     tol: float = 1e-10, maxiter: int = 500, convection=None, inflow_factor=None,
                     outflow: str = "all", prescribed: str = "mixed", poisson=None):
    """Heun step for the field and the hinged ``bodies`` (a sequence of :class:`Hinge`) on a bounded grid.

    ``step(state, control=None) -> state`` with ``state = (u, phi, theta, omega, extra)`` (:func:`initial_state`);
    the initial velocity must be filled. ``control`` (default ``None``: unchanged) sets this step's inputs
    (:mod:`fluidcraft.ref.control`): ``torque``, one external torque per body over rho_f added to ``Hinge.torque``,
    and ``inflow``, the factor of the inflow sides over the step. ``walls``: fixed immersed walls (:class:`fluidcraft.ref.free_body.Walls`) or
    ``None``. ``extra`` holds the step count and time, the iterations and residuals of both stages' solves
    (the pressure and one influence function per body), ``"torque"``: the fluid's torque on each body over
    the last step (over rho_f, middle of the step), ``"stop"`` and ``"stop_side"`` of each body.
    ``poisson`` (default None: unchanged): a solver with the signature of ``solve_weighted`` for the stacked
    solves, run with ``jax.vmap`` (:func:`fluidcraft.ref.free_body.solvers`);
    :func:`fluidcraft.ref.adjoint.solve_weighted_diff` makes the step differentiable.
    """
    if bc is None:
        raise ValueError("the hinged step runs on a bounded grid (bc)")
    if outflow not in OUTFLOW_MODES or prescribed not in PRESCRIBED_MODES:
        raise ValueError("outflow or prescribed")
    bc = _check(grid, bc)
    bodies = tuple(bodies)
    nb = len(bodies)
    if nb < 1:
        raise ValueError("at least one body")
    n, h = grid.ndim, grid.h
    vol = h ** n
    solve_many = solvers(poisson)[1]
    for b in bodies:
        if (n == 3) != (b.axis is not None):
            raise ValueError("a 3D hinge needs an axis, a 2D one none")
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(n)]
    centres = tuple(jnp.asarray(p) for p in grid.centres())
    fill, correct, rhs_bounded = _momentum_parts(grid, nu, bc, convection, None)
    face_w = tuple(jnp.asarray(w, dtype=jnp.float64) for w in grid.face_weights())
    cell_w = jnp.asarray(grid.cell_mask(), dtype=jnp.float64)
    if walls is not None:
        wall_d, wall_n, wall_b = [], [], []
        for d in range(n):
            dist, normal = walls.sdf(faces[d])
            wall_d.append(jnp.asarray(dist))
            wall_n.append(tuple(jnp.asarray(c) for c in normal))
            wall_b.append(jnp.asarray(walls.velocity(faces[d])[d]))
        wall_dc = jnp.asarray(walls.sdf(centres)[0])
    rigid = [rotation_mode(faces, b.hinge, b.axis) for b in bodies]   # static: the hinges do not move
    s = jnp.asarray([float(b.density_ratio) for b in bodies])
    ext_torque = jnp.asarray([float(b.torque) for b in bodies])
    lim_lo = np.asarray([-math.inf if b.lower is None else float(b.lower) for b in bodies])
    lim_hi = np.asarray([math.inf if b.upper is None else float(b.upper) for b in bodies])
    stops = bool(np.any(np.isfinite(lim_lo)) or np.any(np.isfinite(lim_hi)))

    def geometry(ang, q):
        """The immersion, the masked modes, the owned cells of every body."""
        dist, normal, owns = [], [], []
        for d in range(n):
            best = wall_d[d] if walls is not None else None
            bn = wall_n[d] if walls is not None else None
            own_d = []
            for k, b in enumerate(bodies):
                db, nrm = b.sdf(faces[d], ang[k])
                if best is None:
                    o = jnp.ones_like(db, dtype=bool)
                    best, bn = db, tuple(nrm)
                else:
                    o = db < best
                    best = jnp.where(o, db, best)
                    bn = tuple(jnp.where(o, a, c) for a, c in zip(nrm, bn))
                own_d = [jnp.logical_and(x, jnp.logical_not(o)) for x in own_d] + [o]
            dist.append(best)
            normal.append(bn)
            owns.append([x.astype(jnp.float64) for x in own_d])
        # cells
        best, own_c = (wall_dc if walls is not None else None), []
        for k, b in enumerate(bodies):
            dc = b.sdf(centres, ang[k])[0]
            if best is None:
                o, best = jnp.ones_like(dc, dtype=bool), dc
            else:
                o = dc < best
                best = jnp.where(o, dc, best)
            own_c = [jnp.logical_and(x, jnp.logical_not(o)) for x in own_c] + [o]
        own_c = [x.astype(jnp.float64) * cell_w for x in own_c]
        if walls is None and nb == 1:
            modes = [tuple(w * c for w, c in zip(face_w, rigid[0]))]
        else:
            modes = [tuple(w * c for w, c in zip(face_w, tuple(owns[d][k] * rigid[k][d] for d in range(n))))
                     for k in range(nb)]
        bvel = []
        for d in range(n):
            total = None
            owned = None
            for k in range(nb):
                own = owns[d][k] if not (walls is None and nb == 1) else None
                part = (own * (0.0 + q[k] * modes[k][d])) if own is not None else (0.0 + q[k] * modes[k][d])
                total = part if total is None else total + part
                owned = own if owned is None else (None if own is None else owned + own)
            if walls is not None:
                total = total + (1.0 - owned) * wall_b[d]
            bvel.append(total)
        imm = immersion(dist, normal, bvel, eps_cells * h, jnp.zeros(grid.shape))
        return imm, modes, own_c

    def impulse(imm, modes, own_c, mixed, f, phi):
        mix_part = jnp.stack([_dot(e, tuple(a - b for a, b in zip(mixed, f)), vol) for e in modes])
        pres_part = jnp.stack([
            vol * ops.fixed_sum(own_c[k] * phi * ops.divergence(tuple(m * c for m, c in zip(imm.mu0, rigid[k])), h))
            for k in range(nb)])
        return mix_part + pres_part

    def immersed(f, imm, factor):
        g = mix(fill(f, factor), imm, h)
        return g if prescribed == "mixed" else fill(g, factor)

    def stage(f_in, f_ref, base, coef, q_base, ang, v_star, q_n, q_half, phi0, factor, bound, torque):
        imm, modes, own_c = geometry(ang, v_star)
        g = immersed(f_in, imm, factor)
        mixed = g if base is None else tuple(a + coef * b for a, b in zip(base, g))
        mu = tuple(m * w for m, w in zip(imm.mu0, face_w))
        live = jnp.logical_not(dead_cells(mu))
        if outflow == "all":
            mixed = correct(mixed)
        elif outflow == "live":
            mixed = correct(mixed, live)
        else:
            mixed = correct(mixed, live, imm.mu0)
        zero = tuple(jnp.zeros_like(c) for c in f_in)
        ws = [tuple(coef * c for c in mix(zero, with_body(imm, e), h)) for e in modes]
        rhs = jnp.stack([jnp.where(live, ops.divergence(mixed, h), 0.0)]
                        + [jnp.where(live, ops.divergence(w, h), 0.0) for w in ws])
        x0 = jnp.stack([phi0] + [jnp.zeros_like(phi0) for _ in ws])
        phis, iters, res = solve_many(rhs, mu, h, x0=x0, tol=tol, maxiter=maxiter,
                                                  periodic=grid.periodic)
        phi = phis[0]
        u = tuple(a - m * b for a, m, b in zip(mixed, mu, ops.gradient(phi, h)))
        imp = impulse(imm, modes, own_c, mixed, f_ref, phi)
        mass = jnp.stack([jnp.stack([_dot(modes[j], tuple((1.0 - m) * c for m, c in zip(imm.mu0, modes[k])), vol)
                                     for k in range(nb)]) for j in range(nb)])
        d_imp = jnp.stack([impulse(imm, modes, own_c, tuple(a + b for a, b in zip(f_ref, w)), f_ref, phis[1 + k])
                           for k, w in enumerate(ws)], axis=1)
        q_end = q_base + coef * v_star
        residual = (s - 1.0)[:, None] * mass @ (q_end - q_n) / dt + (q_half + imp) / dt - torque
        jac = coef * ((s - 1.0)[:, None] * mass / dt) + d_imp / dt
        dv = jnp.linalg.solve(jac, -residual)
        aux = {}
        if bound is not None:
            # the stops (free_body.AngleStop per body): the free solution first; a body past a limit gets its row
            # replaced by the velocity that keeps it there, the others are solved with it; repeated until no
            # further body passes a limit (at most one pass per body)
            q_lo, q_hi, q_at_lo, q_at_hi = bound
            hit = jnp.zeros(nb, dtype=bool)
            low = jnp.zeros(nb, dtype=bool)
            high = jnp.zeros(nb, dtype=bool)
            for _ in range(nb):
                q_free = q_base + coef * (v_star + dv)
                new_low = jnp.logical_and(q_free < q_lo, jnp.logical_not(hit))
                new_high = jnp.logical_and(q_free > q_hi, jnp.logical_not(hit))
                low, high = jnp.logical_or(low, new_low), jnp.logical_or(high, new_high)
                hit = jnp.logical_or(low, high)
                dv_set = (jnp.where(low, q_at_lo, q_at_hi) - q_base) / coef - v_star
                dv_set = jnp.where(hit, dv_set, 0.0)        # finite also where no limit is set
                jac_c = jnp.where(hit[:, None], jnp.eye(nb, dtype=jac.dtype), jac)
                rhs_c = jnp.where(hit, dv_set, -residual)
                dv_c = jnp.where(hit, dv_set, jnp.linalg.solve(jac_c, rhs_c))
                dv = jnp.where(hit, dv_c, jnp.where(jnp.any(hit), dv_c, dv))
            reaction = residual + jac @ dv
            aux["stop"] = jnp.where(hit, reaction, 0.0)
            aux["side"] = high.astype(jnp.int32) - low.astype(jnp.int32)
        u = tuple(ud + sum(dv[k] * (w[d] - mu[d] * ops.gradient(pk, h)[d])
                           for k, (w, pk) in enumerate(zip(ws, phis[1:])))
                  for d, ud in enumerate(u))
        phi = phi + sum(dv[k] * phis[1 + k] for k in range(nb))
        return u, phi, v_star + dv, imp + d_imp @ dv, mass, (iters, res), aux

    def step(state, control=None):
        ctl = take(control, ("torque", "inflow"), "hinged step")
        torque = ext_torque if "torque" not in ctl else ext_torque + vector(ctl["torque"], nb, "torque", "hinged step")
        u, phi, ang, q, ext = state
        t = ext["t"]
        t1 = t + dt
        now = new = None
        if "inflow" in ctl:
            now, new = control_inflow(ctl["inflow"], "hinged step")
        elif inflow_factor is not None:
            now, new = inflow_factor(t), inflow_factor(t1)
        ang1 = ang + dt * q
        bound1 = bound2 = None
        if stops:
            ang1 = jnp.clip(ang1, lim_lo, lim_hi)
            reach_lo, reach_hi = (lim_lo - ang) / dt, (lim_hi - ang) / dt
            bound1 = (reach_lo, reach_hi, reach_lo, reach_hi)
            bound2 = (2.0 * reach_lo - q, 2.0 * reach_hi - q, jnp.zeros(nb), jnp.zeros(nb))
        zq = jnp.zeros_like(q)
        f1 = tuple(a + dt * b for a, b in zip(u, rhs_bounded(u, None, now)))
        u1, phi1, q1, imp1, _, x1, aux1 = stage(f1, f1, None, 1.0, zq, ang, q, q, zq, phi, new, bound1, torque)
        r1 = rhs_bounded(u1, None, new)
        w = tuple(0.5 * (a + b + dt * c) for a, b, c in zip(u, u1, r1))
        f_in = tuple(a + dt * c for a, c in zip(u, r1))
        u2, phi2, v2, imp2, mass2, x2, aux2 = stage(f_in, w, tuple(0.5 * a for a in u1), 0.5, 0.5 * q1, ang1,
                                                    2.0 * q1 - q, q, 0.5 * imp1, 0.5 * phi1, new, bound2, torque)
        q2 = 0.5 * q1 + 0.5 * v2
        ang2 = ang + dt * (0.5 * (q + q2))
        ext = dict(ext, k=ext["k"] + 1, t=t1, cg=jnp.stack([x1[0], x2[0]]), res=jnp.stack([x1[1], x2[1]]))
        if stops:
            landed = aux2["side"] != 0
            q2 = jnp.where(landed, 0.0, q2)
            on_limit = jnp.where(aux2["side"] < 0, lim_lo, lim_hi)
            ang2 = jnp.where(landed, on_limit, jnp.clip(ang2, lim_lo, lim_hi))
            ext.update(stop=aux2["stop"], stop_side=aux2["side"])
        ext.update(torque=-(0.5 * imp1 + imp2) / dt + mass2 @ (q2 - q) / dt)
        return fill(u2, new), 2.0 * phi2, ang2, q2, ext

    step.controls = {"torque": (nb,), "inflow": ()}
    return step
