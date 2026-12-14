"""Deforming 2D swimmers for the reference layer: midline kinematics, outline and its exact SDF.

A swimmer is a midline ``r(s, t)``, ``0 <= s <= L`` with the head at ``s = 0``,
that carries rigid cross-sections of half width ``w(s)`` along its unit normal
``n(s) = (-sin theta, cos theta)``, ``theta`` the tangent angle.

* **Midline.** From the curvature ``kappa(s, t)`` (:func:`curvature_midline`)
  or directly from the tangent angle (:func:`angle_midline`), the angle and
  the positions ``r = int (cos theta, sin theta) ds`` are integrated on the
  ``N_s`` points with the trapezoidal rule, in a fixed-order prefix sum
  (:func:`fluidcraft.ref.ops.prefix_sum`). A lateral displacement with ``x = s``
  (:func:`displacement_midline`) is the eel of the IB-LBM benchmark
  (``wall_mov.c`` type 10), whose midline stretches as it bends. Velocities
  are the exact time derivatives of the discrete construction (``jax.jvp``
  in ``t``), so positions and velocities agree to round-off.
* **Body frame.** The closed polygon ``r +- w n`` (:func:`outline`) is shifted
  so that its centroid is the origin (:func:`body_frame`). The coupling
  (:mod:`fluidcraft.ref.free_body`) places this frame at the centre ``x_c`` with
  the orientation ``alpha`` and moves it with the rigid velocity it solves
  for, less the rigid part of the deformation (:func:`fluidcraft.ref.free_body.momentum_free`).
* **Signed distance.** The exact distance to the polygon, by brute force over
  its edges (gathers only, no approximation by "distance to the midline minus
  the half width"); the sign from the crossing number, ``d > 0`` in the
  fluid; the normal is the gradient of the distance,
  ``sign(d) (p - q) / |p - q|`` with ``q`` the nearest point of the polygon.
* **Deformation velocity.** The motion of the rigid cross-section through the
  foot ``s*`` of the point on the midline:
  ``u_def(x) = r_t(s*) + theta_t(s*) e_z x (x - r(s*))``. Inside the body
  this is the material velocity of the section model; outside it extends the
  nearest section rigidly, so a rigid motion of the whole body is represented
  exactly, as for a rigid body. On the surface it is the velocity of the
  surface point. The foot follows the linearly interpolated normal
  (:func:`_foot`), which is continuous from segment to segment; the nearest
  point of the polyline is not (it maps a fan at every convex vertex to the
  vertex). ``extension="surface"`` uses, outside the body, the velocity of
  the nearest surface point instead (constant along the normals).
* **Divergence.** ``sigma = (1 - mu0) div u_def`` at the cell centres
  (Gazzola et al. 2011; :func:`fluidcraft.ref.bdim.divergence_source`). Bending a section model
  compresses the inner side: ``div u_def = -eta kappa_t / (1 - eta kappa)`` at
  the distance ``eta`` from an inextensible midline.
* **Self-propulsion.** :func:`fluidcraft.ref.free_body.momentum_free` removes from ``u_def`` the rigid
  motion that carries its ``(1 - mu0)``-weighted linear and angular momentum,
  in the generalized sense of the coupling's rigid modes.

Everything is a pure function of ``(x_c, alpha, t)`` with static shapes. The
grid data are computed in a window of fixed size that follows the body and
are gathered into the full arrays with a periodic roll; outside the window
the distance is far (``mu0 = 1``) and ``u_def = 0``.

:func:`make_window_measure` stops before that embedding and returns the window
arrays, the window's stored origin and the coordinates of its faces; the window,
its points and the arithmetic are those of :func:`make_measure`, so inside the
window the values are the same. :func:`take`, :func:`put` and :func:`embed` move
fields between the window and the whole grid with gathers and selects only
(periodic wrap included), as the embedding of :func:`make_measure` places them.

:func:`make_measure_band` gives the same data as :func:`make_measure` on a band
of tiles: on a fine patch around a slender body most window points only have to
say "fluid", so it measures only the ``tile x tile`` tiles that reach the body or
its band. It takes the signed distance at every tile centre, keeps the
``measure.capacity`` tiles with the smallest distance (a sort and a slice, static
shapes; every tile whose centre is within ``eps + margin + (tile half diagonal)``
of the body or inside it), evaluates distance, normal and section velocity at
their points with the same per-point arithmetic, and gathers the fields back
through each tile's rank in the sort; points of the other tiles get what
:func:`make_measure` gives outside its window. With ``margin_cells >= 2``
everything the coupled step reads is bit for bit that of the window measure:
``mu0``, ``mu1 n`` and the centre weights are functions of the distance within
``eps``, and the deformation velocity enters through ``(1 - mu0) u_def``, the
mixing stencil (one cell around the band) and the divergence source (cells with
``d < eps``, their faces within half a cell). If more tiles qualify than
``measure.capacity`` holds, ``Sample.extent`` is returned infinite so that a run
cannot pass unnoticed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import ops
from .bdim import FAR, Sample, kern0
from .ops import cumulative_trapezoid, prefix_sum
from .grid import Grid

_TINY = 1.0e-12      # below this distance from the polygon the edge normal is used


def integrate_angle(theta, s):
    """Positions ``r = int (cos theta, sin theta) ds`` from the head at the origin, shape (2, N)."""
    return cumulative_trapezoid(jnp.stack([jnp.cos(theta), jnp.sin(theta)]), s)


# --------------------------------------------------------------------------- midlines

def curvature_midline(kappa: Callable) -> Callable:
    """Midline from the curvature ``kappa(s, t)``: ``theta = int kappa ds``, ``theta(0) = 0``.

    Returns ``midline(s, t) -> (r, theta)`` with ``r`` of shape (2, N) and the
    head at the origin. The midline is inextensible (``|r_s| = 1``) up to the
    quadrature error of the positions.
    """

    def midline(s, t):
        theta = cumulative_trapezoid(kappa(s, t), s)
        return integrate_angle(theta, s), theta

    return midline


def angle_midline(angle: Callable) -> Callable:
    """Inextensible midline from the tangent angle ``angle(s, t)``."""

    def midline(s, t):
        theta = angle(s, t)
        return integrate_angle(theta, s), theta

    return midline


def displacement_midline(lateral: Callable) -> Callable:
    """Midline ``(s, y(s, t))`` from a lateral displacement; it stretches where it bends.

    ``lateral`` must act pointwise in ``s``: its derivative along ``s`` is
    taken with one ``jax.jvp`` and gives the tangent ``(1, y_s)``.
    """

    def midline(s, t):
        y, y_s = jax.jvp(lambda ss: lateral(ss, t), (s,), (jnp.ones_like(s),))
        return jnp.stack([s, y]), jnp.arctan(y_s)

    return midline


def smooth_ramp(x):
    """``x - sin(2 pi x) / (2 pi)`` on [0, 1], 0 before and 1 after: C2 at both ends."""
    c = jnp.clip(x, 0.0, 1.0)
    return c - jnp.sin(2.0 * jnp.pi * c) / (2.0 * jnp.pi)


# --------------------------------------------------------------------------- swimmer and its frame

@dataclass(frozen=True)
class Swimmer2D:
    """Midline kinematics and half widths on the fixed midline points ``s`` (head first)."""

    s: np.ndarray
    width: np.ndarray
    midline: Callable          # (s, t) -> (r (2, N), theta (N,)) in any frame

    def __post_init__(self) -> None:
        s = np.asarray(self.s, dtype=np.float64)
        w = np.asarray(self.width, dtype=np.float64)
        if s.ndim != 1 or s.shape != w.shape or s.size < 3:
            raise ValueError("s and width need the same 1D shape, at least 3 points")
        if not np.all(np.diff(s) > 0.0) or np.any(w < 0.0):
            raise ValueError("s must increase and the half widths must be non-negative")
        object.__setattr__(self, "s", s)
        object.__setattr__(self, "width", w)

    @property
    def head_tip(self) -> bool:
        return bool(self.width[0] == 0.0)

    @property
    def tail_tip(self) -> bool:
        return bool(self.width[-1] == 0.0)


def outline(r, theta, width, head_tip: bool, tail_tip: bool):
    """Closed polygon ``r +- w n``: upper side head to tail, then lower side tail to head.

    Ends with zero width are single vertices. For a body along +x the order
    is clockwise (negative signed area).
    """
    nx, ny = -jnp.sin(theta), jnp.cos(theta)
    up = jnp.stack([r[0] + width * nx, r[1] + width * ny])
    lo = jnp.stack([r[0] - width * nx, r[1] - width * ny])
    i0 = 1 if head_tip else 0
    i1 = r.shape[1] - 1 if tail_tip else r.shape[1]
    parts = [r[:, :1]] if head_tip else []
    parts.append(up[:, i0:i1])
    if tail_tip:
        parts.append(r[:, -1:])
    parts.append(lo[:, i0:i1][:, ::-1])
    return jnp.concatenate(parts, axis=1)


def polygon_moments(v):
    """Signed area (negative if clockwise) and centroid of the closed polygon ``v`` (2, M)."""
    x, y = v[0], v[1]
    xn, yn = jnp.roll(x, -1), jnp.roll(y, -1)
    cross = x * yn - xn * y
    area = 0.5 * ops.fixed_sum(cross)
    cx = ops.fixed_sum((x + xn) * cross) / (6.0 * area)
    cy = ops.fixed_sum((y + yn) * cross) / (6.0 * area)
    return area, jnp.stack([cx, cy])


class Frame2D(NamedTuple):
    """A swimmer in its centroid frame (or the time derivative of one)."""

    midline: jax.Array     # (2, N)
    angle: jax.Array       # (N,) tangent angle
    outline: jax.Array     # (2, M) polygon vertices
    area: jax.Array        # signed area of the polygon


def body_frame(swimmer: Swimmer2D, t) -> Frame2D:
    """Midline, tangent angle and outline at time ``t``, shifted so that the outline's centroid is the origin."""
    s = jnp.asarray(swimmer.s)
    r, theta = swimmer.midline(s, t)
    v = outline(r, theta, jnp.asarray(swimmer.width), swimmer.head_tip, swimmer.tail_tip)
    area, c = polygon_moments(v)
    return Frame2D(r - c[:, None], theta, v - c[:, None], area)


def kinematics(swimmer: Swimmer2D, t, rate=None):
    """``(frame, rate)``: :func:`body_frame` at ``t`` and its exact time derivative.

    ``t`` is the swimmer's gait state: the time (a scalar) or a vector the midline reads (a phase, an amplitude,
    ...). ``rate`` is its time derivative (default 1 for every entry: the gait runs with time); the frame's rate is
    the derivative along it, so a gait driven from outside (:mod:`fluidcraft.ref.control`, ``gait``) gets the
    deformation velocity of its changing state."""
    t = jnp.asarray(t, dtype=jnp.asarray(swimmer.s).dtype)
    tangent = jnp.ones_like(t) if rate is None else jnp.asarray(rate, dtype=t.dtype)
    return jax.jvp(lambda tt: body_frame(swimmer, tt), (t,), (tangent,))


def _rotate(v, c, s):
    """Rotation of the (2, ...) array ``v`` by the angle with cosine ``c`` and sine ``s``."""
    return jnp.stack([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class Placed2D(NamedTuple):
    """A swimmer in the lab frame (deformation velocities without the frame's own motion)."""

    midline: jax.Array     # (2, N) positions
    angle: jax.Array       # (N,) tangent angle in the lab frame
    velocity: jax.Array    # (2, N) deformation velocity of the midline points
    rate: jax.Array        # (N,) rate of the tangent angle
    outline: jax.Array     # (2, M) polygon vertices


def placed(swimmer: Swimmer2D, xc, alpha, t, rate=None) -> Placed2D:
    """The swimmer in the lab frame: centroid at ``xc``, body frame rotated by ``alpha`` (``t``, ``rate``: as
    :func:`kinematics`)."""
    frame, rate = kinematics(swimmer, t, rate)
    c, s = jnp.cos(alpha), jnp.sin(alpha)
    centre = jnp.stack([jnp.asarray(xc[0]), jnp.asarray(xc[1])])[:, None]
    return Placed2D(centre + _rotate(frame.midline, c, s), frame.angle + alpha,
                  _rotate(rate.midline, c, s), rate.angle, centre + _rotate(frame.outline, c, s))


def swimmer_radius(swimmer: Swimmer2D, times) -> float:
    """Largest distance of the outline from the centroid over the sample ``times`` (setup)."""
    dtype = jnp.asarray(swimmer.s).dtype

    @jax.jit
    def radius(t):
        v = body_frame(swimmer, t).outline
        return jnp.max(jnp.hypot(v[0], v[1]))

    return max(float(radius(jnp.asarray(t, dtype=dtype))) for t in times)


# --------------------------------------------------------------------------- nearest segments

def nearest_segment(px, py, a, b, chunk: int = 16, crossings: bool = False):
    """Brute-force nearest segment of flat point arrays; ties go to the lowest index.

    ``a`` and ``b`` (2, M) are the segment ends. Returns the squared distance,
    the index of the nearest segment and, with ``crossings``, the number of
    segments that the ray from each point towards +x crosses (half-open rule
    on the end heights, so a ray through a shared vertex counts once): its
    parity is the inside test of a closed polygon. Segments are processed in
    chunks of ``chunk`` in a fixed order; minima and integer counts do not
    depend on the order of a reduction, so the result is deterministic.
    """
    m = a.shape[1]
    nchunk = -(-m // chunk)
    pad = nchunk * chunk - m

    def padded(x):
        return jnp.pad(x, (0, pad))

    ax, ay, by = padded(a[0]), padded(a[1]), padded(b[1])
    ex, ey = padded(b[0] - a[0]), padded(b[1] - a[1])
    ee = ex * ex + ey * ey
    inv_ee = jnp.where(ee > 0.0, 1.0 / jnp.where(ee > 0.0, ee, 1.0), 0.0)
    inv_ey = jnp.where(ey != 0.0, 1.0 / jnp.where(ey != 0.0, ey, 1.0), 0.0)
    index = jnp.arange(nchunk * chunk, dtype=jnp.int32)
    valid = index < m
    segs = tuple(c.reshape(nchunk, chunk) for c in (ax, ay, by, ex, ey, inv_ee, inv_ey, index, valid))
    npts = px.shape[0]
    init = (jnp.full((npts,), jnp.inf, dtype=px.dtype), jnp.zeros((npts,), jnp.int32),
            jnp.zeros((npts,), jnp.int32))

    def body(carry, seg):
        best, k, count = carry
        sax, say, sby, sex, sey, sinv, sinvy, sidx, sval = (c[:, None] for c in seg)
        dx = px[None, :] - sax
        dy = py[None, :] - say
        tt = jnp.clip((dx * sex + dy * sey) * sinv, 0.0, 1.0)
        rx = dx - tt * sex
        ry = dy - tt * sey
        d2 = jnp.where(sval, rx * rx + ry * ry, jnp.inf)
        j = jnp.argmin(d2, axis=0)
        dmin = jnp.min(d2, axis=0)
        better = dmin < best
        best = jnp.where(better, dmin, best)
        k = jnp.where(better, seg[7][0] + j.astype(jnp.int32), k)
        if crossings:
            straddle = (say > py[None, :]) != (sby > py[None, :])
            xint = sax + ((py[None, :] - say) * sinvy) * sex
            hit = straddle & (px[None, :] < xint) & sval
            count = count + jnp.sum(hit, axis=0, dtype=jnp.int32)
        return (best, k, count), None

    (best, k, count), _ = jax.lax.scan(body, init, segs)
    return best, k, count


def _segment_point(px, py, ax, ay, bx, by):
    """Parameter and coordinates of the point of segment ``a b`` nearest to ``p`` (elementwise)."""
    ex, ey = bx - ax, by - ay
    ee = ex * ex + ey * ey
    t = jnp.clip(((px - ax) * ex + (py - ay) * ey) / jnp.where(ee > 0.0, ee, 1.0), 0.0, 1.0)
    t = jnp.where(ee > 0.0, t, 0.0)
    return t, ax + t * ex, ay + t * ey


def polygon_distance(px, py, poly, chunk: int = 16):
    """Exact signed distance (negative inside), normal and nearest point of flat points to a closed polygon."""
    a = poly
    b = jnp.roll(poly, -1, axis=1)
    d2, k, count = nearest_segment(px, py, a, b, chunk, crossings=True)
    ax, ay, bx, by = a[0][k], a[1][k], b[0][k], b[1][k]
    _, qx, qy = _segment_point(px, py, ax, ay, bx, by)
    dist = jnp.sqrt(d2)
    sign = jnp.where(count % 2 == 1, -1.0, 1.0)
    area, _ = polygon_moments(poly)
    # outward normal of the nearest edge, for points on the polygon itself
    ex, ey = bx - ax, by - ay
    el = jnp.hypot(ex, ey)
    el = jnp.where(el > 0.0, el, 1.0)
    orient = -jnp.sign(area)
    ox, oy = -orient * ey / el, orient * ex / el
    safe = jnp.where(dist > _TINY, dist, 1.0)
    nx = jnp.where(dist > _TINY, sign * (px - qx) / safe, ox)
    ny = jnp.where(dist > _TINY, sign * (py - qy) / safe, oy)
    return sign * dist, (nx, ny), (qx, qy)


_FOOT_NEWTON = 3


def _foot(px, py, mid, angle, k):
    """Parameter ``t`` on midline segment ``k`` where ``p - r(t)`` is along the interpolated normal.

    ``r(t)`` runs along the chord and the tangent angle is interpolated
    linearly, so the normal at ``t = 1`` of one segment is the normal at
    ``t = 0`` of the next and every point has one continuous foot. (The
    nearest point of the polyline instead maps a whole fan on the convex side
    of each vertex to the vertex itself; the section velocity is then a rigid
    vertex motion in each fan, and its divergence errs by O(ds / h) per cell.)
    Newton iterations on ``(p - r(t)) . T(t) = 0`` from the chord projection.
    """
    ax, ay = mid[0][k], mid[1][k]
    ex, ey = mid[0][k + 1] - ax, mid[1][k + 1] - ay
    th0, dth = angle[k], angle[k + 1] - angle[k]
    dx, dy = px - ax, py - ay
    t = (dx * ex + dy * ey) / (ex * ex + ey * ey)
    for _ in range(_FOOT_NEWTON):
        th = th0 + t * dth
        c, s = jnp.cos(th), jnp.sin(th)
        rx, ry = dx - t * ex, dy - t * ey
        f = rx * c + ry * s
        fp = -(ex * c + ey * s) + dth * (ry * c - rx * s)
        t = t - f / fp
    return t


def section_velocity(px, py, mid, angle, vel, rate, chunk: int = 16):
    """``r_t(s*) + theta_t(s*) e_z x (p - r(s*))``, ``s*`` the foot of ``p`` on the midline (:func:`_foot`).

    The nearest segment of the polyline gives the first guess; a foot beyond
    either end moves to the neighbouring segment. Positions follow the chord,
    angles and velocities are interpolated linearly, and the ends of the
    midline clamp (rigid motion of the end sections beyond the tips).
    """
    nseg = mid.shape[1] - 1
    _, k, _ = nearest_segment(px, py, mid[:, :-1], mid[:, 1:], chunk)
    t = _foot(px, py, mid, angle, k)
    k = jnp.clip(k + jnp.where(t < 0.0, -1, jnp.where(t > 1.0, 1, 0)), 0, nseg - 1)
    t = jnp.clip(_foot(px, py, mid, angle, k), 0.0, 1.0)
    rx = mid[0][k] + t * (mid[0][k + 1] - mid[0][k])
    ry = mid[1][k] + t * (mid[1][k + 1] - mid[1][k])
    vx = vel[0][k] + t * (vel[0][k + 1] - vel[0][k])
    vy = vel[1][k] + t * (vel[1][k + 1] - vel[1][k])
    w = rate[k] + t * (rate[k + 1] - rate[k])
    return vx - w * (py - ry), vy + w * (px - rx)


# --------------------------------------------------------------------------- grid data

def _embed(win, shape, start, fill):
    """Window values at stored indices ``start + k`` (periodic wrap), ``fill`` elsewhere; gathers only."""
    full = jnp.pad(win, [(0, n - w) for n, w in zip(shape, win.shape)], constant_values=fill)
    for axis in range(len(shape)):
        full = jnp.roll(full, start[axis], axis=axis)
    return full


def make_measure(grid: Grid, swimmer: Swimmer2D, eps: float, margin_cells: int = 8,
                 chunk: int = 16, extension: str = "rigid", times=None):
    """``measure(xc, alpha, t, rate=None) -> Sample`` on the faces and centres of ``grid`` (``t`` the gait state,
    ``rate`` its rate: :func:`kinematics`; ``times`` then lists gait states).

    The data are computed in a square window of ``2 (R + eps + margin) / h``
    cells around ``x_c`` (``R`` the largest centroid distance of the outline
    over ``times``, default two periods' worth of samples in ``[0, 2]``), or the
    whole grid if that is smaller. ``measure.window`` is the window shape and
    ``measure.reach`` the distance from ``x_c`` that it covers with the margin
    kept; ``Sample.extent`` must stay below it.
    """
    if grid.ndim != 2:
        raise NotImplementedError("the swimmer geometry is 2D")
    if extension not in ("rigid", "surface"):
        raise ValueError(f"unknown extension {extension!r}")
    h = grid.h
    if times is None:
        times = np.linspace(0.0, 2.0, 65)
    radius = swimmer_radius(swimmer, times)
    half = radius + eps + margin_cells * h
    window = tuple(min(n, 2 * int(math.ceil(half / h)) + 2) for n in grid.shape)
    reach = min(0.5 * w * h for w in window) - eps - margin_cells * h
    sets = [tuple(0.0 if e == d else 0.5 for e in range(2)) for d in range(2)] + [(0.5, 0.5)]
    size = window[0] * window[1]

    def start_index(xc):
        out = []
        for e in range(2):
            i0 = jnp.floor(xc[e] / h + grid.ghost[e] - 0.5 * window[e]).astype(jnp.int32)
            if not grid.periodic[e]:
                i0 = jnp.clip(i0, 0, grid.shape[e] - window[e])
            out.append(i0)
        return out

    def measure(xc, alpha, t, rate=None) -> Sample:
        lab = placed(swimmer, xc, alpha, t, rate)
        poly = lab.outline
        start = start_index(xc)
        pts = []
        for off in sets:
            axes = [(start[e] + jnp.arange(window[e]) - grid.ghost[e] + off[e]) * h for e in range(2)]
            gx, gy = jnp.meshgrid(axes[0], axes[1], indexing="ij")
            pts.append((gx.ravel(), gy.ravel()))
        px = jnp.concatenate([p[0] for p in pts])
        py = jnp.concatenate([p[1] for p in pts])
        dist, (nx, ny), (qx, qy) = polygon_distance(px, py, poly, chunk)
        faces = slice(0, 2 * size)          # the velocity is needed on the faces only
        fx, fy = px[faces], py[faces]
        if extension == "surface":
            outside = dist[faces] > 0.0
            fx, fy = jnp.where(outside, qx[faces], fx), jnp.where(outside, qy[faces], fy)
        ux, uy = section_velocity(fx, fy, lab.midline, lab.angle, lab.velocity, lab.rate, chunk)

        def grid_field(flat, k, fill):
            return _embed(flat[k * size:(k + 1) * size].reshape(window), grid.shape, start, fill)

        dists = tuple(grid_field(dist, d, FAR) for d in range(2))
        normals = tuple((grid_field(nx, d, 0.0), grid_field(ny, d, 0.0)) for d in range(2))
        vels = (grid_field(ux, 0, 0.0), grid_field(uy, 1, 0.0))
        dist_c = grid_field(dist, 2, FAR)
        centre = jnp.stack([jnp.asarray(xc[0]), jnp.asarray(xc[1])])[:, None]
        extent = jnp.max(jnp.hypot(*(poly - centre)))
        return Sample(dists, normals, vels, dist_c, extent)

    measure.window = window
    measure.reach = reach
    measure.radius = radius
    return measure


# --------------------------------------------------------------------------- window measure

class WindowSample(NamedTuple):
    """Body data on the window: per direction ``d`` on the ``d``-faces, and at the cell centres."""

    dist: tuple            # signed distance, d > 0 in the fluid
    normal: tuple          # per direction, the normal components
    velocity: tuple        # the d-component of u_def on the d-faces
    dist_c: jax.Array      # signed distance at the cell centres
    extent: jax.Array      # largest distance of the outline from x_c
    start: tuple           # stored index of the window's first cell, per direction
    faces: tuple           # per direction d, the coordinates (x, y) of the window's d-faces


def make_window_measure(grid: Grid, swimmer: Swimmer2D, eps: float, margin_cells: int = 8,
                        chunk: int = 16):
    """``measure(xc, alpha, t) -> WindowSample``: :func:`make_measure` on its window
    (its default ``extension="rigid"`` and ``times``).

    ``measure.window``, ``measure.reach`` and ``measure.radius`` are as there.
    """
    if grid.ndim != 2:
        raise NotImplementedError("the swimmer geometry is 2D")
    h = grid.h
    radius = swimmer_radius(swimmer, np.linspace(0.0, 2.0, 65))
    half = radius + eps + margin_cells * h
    window = tuple(min(n, 2 * int(math.ceil(half / h)) + 2) for n in grid.shape)
    reach = min(0.5 * w * h for w in window) - eps - margin_cells * h
    sets = [tuple(0.0 if e == d else 0.5 for e in range(2)) for d in range(2)] + [(0.5, 0.5)]
    size = window[0] * window[1]

    def start_index(xc):
        out = []
        for e in range(2):
            i0 = jnp.floor(xc[e] / h + grid.ghost[e] - 0.5 * window[e]).astype(jnp.int32)
            if not grid.periodic[e]:
                i0 = jnp.clip(i0, 0, grid.shape[e] - window[e])
            out.append(i0)
        return out

    def measure(xc, alpha, t) -> WindowSample:
        lab = placed(swimmer, xc, alpha, t)
        poly = lab.outline
        start = start_index(xc)
        pts = []
        for off in sets:
            axes = [(start[e] + jnp.arange(window[e]) - grid.ghost[e] + off[e]) * h for e in range(2)]
            gx, gy = jnp.meshgrid(axes[0], axes[1], indexing="ij")
            pts.append((gx.ravel(), gy.ravel()))
        px = jnp.concatenate([p[0] for p in pts])
        py = jnp.concatenate([p[1] for p in pts])
        dist, (nx, ny), _ = polygon_distance(px, py, poly, chunk)
        faces = slice(0, 2 * size)
        fx, fy = px[faces], py[faces]
        ux, uy = section_velocity(fx, fy, lab.midline, lab.angle, lab.velocity, lab.rate, chunk)

        def win(flat, k):
            return flat[k * size:(k + 1) * size].reshape(window)

        dists = tuple(win(dist, d) for d in range(2))
        normals = tuple((win(nx, d), win(ny, d)) for d in range(2))
        vels = (win(ux, 0), win(uy, 1))
        dist_c = win(dist, 2)
        centre = jnp.stack([jnp.asarray(xc[0]), jnp.asarray(xc[1])])[:, None]
        extent = jnp.max(jnp.hypot(*(poly - centre)))
        coords = tuple((pts[d][0].reshape(window), pts[d][1].reshape(window)) for d in range(2))
        return WindowSample(dists, normals, vels, dist_c, extent, tuple(start), coords)

    measure.window = window
    measure.reach = reach
    measure.radius = radius
    return measure


def _rows(start, w: int, n: int):
    return (start + jnp.arange(w, dtype=jnp.int32)) % n


def take(a, start, window):
    """The window of the whole-grid field ``a`` (periodic wrap), by two gathers."""
    out = a
    for axis, (s, w) in enumerate(zip(start, window)):
        out = jnp.take(out, _rows(s, w, a.shape[axis]), axis=axis)
    return out


def _placed(shape, win, start):
    """``(gathered, inside)``: ``win`` gathered onto the whole grid and the mask of the window cells."""
    inside = None
    gathered = win
    for axis, (s, w) in enumerate(zip(start, win.shape)):
        n = shape[axis]
        local = (jnp.arange(n, dtype=jnp.int32) - s) % n
        ok = local < w
        gathered = jnp.take(gathered, jnp.where(ok, local, 0), axis=axis)
        mask = ok.reshape(tuple(-1 if e == axis else 1 for e in range(len(shape))))
        inside = mask if inside is None else inside & mask
    return gathered, inside


def put(a, win, start):
    """The whole-grid field ``a`` with its window replaced by ``win`` (a gather and a select).

    Placement as ``make_measure``'s embedding: window cell ``k`` at stored
    index ``(start + k) mod n``.
    """
    gathered, inside = _placed(a.shape, win, start)
    return jnp.where(inside, gathered, a)


def embed(shape, win, start, fill):
    """The window ``win`` in a whole-grid field that is ``fill`` elsewhere (``make_measure``'s embedding)."""
    gathered, inside = _placed(tuple(shape), win, start)
    return jnp.where(inside, gathered, jnp.asarray(fill, dtype=win.dtype))


# --------------------------------------------------------------------------- band measure

def _outline_stats(swimmer: Swimmer2D, times) -> tuple:
    """Largest area and perimeter of the outline over the sample times (setup)."""
    dtype = jnp.asarray(swimmer.s).dtype

    @jax.jit
    def stats(t):
        frame = body_frame(swimmer, t)
        v = frame.outline
        e = jnp.roll(v, -1, axis=1) - v
        return jnp.abs(frame.area), jnp.sum(jnp.hypot(e[0], e[1]))

    out = [stats(jnp.asarray(float(t), dtype=dtype)) for t in times]
    return max(float(a) for a, _ in out), max(float(p) for _, p in out)


def make_measure_band(grid: Grid, swimmer: Swimmer2D, eps: float, tile: int = 4, margin_cells: float = 2.0,
                      safety: float = 1.35, chunk: int = 16):
    """``measure(xc, alpha, t) -> Sample`` on a bounded ``grid``, evaluated on the tiles near the body.

    ``xc`` is the body centre in the grid's coordinates. The capacity (tiles) is ``safety`` times the
    tiles that the body and its band of ``eps + margin + tile half diagonal`` can cover (largest
    outline area and perimeter over 65 samples of two periods).
    ``measure.capacity``, ``measure.tiles`` and ``measure.points`` describe the work.
    """
    if grid.ndim != 2:
        raise NotImplementedError("the swimmer geometry is 2D")
    if any(grid.periodic):
        raise NotImplementedError("the band measure is written for bounded patches")
    h, T = grid.h, int(tile)
    shape = grid.shape
    nt = tuple(-(-n // T) for n in shape)
    ntiles = nt[0] * nt[1]
    reach = eps + margin_cells * h + 0.5 * T * h * math.sqrt(2.0)
    area, perimeter = _outline_stats(swimmer, np.linspace(0.0, 2.0, 65))
    capacity = int(math.ceil(safety * (area + perimeter * reach + math.pi * reach * reach) / (T * h) ** 2)) + 16
    K = int(min(capacity, ntiles))
    sets = [(0.0, 0.5), (0.5, 0.0), (0.5, 0.5)]
    # static tables: tile centres, each grid point's tile and place in it
    ti, tj = np.meshgrid(np.arange(nt[0]), np.arange(nt[1]), indexing="ij")
    centre_x = jnp.asarray(((ti.ravel() * T + 0.5 * T) - grid.ghost[0]) * h)
    centre_y = jnp.asarray(((tj.ravel() * T + 0.5 * T) - grid.ghost[1]) * h)
    gi, gj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    tile_id = jnp.asarray((gi // T) * nt[1] + (gj // T), dtype=jnp.int32)
    local_id = jnp.asarray((gi % T) * T + (gj % T), dtype=jnp.int32)
    la, lb = np.meshgrid(np.arange(T), np.arange(T), indexing="ij")
    la, lb = jnp.asarray(la.ravel(), dtype=jnp.int32), jnp.asarray(lb.ravel(), dtype=jnp.int32)
    per_tile = T * T
    n_sel = K * per_tile

    def measure(xc, alpha, t) -> Sample:
        lab = placed(swimmer, xc, alpha, t)
        poly = lab.outline
        d_tile, _, _ = polygon_distance(centre_x, centre_y, poly, chunk)
        order = jnp.argsort(d_tile)
        rank = jnp.argsort(order).astype(jnp.int32)             # each tile's place in the sort
        chosen = order[:K].astype(jnp.int32)
        if K < ntiles:
            overflow = d_tile[order[K]] <= reach
        else:
            overflow = jnp.asarray(False)
        ix = ((chosen // nt[1])[:, None] * T + la[None, :]).ravel()
        iy = ((chosen % nt[1])[:, None] * T + lb[None, :]).ravel()
        px = jnp.concatenate([(ix - grid.ghost[0] + off[0]) * h for off in sets])
        py = jnp.concatenate([(iy - grid.ghost[1] + off[1]) * h for off in sets])
        dist, (nx, ny), _ = polygon_distance(px, py, poly, chunk)
        faces = slice(0, 2 * n_sel)
        fx, fy = px[faces], py[faces]
        ux, uy = section_velocity(fx, fy, lab.midline, lab.angle, lab.velocity, lab.rate, chunk)
        r = rank[tile_id]
        inside = r < K
        index = jnp.minimum(r, K - 1) * per_tile + local_id

        def grid_field(flat, k, fill):
            return jnp.where(inside, flat[k * n_sel:(k + 1) * n_sel][index], fill)

        dists = tuple(grid_field(dist, d, FAR) for d in range(2))
        normals = tuple((grid_field(nx, d, 0.0), grid_field(ny, d, 0.0)) for d in range(2))
        vels = (grid_field(ux, 0, 0.0), grid_field(uy, 1, 0.0))
        dist_c = grid_field(dist, 2, FAR)
        centre = jnp.stack([jnp.asarray(xc[0]), jnp.asarray(xc[1])])[:, None]
        extent = jnp.max(jnp.hypot(*(poly - centre)))
        return Sample(dists, normals, vels, dist_c, jnp.where(overflow, jnp.inf, extent))

    measure.capacity = K
    measure.tiles = ntiles
    measure.tile = T
    measure.points = 3 * n_sel + ntiles
    measure.window = (K, per_tile)
    measure.reach = reach
    return measure


# --------------------------------------------------------------------------- profiles

def arc_samples(width: Callable, length: float, spacing: float, fine: int = 400001) -> np.ndarray:
    """Midline points spaced by about ``spacing`` along the outline of the straight body (setup, numpy).

    ``width`` maps a numpy array of ``s`` to half widths. Uniform steps in
    ``s`` would resolve a rounded head poorly (``w ~ sqrt(s)``), so the points
    are uniform in the arc length of ``(s, w(s))``.
    """
    s = np.linspace(0.0, length, fine)
    w = np.asarray(width(s), dtype=np.float64)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(s), np.diff(w)))])
    n = max(3, int(math.ceil(arc[-1] / spacing)) + 1)
    return np.interp(np.linspace(0.0, arc[-1], n), arc, s)
