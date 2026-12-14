"""Deforming 3D swimmers: elliptic cross-sections swept along a planar midline (B9).

The body of Kern & Koumoutsakos (2006) and Kern (2007, thesis section 6.2 and
appendix C.1) is a midline ``r(s, t)`` in the x-y plane
of its frame, ``0 <= s <= L`` with the head at ``s = 0``, that carries rigid
elliptic cross-sections in the plane of the normal
``N = (-sin theta, cos theta, 0)`` and ``e_z``: half width ``w(s)`` along
``N``, half height ``h(s)`` along ``e_z``.

* **Profile.** :class:`KernProfile` (thesis eqs. 6.1, 6.2). The head is a
  point; the half height does not vanish at the tail (``h(L) = 0.0222 L``),
  so the tail ends in a vertical segment. :func:`straight_body_integrals`
  (high-order quadrature) and :func:`kern_slices` (Kern's disks of
  ``ds = 0.001 L``) give volume, centre of mass, yaw moment and surface area.
* **Midline.** Tangent angles ``theta_i`` on the uniform nodes
  ``s_i = i ds``; between nodes the angle is linear, so each segment is a
  circular arc and the midline is parametrized by arc length exactly
  (``|r_s| = 1``): the nodes are the exact integrals
  ``r_{i+1} - r_i = ds sinc(dtheta / 2) (cos, sin)(mean angle)``, summed in a
  fixed-order prefix sum (:func:`arc_nodes`). The angles come from a
  curvature (:func:`curvature_angle`, trapezoidal, ``theta(0) = 0``) or are
  given directly. Velocities are the exact time derivatives of this
  construction (``jax.jvp`` in ``t``).
* **Recoil (thesis appendix C.1).** :func:`body_frame` translates the
  midline so that the centre of mass of the slice model (mass ``pi w h`` per
  length, own yaw moment ``pi w^3 h / 4`` per length, trapezoidal weights on
  the nodes) is the origin, and rotates it by ``-psi(t)``,
  ``psi = int_0^t H / I``, ``H`` the yaw angular momentum of the deformation
  about the centre of mass and ``I`` the yaw moment of inertia. ``psi`` is a
  Gauss-Legendre quadrature whose derivative is *defined* as ``H / I``
  (:func:`make_heading`, custom JVP), so the linear and the yaw angular
  momentum of the frame velocities vanish to round-off at every time.
* **Signed distance** (:func:`swept_distance`) to the surface
  ``X(s, phi) = r(s) + w(s) cos(phi) N(s) + h(s) sin(phi) e_z``, the union of
  the section curves ``E(s)``. The foot ``s*`` of a point on the midline is
  found as in 2D (nearest segment, then Newton along the interpolated normal);
  the point is inside when ``0 < s* < L``, it lies in the plane of the
  section through ``s*`` (``|delta| <= ds``: a foot clamped to a segment end
  far behind the tail tip is not a foot) and inside the ellipse of
  that section. The distance is ``min_s dist(p, E(s))`` over a
  bracket around ``s*`` that contains the minimizer (``|s - s*|`` is at most
  ``dist / (1 - kappa |eta|)``): each term is an exact point-ellipse distance
  in the section plane (:func:`ellipse_distance`, Eberly's bisection)
  combined with the offset along the tangent; the bracket is sampled and the
  best sample refined by golden section. The head tip (``w = h = 0``) and the
  tail segment (``w = 0``) are the degenerate sections of the same formula.
* **Deformation velocity**, as the 2D section model (:mod:`fluidcraft.ref.swimmer2d`):
  ``u_def = r_t(s*) + theta_t(s*) e_z x (x - r(s*))`` with zero vertical
  component, the material velocity of the section through the foot; outside
  the body it extends the nearest section rigidly. Bending a section model
  compresses the inner side: ``div u_def = -eta kappa_t / (1 - eta kappa)``.

Everything on the dynamics path is a pure function of ``(x_c, yaw, t)`` with
static shapes, gathers only, and reductions in a fixed order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import ops
from .bdim import FAR, Sample
from .ops import cumulative_trapezoid, prefix_sum
from .swimmer2d import nearest_segment
from .grid import Grid

_TINY = 1.0e-12          # below this distance from the surface the section normal is used
_BISECT = 100            # bisection steps of the point-ellipse root (double precision)
_FOOT_NEWTON = 4         # Newton steps of the foot on one arc segment
_GOLD = 0.5 * (math.sqrt(5.0) - 1.0)


# --------------------------------------------------------------------------- profile

def _root(v, xp=jnp):
    """``sqrt(max(v, 0))`` with a zero derivative where ``v <= 0`` (the plain form has ``inf * 0 = NaN`` there,
    which reaches every tangent through the clamped foot of the points beyond the tips). Same values."""
    r = xp.maximum(v, 0.0)
    pos = r > 0.0
    return xp.where(pos, xp.sqrt(xp.where(pos, r, 1.0)), 0.0)


@dataclass(frozen=True)
class KernProfile:
    """Half width ``w(s)`` and half height ``h(s)`` of Kern (2007), eqs. 6.1 and 6.2.

    Lengths are in units of the body length ``length`` (default 1):
    ``w = sqrt(2 w_h s - s^2)`` up to ``s_b``, ``w_h - (w_h - w_t) ((s - s_b) /
    (s_t - s_b))^2`` up to ``s_t``, ``w_t (L - s) / (L - s_t)`` to the tail;
    ``h = b sqrt(1 - ((s - a) / a)^2)``. Both are zero outside ``[0, L]``.
    """

    length: float = 1.0
    w_h: float = 0.04
    s_b: float = 0.04
    s_t: float = 0.95
    w_t: float = 0.01
    a: float = 0.51
    b: float = 0.08

    def width(self, s, xp=jnp):
        big_l, wh, sb, st, wt = self.length, self.w_h, self.s_b, self.s_t, self.w_t
        head = _root(2.0 * wh * s - s * s, xp)
        q = (s - sb) / (st - sb)
        mid = wh - (wh - wt) * q * q
        tail = wt * (big_l - s) / (big_l - st)
        out = xp.where(s < sb, head, xp.where(s < st, mid, tail))
        return xp.where((s < 0.0) | (s > big_l), 0.0, out)

    def height(self, s, xp=jnp):
        q = (s - self.a) / self.a
        out = self.b * _root(1.0 - q * q, xp)
        return xp.where((s < 0.0) | (s > self.length), 0.0, out)

    def slopes(self, s):
        """``(w'(s), h'(s))`` for ``0 < s <= L`` (numpy; one-sided at the joints)."""
        s = np.asarray(s, dtype=np.float64)
        wh, sb, st, wt = self.w_h, self.s_b, self.s_t, self.w_t
        w = self.width(s, np)
        head = (wh - s) / np.where(w > 0.0, w, 1.0)
        mid = -2.0 * (wh - wt) * (s - sb) / (st - sb) ** 2
        tail = np.full_like(s, -wt / (self.length - st))
        dw = np.where(s < sb, head, np.where(s < st, mid, tail))
        q = (s - self.a) / self.a
        dh = -self.b * q / (self.a * np.sqrt(np.maximum(1.0 - q * q, 1e-300)))
        return dw, dh


def ellipse_perimeter(a, b, iters: int = 40):
    """Perimeter of the ellipse with half axes ``a`` and ``b`` (numpy), by the arithmetic-geometric mean.

    ``P = 2 pi (a^2 - sum_n 2^(n-1) c_n^2) / M(a, b)`` with ``a >= b``,
    ``c_0^2 = a^2 - b^2``, ``c_{n+1} = (a_n - b_n) / 2``: this is ``4 a E(m)``,
    ``E`` the complete elliptic integral of the second kind, ``m = 1 - b^2 / a^2``.
    A segment (``b = 0``) has ``P = 4 a``.
    """
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    big, small = np.maximum(a, b), np.minimum(a, b)
    an, bn = big.copy(), small.copy()
    total = 0.5 * (big * big - small * small)
    weight = 0.5
    for _ in range(iters):
        cn = 0.5 * (an - bn)
        an, bn = 0.5 * (an + bn), np.sqrt(an * bn)
        weight *= 2.0
        total = total + weight * cn * cn
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 2.0 * np.pi * (big * big - total) / an
    return np.where(small > 0.0, p, 4.0 * big)


def _composite_nodes(profile: KernProfile, nodes: int):
    """Gauss-Legendre nodes and weights on ``[0, s_b]`` (``s = s_b u^2``), ``[s_b, s_t]``, ``[s_t, L]``.

    The substitution on the head removes the square-root behaviour of ``w`` and
    ``h`` at ``s = 0``; the joints of the three-piece width are piece ends.
    """
    x, w = np.polynomial.legendre.leggauss(nodes)
    u, wu = 0.5 * (x + 1.0), 0.5 * w
    sb, st, big_l = profile.s_b, profile.s_t, profile.length
    s_head, w_head = sb * u * u, 2.0 * sb * u * wu
    s_mid, w_mid = sb + (st - sb) * u, (st - sb) * wu
    s_tail, w_tail = st + (big_l - st) * u, (big_l - st) * wu
    return np.concatenate([s_head, s_mid, s_tail]), np.concatenate([w_head, w_mid, w_tail])


def _section_moments(profile: KernProfile, s):
    w, h = profile.width(s, np), profile.height(s, np)
    area = np.pi * w * h
    return w, h, area, 0.25 * area * w * w           # own yaw moment pi w^3 h / 4


def _lateral_area_density(profile: KernProfile, s, phi_points: int):
    """``int_0^2pi |X_s x X_phi| dphi`` of the straight body (periodic trapezoid in ``phi``)."""
    w, h = profile.width(s, np), profile.height(s, np)
    dw, dh = profile.slopes(s)
    phi = 2.0 * np.pi * np.arange(phi_points) / phi_points
    c, sn = np.cos(phi)[None, :], np.sin(phi)[None, :]
    w, h, dw, dh = (v[:, None] for v in (w, h, dw, dh))
    slope = dw * h * c * c + dh * w * sn * sn
    density = np.sqrt(slope * slope + (h * c) ** 2 + (w * sn) ** 2)
    return density.sum(axis=1) * (2.0 * np.pi / phi_points)


def straight_body_integrals(profile: KernProfile, nodes: int = 200, phi_points: int = 4096) -> dict:
    """Volume, centre of mass, yaw moments and surface areas of the straight body (numpy).

    ``area_perimeter = int P(w, h) ds`` (the sum of the slices' rims, the
    reading that gives Kern's ``S = 0.304``); ``area_exact`` is the lateral
    area of the surface, which also counts the slopes ``w'``, ``h'``.
    ``yaw_axis = int pi w h (s - x_c)^2 ds``, ``yaw_own = int pi w^3 h / 4 ds``.
    Density 1 (neutrally buoyant in a fluid of density 1).
    """
    s, q = _composite_nodes(profile, nodes)
    w, h, area, own = _section_moments(profile, s)
    volume = float(np.sum(q * area))
    centre = float(np.sum(q * area * s) / volume)
    yaw_axis = float(np.sum(q * area * (s - centre) ** 2))
    yaw_own = float(np.sum(q * own))
    perim = float(np.sum(q * ellipse_perimeter(w, h)))
    exact = float(np.sum(q * _lateral_area_density(profile, s, phi_points)))
    return {"volume": volume, "centre": centre, "yaw_axis": yaw_axis, "yaw_own": yaw_own,
            "yaw": yaw_axis + yaw_own, "area_perimeter": perim, "area_exact": exact,
            "nodes_per_piece": nodes, "phi_points": phi_points}


def kern_slices(profile: KernProfile, ds: float = 0.001) -> dict:
    """The same quantities from uniform elliptic disks of thickness ``ds`` centred at ``(i + 1/2) ds``."""
    n = int(round(profile.length / ds))
    s = (np.arange(n) + 0.5) * ds
    w, h, area, own = _section_moments(profile, s)
    volume = float(np.sum(area) * ds)
    centre = float(np.sum(area * s) * ds / volume)
    yaw_axis = float(np.sum(area * (s - centre) ** 2) * ds)
    yaw_own = float(np.sum(own) * ds)
    return {"volume": volume, "centre": centre, "yaw_axis": yaw_axis, "yaw_own": yaw_own,
            "yaw": yaw_axis + yaw_own, "area_perimeter": float(np.sum(ellipse_perimeter(w, h)) * ds),
            "ds": ds}


# --------------------------------------------------------------------------- midline

def arc_nodes(theta, ds: float):
    """Node positions (2, N) of the arc spline with node angles ``theta``, spacing ``ds``, head at the origin.

    Within a segment the angle is linear, so ``r_{i+1} - r_i = ds
    sinc(dtheta / 2) (cos, sin)((theta_i + theta_{i+1}) / 2)`` exactly and
    ``|r_s| = 1`` everywhere.
    """
    dth = theta[..., 1:] - theta[..., :-1]
    mean = 0.5 * (theta[..., 1:] + theta[..., :-1])
    chord = ds * jnp.sinc(dth / (2.0 * jnp.pi))
    inc = jnp.stack([chord * jnp.cos(mean), chord * jnp.sin(mean)])
    lead = jnp.zeros(inc.shape[:-1] + (1,), dtype=inc.dtype)
    return jnp.concatenate([lead, prefix_sum(inc)], axis=-1)


def _arc(r0x, r0y, th0, kap, sig):
    """Position and angle at arc length ``sig`` from a node at ``(r0x, r0y)`` with angle ``th0``, curvature ``kap``."""
    half = 0.5 * kap * sig
    chord = sig * jnp.sinc(half / jnp.pi)
    mean = th0 + half
    return r0x + chord * jnp.cos(mean), r0y + chord * jnp.sin(mean), th0 + kap * sig


def curvature_angle(kappa: Callable) -> Callable:
    """Node angles ``theta = int_0^s kappa ds`` (trapezoidal, fixed order), ``theta(0) = 0``."""

    def angle(s, t):
        return cumulative_trapezoid(kappa(s, t), s)

    return angle


def cosine_ramp(x):
    """``(1 - cos(pi x)) / 2`` on [0, 1], 0 before and 1 after (Dorschner et al. 2017, eq. 26): C1."""
    c = jnp.clip(x, 0.0, 1.0)
    return 0.5 * (1.0 - jnp.cos(jnp.pi * c))


TANH_RAMP_END = 7.0      # tanh(7 pi) rounds to 1 in double precision


def tanh_ramp(x):
    """``tanh(pi x)`` (Bergmann & Iollo 2016), exactly 1 from ``x = 7`` on, 0 before ``x = 0``."""
    c = jnp.clip(x, 0.0, TANH_RAMP_END)
    return jnp.where(x >= TANH_RAMP_END, 1.0, jnp.tanh(jnp.pi * c))


# --------------------------------------------------------------------------- swimmer and recoil

def make_heading(omega: Callable, ramp_end: float, period: float, nodes: int = 16,
                 per_period: int = 4) -> Callable:
    """``psi(t) = int_0^t omega`` with ``d psi / dt`` defined as ``omega(t)`` (custom JVP).

    ``omega`` must be periodic in ``t`` with ``period`` from ``ramp_end`` on.
    The integral is a Gauss-Legendre rule of ``nodes`` points on pieces of
    ``period / per_period`` (scaled to the partial interval): the ramp
    ``[0, min(t, ramp_end)]``, whole periods (their integral computed once),
    and the partial period. Its derivative is ``omega(t)`` exactly, so the
    frame's angular momentum vanishes to round-off; the angle itself carries the
    quadrature error, which is far below anything the grid resolves.
    """
    x, w = np.polynomial.legendre.leggauss(nodes)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    n_ramp = max(1, int(math.ceil(ramp_end / period - 1e-12))) * per_period

    def rule(pieces):
        j = np.arange(pieces)[:, None]
        return ((j + x[None, :]) / pieces).ravel(), np.broadcast_to(w[None, :] / pieces,
                                                                     (pieces, nodes)).ravel()

    ramp_u, ramp_w = rule(n_ramp)
    per_u, per_w = rule(per_period)
    omega_v = jax.vmap(omega)

    def integral(a, b, u, wq):
        tq = a + (b - a) * jnp.asarray(u)
        return (b - a) * ops.fixed_sum(jnp.asarray(wq) * omega_v(tq))

    full = float(jax.jit(lambda a: integral(a, a + period, per_u, per_w))(jnp.asarray(float(ramp_end))))

    def _psi(t):
        tr = jnp.clip(t, 0.0, ramp_end)
        ramp_part = integral(jnp.zeros_like(t), tr, ramp_u, ramp_w)
        tau = jnp.maximum(t - ramp_end, 0.0)
        k = jnp.floor(tau / period)
        frac = tau - k * period
        start = jnp.full_like(t, ramp_end)
        return ramp_part + k * full + integral(start, start + frac, per_u, per_w)

    @jax.custom_jvp
    def psi(t):
        return _psi(t)

    @psi.defjvp
    def _psi_jvp(primals, tangents):
        (t,), (dt,) = primals, tangents
        return _psi(t), omega(t) * dt

    return psi


class Frame3D(NamedTuple):
    """Midline (2, N) and tangent angles (N,) in the horizontal plane of the body frame (or their rates)."""

    midline: jax.Array
    angle: jax.Array


RECOIL = ("full", "translation", "none")


@dataclass(frozen=True)
class Swimmer3D:
    """A swimmer of :class:`KernProfile` sections on ``nodes`` uniform midline nodes.

    ``angle(s, t)`` gives the node angles in any frame (the head may swing);
    ``recoil`` selects the frame of :func:`body_frame`: ``"full"`` (Kern's
    recoil correction), ``"translation"`` (centre of mass at the origin only)
    or ``"none"`` (head at the origin). The motion must be periodic with
    ``period`` after ``ramp_end`` (the start-up ramp), for :func:`make_heading`.
    """

    profile: KernProfile
    angle: Callable
    nodes: int = 1001
    period: float = 1.0
    ramp_end: float = 1.0
    recoil: str = "full"
    quad_nodes: int = 16
    quad_pieces: int = 4

    def __post_init__(self) -> None:
        if self.nodes < 3:
            raise ValueError("need at least 3 midline nodes")
        if self.recoil not in RECOIL:
            raise ValueError(f"recoil must be one of {RECOIL}, got {self.recoil!r}")
        s = np.linspace(0.0, self.profile.length, self.nodes)
        ds = self.profile.length / (self.nodes - 1)
        q = np.full(self.nodes, ds)
        q[0] = q[-1] = 0.5 * ds
        _, _, area, own = _section_moments(self.profile, s)
        object.__setattr__(self, "s", s)
        object.__setattr__(self, "ds", ds)
        object.__setattr__(self, "mass", area * q)          # trapezoidal slice masses
        object.__setattr__(self, "own", own * q)            # own yaw moments of the slices
        object.__setattr__(self, "width", self.profile.width(s, np))
        object.__setattr__(self, "height", self.profile.height(s, np))
        heading = None
        if self.recoil == "full":
            heading = make_heading(lambda t: yaw_rate(self, t), self.ramp_end, self.period,
                                   self.quad_nodes, self.quad_pieces)
        object.__setattr__(self, "heading", heading)


def raw_frame(sw: Swimmer3D, t) -> Frame3D:
    """Node positions and angles of the construction, head at the origin, before the recoil correction."""
    s = jnp.asarray(sw.s)
    theta = sw.angle(s, t)
    return Frame3D(arc_nodes(theta, sw.ds), theta)


def raw_kinematics(sw: Swimmer3D, t):
    """``(frame, rate)`` of :func:`raw_frame` (exact time derivative)."""
    t = jnp.asarray(t, dtype=jnp.asarray(sw.s).dtype)
    return jax.jvp(lambda tt: raw_frame(sw, tt), (t,), (jnp.ones_like(t),))


def mass_moments(sw: Swimmer3D, frame: Frame3D, rate: Frame3D):
    """Centre of mass, its velocity, the yaw angular momentum about it and the yaw moment of inertia.

    Slice model: masses ``pi w h q_i`` at the nodes, own yaw moments
    ``pi w^3 h q_i / 4`` rotating with the tangent angle (``q_i`` trapezoidal
    weights).
    """
    m, own = jnp.asarray(sw.mass), jnp.asarray(sw.own)
    total = ops.fixed_sum(m)
    rc = jnp.stack([ops.fixed_sum(m * frame.midline[0]), ops.fixed_sum(m * frame.midline[1])]) / total
    vc = jnp.stack([ops.fixed_sum(m * rate.midline[0]), ops.fixed_sum(m * rate.midline[1])]) / total
    rx, ry = frame.midline[0] - rc[0], frame.midline[1] - rc[1]
    vx, vy = rate.midline[0] - vc[0], rate.midline[1] - vc[1]
    angular = ops.fixed_sum(m * (rx * vy - ry * vx)) + ops.fixed_sum(own * rate.angle)
    inertia = ops.fixed_sum(m * (rx * rx + ry * ry)) + ops.fixed_sum(own)
    return rc, vc, angular, inertia


def yaw_rate(sw: Swimmer3D, t):
    """``H / I`` of the uncorrected deformation: the rotation rate the recoil correction removes."""
    frame, rate = raw_kinematics(sw, t)
    _, _, angular, inertia = mass_moments(sw, frame, rate)
    return angular / inertia


def _rotate(v, c, s):
    return jnp.stack([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def body_frame(sw: Swimmer3D, t) -> Frame3D:
    """The recoil-corrected midline (Kern 2007, appendix C.1) at time ``t``."""
    t = jnp.asarray(t, dtype=jnp.asarray(sw.s).dtype)
    raw = raw_frame(sw, t)
    if sw.recoil == "none":
        return raw
    m = jnp.asarray(sw.mass)
    total = ops.fixed_sum(m)
    rc = jnp.stack([ops.fixed_sum(m * raw.midline[0]), ops.fixed_sum(m * raw.midline[1])]) / total
    centred = raw.midline - rc[:, None]
    if sw.recoil == "translation":
        return Frame3D(centred, raw.angle)
    psi = sw.heading(t)
    return Frame3D(_rotate(centred, jnp.cos(psi), -jnp.sin(psi)), raw.angle - psi)


def kinematics(sw: Swimmer3D, t, rate=None):
    """``(frame, rate)``: :func:`body_frame` at ``t`` and its time derivative.

    ``t`` and ``rate`` as :func:`fluidcraft.ref.swimmer2d.kinematics`: a gait state and its rate (default 1). A gait
    driven from outside needs ``recoil`` ``"translation"`` or ``"none"``: Kern's heading of ``"full"`` is integrated
    over the time of a fixed periodic gait; the coupled step's momentum-free correction removes the frame's rotation
    either way."""
    if rate is not None and sw.recoil == "full":
        raise ValueError("a gait driven from outside needs recoil 'translation' or 'none' (the 'full' heading is "
                         "integrated over time for a fixed gait)")
    t = jnp.asarray(t, dtype=jnp.asarray(sw.s).dtype)
    tangent = jnp.ones_like(t) if rate is None else jnp.asarray(rate, dtype=t.dtype)
    return jax.jvp(lambda tt: body_frame(sw, tt), (t,), (tangent,))


def frame_momentum(sw: Swimmer3D, t) -> dict:
    """Linear momentum, centre of mass and yaw angular momentum (about the origin) of :func:`kinematics`.

    With ``recoil="full"`` all of them vanish to round-off. ``scale_p`` and
    ``scale_h`` (mass times the largest node speed, and that times the largest
    node radius) are the natural magnitudes to compare them with.
    """
    frame, rate = kinematics(sw, t)
    m, own = jnp.asarray(sw.mass), jnp.asarray(sw.own)
    p = jnp.stack([ops.fixed_sum(m * rate.midline[0]), ops.fixed_sum(m * rate.midline[1])])
    rc = jnp.stack([ops.fixed_sum(m * frame.midline[0]), ops.fixed_sum(m * frame.midline[1])]) / ops.fixed_sum(m)
    angular = (ops.fixed_sum(m * (frame.midline[0] * rate.midline[1] - frame.midline[1] * rate.midline[0]))
               + ops.fixed_sum(own * rate.angle))
    speed = jnp.max(jnp.hypot(rate.midline[0], rate.midline[1]))
    radius = jnp.max(jnp.hypot(frame.midline[0], frame.midline[1]))
    total = ops.fixed_sum(m)
    inertia = ops.fixed_sum(m * (frame.midline[0] ** 2 + frame.midline[1] ** 2)) + ops.fixed_sum(own)
    return {"momentum": p, "centre": rc, "angular": angular, "mass": total, "inertia": inertia,
            "scale_p": total * speed, "scale_h": total * speed * radius}


class Placed3D(NamedTuple):
    """A swimmer in the lab frame (deformation velocities without the frame's own motion)."""

    midline: jax.Array     # (2, N) horizontal positions of the nodes
    z: jax.Array           # height of the midline plane
    angle: jax.Array       # (N,) tangent angles in the lab frame
    velocity: jax.Array    # (2, N) deformation velocity of the nodes
    rate: jax.Array        # (N,) rate of the tangent angles


def placed(sw: Swimmer3D, xc, yaw, t, rate=None) -> Placed3D:
    """The swimmer with its body frame at ``xc = (x, y, z)``, rotated by ``yaw`` about ``e_z`` (``t``, ``rate``:
    :func:`kinematics`)."""
    frame, rate = kinematics(sw, t, rate)
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    centre = jnp.stack([jnp.asarray(xc[0]), jnp.asarray(xc[1])])[:, None]
    return Placed3D(centre + _rotate(frame.midline, c, s), jnp.asarray(xc[2]), frame.angle + yaw,
                    _rotate(rate.midline, c, s), rate.angle)


def swimmer_extent(sw: Swimmer3D, times) -> tuple[float, float]:
    """Largest horizontal distance of the body from the frame origin over ``times``, and the half height."""
    w = jnp.asarray(sw.width)

    @jax.jit
    def radius(t):
        r = body_frame(sw, t).midline
        return jnp.max(jnp.hypot(r[0], r[1]) + w)

    dtype = jnp.asarray(sw.s).dtype
    reach = max(float(radius(jnp.asarray(t, dtype=dtype))) for t in times)
    return reach, float(np.max(sw.height))


# --------------------------------------------------------------------------- point-ellipse distance

def _sign(x):
    return jnp.where(x < 0.0, -1.0, 1.0)


def _implicit_root(root, n0, r0, z1):
    """The bisected root ``s`` of ``G(s) = (n0 / (s + r0))^2 + (z1 / (s + 1))^2 - 1`` with the derivative of the
    root itself, ``ds = -dG / G'(s)`` (the implicit function theorem), and the same value.

    Bisection's own derivative is that of its bracket (the end points chosen by the comparisons), not that of
    the root it converges to. The value is returned unchanged (``s0 + (c - c)`` with ``c`` the Newton correction
    from the stopped ``s0``), so the forward arithmetic is that of the bisection.
    """
    s0 = jax.lax.stop_gradient(root)
    a0, a1 = s0 + r0, s0 + 1.0
    a0s, a1s = jnp.where(a0 != 0.0, a0, 1.0), jnp.where(a1 != 0.0, a1, 1.0)
    g = (n0 / a0s) ** 2 + (z1 / a1s) ** 2 - 1.0
    dg = -2.0 * n0 * n0 / (a0s ** 3) - 2.0 * z1 * z1 / (a1s ** 3)
    dgs = jnp.where(dg != 0.0, dg, -1.0)
    corr = s0 - g / dgs
    return s0 + (corr - jax.lax.stop_gradient(corr))


def ellipse_distance(u, v, a, b, iters: int = _BISECT):
    """Distance from ``(u, v)`` to the ellipse ``(a cos t, b sin t)`` and its nearest point (elementwise).

    Eberly (2013), "Distance from a point to an ellipse, an ellipsoid, or a
    hyperellipsoid" (Geometric Tools): reflect into the first quadrant, order
    the half axes ``e0 >= e1``, and bisect the root ``s`` of
    ``(r0 z0 / (s + r0))^2 + (z1 / (s + 1))^2 = 1``, ``r0 = (e0 / e1)^2``,
    ``z = y / e``; points on an axis have closed forms. ``iters`` fixed
    bisection steps (no data-dependent exit). ``a = 0`` is the segment
    ``|v| <= b`` (the tail end), ``a = b = 0`` the point (the head tip).
    Returns ``(distance, (u_q, v_q))``.
    """
    u, v = jnp.asarray(u), jnp.asarray(v)
    a, b = jnp.asarray(a, dtype=u.dtype), jnp.asarray(b, dtype=u.dtype)
    yu, yv = jnp.abs(u), jnp.abs(v)
    swap = a < b
    e0, e1 = jnp.where(swap, b, a), jnp.where(swap, a, b)
    y0, y1 = jnp.where(swap, yv, yu), jnp.where(swap, yu, yv)
    pos = e1 > 0.0
    e0s, e1s = jnp.where(pos, e0, 1.0), jnp.where(pos, e1, 1.0)
    # closer to the e0 axis than the bisection can resolve: on the axis (changes the distance < 1e-24 e1)
    y1 = jnp.where(y1 < 1e-24 * e1s, 0.0, y1)
    z0, z1 = y0 / e0s, y1 / e1s
    g = z0 * z0 + z1 * z1 - 1.0
    r0 = (e0s / e1s) ** 2
    n0 = r0 * z0
    lo = z1 - 1.0
    hi = jnp.where(g < 0.0, 0.0, jnp.hypot(n0, z1) - 1.0)

    def bisect(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        ratio0 = n0 / (mid + r0)
        ratio1 = z1 / jnp.where(mid + 1.0 != 0.0, mid + 1.0, 1.0)
        gm = ratio0 * ratio0 + ratio1 * ratio1 - 1.0
        return jnp.where(gm > 0.0, mid, lo), jnp.where(gm < 0.0, mid, hi)

    lo, hi = jax.lax.fori_loop(0, iters, bisect, (lo, hi))
    root = _implicit_root(0.5 * (lo + hi), n0, r0, z1)
    x0g = r0 * y0 / (root + r0)
    x1g = y1 / jnp.where(root + 1.0 > 0.0, root + 1.0, 1.0)
    # on the e0 axis (y1 = 0): inside the evolute the nearest point leaves the axis
    numer0, denom0 = e0 * y0, e0 * e0 - e1 * e1
    inner = numer0 < denom0
    xde0 = jnp.where(inner, numer0 / jnp.where(denom0 > 0.0, denom0, 1.0), 1.0)
    x0a = jnp.where(inner, e0 * xde0, e0)
    x1a = jnp.where(inner, e1 * jnp.sqrt(jnp.maximum(1.0 - xde0 * xde0, 0.0)), 0.0)
    on = g == 0.0
    x0 = jnp.where(y1 > 0.0, jnp.where(y0 > 0.0, jnp.where(on, y0, x0g), 0.0), x0a)
    x1 = jnp.where(y1 > 0.0, jnp.where(y0 > 0.0, jnp.where(on, y1, x1g), e1), x1a)
    # degenerate ellipse: the segment |x0| <= e0 (a point if e0 = 0)
    x0 = jnp.where(pos, x0, jnp.minimum(y0, e0))
    x1 = jnp.where(pos, x1, 0.0)
    dist = jnp.hypot(x0 - y0, x1 - y1)
    qu = jnp.where(swap, x1, x0) * _sign(u)
    qv = jnp.where(swap, x0, x1) * _sign(v)
    return dist, (qu, qv)


# --------------------------------------------------------------------------- signed distance

def _foot_arc(px, py, mid, angle, k, ds):
    """Arc length on segment ``k`` (from its first node) where ``p - r`` is along the normal.

    Newton on ``(p - r(sig)) . T(sig) = 0`` along the circular arc of the
    segment, from the projection on the chord.
    """
    r0x, r0y = mid[0][k], mid[1][k]
    th0 = angle[k]
    kap = (angle[k + 1] - th0) / ds
    ex, ey = mid[0][k + 1] - r0x, mid[1][k + 1] - r0y
    sig = ds * ((px - r0x) * ex + (py - r0y) * ey) / (ex * ex + ey * ey)
    for _ in range(_FOOT_NEWTON):
        rx, ry, th = _arc(r0x, r0y, th0, kap, sig)
        c, s = jnp.cos(th), jnp.sin(th)
        dx, dy = px - rx, py - ry
        f = dx * c + dy * s
        fp = -1.0 + kap * (dy * c - dx * s)
        fp = jnp.where(jnp.abs(fp) > 1e-12, fp, -1.0)
        sig = sig - f / fp
    return sig


def foot(px, py, lab: Placed3D, ds: float, chunk: int = 16):
    """Segment ``k`` and the arc length ``sig`` on it of the foot of each point on the midline.

    The nearest segment of the node polyline is the first guess; a foot beyond
    either end of it moves to the neighbouring segment. ``k ds + sig`` is the
    foot ``s*``; it is below 0 or above ``L`` only beyond the head or the tail.
    """
    nseg = lab.midline.shape[1] - 1
    _, k, _ = nearest_segment(px, py, lab.midline[:, :-1], lab.midline[:, 1:], chunk)
    sig = _foot_arc(px, py, lab.midline, lab.angle, k, ds)
    k = jnp.clip(k + jnp.where(sig < 0.0, -1, jnp.where(sig > ds, 1, 0)), 0, nseg - 1)
    sig = _foot_arc(px, py, lab.midline, lab.angle, k, ds)
    lo = jnp.where(k == 0, -jnp.inf, 0.0)
    hi = jnp.where(k == nseg - 1, jnp.inf, ds)
    return k, jnp.clip(sig, lo, hi)


class _Section(NamedTuple):
    dist: jax.Array        # distance from the point to the section curve E(s)
    delta: jax.Array       # offset along the tangent
    eta: jax.Array         # coordinates in the section plane
    zeta: jax.Array
    qe: jax.Array          # nearest point of the ellipse, in the section plane
    qz: jax.Array
    cos: jax.Array         # tangent (cos, sin) of the section
    sin: jax.Array
    w: jax.Array
    h: jax.Array


def _section(px, py, pz, lab: Placed3D, profile: KernProfile, s, ds: float, iters: int) -> _Section:
    """Distance from points to the section curve ``E(s)`` (``s`` per point, any shape that broadcasts)."""
    nseg = lab.midline.shape[1] - 1
    k = jnp.clip(jnp.floor(s / ds).astype(jnp.int32), 0, nseg - 1)
    sig = s - k * ds
    th0 = lab.angle[k]
    kap = (lab.angle[k + 1] - th0) / ds
    rx, ry, th = _arc(lab.midline[0][k], lab.midline[1][k], th0, kap, sig)
    c, sn = jnp.cos(th), jnp.sin(th)
    dx, dy = px - rx, py - ry
    delta = dx * c + dy * sn
    eta = dy * c - dx * sn
    zeta = pz - lab.z
    w, h = profile.width(s), profile.height(s)
    e, (qe, qz) = ellipse_distance(eta, zeta, w, h, iters)
    return _Section(jnp.sqrt(delta * delta + e * e), delta, eta, zeta, qe, qz, c, sn, w, h)


def _golden(fun, a, b, iters: int):
    """Golden-section minimization of ``fun`` on ``[a, b]`` (elementwise), ``iters`` fixed steps."""
    c = b - _GOLD * (b - a)
    d = a + _GOLD * (b - a)
    fc, fd = fun(c), fun(d)

    def body(_, st):
        a, b, c, d, fc, fd = st
        left = fc < fd
        a2, b2 = jnp.where(left, a, c), jnp.where(left, d, b)
        xn = jnp.where(left, b2 - _GOLD * (b2 - a2), a2 + _GOLD * (b2 - a2))
        fn = fun(xn)
        return (a2, b2, jnp.where(left, xn, d), jnp.where(left, c, xn),
                jnp.where(left, fn, fd), jnp.where(left, fc, fn))

    a, b, c, d, fc, fd = jax.lax.fori_loop(0, iters, body, (a, b, c, d, fc, fd))
    left = fc < fd
    return jnp.where(left, c, d), jnp.where(left, fc, fd)


class SweptDistance(NamedTuple):
    dist: jax.Array        # signed distance, > 0 in the fluid
    normal: tuple          # gradient of the distance (nx, ny, nz)
    foot: jax.Array        # s* clamped to [0, L]
    nearest: jax.Array     # s of the nearest section curve
    foot_dist: jax.Array   # signed distance to the section curve through the foot only (diagnostic)
    velocity: tuple | None  # u_def at the points (ux, uy, uz), if asked for


def swept_distance(px, py, pz, lab: Placed3D, sw: Swimmer3D, samples: int = 24, golden: int = 20,
                   bracket: float = 3.0, chunk: int = 16, velocity: bool = False,
                   iters: int = _BISECT) -> SweptDistance:
    """Signed distance (``> 0`` in the fluid), normal and foot of flat point arrays.

    ``bracket`` times the distance to the section through the foot bounds
    ``|s - s*|`` for the nearest section; it must exceed ``1 / (1 - kappa
    |eta|)`` (curvature ``kappa`` and in-plane offset ``eta`` of the points
    that matter), 3 covers ``kappa |eta| < 2/3``. ``samples`` points of the
    bracket are compared and the best one refined by ``golden`` steps of
    golden section. With ``velocity`` the deformation velocity of the section
    through the foot is returned too (the foot clamped to the body: the end
    sections move rigidly beyond the tips).
    """
    prof, ds, big_l = sw.profile, sw.ds, sw.profile.length
    k, sig = foot(px, py, lab, ds, chunk)
    s_raw = k * ds + sig
    s_star = jnp.clip(s_raw, 0.0, big_l)
    at_foot = _section(px, py, pz, lab, prof, s_star, ds, iters)
    w, h = at_foot.w, at_foot.h
    # inside: the foot on the body, the point in the plane of the section through it (|delta| within one node
    # spacing: a foot that Newton found is at delta ~ 0; one clamped to a segment end beyond the tail tip is not)
    # and inside that section's ellipse
    inside = ((s_raw > 0.0) & (s_raw < big_l) & (jnp.abs(at_foot.delta) <= ds)
              & (at_foot.eta ** 2 * h * h + at_foot.zeta ** 2 * w * w < w * w * h * h))
    half = bracket * at_foot.dist
    lo = jnp.maximum(s_star - half, 0.0)
    hi = jnp.minimum(s_star + half, big_l)
    frac = jnp.linspace(0.0, 1.0, samples, dtype=px.dtype)
    ss = lo[:, None] + (hi - lo)[:, None] * frac[None, :]
    dk = _section(px[:, None], py[:, None], pz[:, None], lab, prof, ss, ds, iters).dist
    jb = jnp.argmin(dk, axis=1)[:, None]
    take = lambda arr, idx: jnp.take_along_axis(arr, idx, axis=1)[:, 0]   # noqa: E731
    s_best, d_best = take(ss, jb), take(dk, jb)
    a = take(ss, jnp.maximum(jb - 1, 0))
    b = take(ss, jnp.minimum(jb + 1, samples - 1))
    s_gold, d_gold = _golden(lambda x: _section(px, py, pz, lab, prof, x, ds, iters).dist, a, b, golden)
    s_min = jnp.where(d_gold < d_best, s_gold, s_best)
    d_min = jnp.minimum(d_gold, d_best)
    s_min = jnp.where(at_foot.dist <= d_min, s_star, s_min)
    near = _section(px, py, pz, lab, prof, s_min, ds, iters)
    dist = near.dist
    sign = jnp.where(inside, -1.0, 1.0)
    # p - q = delta T + (eta - q_eta) N + (zeta - q_zeta) e_z
    ge = near.eta - near.qe
    gx = near.delta * near.cos - ge * near.sin
    gy = near.delta * near.sin + ge * near.cos
    gz = near.zeta - near.qz
    # on the surface: the outward normal of the ellipse in the section plane
    ne = jnp.where(near.w > 0.0, near.qe / jnp.where(near.w > 0.0, near.w ** 2, 1.0), _sign(near.eta))
    nz = jnp.where(near.h > 0.0, near.qz / jnp.where(near.h > 0.0, near.h ** 2, 1.0), 0.0)
    nn = jnp.hypot(ne, nz)
    nn = jnp.where(nn > 0.0, nn, 1.0)
    far = dist > _TINY
    safe = jnp.where(far, dist, 1.0)
    normal = (jnp.where(far, sign * gx / safe, -near.sin * ne / nn),
              jnp.where(far, sign * gy / safe, near.cos * ne / nn),
              jnp.where(far, sign * gz / safe, nz / nn))
    vel = None
    if velocity:
        vel = section_velocity(px, py, lab, s_star, ds)
    return SweptDistance(sign * dist, normal, s_star, s_min, sign * at_foot.dist, vel)


def section_velocity(px, py, lab: Placed3D, s, ds: float):
    """``r_t(s) + theta_t(s) e_z x (p - r(s))`` and a zero vertical component, ``s`` per point in ``[0, L]``.

    ``r_t`` is the exact rate of the arc-spline point at arc length ``s`` (its
    node, angles and their rates), ``theta_t`` is linear in the segment.
    """
    nseg = lab.midline.shape[1] - 1
    k = jnp.clip(jnp.floor(s / ds).astype(jnp.int32), 0, nseg - 1)
    sig = s - k * ds
    prim = (lab.midline[0][k], lab.midline[1][k], lab.angle[k], (lab.angle[k + 1] - lab.angle[k]) / ds)
    tang = (lab.velocity[0][k], lab.velocity[1][k], lab.rate[k], (lab.rate[k + 1] - lab.rate[k]) / ds)
    (rx, ry, _), (vx, vy, w) = jax.jvp(lambda x0, y0, t0, kk: _arc(x0, y0, t0, kk, sig), prim, tang)
    return vx - w * (py - ry), vy + w * (px - rx), jnp.zeros_like(px)


# --------------------------------------------------------------------------- grid data

def _embed(win, shape, start, fill):
    """Window values at stored indices ``start + k`` (periodic wrap), ``fill`` elsewhere; gathers only."""
    full = jnp.pad(win, [(0, n - w) for n, w in zip(shape, win.shape)], constant_values=fill)
    for axis in range(len(shape)):
        full = jnp.roll(full, start[axis], axis=axis)
    return full


def make_measure(grid: Grid, sw: Swimmer3D, eps: float, margin_cells: int = 8, chunk: int = 16,
                 times=None, samples: int = 24, golden: int = 20, bracket: float = 3.0):
    """``measure(xc, yaw, t, rate=None) -> bdim.Sample`` on the faces and centres of a 3D ``grid`` (``t`` the gait
    state, ``rate`` its rate: :func:`kinematics`).

    As :func:`fluidcraft.ref.swimmer2d.make_measure`: the data are computed in a box
    window around ``xc`` (``2 (R + eps + margin) / h`` cells horizontally,
    ``R`` the largest horizontal reach of the body over ``times``, default
    two periods; ``2 (h_max + eps + margin) / h`` vertically) and gathered into
    the full arrays with a periodic roll; outside it the distance is
    ``FAR`` and ``u_def = 0``. ``Sample.extent`` (the horizontal reach from
    ``xc``) must stay below ``measure.reach``.
    """
    if grid.ndim != 3:
        raise ValueError("the swept-section swimmer needs a 3D grid")
    h = grid.h
    if times is None:
        times = np.linspace(0.0, 2.0 * sw.period, 65)
    reach_xy, half_z = swimmer_extent(sw, times)
    half = (reach_xy + eps + margin_cells * h,) * 2 + (half_z + eps + margin_cells * h,)
    window = tuple(min(n, 2 * int(math.ceil(e / h)) + 2) for n, e in zip(grid.shape, half))
    reach = min(0.5 * window[e] * h for e in range(2)) - eps - margin_cells * h
    sets = [tuple(0.0 if e == d else 0.5 for e in range(3)) for d in range(3)] + [(0.5, 0.5, 0.5)]
    size = window[0] * window[1] * window[2]
    width = jnp.asarray(sw.width)

    def start_index(xc):
        out = []
        for e in range(3):
            i0 = jnp.floor(xc[e] / h + grid.ghost[e] - 0.5 * window[e]).astype(jnp.int32)
            if not grid.periodic[e]:
                i0 = jnp.clip(i0, 0, grid.shape[e] - window[e])
            out.append(i0)
        return out

    def measure(xc, yaw, t, rate=None) -> Sample:
        lab = placed(sw, xc, yaw, t, rate)
        start = start_index(xc)
        pts = []
        for off in sets:
            axes = [(start[e] + jnp.arange(window[e]) - grid.ghost[e] + off[e]) * h for e in range(3)]
            mesh = jnp.meshgrid(*axes, indexing="ij")
            pts.append(tuple(m.ravel() for m in mesh))
        px, py, pz = (jnp.concatenate([p[e] for p in pts]) for e in range(3))
        sd = swept_distance(px, py, pz, lab, sw, samples, golden, bracket, chunk)
        faces = slice(0, 3 * size)
        vel = section_velocity(px[faces], py[faces], lab, sd.foot[faces], sw.ds)

        def grid_field(flat, k, fill):
            return _embed(flat[k * size:(k + 1) * size].reshape(window), grid.shape, start, fill)

        dists = tuple(grid_field(sd.dist, d, FAR) for d in range(3))
        normals = tuple(tuple(grid_field(c, d, 0.0) for c in sd.normal) for d in range(3))
        vels = tuple(grid_field(vel[d], d, 0.0) for d in range(3))
        dist_c = grid_field(sd.dist, 3, FAR)
        centre = jnp.stack([jnp.asarray(xc[0]), jnp.asarray(xc[1])])[:, None]
        extent = jnp.max(jnp.hypot(*(lab.midline - centre)) + width)
        return Sample(dists, normals, vels, dist_c, extent)

    measure.window = window
    measure.reach = reach
    measure.radius = reach_xy
    return measure
