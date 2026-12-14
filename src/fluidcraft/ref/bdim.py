"""Boundary data immersion method, BDIM (Weymouth & Yue 2011; Maertens & Weymouth 2015).

Every face blends the predicted fluid velocity ``f`` with the body velocity ``b``:

    u* = mu0 f + (1 - mu0) b + mu1 n . grad(f - b)

``mu0`` and ``mu1`` are the zeroth and (negative) first moments of a cosine
kernel of half-width ``eps`` evaluated at the signed distance ``d`` (positive
in the fluid). The kernels follow WaterLily.jl:

    kern0(x) = 1/2 + x/2 + sin(pi x) / (2 pi)
    kern1(x) = (1 - x^2)/4 - (x sin(pi x) + (1 + cos(pi x)) / pi) / (2 pi)

with ``x = d / eps`` clipped to [-1, 1]; ``kern1(x) = -int_{-1}^{x} s K(s) ds``
for ``K(s) = (1 + cos(pi s)) / 2``. The Poisson coefficient is ``mu0`` on the
faces, so the pressure correction does not enter the body.

The kernels are written with ``jax.numpy`` so that moving geometry can be
measured inside compiled loops.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import ops
from .grid import Grid

FAR = 1.0e6          # distance outside the measured window: mu0 = 1, mu1 = 0


def kern0(x):
    """Exactly 0 for ``x <= -1`` and 1 for ``x >= 1``, so dead cells and the far fluid are exact."""
    x = jnp.asarray(x)
    s = jnp.clip(x, -1.0, 1.0)
    k = 0.5 + 0.5 * s + 0.5 * jnp.sin(jnp.pi * s) / jnp.pi
    return jnp.where(x <= -1.0, 0.0, jnp.where(x >= 1.0, 1.0, k))


def kern1(x):
    """Exactly 0 for ``abs(x) >= 1``."""
    x = jnp.asarray(x)
    s = jnp.clip(x, -1.0, 1.0)
    k = 0.25 * (1.0 - s * s) - 0.5 * (s * jnp.sin(jnp.pi * s)
                                      + (1.0 + jnp.cos(jnp.pi * s)) / jnp.pi) / jnp.pi
    return jnp.where(jnp.abs(x) >= 1.0, 0.0, k)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Immersion:
    """BDIM data on the MAC faces.

    ``mu0[d]`` and ``body[d]`` live on the ``d``-faces; ``mu1n[d][e]`` is
    ``mu1 * n_e`` on the ``d``-faces; ``sigma`` is the target divergence at
    the cell centres (zero for rigid bodies). ``dist[d]`` and ``normal[d]``
    are the signed distance and the unit normal on the ``d``-faces, kept for
    the operators that probe along the normal (:func:`ghost`, :func:`rebuild`).
    """

    mu0: tuple
    mu1n: tuple
    body: tuple
    sigma: jax.Array
    dist: tuple | None = None
    normal: tuple | None = None

    def tree_flatten(self):
        return (self.mu0, self.mu1n, self.body, self.sigma, self.dist, self.normal), None

    @classmethod
    def tree_unflatten(cls, _, children):
        return cls(*children)


SignedDistance = Callable[[tuple], tuple]  # points -> (d, (n_0, ..., n_{n-1}))
BodyVelocity = Callable[[tuple], tuple]    # points -> (b_0, ..., b_{n-1})


def immersion(distance, normal, body, eps: float, sigma) -> Immersion:
    """Build the face data from per-face distances, normals and body velocities."""
    mu0, mu1n = [], []
    for d, n_d in zip(distance, normal):
        x = d / eps
        mu0.append(kern0(x))
        m1 = eps * kern1(x)
        mu1n.append(tuple(m1 * n_e for n_e in n_d))
    return Immersion(tuple(mu0), tuple(mu1n), tuple(body), sigma, tuple(distance),
                     tuple(tuple(n_d) for n_d in normal))


def measure(grid: Grid, sdf: SignedDistance, velocity: BodyVelocity,
            eps_cells: float = 1.0, wall_sigma: float | None = None) -> Immersion:
    """Evaluate the BDIM weights and the body velocity on every face of ``grid``.

    ``wall_sigma`` (default ``None``: no change) is ``sigma = nu dt / h^2`` of
    the step the weights are for. The signed distance is then shifted by the
    mean BDIM wall offset at that sigma, ``wall_offset_cells(wall_sigma,
    eps_cells) h`` (negative: the body grows into the fluid), so that the
    effective wall of the mixing sits on the true wall in steady viscous flow.
    The stored ``dist`` is the
    shifted distance, the one the kernels see.
    """
    shift = None if wall_sigma is None else wall_offset_cells(wall_sigma, eps_cells) * grid.h
    distance, normal, body = [], [], []
    for d in range(grid.ndim):
        points = tuple(jnp.asarray(p) for p in grid.faces(d))
        dist, n_d = sdf(points)
        dist = jnp.asarray(dist)
        distance.append(dist if shift is None else dist + shift)
        normal.append(tuple(jnp.asarray(c) for c in n_d))
        body.append(jnp.asarray(velocity(points)[d]))
    sigma = jnp.zeros(grid.shape, dtype=distance[0].dtype)
    return immersion(distance, normal, body, eps_cells * grid.h, sigma)


# Mean offset of BDIM's effective wall in cells (negative: inside the body, the
# fluid gap is wider), from the exact steady plane Couette flow of
# fluidcraft.cases.flows.plane_couette_1d: mixing with WaterLily's second stage ("once"), the interior
# linear profile extrapolated to the wall velocity, mean over 40 sub-cell wall
# positions; identical to five digits on 32, 64, 128 and 256 cells. Computed on
# a CPU.
# The offset falls roughly like sigma^(1/3); the smallest sigma stands for the sigma -> 0 limit.
OFFSET_SIGMAS = (1e-7, 1e-5, 1e-4, 3e-4, 1e-3, 2e-3, 4e-3, 7e-3, 0.01, 0.015, 0.02, 0.03, 0.04,
                 0.05, 0.065, 0.08, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25)
OFFSET_CELLS = {
    1.0: (+0.021843, +0.012318, -0.000132, -0.011227, -0.030243, -0.046025, -0.066734, -0.088017,
          -0.104136, -0.125230, -0.142167, -0.169075, -0.190468, -0.208443, -0.231165, -0.250383,
          -0.272258, -0.295389, -0.315201, -0.332574, -0.348070, -0.362068, -0.374843),
    2.0: (-0.022746, -0.034339, -0.049735, -0.062080, -0.081282, -0.095861, -0.113722, -0.131102,
          -0.143873, -0.160343, -0.173530, -0.194692, -0.211897, -0.226720, -0.246041, -0.262959,
          -0.282922, -0.304905, -0.324484, -0.342239, -0.358546, -0.373664, -0.387783),
}


def wall_offset_cells(sigma: float, eps_cells: float = 1.0) -> float:
    """Mean wall offset of BDIM at ``sigma = nu dt / h^2``, in cells (negative: inside the body).

    Linear interpolation of :data:`OFFSET_CELLS` in ``sigma^(1/3)``; sigma is
    clamped to the table (it ends at 0.25, the explicit diffusion limit of the
    2D step). Only the tabulated kernel widths, 1 and 2 cells, are available.
    The sub-cell scatter around this mean is +-0.09 h (sigma -> 0) to +-0.02 h
    (sigma = 0.25) for one cell, +-0.07 h to +-0.002 h for two.
    """
    key = float(eps_cells)
    if key not in OFFSET_CELLS:
        raise ValueError(f"no wall offset table for eps_cells={eps_cells}; have {sorted(OFFSET_CELLS)}")
    s = min(max(float(sigma), OFFSET_SIGMAS[0]), OFFSET_SIGMAS[-1]) ** (1.0 / 3.0)
    nodes = [v ** (1.0 / 3.0) for v in OFFSET_SIGMAS]
    values = OFFSET_CELLS[key]
    k = max(i for i in range(len(nodes) - 1) if nodes[i] <= s) if s < nodes[-1] else len(nodes) - 2
    w = (s - nodes[k]) / (nodes[k + 1] - nodes[k])
    return float((1.0 - w) * values[k] + w * values[k + 1])


def mix(f, imm: Immersion, h: float):
    """``u* = mu0 f + (1 - mu0) b + mu1 n . grad(f - b)`` on every face (central differences).

    Written this way (not ``b + mu0 (f - b)``) the result is exactly ``f``
    where ``mu0 = 1`` and exactly ``b`` where ``mu0 = 0``.
    """
    n = len(f)
    out = []
    for d in range(n):
        g = f[d] - imm.body[d]
        ddn = sum(imm.mu1n[d][e] * (jnp.roll(g, -1, axis=e) - jnp.roll(g, 1, axis=e))
                  for e in range(n)) / (2.0 * h)
        out.append(imm.mu0[d] * f[d] + (1.0 - imm.mu0[d]) * imm.body[d] + ddn)
    return tuple(out)


def mix_linear(e, imm: Immersion, h: float):
    """Derivative of ``mix`` with respect to the body velocity, applied to the field ``e``.

    ``mix`` is affine in ``b``; this returns ``(1 - mu0) e - mu1 n . grad e``.
    """
    n = len(e)
    out = []
    for d in range(n):
        ddn = sum(imm.mu1n[d][k] * (jnp.roll(e[d], -1, axis=k) - jnp.roll(e[d], 1, axis=k))
                  for k in range(n)) / (2.0 * h)
        out.append((1.0 - imm.mu0[d]) * e[d] - ddn)
    return tuple(out)


def with_body(imm: Immersion, body) -> Immersion:
    """The same weights with another body velocity (for the linear response to ``b``)."""
    return Immersion(imm.mu0, imm.mu1n, tuple(body), imm.sigma, imm.dist, imm.normal)


def scale_mu1(imm: Immersion, factor: float) -> Immersion:
    """``mu1`` times ``factor`` (ablations: 0 drops the first moment, -1 flips it)."""
    return Immersion(imm.mu0, tuple(tuple(factor * c for c in row) for row in imm.mu1n),
                     imm.body, imm.sigma, imm.dist, imm.normal)


def _sources(f, imm: Immersion, h: float, eps: float, d: int):
    """Upwind sweeps along the normal that carry fluid data into ``d < eps + h``.

    Sources are the faces with ``dist >= eps + h``, where the central normal
    derivative ``n . grad f`` reads fluid faces only. Each sweep replaces every
    other face by the ``|n_e|``-weighted mean of its neighbours one cell towards
    the fluid; the swept source indicator normalizes the result. Returns, per
    face, the averaged source value ``f_s``, normal derivative ``g_s``,
    distance ``d_s`` and body velocity ``b_s``. Gathers with static offsets
    only; linear in ``f``.
    """
    n = len(f)
    dist, normal = imm.dist[d], imm.normal[d]
    src = dist >= eps + h
    fd = f[d]
    gn = sum(normal[e] * (jnp.roll(fd, -1, axis=e) - jnp.roll(fd, 1, axis=e))
             for e in range(n)) / (2.0 * h)
    one = jnp.ones_like(fd)
    start = jnp.stack([c * src for c in (fd, gn, dist, imm.body[d], one)])
    total = sum(jnp.abs(c) for c in normal)
    weight = tuple(jnp.abs(c) / jnp.where(total > 0.0, total, 1.0) for c in normal)
    sweeps = 4 * int(math.ceil(eps / h)) + 6

    def sweep(_, v):
        acc = 0.0
        for e in range(n):
            up = jnp.where(normal[e] >= 0.0, jnp.roll(v, -1, axis=e + 1), jnp.roll(v, 1, axis=e + 1))
            acc = acc + weight[e] * up
        return jnp.where(src, start, acc)

    v = jax.lax.fori_loop(0, sweeps, sweep, start)
    w = jnp.where(v[4] > 1e-12, v[4], 1.0)
    return v[0] / w, v[1] / w, v[2] / w, v[3] / w


def ghost(u, imm: Immersion, h: float, eps: float):
    """The field the momentum stencils read: wall-consistent values below ``d = eps``.

    Fluid faces (``d >= eps``) keep ``u``. The layer the stencils of the fluid
    faces reach, ``eps - h <= d < eps``, and every fluid face of the band
    (``0 <= d < eps``) get the linear interpolation between the wall (``u = b``
    at ``d = 0``) and the swept fluid source at distance ``d_s`` (between
    ``eps + h`` and about ``eps + 2h``): ``b + (d / d_s) (u_s - b_s)``. Deeper
    faces get ``b``. A linear no-slip profile is read exactly, so the explicit
    momentum increment does not leak into the band,
    and on the fluid side of the band this
    field is the velocity the scheme represents.
    """
    out = []
    for d in range(len(u)):
        dist = imm.dist[d]
        layer = (dist >= min(0.0, eps - h)) & (dist < eps)
        f_s, _, d_s, b_s = _sources(u, imm, h, eps, d)
        val = imm.body[d] + (dist / jnp.where(d_s > 0.0, d_s, 1.0)) * (f_s - b_s)
        out.append(jnp.where(dist >= eps, u[d], jnp.where(layer, val, imm.body[d])))
    return tuple(out)


def extend(f, imm: Immersion, h: float, eps: float):
    """Linear extension of the fluid field along the normal into ``-(eps + h) < d < eps``.

    ``f_s + (d - d_s) g_s`` from :func:`_sources`; fluid faces keep ``f`` and
    deeper faces get the body velocity. Depends on the fluid faces only.
    """
    out = []
    for d in range(len(f)):
        dist = imm.dist[d]
        f_s, g_s, d_s, _ = _sources(f, imm, h, eps, d)
        ext = f_s + (dist - d_s) * g_s
        out.append(jnp.where(dist >= eps, f[d], jnp.where(dist > -(eps + h), ext, imm.body[d])))
    return tuple(out)


def history_free(eps: float, switch: str = "c0") -> dict:
    """The slots of the history-free band for the immersed and coupled steps.

    ``make_immersed_step(..., **history_free(eps))``: the band is rebuilt from
    the fluid every stage and the momentum right-hand side reads the
    wall-consistent closure. ``switch="c0"`` is the first prototype
    (:func:`rebuild`, :func:`ghost`: hard thresholds, C0 in the geometry);
    ``"c1"`` the smooth one (:func:`rebuild_c1`, :func:`ghost_c1`).
    """
    if switch == "c0":
        return {"immerse": functools.partial(rebuild, eps=eps),
                "closure": functools.partial(ghost, eps=eps)}
    if switch == "c1":
        return {"immerse": functools.partial(rebuild_c1, eps=eps),
                "closure": functools.partial(ghost_c1, eps=eps)}
    raise ValueError(f"unknown switch {switch!r}")


def rebuild(f, imm: Immersion, h: float, eps: float):
    """History-free immersion: ``mix`` applied to the fluid field extended into the band.

    Fluid faces keep ``f``; the band (and the body layer its ``mu1`` stencil
    reads) takes :func:`extend` of the fluid values, then everything is mixed.
    The band never reads its own previous values, so the operator is
    idempotent and affine in ``(f, b)``; ``rebuild(0, b=e)`` is its response
    to the body velocity, and ``rebuild(0, b) = mix(0, b)``: an impulsive start
    sees exactly the BDIM band.
    """
    return mix(extend(f, imm, h, eps), imm, h)


# --------------------------------------------------------------------------- C1 switch

def ramp(x):
    """Smooth step: exactly 0 for ``x <= 0`` and 1 for ``x >= 1``, C2 in between (``kern0`` on [0, 1])."""
    return kern0(2.0 * jnp.asarray(x) - 1.0)


SOURCE_RAMP_CELLS = 0.5   # width of the source ramp: no sources below eps + h, full ones from eps + 1.5 h
SMOOTH_ABS = 0.05         # sweep weights n_e^2 / sqrt(n_e^2 + k^2): |n_e| away from 0, C-infinity at 0


def _sources_c1(f, imm: Immersion, h: float, eps: float, d: int):
    """Smooth counterpart of :func:`_sources`, C1 in the geometry.

    Every face is a source with the weight ``s = ramp((dist - eps - h) / w)``,
    ``w = SOURCE_RAMP_CELLS h``: none below ``eps + h`` (where the central
    normal derivative would read the band), full ones from ``eps + h + w``. A
    sweep keeps the share ``s`` of a face's own data and takes the rest from
    its neighbours one cell towards the fluid, weighted by a smooth ``|n_e|``,
    ``n_e^2 / sqrt(n_e^2 + k^2)`` with ``k = SMOOTH_ABS`` (``|n_e|`` has a kink
    where ``n_e`` changes sign; this weight and its derivative vanish there),
    and by ``ramp(n . n_up)``, which stops the sweep where the normals of
    neighbours oppose, on the medial axis of a gap: a path that crossed it
    would bring the distance and body velocity of the other wall. (With a
    ramp one cell wide, half the paths of a gap 6.4 cells wide still ran on
    to the medial axis; B13 on N = 32 and B13T on N = 64, earlier runs.) Weights proportional to ``|n_e|`` move the
    mean step along ``n``;
    ``n_e^2`` moved it towards the nearer axis (11.6 degrees off at 30
    degrees), so the sources drifted along curved walls and B13, B13N and B4
    were about twice the C0 errors. Returns the averaged source value, normal derivative, distance
    and body velocity, and the swept weight ``total`` in [0, 1], the share of
    the sweep paths that ended on a source: 1 where fluid is plentiful,
    falling smoothly to 0 in gaps narrower than ``2 (eps + h)``. Gathers with
    static offsets only; linear in ``f``.
    """
    n = len(f)
    dist, normal = imm.dist[d], imm.normal[d]
    s = ramp((dist - (eps + h)) / (SOURCE_RAMP_CELLS * h))
    fd = f[d]
    gn = sum(normal[e] * (jnp.roll(fd, -1, axis=e) - jnp.roll(fd, 1, axis=e))
             for e in range(n)) / (2.0 * h)
    one = jnp.ones_like(fd)
    start = jnp.stack([c * s for c in (fd, gn, dist, imm.body[d], one)])
    keep = 1.0 - s
    smooth_abs = [c * c / jnp.sqrt(c * c + SMOOTH_ABS**2) for c in normal]
    total = sum(smooth_abs)
    weight = []
    for e in range(n):
        up_normal = [jnp.where(normal[e] >= 0.0, jnp.roll(c, -1, axis=e), jnp.roll(c, 1, axis=e))
                     for c in normal]
        aligned = ramp(sum(a * b for a, b in zip(normal, up_normal)))
        weight.append(aligned * smooth_abs[e] / jnp.where(total > 0.0, total, 1.0))
    sweeps = 4 * int(math.ceil(eps / h)) + 8

    def sweep(_, v):
        acc = 0.0
        for e in range(n):
            up = jnp.where(normal[e] >= 0.0, jnp.roll(v, -1, axis=e + 1), jnp.roll(v, 1, axis=e + 1))
            acc = acc + weight[e] * up
        return start + keep * acc

    v = jax.lax.fori_loop(0, sweeps, sweep, start)
    w = jnp.where(v[4] > 1e-12, v[4], 1.0)
    return v[0] / w, v[1] / w, v[2] / w, v[3] / w, v[4]


def ghost_c1(u, imm: Immersion, h: float, eps: float):
    """The momentum closure of the smooth switch: :func:`ghost` blended in the geometry.

    * ``d >= eps + h``: ``u``.
    * ``eps <= d < eps + h``: ``c u + (1 - c) w`` with ``c = ramp((d - eps) / h)``
      and ``w = b + (d / d_s) (u_s - b_s)`` the wall interpolation of
      :func:`ghost`, so the closure meets the fluid without a jump. These
      faces are fluid (``mu0 = 1``); :func:`rebuild_c1` relaxes them towards the
      extension of the deeper fluid by the same ``c``.
    * ``lower <= d < eps``, ``lower = min(0, eps - h)`` (every face the
      stencils of the fluid faces read): ``w``; below, ``w`` is ramped to ``b``
      over one cell, so the closure is C1 there too (``w = b`` at ``d = 0``,
      but its slope is not zero).
    * Where the sweep finds little fluid (gaps narrower than ``2 (eps + 1.5h)``)
      the result is blended with ``u`` itself by ``ramp(total)``
      (:func:`_sources_c1`), so a gap without sources falls back to the BDIM
      state, continuously.
    """
    out = []
    lower = min(0.0, eps - h)
    for d in range(len(u)):
        dist, body = imm.dist[d], imm.body[d]
        f_s, _, d_s, b_s, total = _sources_c1(u, imm, h, eps, d)
        conf = ramp(total)
        wall = body + (dist / jnp.where(d_s > 0.0, d_s, 1.0)) * (f_s - b_s)
        c = ramp((dist - eps) / h)
        inside = body + ramp((dist - lower + h) / h) * (wall - body)
        near = jnp.where(dist >= lower, c * u[d] + (1.0 - c) * wall, inside)
        out.append(jnp.where(dist >= eps + h, u[d], conf * near + (1.0 - conf) * u[d]))
    return tuple(out)


def rebuild_c1(f, imm: Immersion, h: float, eps: float):
    """History-free immersion with the smooth switch, local in the band (thin bodies).

    With ``E = f_s + (d - d_s) g_s`` the linear extension of the swept fluid
    source (:func:`_sources_c1`) and ``mu1`` the scalar first moment:

    * ``d >= eps + h``: ``f``;
    * ``eps <= d < eps + h``: ``c f + (1 - c) E``, ``c = ramp((d - eps) / h)``
      (fluid faces relaxed towards the extension, so the band meets them
      without a jump);
    * band: ``mu0 E + (1 - mu0) b + mu1 (g_s - n . grad b)``. This is
      ``mix`` of the extension with the normal derivative of the extension
      taken from the face's own source, ``g_s``, instead of differencing the
      extended values of its neighbours: inside a body thinner than
      ``2 (eps + h)`` the neighbours across the mid-surface are extended from
      the other side, and their difference is not the normal derivative of
      either side.

    Where the sweep finds little fluid, ``E`` and ``g_s`` are blended with
    ``f`` and its central normal derivative by ``ramp(total)``: without sources
    this is ``mix(f)``. The result is affine in ``(f, b)``, ``rebuild_c1(0, b) =
    mix(0, b)`` (an impulsive start sees the BDIM band), and with sources the
    band does not read its own values; the faces in ``eps <= d < eps + h`` do,
    as fluid faces.
    """
    n = len(f)
    out = []
    for d in range(n):
        dist, body, mu0 = imm.dist[d], imm.body[d], imm.mu0[d]
        f_s, g_s, d_s, _, total = _sources_c1(f, imm, h, eps, d)
        conf = ramp(total)
        ext = f_s + (dist - d_s) * g_s
        c = ramp((dist - eps) / h)
        ext = jnp.where(dist >= eps, c * f[d] + (1.0 - c) * ext, ext)
        ext = conf * ext + (1.0 - conf) * f[d]
        mu1 = sum(imm.mu1n[d][e] * imm.normal[d][e] for e in range(n))
        dn_f = sum(imm.mu1n[d][e] * (jnp.roll(f[d], -1, axis=e) - jnp.roll(f[d], 1, axis=e))
                   for e in range(n)) / (2.0 * h)
        dn_b = sum(imm.mu1n[d][e] * (jnp.roll(body, -1, axis=e) - jnp.roll(body, 1, axis=e))
                   for e in range(n)) / (2.0 * h)
        band = mu0 * ext + (1.0 - mu0) * body + conf * mu1 * g_s + (1.0 - conf) * dn_f - dn_b
        out.append(jnp.where(dist >= eps + h, f[d], band))
    return tuple(out)


# Faces with 1 - mu0 below this count as fluid in ``constrain`` (the ratio
# mu1 / (1 - mu0) tends to eps at the fluid edge but is lost to cancellation).
_FLUID_EDGE = 1e-9


def constrain(f, imm: Immersion, h: float, iters: int = 60):
    """Fixed point of the mixing for given fluid values, the ``dt -> 0`` limit of repeated mixing.

    ``mix`` is not idempotent: applied once per stage, the band keeps a memory
    of the momentum increment, and the steady band depends on the time step.
    Here the band (``0 < mu0 < 1``) solves ``(1 - mu0) g = mu1 n . grad g`` for
    ``g = u - b`` by Jacobi iterations started from the mixed field, with
    ``g = f - b`` on fluid faces and ``g = 0`` in the body. The result is linear
    in ``(f, b)``, so its response to the body velocity is ``constrain(0, b=e)``.
    """
    n = len(f)
    fixed, band, ratio, g = [], [], [], []
    for d in range(n):
        mu0 = imm.mu0[d]
        rest = 1.0 - mu0
        is_band = (mu0 > 0.0) & (rest > _FLUID_EDGE)
        diff = f[d] - imm.body[d]
        fixed.append(jnp.where(mu0 > 0.0, diff, 0.0))
        band.append(is_band)
        ratio.append(tuple(jnp.where(is_band, c / jnp.where(is_band, rest, 1.0), 0.0)
                           for c in imm.mu1n[d]))
        ddn = sum(imm.mu1n[d][e] * (jnp.roll(diff, -1, axis=e) - jnp.roll(diff, 1, axis=e))
                  for e in range(n)) / (2.0 * h)
        g.append(jnp.where(is_band, mu0 * diff + ddn, fixed[d]))

    def sweep(_, g):
        out = []
        for d in range(n):
            ddn = sum(ratio[d][e] * (jnp.roll(g[d], -1, axis=e) - jnp.roll(g[d], 1, axis=e))
                      for e in range(n)) / (2.0 * h)
            out.append(jnp.where(band[d], ddn, fixed[d]))
        return tuple(out)

    g = jax.lax.fori_loop(0, iters, sweep, tuple(g))
    return tuple(imm.body[d] + g[d] for d in range(n))


def constraint_residual(u, imm: Immersion, h: float):
    """``max |(1 - mu0)(u - b) - mu1 n . grad(u - b)|`` over the band faces of every component."""
    n = len(u)
    worst = 0.0
    for d in range(n):
        g = u[d] - imm.body[d]
        ddn = sum(imm.mu1n[d][e] * (jnp.roll(g, -1, axis=e) - jnp.roll(g, 1, axis=e))
                  for e in range(n)) / (2.0 * h)
        band = (imm.mu0[d] > 0.0) & (imm.mu0[d] < 1.0)
        worst = jnp.maximum(worst, jnp.max(jnp.where(band, jnp.abs((1.0 - imm.mu0[d]) * g - ddn),
                                                     0.0)))
    return worst


# --------------------------------------------------------------------------- body samples and divergence

class Sample(NamedTuple):
    """Body data on a grid: per direction ``d`` on the ``d``-faces, and at the cell centres."""

    dist: tuple            # signed distance, d > 0 in the fluid
    normal: tuple          # per direction, the normal components
    velocity: tuple        # the d-component of u_def on the d-faces
    dist_c: jax.Array      # signed distance at the cell centres
    extent: jax.Array      # largest distance of the outline from x_c


def divergence_source(udef, dist_c, eps: float, h: float):
    """``sigma = (1 - mu0) D u_def`` at the cell centres, ``mu0 = kern0(d / eps)`` there."""
    return (1.0 - kern0(dist_c / eps)) * ops.divergence(udef, h)


# --------------------------------------------------------------------------- band window
# The history-free band evaluated only in a window around a fixed body (the B2 cylinder).
# rebuild_c1 and ghost_c1 (and the C0 pair) return their input unchanged on every face with
# dist >= eps + h, and their band values depend only on faces a bounded number of cells away:
# the upwind sweeps of the sources run 4 ceil(eps / h) + 8 times (C0: + 6), one cell each, and
# a face with full source weight (dist >= eps + (1 + SOURCE_RAMP_CELLS) h) keeps its own data.
# So the operators can be evaluated on a window that holds every face with less than full
# source weight, widened by the number of sweeps and a margin: inside the window the
# arithmetic is the same, outside it the result is the input. windowed_slots returns the two
# slots of history_free evaluated that way; the window is static (the body must not move).
# Where the window would reach the end of a stored direction it takes the whole direction, so
# every roll inside it sees the same neighbours as on the full grid.

MARGIN = 3


def _sweeps(eps: float, h: float, switch: str) -> int:
    return 4 * int(math.ceil(eps / h)) + (8 if switch == "c1" else 6)


def band_window(imm: Immersion, h: float, eps: float, switch: str = "c1", margin: int = MARGIN):
    """Static slices of the window (one per direction) around the faces without full source weight."""
    full = eps + (1.0 + SOURCE_RAMP_CELLS) * h if switch == "c1" else eps + h
    shape = np.asarray(imm.dist[0]).shape
    near = np.zeros(shape, dtype=bool)
    for d in imm.dist:
        near |= np.asarray(d) < full
    if not near.any():
        return None
    reach = _sweeps(eps, h, switch) + margin
    out = []
    for axis, n in enumerate(shape):
        other = tuple(e for e in range(len(shape)) if e != axis)
        idx = np.nonzero(near.any(axis=other))[0]
        lo, hi = int(idx[0]) - reach, int(idx[-1]) + 1 + reach
        if lo < 0 or hi > n:
            lo, hi = 0, n
        out.append(slice(lo, hi))
    return tuple(out)


def _crop(imm: Immersion, window) -> Immersion:
    def c(a):
        return a[window]
    return Immersion(tuple(c(m) for m in imm.mu0), tuple(tuple(c(x) for x in row) for row in imm.mu1n),
                     tuple(c(b) for b in imm.body), c(imm.sigma),
                     tuple(c(x) for x in imm.dist), tuple(tuple(c(x) for x in row) for row in imm.normal))


def _windowed(op, window):
    def apply(f, imm, h):
        out = op(tuple(c[window] for c in f), _crop(imm, window), h)
        return tuple(c.at[window].set(o) for c, o in zip(f, out))
    return apply


def windowed_slots(imm: Immersion, h: float, eps: float, switch: str = "c1") -> dict:
    """``{"immerse", "closure"}`` of ``history_free(eps, switch)`` evaluated in the band window.

    ``imm`` gives the (fixed) geometry that the window is cut from; the slots
    still take the immersion of each call.
    """
    window = band_window(imm, h, eps, switch)
    slots = history_free(eps, switch)
    if window is None:
        return slots
    return {"immerse": _windowed(slots["immerse"], window),
            "closure": _windowed(slots["closure"], window)}
