"""Moving-body device parts of the whole CUDA step, callable from JAX.

The whole step links the CUDA library
``fluidcraft_body2d`` and calls its host launchers (``cuda/body2d/include/fluidcraft/body2d/body.h``)
directly. This module wraps the same launchers as XLA FFI calls, so that the
parts can be checked against the reference layer from Python:

* :class:`SwimGeom2D` - a self-propelled swimmer on its window
  (:func:`fluidcraft.ref.swimmer2d.make_measure` and the ``shape()`` of
  :func:`fluidcraft.ref.free_body._make_deforming_step`): signed distance, normal
  and ``u_def`` on the faces, ``mu0`` with weak-link pinning, ``mu1 n``, the
  body velocity, ``sigma``, the compatibility weight, and the momentum-free
  correction with its mass matrix. The swimmer is placed either from given
  lab-frame arrays (:func:`fluidcraft.ref.swimmer2d.placed`) or by the device
  kinematics of the type-10 eel of B5.
* :class:`CircleGeom2D` - a free rigid circle with fixed walls (the rigid path of
  :func:`fluidcraft.ref.free_body.make_coupled_step`, B14 and B4).
* :func:`influence`, :func:`impulse`, :func:`field_update` - the Schur parts:
  influence right-hand sides ``w_k = coef mix(0, b = e_k)`` and ``D w_k``,
  generalized impulses in fixed order with the 3 x 3 solve on the device,
  and the update of the field and the potential.

All arrays are float64 with a leading environment axis ``E`` (one swimmer per
environment). Full-grid fields have the stored shape of the grid,
``(E, n0, n1)``; outside the body's window they hold the far values (or the
walls' immersion), as the whole step keeps them. Only the forward maps exist:
the whole step has no adjoint this round.
"""

from __future__ import annotations

import functools
import importlib
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import _backend
from ..ref import swimmer2d as ref_body
from ..ref.grid import Grid

FLOAT = jnp.float64


# --------------------------------------------------------------------------- extension

@functools.cache
def extension():
    """The module ``_fluidcraft_body2d``, or ``None`` when it is not built."""
    if _backend.reference_forced():
        return None
    try:
        return importlib.import_module("_fluidcraft_body2d")
    except ImportError:
        return None


@functools.cache
def gpu_present() -> bool:
    try:
        return len(jax.devices("gpu")) > 0
    except RuntimeError:
        return False


def available() -> bool:
    """Whether the body kernels can run here: the extension is built and a GPU is present."""
    return extension() is not None and gpu_present()


def unavailable_reason() -> str:
    if _backend.reference_forced():
        return _backend.REASON
    if extension() is None:
        return "the CUDA extension _fluidcraft_body2d is not built (cmake -S cuda -B build)"
    if not gpu_present():
        return "no CUDA device"
    return ""


@functools.cache
def _register() -> None:
    ext = extension()
    if ext is None or not gpu_present():
        raise RuntimeError(f"fluidcraft body kernels unavailable: {unavailable_reason()}")
    for name, capsule in ext.registrations().items():
        jax.ffi.register_ffi_target(name, capsule, platform="CUDA")


def _grid_attrs(grid: Grid) -> dict:
    return {"n0": np.int64(grid.shape[0]), "n1": np.int64(grid.shape[1]),
            "g0": np.int64(grid.ghost[0]), "g1": np.int64(grid.ghost[1]),
            "p0": np.int64(int(grid.periodic[0])), "p1": np.int64(int(grid.periodic[1])),
            "h": np.float64(grid.h)}


def _sds(shape, dtype=FLOAT):
    return jax.ShapeDtypeStruct(tuple(int(s) for s in shape), dtype)


def _env(x, size: int):
    """A per-environment array of shape (E, size) from (size,) or (E, size)."""
    a = jnp.asarray(x, dtype=FLOAT)
    return a.reshape((-1, size))


def window_shape(grid: Grid, radius: float, eps: float, margin_cells: int = 8) -> tuple:
    """The window of :func:`fluidcraft.ref.swimmer2d.make_measure` for a body of the given radius."""
    half = radius + eps + margin_cells * grid.h
    return tuple(min(n, 2 * int(math.ceil(half / grid.h)) + 2) for n in grid.shape)


# --------------------------------------------------------------------------- swimmer

class SwimShape2D(NamedTuple):
    """Results of :meth:`SwimGeom2D.shape` (full-grid fields ``(E, n0, n1)`` unless noted)."""

    mu0: tuple             # zeroth moment on the d-faces, weak-link pinning applied
    mu1n: tuple            # mu1n[d][e] = mu1 n_e on the d-faces (zero where mu0 is pinned)
    body: tuple            # body velocity sum_k q_k e_k + u_def (momentum-free)
    sigma: jax.Array       # (1 - mu0) D u_def at the centres
    fluid_c: jax.Array     # kern0(dist_c / eps) at the centres
    udef: tuple            # momentum-free u_def - c . e
    correction: jax.Array  # (E, 3): c with M c = P
    mass: jax.Array        # (E, 3, 3)
    momentum: jax.Array    # (E, 3): P = <e_j, (1 - mu0) u_def>
    orient: jax.Array      # (E,): -sign(area) of the outline
    extent: jax.Array      # (E,): largest distance of the outline from x_c
    start: jax.Array       # (E, 2) int32: stored index of the window's first cell
    dist: tuple            # window (E, W0, W1): signed distance on the 0-, 1-faces and centres
    normal: tuple          # window: normal[d][e] on the d-faces
    udef_raw: tuple        # window: u_def on the d-faces (before the correction)
    live: jax.Array        # window bits (E, W0, ceil(W1 / 32)) uint32: live cells after pinning
    pinned: tuple          # window bits of the pinned faces per direction
    placed: tuple          # (midline (E, 2, N), angle, velocity (E, 2, N), rate, outline (E, 2, M))
    work: jax.Array        # the workspace, for influence(), impulse() and the next shape()
    band: tuple            # (E, n0, n1) uint8 per direction: mixing is not the identity there
    w: tuple               # Poisson weights mu0 (periodic grids)
    live_c: jax.Array      # (E, n0, n1) 1.0 on live cells (fluidcraft.ref.poisson.dead_cells of w)
    dead: jax.Array        # (E, n0, n1) uint8


@dataclass(frozen=True)
class LateralGait2D:
    """The eel of B5 on the device (the lateral displacement of ``fluidcraft.geometry.swimmers2d.eel_lateral``).

    ``inextensible``: ``True`` is the midline of ``b5.eel(h, "inextensible")`` (tangent angle ``asin(dy/ds)`` at
    arc length ``s``), ``False`` the type-10 midline ``x = s``. Left out, it is what
    ``swimmers2d.DEFAULT_KINEMATICS`` names, read when the gait is made: the device and the reference have one
    default eel, and code that means the ``x = s`` eel says ``LateralGait2D(inextensible=False)`` beside
    ``b5.eel(h, "type10")``."""

    amplitude: float = 0.125
    length: float = 1.0
    period: float = 1.0
    ramp_periods: float = 1.0
    inextensible: bool | None = None

    def __post_init__(self):
        if self.inextensible is None:
            from fluidcraft.geometry import swimmers2d

            object.__setattr__(self, "inextensible", swimmers2d.DEFAULT_KINEMATICS == "inextensible")


@dataclass(frozen=True)
class CurvatureGait2D:
    """The curvature gait of the B16 fish (fluidcraft.geometry.swimmers2d.fish_curvature): A linear from a_head to a_tail."""

    a_head: float = 0.82
    a_tail: float = 5.7
    length: float = 1.0
    period: float = 1.0
    ramp_periods: float = 1.0


class SwimGeom2D:
    """A self-propelled swimmer of ``fluidcraft.ref.swimmer2d`` on ``grid``, computed on the device.

    ``eps`` is the BDIM half width ``eps_cells * h``; ``weak_link`` and ``sigma``
    are those of :class:`fluidcraft.ref.free_body.DeformingBody`. ``full=True``
    computes the distance, normal and ``u_def`` on every window point, as
    the reference does; ``full=False`` (band mode) computes them exactly where
    the step reads them (``|d| < eps + h`` and the body's interior) and the
    sign elsewhere, which leaves every field the step uses unchanged.
    """

    def __init__(self, grid: Grid, swimmer: ref_body.Swimmer2D, eps: float, weak_link: float = 0.0,
                 sigma: bool = True, full: bool = False, margin_cells: int = 8, times=None,
                 window=None):
        if grid.ndim != 2:
            raise NotImplementedError("the swimmer geometry is 2D")
        self.grid = grid
        self.swimmer = swimmer
        self.eps = float(eps)
        self.weak_link = float(weak_link)
        self.sigma = bool(sigma)
        self.full = bool(full)
        if window is None:
            if times is None:
                times = np.linspace(0.0, 2.0, 65)
            radius = ref_body.swimmer_radius(swimmer, times)
            window = window_shape(grid, radius, self.eps, margin_cells)
        self.window = tuple(int(w) for w in window)
        eps_cells = self.eps / grid.h
        self.link_sweeps = 4 * int(math.ceil(eps_cells)) + 2
        self.npoints = int(swimmer.s.size)
        # outline(): the tips are single vertices, both sides carry the other points
        i0 = 1 if swimmer.head_tip else 0
        i1 = self.npoints - 1 if swimmer.tail_tip else self.npoints
        self.nvert = int(swimmer.head_tip) + int(swimmer.tail_tip) + 2 * (i1 - i0)

    def _attrs(self, mode: int, gait, incremental: bool) -> dict:
        a = _grid_attrs(self.grid)
        a.update({"win0": np.int64(self.window[0]), "win1": np.int64(self.window[1]),
                  "eps": np.float64(self.eps), "weak_link": np.float64(self.weak_link),
                  "link_sweeps": np.int64(self.link_sweeps), "sigma": np.int64(int(self.sigma)),
                  "full": np.int64(int(self.full)),
                  "head_tip": np.int64(int(self.swimmer.head_tip)),
                  "tail_tip": np.int64(int(self.swimmer.tail_tip)), "mode": np.int64(mode),
                  "amplitude": np.float64(gait.a_head if mode == 2 else gait.amplitude),
                  "length": np.float64(gait.length), "period": np.float64(gait.period),
                  "ramp_periods": np.float64(gait.ramp_periods),
                  "a_tail": np.float64(gait.a_tail if mode == 2 else 0.0),
                  "inextensible": np.int64(int(bool(getattr(gait, "inextensible", False))) if mode == 1 else 0),
                  "incremental": np.int64(int(incremental))})
        return a

    def workspace_bytes(self, envs: int) -> int:
        _register()
        return int(extension().swimmer_workspace_bytes(envs, self.npoints, self.nvert, *self.window))

    def _results(self, envs: int):
        n0, n1 = self.grid.shape
        w0, w1 = self.window
        nw = (w1 + 31) // 32
        full = _sds((envs, n0, n1))
        return ([full] * 12
                + [_sds((envs, 15)), _sds((envs, 4)), _sds((envs, 4), jnp.int32), _sds((envs, 2), jnp.int32),
                   _sds((3, envs, w0, w1)), _sds((4, envs, w0, w1)), _sds((2, envs, w0, w1)),
                   _sds((envs, 5, w0, nw), jnp.uint32),
                   _sds((6, envs, self.npoints)), _sds((2, envs, self.nvert)),
                   _sds((envs, w0, nw), jnp.uint32), _sds((2, envs, w0, nw), jnp.uint32),
                   _sds((envs, w0, w1)), _sds((self.workspace_bytes(envs),), jnp.uint8),
                   _sds((2, envs, n0, n1), jnp.uint8), _sds((2, envs, n0, n1)), full,
                   _sds((envs, n0, n1), jnp.uint8)])

    def _call(self, mode, operands, envs, gait, previous: SwimShape2D | None):
        _register()
        incremental = previous is not None
        ops = list(operands)
        aliases = None
        if incremental:
            prev = [*previous.mu0, *previous.mu1n[0], *previous.mu1n[1], *previous.body,
                    previous.sigma, previous.fluid_c, *previous.udef,
                    jnp.stack(previous.band), jnp.stack(previous.w), previous.live_c, previous.dead]
            aliases = {len(ops) + k: k for k in range(12)}
            aliases.update({len(ops) + 12: 26, len(ops) + 13: 27, len(ops) + 14: 28, len(ops) + 15: 29,
                            len(ops) + 16: 25})
            ops = ops + prev + [previous.work]
        call = jax.ffi.ffi_call("fluidcraft_body2d_swimmer_shape", self._results(envs),
                                input_output_aliases=aliases)
        r = call(*ops, **self._attrs(mode, gait, incremental))
        coef = r[12]
        placed = r[20]
        return SwimShape2D(mu0=(r[0], r[1]), mu1n=((r[2], r[3]), (r[4], r[5])), body=(r[6], r[7]),
                     sigma=r[8], fluid_c=r[9], udef=(r[10], r[11]),
                     correction=coef[:, 0:3], mass=coef[:, 3:12].reshape(-1, 3, 3),
                     momentum=coef[:, 12:15], orient=r[13][:, 0], extent=r[13][:, 1],
                     start=r[14][:, 0:2],
                     dist=(r[16][0], r[16][1], r[16][2]),
                     normal=((r[17][0], r[17][1]), (r[17][2], r[17][3])),
                     udef_raw=(r[18][0], r[18][1]),
                     live=r[22], pinned=(r[23][0], r[23][1]),
                     placed=(jnp.stack([placed[0], placed[1]], axis=1), placed[2],
                             jnp.stack([placed[3], placed[4]], axis=1), placed[5],
                             jnp.stack([r[21][0], r[21][1]], axis=1)),
                     work=r[25], band=(r[26][0], r[26][1]), w=(r[27][0], r[27][1]), live_c=r[28],
                     dead=r[29])

    def shape_placed(self, placed, xc, q, previous: SwimShape2D | None = None) -> SwimShape2D:
        """Everything of ``shape()`` from lab-frame arrays: ``placed = (midline, angle, velocity, rate,
        outline)`` with a leading environment axis (or :class:`fluidcraft.ref.swimmer2d.Placed2D` for one)."""
        mid, ang, vel, rate, outl = placed
        mid, vel, outl = (jnp.asarray(a, FLOAT) for a in (mid, vel, outl))
        if mid.ndim == 2:
            mid, ang, vel, rate, outl = mid[None], jnp.asarray(ang)[None], vel[None], \
                jnp.asarray(rate)[None], outl[None]
        envs = mid.shape[0]
        ops = [mid[:, 0], mid[:, 1], jnp.asarray(ang, FLOAT), vel[:, 0], vel[:, 1],
               jnp.asarray(rate, FLOAT), outl[:, 0], outl[:, 1], _env(xc, 2), _env(q, 3)]
        return self._call(0, ops, envs, LateralGait2D(inextensible=False), previous)     # the gait is not used in this mode

    def shape_lateral(self, xc, alpha, t, q, gait: LateralGait2D | None = None,
                     previous: SwimShape2D | None = None) -> SwimShape2D:
        """Everything of ``shape()`` with the swimmer placed by the device kinematics (the eel of ``gait``,
        default ``LateralGait2D()``; it must be the midline the swimmer of this object was made with)."""
        gait = LateralGait2D() if gait is None else gait
        xc = _env(xc, 2)
        envs = xc.shape[0]
        ops = [jnp.asarray(self.swimmer.s, FLOAT), jnp.asarray(self.swimmer.width, FLOAT), xc,
               jnp.asarray(alpha, FLOAT).reshape(envs), jnp.asarray(t, FLOAT).reshape(envs),
               _env(q, 3)]
        return self._call(1, ops, envs, gait, previous)

    def shape_curvature(self, xc, alpha, t, q, gait: CurvatureGait2D = CurvatureGait2D(),
                        previous: SwimShape2D | None = None) -> SwimShape2D:
        """Everything of ``shape()`` with the swimmer placed by the device kinematics (B16 curvature gait)."""
        xc = _env(xc, 2)
        envs = xc.shape[0]
        ops = [jnp.asarray(self.swimmer.s, FLOAT), jnp.asarray(self.swimmer.width, FLOAT), xc,
               jnp.asarray(alpha, FLOAT).reshape(envs), jnp.asarray(t, FLOAT).reshape(envs),
               _env(q, 3)]
        return self._call(2, ops, envs, gait, previous)

    def body_velocity(self, shp: SwimShape2D, xc, q):
        """``b = sum_k q_k e_k + (u_def - c . e)`` on the window of ``shp`` (stage 2), far values elsewhere."""
        _register()
        xc = _env(xc, 2)
        envs = xc.shape[0]
        full = _sds((envs,) + tuple(self.grid.shape))
        attrs = _grid_attrs(self.grid)
        attrs.update({"npoints": np.int64(self.npoints), "nvert": np.int64(self.nvert),
                      "win0": np.int64(self.window[0]), "win1": np.int64(self.window[1])})
        r = jax.ffi.ffi_call("fluidcraft_body2d_swimmer_body", [full, full])(shp.work, xc, _env(q, 3), **attrs)
        return (r[0], r[1])

    def schur_attrs(self) -> dict:
        a = _grid_attrs(self.grid)
        a.update({"kind": np.int64(0), "npoints": np.int64(self.npoints), "nvert": np.int64(self.nvert),
                  "win0": np.int64(self.window[0]), "win1": np.int64(self.window[1])})
        return a


# --------------------------------------------------------------------------- rigid circle

class CircleShape2D(NamedTuple):
    mu0: tuple
    mu1n: tuple
    body: tuple
    mass: jax.Array        # (E, 3, 3)
    start: jax.Array       # (E, 2) int32
    own: jax.Array         # window (E, W0, W1) uint8: bit 0, 1 own on the 0-, 1-faces, bit 2 own_c
    work: jax.Array
    band: tuple
    w: tuple
    live_c: jax.Array
    dead: jax.Array


class CircleGeom2D:
    """A free rigid circle of radius ``radius`` with fixed walls, on its window (B14, B4).

    ``walls`` is ``None`` or ``(d, n, b, dc)``: the walls' distance ``d[d]``,
    normal ``n[d][e]`` and velocity ``b[d]`` on the d-faces and the distance
    ``dc`` at the centres, full-grid arrays as ``fluidcraft.ref.free_body`` builds them.
    """

    def __init__(self, grid: Grid, radius: float, eps: float, walls=None, margin_cells: int = 8,
                 window=None):
        self.grid = grid
        self.radius = float(radius)
        self.eps = float(eps)
        self.walls = walls
        self.window = tuple(int(w) for w in (window or window_shape(grid, radius, eps, margin_cells)))

    def workspace_bytes(self, envs: int) -> int:
        _register()
        return int(extension().rigid_workspace_bytes(envs, *self.window))

    def shape(self, xc, q, previous: CircleShape2D | None = None) -> CircleShape2D:
        _register()
        xc = _env(xc, 2)
        envs = xc.shape[0]
        n0, n1 = self.grid.shape
        w0, w1 = self.window
        ops = []
        if self.walls is not None:
            d, n, b, dc = self.walls
            ops += [jnp.asarray(x, FLOAT)[None] for x in (d[0], d[1], n[0][0], n[0][1], n[1][0], n[1][1],
                                                          b[0], b[1], dc)]
        ops += [xc, _env(q, 3)]
        aliases = None
        if previous is not None:
            aliases = {len(ops) + k: k for k in range(8)}
            aliases.update({len(ops) + 8: 13, len(ops) + 9: 14, len(ops) + 10: 15, len(ops) + 11: 16,
                            len(ops) + 12: 12})
            ops += [*previous.mu0, *previous.mu1n[0], *previous.mu1n[1], *previous.body,
                    jnp.stack(previous.band), jnp.stack(previous.w), previous.live_c, previous.dead,
                    previous.work]
        full = _sds((envs, n0, n1))
        results = ([full] * 8 + [_sds((envs, 15)), _sds((envs, 4), jnp.int32), _sds((envs, 2), jnp.int32),
                                 _sds((envs, w0, w1), jnp.uint8),
                                 _sds((self.workspace_bytes(envs),), jnp.uint8),
                                 _sds((2, envs, n0, n1), jnp.uint8), _sds((2, envs, n0, n1)), full,
                                 _sds((envs, n0, n1), jnp.uint8)])
        attrs = _grid_attrs(self.grid)
        attrs.update({"win0": np.int64(w0), "win1": np.int64(w1), "radius": np.float64(self.radius),
                      "eps": np.float64(self.eps), "walls": np.int64(int(self.walls is not None)),
                      "incremental": np.int64(int(previous is not None))})
        r = jax.ffi.ffi_call("fluidcraft_body2d_rigid_shape", results, input_output_aliases=aliases)(*ops, **attrs)
        return CircleShape2D(mu0=(r[0], r[1]), mu1n=((r[2], r[3]), (r[4], r[5])), body=(r[6], r[7]),
                          mass=r[8][:, 3:12].reshape(-1, 3, 3), start=r[9][:, 0:2], own=r[11],
                          work=r[12], band=(r[13][0], r[13][1]),
                          w=(r[14][0], r[14][1]), live_c=r[15], dead=r[16])

    def schur_attrs(self) -> dict:
        a = _grid_attrs(self.grid)
        a.update({"kind": np.int64(1), "npoints": np.int64(0), "nvert": np.int64(0),
                  "win0": np.int64(self.window[0]), "win1": np.int64(self.window[1])})
        return a


# --------------------------------------------------------------------------- Schur parts

def influence(body, shp, xc, coef: float):
    """``(ws, rhs)``: ``ws[k][d] = coef mix(0, b = e_k)`` and ``rhs[k] = live ? D ws[k] : 0`` (full grid).

    ``body`` is a :class:`SwimGeom2D` or :class:`CircleGeom2D` and ``shp`` its shape;
    the swimmer masks by the live cells after pinning, the rigid path does not.
    """
    _register()
    xc = _env(xc, 2)
    envs = xc.shape[0]
    full = _sds((envs,) + tuple(body.grid.shape))
    attrs = body.schur_attrs()
    attrs["coef"] = np.float64(coef)
    r = jax.ffi.ffi_call("fluidcraft_body2d_influence", [full] * 9)(
        shp.mu0[0], shp.mu0[1], shp.mu1n[0][0], shp.mu1n[0][1], shp.mu1n[1][0], shp.mu1n[1][1],
        shp.work, xc, **attrs)
    return ((r[0], r[1]), (r[2], r[3]), (r[4], r[5])), (r[6], r[7], r[8])


class SchurResult2D(NamedTuple):
    imp: jax.Array       # (E, 3) generalized impulse of the stage field
    d_imp: jax.Array     # (E, 3, 3) d_imp[j][k] = dQ_j / dv_k
    dv: jax.Array        # (E, 3)
    v_new: jax.Array     # (E, 3) v_star + dv
    imp_new: jax.Array   # (E, 3) imp + d_imp dv


def impulse(body, shp, xc, mixed, fref, ws, phis, mass, mass_n, q_base, v_star, q_n, q_half, *,
            s: float, dt: float, coef: float, force=(0.0, 0.0, 0.0), deforming: bool = True,
            return_sums: bool = False):
    """Impulses in fixed order and the Schur solve of one stage (``stage()`` after the solve).

    ``phis`` are the pressure potential and the three influence potentials,
    full-grid arrays ``(E, n0, n1)``; ``mass`` the stage's and ``mass_n`` the
    step's first mass matrix ``(E, 3, 3)``.
    """
    _register()
    xc = _env(xc, 2)
    envs = xc.shape[0]
    attrs = body.schur_attrs()
    attrs.update({"s": np.float64(s), "dt": np.float64(dt), "coef": np.float64(coef),
                  "f0": np.float64(force[0]), "f1": np.float64(force[1]), "f2": np.float64(force[2]),
                  "deforming": np.int64(int(deforming))})
    npart = int(extension().schur_part_doubles(body.window[0], body.window[1], envs))
    results = [_sds((envs, 3)), _sds((envs, 9)), _sds((envs, 3)), _sds((envs, 3)), _sds((envs, 3)),
               _sds((npart,))]
    ops = [mixed[0], mixed[1], fref[0], fref[1], ws[0][0], ws[0][1], ws[1][0], ws[1][1], ws[2][0], ws[2][1],
           *phis, shp.mu0[0], shp.mu0[1], shp.work, xc,
           jnp.asarray(mass, FLOAT).reshape(envs, 9), jnp.asarray(mass_n, FLOAT).reshape(envs, 9),
           _env(q_base, 3), _env(v_star, 3), _env(q_n, 3), _env(q_half, 3)]
    r = jax.ffi.ffi_call("fluidcraft_body2d_impulse", results)(*ops, **attrs)
    out = SchurResult2D(r[0], r[1].reshape(envs, 3, 3), r[2], r[3], r[4])
    if return_sums:
        # the 28 window sums of the stage (stage-2 results), per environment: field x 7
        return out, window_sums(r[5], body.window, envs)
    return out


def window_sums(part, window, envs: int):
    """The 28 window sums of :func:`impulse` from its scratch (fields x 7, before the volume factor)."""
    p1 = 1
    while p1 < window[0] * window[1]:
        p1 <<= 1
    p1 = max(p1 // 8, 1)
    start = 28 * p1 * envs
    return part[start:start + 28 * envs].reshape(envs, 4, 7)


def field_update(body, shp, xc, u, phi, ws, phik, dv):
    """``u_d + sum_k dv_k (w_k - mu0 G_d phi_k)`` and ``phi + sum_k dv_k phi_k`` (full grid)."""
    _register()
    xc = _env(xc, 2)
    envs = xc.shape[0]
    full = _sds((envs,) + tuple(body.grid.shape))
    r = jax.ffi.ffi_call("fluidcraft_body2d_field_update", [full] * 3)(
        u[0], u[1], phi, ws[0][0], ws[0][1], ws[1][0], ws[1][1], ws[2][0], ws[2][1], *phik,
        shp.mu0[0], shp.mu0[1], shp.work, xc, _env(dv, 3), **body.schur_attrs())
    return (r[0], r[1]), r[2]
