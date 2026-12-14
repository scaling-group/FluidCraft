"""A fixed NACA 0012 at Re = 1000 and 10 degrees angle of attack on static nested grids (2D).

Units: chord c = 1, free stream U = 1 along x, rho = 1, nu = 1e-3, time in c / U. Other Reynolds numbers: the
knob ``re`` (``fluidcraft score --spec``) and the key ``re=`` of the command line set nu = 1 / re; every report
carries ``re``. The airfoil is
turned nose up by the angle of attack about its quarter-chord point, which sits on a vertex of
the coarsest grid; drag is the force along x, lift the force along y, both over rho U^2 c / 2.

Section: y_t = 5 t (0.2969 sqrt(x) - 0.1260 x - 0.3516 x^2 + 0.2843 x^3 + a4 x^4), t = 0.12:
``te="blunt"`` is the standard formula (a4 = -0.1015, trailing edge 0.00252 c thick), ``"sharp"`` the
closed one (a4 = -0.1036), as in ``tests/comparisons/openfoam/naca0012/make_case.py``. The signed distance is
computed once on the host: the exact distance to the outline as a closed polyline of ``2 OUTLINE``
segments (cosine spacing from the nose), negative inside, the normal along the line to the
nearest point; farther than ``FAR`` from the section's bounding box only a positive lower bound
is stored (the immersion reads the distance within one band width).

Domain and conditions (fluidcraft.ref.nested, as schaefer_turek_nested_2d): the coarsest level is a box of 224 x 224 cells
of spacing 8 c / 45 (39.8 c each way) with the quarter-chord point at its centre: uniform inflow
(U, 0) 19.9 c ahead, convective outflow (speed U) 19.9 c behind, free-slip sides 19.9 c above
and below. The OpenFOAM set-up it is compared with has a C mesh of radius 20 c with free-stream
conditions all around and the free stream turned instead of the airfoil; the differences are the
shape of the outer boundary, the slip sides and the inflow that fixes both velocity components.

Levels: the finest spacing is c / n; every patch has half the spacing of its parent. The boxes
(``BOXES``, in units of 2 c / 45 from the quarter-chord point) are fixed in space, so n = 90, 180,
360 is a refinement of every region by two with 4, 5 and 6 patches: the finest box reaches
0.76 c ahead, 2.27 c behind, 0.71 c below and 0.62 c above the quarter-chord point, the next ones
are twice as large each; n = 45 (3 patches) is for tests.

Immersion: BDIM (``fluidcraft.ref.bdim.mix``) on the finest level, half band ``EPS_CELLS``;
``wall_shift`` adds the sigma-dependent shift of the signed distance (``bdim.wall_offset_cells``).
Convection: ``"quick"`` (``fluidcraft.ref.ops.CONVECTION["quick"]``, the default scheme) or
``"central"``; with a wide scheme the coarsest level keeps the central one within
``fluidcraft.ref.boundary.EDGE_CELLS`` cells of the domain boundary, where the ghost layers beyond the
first hold no flow values for the wider stencil (:func:`fluidcraft.ref.boundary.edge_convection`).

Forces: the momentum exchange of :mod:`fluidcraft.cases.flows.schaefer_turek_nested_2d` on the finest level (faces and cells
within ``OWN_MARGIN`` of the outline), labelled at the middle of the step.

Statistics (:func:`statistics`, the algorithm of ``tests/comparisons/openfoam/naca0012/post.py``): the window
is cut to whole lift periods, from the first to the last upward crossing of C_l through its
window mean; means are trapezoid integrals over that span; f = periods / span; ``st_chord`` =
f c / U and ``st_sin_alpha`` = f c sin(alpha) / U.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import bdim, nested, ops
from fluidcraft.ref.boundary import EDGE_CELLS, Side, edge_convection, net_outflux  # noqa: F401 (EDGE_CELLS: its earlier home)
from fluidcraft.cases.common.convection_scheme import NAMES as _CONV_NAMES
from fluidcraft.cases.common.convection_scheme import entry as _entry
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells

ALPHA_DEG = 10.0
NU = 1e-3
U = 1.0
RHO = 1.0
THICKNESS = 0.12
COEFFS = (0.2969, -0.1260, -0.3516, 0.2843)
A4 = {"blunt": -0.1015, "sharp": -0.1036}
OUTLINE = 600                # segments per surface of the outline polyline
FAR = 0.08                   # beyond this distance from the bounding box only a lower bound is kept
UNIT = 2.0 / 45.0            # c; the boxes are whole numbers of it
COARSE_CELLS, COARSE_GHOST = 224, 16
H_COARSE = 4.0 * UNIT
QUARTER = (0.5 * COARSE_CELLS * H_COARSE, 0.5 * COARSE_CELLS * H_COARSE)
# ((x_lo, x_hi), (y_lo, y_hi)) in UNIT from the quarter-chord point, finest first
BOXES = (((-17, 51), (-16, 14)), ((-34, 102), (-32, 28)), ((-68, 204), (-64, 56)),
         ((-136, 384), (-128, 112)), ((-272, 412), (-256, 224)), ((-432, 432), (-432, 432)))
LEVELS = {45: 3, 90: 4, 180: 5, 360: 6}       # n (cells per chord on the finest level): patches
# stored sizes of the patches are multiples of this, so that the patch V-cycle can halve them down to
# at most ``multigrid.DENSE_MAX`` cells (n = 180 with 8: 552 x 248 stops at 69 x 31, too many)
ALIGN = {45: 8, 90: 8, 180: 16, 360: 32}
EPS_CELLS = 1.0
OWN_MARGIN = 0.05
CFL = 0.2                    # dt <= CFL h / U (the flow reaches about 1.4 U over the nose)
SIGMA_MAX = 0.125
T_END = 100.0
WINDOW = 40.0
REFERENCE = {"c_l": (0.4158, 0.4180, 0.4188, 0.4192), "c_d": (0.1648, 0.1650, 0.1651, 0.1647),
             "labels": ("Kurtulus coarse", "Kurtulus medium", "Kurtulus fine", "Mittal & Tezduyar 1994"),
             "band_2_percent": {"c_l": (0.410, 0.427), "c_d": (0.162, 0.168)}}


# --------------------------------------------------------------------------- the section

def half_thickness(x, te: str):
    a0, a1, a2, a3 = COEFFS
    x = np.asarray(x, dtype=np.float64)
    return 5.0 * THICKNESS * (a0 * np.sqrt(x) + a1 * x + a2 * x ** 2 + a3 * x ** 3 + A4[te] * x ** 4)


def outline(te: str) -> np.ndarray:
    """The closed outline in the section's own frame (nose at the origin), counter-clockwise from the upper edge end."""
    x = 0.5 * (1.0 - np.cos(np.pi * np.arange(OUTLINE + 1) / OUTLINE))
    y = np.maximum(half_thickness(x, te), 0.0)
    upper = np.column_stack([x[::-1], y[::-1]])          # trailing edge -> nose
    lower = np.column_stack([x[1:], -y[1:]])              # nose -> trailing edge
    return np.concatenate([upper, lower], axis=0)


def to_section(points):
    """Lab coordinates -> the section's frame (the airfoil is turned nose up about its quarter chord)."""
    a = math.radians(ALPHA_DEG)
    rx, ry = np.asarray(points[0]) - QUARTER[0], np.asarray(points[1]) - QUARTER[1]
    return 0.25 + rx * math.cos(a) - ry * math.sin(a), rx * math.sin(a) + ry * math.cos(a)


def to_lab(x, y):
    a = math.radians(ALPHA_DEG)
    return (QUARTER[0] + (x - 0.25) * math.cos(a) + y * math.sin(a),
            QUARTER[1] - (x - 0.25) * math.sin(a) + y * math.cos(a))


def sdf(points, te: str):
    """``(distance, (n_x, n_y))`` of the airfoil at lab points: negative inside, the normal points outwards."""
    shape = np.asarray(points[0]).shape
    xs, ys = (np.asarray(c, dtype=np.float64).ravel() for c in to_section(points))
    ymax = float(np.max(half_thickness(np.linspace(0.0, 1.0, 2001), te)))
    # a lower bound of the distance: to the bounding box [0, 1] x [-ymax, ymax]
    bx = np.maximum(np.maximum(-xs, xs - 1.0), 0.0)
    by = np.maximum(np.abs(ys) - ymax, 0.0)
    box = np.hypot(bx, by)
    dist = np.maximum(box, FAR)
    nx = np.where(box > 0.0, np.sign(xs - 0.5) * bx, 0.0)
    ny = np.where(box > 0.0, np.sign(ys) * by, 1.0)
    near = np.nonzero(box < FAR)[0]
    if near.size:
        poly = outline(te)
        a, b = poly, np.roll(poly, -1, axis=0)
        keep = np.linalg.norm(b - a, axis=1) > 0.0          # the closed edge joins two equal points
        a, b = a[keep], b[keep]
        ab = b - a
        ab2 = np.sum(ab * ab, axis=1)
        for chunk in np.array_split(near, max(1, near.size // 1024)):
            p = np.column_stack([xs[chunk], ys[chunk]])
            ap = p[:, None, :] - a[None, :, :]
            t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0)
            q = a[None, :, :] + t[:, :, None] * ab[None, :, :]
            d2 = np.sum((p[:, None, :] - q) ** 2, axis=2)
            k = np.argmin(d2, axis=1)
            rows = np.arange(chunk.size)
            qk = q[rows, k]
            d = np.sqrt(d2[rows, k])
            x, y = p[:, 0], p[:, 1]
            inside = (x > 0.0) & (x < 1.0) & (np.abs(y) < half_thickness(np.clip(x, 0.0, 1.0), te))
            sign = np.where(inside, -1.0, 1.0)
            # on the outline itself: the normal of the nearest segment (the outline runs counter-clockwise)
            seg = ab[k]
            fallback = np.column_stack([seg[:, 1], -seg[:, 0]]) / np.linalg.norm(seg, axis=1)[:, None]
            safe = np.where(d > 1e-14, d, 1.0)
            direction = np.where((d > 1e-14)[:, None], sign[:, None] * (p - qk) / safe[:, None], fallback)
            dist[chunk] = sign * d
            nx[chunk], ny[chunk] = direction[:, 0], direction[:, 1]
    norm = np.hypot(nx, ny)
    norm = np.where(norm > 0.0, norm, 1.0)
    nx, ny = nx / norm, ny / norm
    a = math.radians(ALPHA_DEG)                              # the normal back to the lab frame
    lx = nx * math.cos(a) + ny * math.sin(a)
    ly = -nx * math.sin(a) + ny * math.cos(a)
    return dist.reshape(shape), (lx.reshape(shape), ly.reshape(shape))


# --------------------------------------------------------------------------- grids

def make_nested(n: int, grow=None) -> nested.NestedGrid:
    """The composite grid with ``n`` cells per chord on the finest level (a key of ``LEVELS``).

    ``grow = (level, dx, dy)`` moves the downstream and the upper edge of the box of ``level`` outward
    by ``dx`` and ``dy`` (in ``UNIT``): a test grid whose box corner sits elsewhere.
    """
    patches = LEVELS[n]
    units = list(BOXES)
    if grow is not None:
        level, dx, dy = (int(v) for v in grow)
        (x0, x1), (y0, y1) = units[level]
        units[level] = ((x0, x1 + dx), (y0, y1 + dy))
    coarse = Grid.bounded((COARSE_CELLS, COARSE_CELLS), H_COARSE, ghost=(COARSE_GHOST, COARSE_GHOST))
    boxes, origin, hp = [], (0.0, 0.0), H_COARSE
    for j in range(patches - 1, -1, -1):                     # the coarsest patch first
        lower, extent, new_origin = [], [], []
        for d in range(2):
            lo, hi = units[j][d]
            a = (QUARTER[d] + lo * UNIT - origin[d]) / hp
            e = (hi - lo) * UNIT / hp
            if abs(a - round(a)) > 1e-9 or abs(e - round(e)) > 1e-9:
                raise ValueError(f"box {j} does not sit on the cells of its parent (n = {n})")
            lower.append(int(round(a)))
            extent.append(int(round(e)))
            new_origin.append(QUARTER[d] + lo * UNIT)
        boxes.append((tuple(lower), tuple(extent)))
        origin, hp = tuple(new_origin), 0.5 * hp
    nst = nested.nest(coarse, boxes, align=ALIGN[n])
    if abs(nst.grids[0].h * n - 1.0) > 1e-12:
        raise ValueError(f"finest spacing {nst.grids[0].h} is not 1 / {n}")
    if any(g.shape == coarse.shape for g in nst.grids[:-1]):
        raise ValueError("a patch has the stored shape of the coarsest level (the convection switch tells them apart by shape)")
    return nst


def boundary_conditions():
    def stream(points):
        x = np.asarray(points[0])
        return (np.full_like(x, U), np.zeros_like(x))
    return ((Side("inflow", stream), Side("outflow", speed=U)), (Side("slip"), Side("slip")))


def make_convection(name: str | None, top: Grid, central_below: float | None = None):
    """One operator for every level of the airfoil grids, told apart by the stored shape.

    ``central`` as it is (``ops.convection_central``); any other scheme (``None``: the default one)
    acts on the patches as it is and on the coarsest level with the central scheme near the domain
    boundary (:func:`fluidcraft.ref.boundary.edge_convection`, the treatment that was written here first).
    ``central_below``, a switch of this bench: levels with a spacing below it keep the central
    scheme, the wide scheme acts only on the coarser ones (the step hands every level its own spacing).
    """
    name = ops.convection_name(name)
    if name == "central":
        return ops.convection_central
    wide = ops.CONVECTION[name]
    edged = edge_convection(top, wide)

    def convection(u, h: float):
        if central_below is not None and h < central_below * (1.0 - 1e-9):
            return ops.convection_central(u, h)
        return edged(u, h) if u[0].shape == top.shape else wide(u, h)

    return convection


def fixed_dt(h: float, nu: float = NU) -> tuple[float, int]:
    limit = min(CFL * h / U, SIGMA_MAX * h * h / nu)
    per_unit = int(math.ceil(1.0 / limit - 1e-9))
    return 1.0 / per_unit, per_unit


def geometry_frame(te: str = "sharp") -> dict:
    """Where this case puts a geometry program's body (the parameters of ``fluidcraft.geometry`` shape naca4_2d)."""
    return {"chord": 1.0, "thickness": THICKNESS, "te": te, "alpha_deg": ALPHA_DEG, "pivot": QUARTER,
            "pivot_chord": 0.25, "outline": OUTLINE, "far": FAR}


def measure(nst: nested.NestedGrid, te: str, wall_sigma: float | None = None, shape=None) -> bdim.Immersion:
    """The airfoil's BDIM data on the faces of level 0; with ``wall_sigma`` the distance is shifted as in ``bdim.measure``.

    ``shape = (sdf(points), velocity(points))`` replaces the airfoil of this module (a bound geometry program)."""
    grid = nst.grids[0]
    shift = 0.0 if wall_sigma is None else bdim.wall_offset_cells(wall_sigma, EPS_CELLS) * grid.h
    distance, normal, body = [], [], []
    for d in range(grid.ndim):
        dist, n_d = sdf(nst.faces(0, d), te) if shape is None else shape[0](nst.faces(0, d))
        distance.append(jnp.asarray(dist + shift))
        normal.append(tuple(jnp.asarray(c) for c in n_d))
        body.append(jnp.zeros(grid.shape) if shape is None else jnp.asarray(shape[1](nst.faces(0, d))[d]))
    return bdim.immersion(distance, normal, body, EPS_CELLS * grid.h, jnp.zeros(grid.shape))


# --------------------------------------------------------------------------- statistics

def _crossings(t, y):
    k = np.nonzero((y[:-1] < 0.0) & (y[1:] >= 0.0))[0]
    return t[k] - y[k] * (t[k + 1] - t[k]) / (y[k + 1] - y[k])


def _mean_between(t, y, a, b):
    sel = (t >= a) & (t <= b)
    ts = np.concatenate([[a], t[sel], [b]])
    ys = np.concatenate([[np.interp(a, t, y)], y[sel], [np.interp(b, t, y)]])
    return float(np.sum(0.5 * (ys[1:] + ys[:-1]) * np.diff(ts)) / (b - a))


def statistics(t, cd, cl, t0: float, t1: float) -> dict:
    """Means, amplitudes and frequency over the whole lift periods of [t0, t1] (see the module docstring)."""
    t, cd, cl = (np.asarray(v, dtype=np.float64) for v in (t, cd, cl))
    sel = (t >= t0) & (t <= t1)
    ts, cds, cls = t[sel], cd[sel], cl[sel]
    out = {"window": [float(t0), float(t1)], "periods": 0}
    if ts.size < 4:
        out["periodic"] = False
        return out
    ups = _crossings(ts, cls - cls.mean())
    out["periods"] = int(max(len(ups) - 1, 0))
    if len(ups) < 3:
        out.update({"periodic": False, "c_l_mean": float(cls.mean()), "c_d_mean": float(cds.mean())})
        return out
    a, b = float(ups[0]), float(ups[-1])
    full = (ts >= a) & (ts <= b)
    periods = np.diff(ups)
    f = (len(ups) - 1) / (b - a)
    half = float(ups[(len(ups) - 1) // 2])
    out.update({
        "periodic": True, "span": [a, b],
        "c_l_mean": _mean_between(ts, cls, a, b), "c_d_mean": _mean_between(ts, cds, a, b),
        "c_l_amplitude": float(0.5 * (cls[full].max() - cls[full].min())),
        "c_d_amplitude": float(0.5 * (cds[full].max() - cds[full].min())),
        "c_l_max": float(cls[full].max()), "c_l_min": float(cls[full].min()),
        "frequency": float(f), "st_chord": float(f), "st_sin_alpha": float(f * math.sin(math.radians(ALPHA_DEG))),
        "period_mean": float(periods.mean()), "period_min": float(periods.min()), "period_max": float(periods.max()),
        "halves": {"c_l_mean": [_mean_between(ts, cls, a, half), _mean_between(ts, cls, half, b)],
                   "c_d_mean": [_mean_between(ts, cds, a, half), _mean_between(ts, cds, half, b)]},
    })
    return out


# --------------------------------------------------------------------------- states and fields

def save_state(path, nst: nested.NestedGrid, u, phi, t: float, steps: int, series: dict) -> None:
    arrays = {"t": t, "steps": steps, "levels": nst.levels, "h0": nst.grids[0].h,
              "series_t": np.asarray(series["t"]), "series_c_d": np.asarray(series["c_d"]),
              "series_c_l": np.asarray(series["c_l"])}
    for l in range(nst.levels):
        arrays[f"phi{l}"] = np.asarray(phi[l])
        for d in range(2):
            arrays[f"u{l}_{d}"] = np.asarray(u[l][d])
    np.savez(path, **arrays)


def load_state(path, nst: nested.NestedGrid):
    data = np.load(path)
    if int(data["levels"]) != nst.levels or abs(float(data["h0"]) - nst.grids[0].h) > 1e-15:
        raise ValueError("the saved state belongs to another grid")
    u = [tuple(jnp.asarray(data[f"u{l}_{d}"]) for d in range(2)) for l in range(nst.levels)]
    phi = [jnp.asarray(data[f"phi{l}"]) for l in range(nst.levels)]
    series = {"t": data["series_t"].tolist(), "c_d": data["series_c_d"].tolist(), "c_l": data["series_c_l"].tolist()}
    return u, phi, float(data["t"]), int(data["steps"]), series


def save_fields(path, nst: nested.NestedGrid, u, te: str, t: float) -> None:
    """The final velocity of every level (float32) with its placement, for the vorticity picture."""
    arrays = {"levels": nst.levels, "t": t, "te": te, "alpha_deg": ALPHA_DEG, "quarter": np.asarray(QUARTER)}
    for l, grid in enumerate(nst.grids):
        arrays[f"h{l}"] = grid.h
        arrays[f"origin{l}"] = np.asarray(nst.origins[l])
        arrays[f"ghost{l}"] = np.asarray(grid.ghost)
        arrays[f"cells{l}"] = np.asarray(grid.cells)
        for d in range(2):
            arrays[f"u{l}_{d}"] = np.asarray(u[l][d], dtype=np.float32)
    np.savez_compressed(path, **arrays)


# --------------------------------------------------------------------------- the run

def simulate(n: int, te: str = "sharp", convection: str | None = None, wall_shift: bool = True,
             t_end: float = T_END, tol: float = 1e-10, init_from=None, save_to=None, fields_to=None,
             budget: float | None = None, trace: bool = False, central_levels: int = 0, grow=None,
             dumps=(), reflux: bool = False, log=None, geometry: dict | None = None,
             re: float | None = None) -> dict:
    """March the airfoil on the grid ``n`` to ``t_end`` (c / U) or until the wall-clock ``budget`` (seconds).

    ``central_levels``: with a wide scheme, that many of the finest levels keep the central scheme.
    ``reflux``: the refluxed momentum right-hand side of ``nested.make_step`` (central scheme only).
    ``grow``: see :func:`make_nested`. ``dumps``: times at which the velocity of every level is saved
    beside ``fields_to`` (``..._fields_t<time>.npz``); a time inside a unit is reached by a separate
    march from the start of that unit, the main march is not touched.

    ``trace``: if the run stops being finite, the last time unit is marched again from its start in
    chunks of ``TRACE_CHUNK`` steps; after each chunk the largest velocity of every level and where
    it sits are recorded (``blowup`` in the report), and the fields of the last finite chunk are the
    ones saved for the picture.

    ``geometry`` (default ``None``: the airfoil of this module) is a case spec's ``[geometry]`` table: the body
    is that program (:mod:`fluidcraft.geometry`), its parameters defaulting to this case's
    (:func:`geometry_frame` with ``te``), measured once with its surface velocity at t = 0. The coefficients
    keep the chord as their reference length; the boxes of the nested grids stay where they are.

    ``re`` (default ``None``: Re 1000, ``NU``) is the Reynolds number U c / nu; the viscosity is 1 / re (c = U = 1),
    which for re = 1000 is ``NU`` to the last bit.
    """
    clock0 = time.perf_counter()
    nu = NU if re is None else 1.0 / float(re)
    re_value = 1.0 / NU if re is None else float(re)
    convection = ops.convection_name(convection)
    nst = make_nested(n, grow)
    fine, top = nst.grids[0], nst.grids[-1]
    h = fine.h
    dt, per_unit = fixed_dt(h, nu)
    sigma = nu * dt / (h * h)
    bc = boundary_conditions()
    start = time.perf_counter()
    if geometry is None:
        shape, geometry_info = None, None
        body_sdf = lambda points: sdf(points, te)      # noqa: E731
    else:
        from fluidcraft.geometry import bind_block

        g_sdf, g_velocity, geometry_info = bind_block(geometry, geometry_frame(te))
        shape, body_sdf = (g_sdf, g_velocity), g_sdf
    imm = measure(nst, te, sigma if wall_shift else None, shape)
    measure_seconds = time.perf_counter() - start
    step = nested.make_step(nst, nu, dt, bc, tol=tol, immerse=bdim.mix,
                            convection=make_convection(
                                convection, top, nst.grids[central_levels].h if central_levels else None),
                            reflux=reflux)
    if init_from is None:
        u = []
        for g in nst.grids:
            u.append((jnp.full(g.shape, U), jnp.zeros(g.shape)))
        u = nested.average_down(nst, u)
        _, phi = nested.zeros(nst)
        t, steps0, series = 0.0, 0, {"t": [], "c_d": [], "c_l": []}
    else:
        u, phi, t, steps0, series = load_state(init_from, nst)

    own_f = [jnp.asarray(body_sdf(nst.faces(0, d))[0] < OWN_MARGIN, dtype=jnp.float64) for d in range(2)]
    own_c = jnp.asarray(body_sdf(nst.centres(0))[0] < OWN_MARGIN, dtype=jnp.float64)
    vol = h * h
    scale = 2.0 / (RHO * U * U)

    def impulse(mu, f, mixed, phi_):
        out = []
        for j in range(2):
            flux = tuple(mu[d] if d == j else jnp.zeros_like(mu[d]) for d in range(2))
            out.append(vol * ops.fixed_sum(own_f[j] * (mixed[j] - f[j]))
                       + vol * ops.fixed_sum(own_c * phi_ * ops.divergence(flux, h)))
        return jnp.stack(out)

    def segment(u, phi, imm, weights, length=per_unit):
        comp = nested.CompositeProjection(nst, weights, tol)       # from traced weights (see nested.CompositeProjection)
        mu = weights[0]

        def body(carry, _):
            u, phi = carry
            u_new, phi, st = step(u, phi, imm, comp)
            q = 0.5 * impulse(mu, st["f1"][0], st["mixed1"][0], st["phi1"][0]) \
                + impulse(mu, st["w"][0], st["mixed2"][0], st["phi2"][0])
            return (u_new, phi), {"force": -RHO * q / dt, "iterations": st["iterations"]}

        (u, phi), hist = jax.lax.scan(body, (u, phi), None, length=length)
        return u, phi, hist

    weights = nested.poisson_weights(nst, imm.mu0)
    start = time.perf_counter()
    run = jax.jit(segment).lower(u, phi, imm, weights).compile()
    compile_seconds = time.perf_counter() - start

    seconds, steps, iters, stopped = 0.0, 0, [], "t_end"
    units = []
    blowup = None
    dumped = []

    def dump(velocity, when):
        if fields_to is None:
            return
        target = str(fields_to).replace("_fields.npz", f"_fields_t{when:g}.npz")
        save_fields(target, nst, velocity, te, when)
        dumped.append({"t": when, "file": target})

    while t < t_end - 1e-9:
        for when in dumps:                          # a time inside the coming unit: a march of its own
            k = int(round((when - t) / dt))
            if 0 < k < per_unit:
                part = jax.jit(lambda u, phi, imm, weights, k=k: segment(u, phi, imm, weights, k))
                dump(jax.block_until_ready(part(u, phi, imm, weights))[0], t + k * dt)
        a = time.perf_counter()
        before = (u, phi, t)
        u, phi, hist = jax.block_until_ready(run(u, phi, imm, weights))
        unit_seconds = time.perf_counter() - a
        seconds += unit_seconds
        f = np.asarray(hist["force"]) * scale
        series["t"].extend((t + dt * (np.arange(per_unit) + 0.5)).tolist())
        series["c_d"].extend(f[:, 0].tolist())
        series["c_l"].extend(f[:, 1].tolist())
        it = np.asarray(hist["iterations"])
        iters.append(it)
        t += 1.0
        steps += per_unit
        units.append({"t": t, "c_d": float(f[:, 0].mean()), "c_l": float(f[:, 1].mean()),
                      "seconds": unit_seconds, "iterations_mean": float(it.mean()), "iterations_max": int(it.max())})
        units[-1]["levels"] = level_maxima(nst, u, nu)   # per time unit: the largest velocity of every level
        for when in dumps:
            if abs(when - t) < 0.5 * dt:
                dump(u, t)
        if not np.all(np.isfinite(f)):
            stopped = "not finite"
            if trace:
                blowup, u = trace_blowup(nst, segment, before, imm, weights, dt, log, nu)
            break
        if log is not None and (int(round(t)) % 5 == 0 or t >= t_end - 1e-9):
            log(f"n={n} te={te} conv={convection} t={t:.0f} c_d={units[-1]['c_d']:.5f} c_l={units[-1]['c_l']:.5f} "
                f"{unit_seconds:.1f}s/unit it={units[-1]['iterations_mean']:.2f}")
        if budget is not None and t < t_end - 1e-9 and time.perf_counter() - clock0 + 1.5 * unit_seconds > budget:
            stopped = "budget"
            break

    its = np.concatenate(iters, axis=0) if iters else np.zeros((0, 2))
    live = [nested.valid_cells(nst, l) & ~np.asarray(dead_cells(weights[l])) for l in range(nst.levels)]
    div = nested.divergence(nst, u)
    max_div = max(float(np.max(np.abs(np.asarray(d)[m]))) for d, m in zip(div, live)) * h / U
    t_fields = blowup["t_last_finite"] if blowup is not None else t
    tt, cd, cl = (np.asarray(series[k]) for k in ("t", "c_d", "c_l"))
    finite = bool(np.all(np.isfinite(cd)) and np.all(np.isfinite(cl)))
    t1 = float(t)
    t0 = max(t1 - WINDOW, 0.5 * t1)
    composite = nst.cells()
    levels = [{"level": l, "h": g.h, "cells_per_chord": 1.0 / g.h, "cells": list(g.cells), "shape": list(g.shape),
               "origin": list(nst.origins[l]), "valid_cells": int(nested.valid_cells(nst, l).sum()),
               "sigma": nu * dt / (g.h * g.h), "courant_at_u": dt * U / g.h, "cell_reynolds_at_u": U * g.h / nu}
              for l, g in enumerate(nst.grids)]
    stride = max(1, len(tt) // 5000)
    a = math.radians(ALPHA_DEG)
    nose = (QUARTER[0] - 0.25 * math.cos(a), QUARTER[1] + 0.25 * math.sin(a))
    for row, g in zip(levels, nst.grids):          # the box of every level, chords from the leading edge
        row["box"] = [row["origin"][0] - nose[0], row["origin"][0] + g.lengths[0] - nose[0],
                      row["origin"][1] - nose[1], row["origin"][1] + g.lengths[1] - nose[1]]
    out = {
        "case": f"NACA 0012, Re {re_value:g}, alpha 10 deg", "convection_default": ops.convection_name(),
        "re": re_value, "nu": nu, "n": n, "te": te, "a4": A4[te],
        "te_thickness": float(2.0 * max(half_thickness(1.0, te), 0.0)), "te_thickness_cells": float(2.0 * max(half_thickness(1.0, te), 0.0) / h),
        "convection": convection, "central_levels": central_levels, "grow": None if grow is None else list(grow),
        "reflux": reflux,
        "wall_shift": wall_shift, "eps_cells": EPS_CELLS, "tol": tol,
        "wall_shift_cells": bdim.wall_offset_cells(sigma, EPS_CELLS) if wall_shift else None,
        "levels": levels, "patches": nst.levels - 1, "cells_composite": composite, "cells_stored": nst.stored(),
        "quarter_chord": list(QUARTER), "domain": list(top.lengths),
        "dt": dt, "steps_per_unit": per_unit, "sigma": sigma, "cfl": dt * U / h,
        "t_end": t1, "steps": steps, "steps_before": steps0, "stopped": stopped,
        "init_from": None if init_from is None else str(init_from),
        "seconds": seconds, "compile_seconds": compile_seconds, "measure_seconds": measure_seconds,
        "ms_per_step": 1e3 * seconds / max(steps, 1),
        "ns_per_cell_step": 1e9 * seconds / max(steps * composite, 1),
        "iterations_per_solve_mean": float(its.mean()) if its.size else None,
        "iterations_per_solve_max": int(its.max()) if its.size else None,
        "max_div": max_div, "net_outflux": float(net_outflux(u[-1], top)) / (U * top.lengths[1]),
        "finite": finite, "units": units, "blowup": blowup, "first_above": first_above(units, blowup),
        "dumps": dumped, "reference": REFERENCE,
        "statistics": statistics(tt, cd, cl, t0, t1) if finite and len(tt) else None,
        "earlier_window": statistics(tt, cd, cl, max(t0 - 0.5 * (t1 - t0), 0.0), t0) if finite and len(tt) else None,
        "definitions": {"c_l": "force along y / (0.5 rho U^2 c)", "c_d": "force along x / (0.5 rho U^2 c)",
                        "st_chord": "f c / U", "st_sin_alpha": "f c sin(alpha) / U",
                        "f": "whole lift periods in the window / their span"},
        "history": {"t": tt[::stride].tolist(), "c_d": cd[::stride].tolist(), "c_l": cl[::stride].tolist()},
    }
    if geometry_info is not None:
        out["geometry"] = geometry_info
    if save_to is not None:
        save_state(save_to, nst, u, phi, t, steps0 + steps, series)
        out["saved_to"] = str(save_to)
    if fields_to is not None:
        save_fields(fields_to, nst, u, te, t_fields)
        out["fields"] = str(fields_to)
    return out


TRACE_CHUNK = 10
ABOVE = 1.5                  # U; the nose of the airfoil reaches about 1.4 U in a sound run


def first_above(units: list, blowup=None, threshold: float = ABOVE) -> dict:
    """The first time unit (and, with a trace, the first chunk of ``TRACE_CHUNK`` steps) at whose end a level
    holds a velocity above ``threshold`` or a value that is not finite: the time and those levels."""
    def scan(records):
        for record in records:
            rows = [r for r in record.get("levels", []) if not r["finite"] or r["max"] > threshold]
            if rows:
                return {"t": record["t"], "levels": rows}
        return None

    out = {"threshold": threshold, "unit": scan(units)}
    if blowup is not None:
        out["chunk"] = scan(blowup["chunks"])
    return out


def level_maxima(nst: nested.NestedGrid, u, nu: float = NU) -> list:
    """Per level: the largest |u_x| or |u_y| over the faces of its valid cells (those no finer level covers),
    where it sits (chords from the leading edge, x along the stream), the cell Reynolds number
    max |u| h / nu, and whether every stored value of the level is finite."""
    a = math.radians(ALPHA_DEG)
    nose = (QUARTER[0] - 0.25 * math.cos(a), QUARTER[1] + 0.25 * math.sin(a))
    out = []
    for l in range(nst.levels):
        best, finite = None, True
        valid = nested.valid_cells(nst, l)
        for d in range(2):
            arr = np.abs(np.asarray(u[l][d]))
            if not np.all(np.isfinite(arr)):
                finite = False
            arr = np.where(np.isfinite(arr) & valid, arr, -1.0)
            i = np.unravel_index(int(np.argmax(arr)), arr.shape)
            x, y = (float(c[i]) for c in nst.faces(l, d))
            if best is None or arr[i] > best["max"]:
                best = {"max": float(arr[i]), "component": d, "x": x - nose[0], "y": y - nose[1]}
        best.update({"level": l, "finite": finite, "cell_reynolds": best["max"] * nst.grids[l].h / nu})
        out.append(best)
    return out


def trace_blowup(nst: nested.NestedGrid, segment, before, imm, weights, dt: float, log=None, nu: float = NU):
    """March again from ``before``, first in chunks of ``TRACE_CHUNK`` steps until the fields stop being
    finite, then the failing chunk once more step by step.

    Returns the record and the velocity of the last finite step. Per chunk and per step:
    :func:`level_maxima` and the solver iterations of the two solves of each step.
    """
    def show(tag, t, rows, it):
        if log is not None:
            log(f"trace {tag} t={t:.5f} it={np.asarray(it).mean():.1f} " + " ".join(
                f"L{r['level']}:{r['max']:.3g}@({r['x']:.2f},{r['y']:.2f}){'' if r['finite'] else '!'}" for r in rows))

    u, phi, t = before
    small = jax.jit(lambda u, phi, imm, weights: segment(u, phi, imm, weights, TRACE_CHUNK))
    chunks, good = [], (u, phi, t)
    for k in range(10 ** 6):
        u, phi, hist = jax.block_until_ready(small(u, phi, imm, weights))
        t += TRACE_CHUNK * dt
        rows = level_maxima(nst, u, nu)
        it = np.asarray(hist["iterations"])
        ok = all(r["finite"] for r in rows)
        chunks.append({"t": t, "finite": ok, "iterations_mean": float(it.mean()), "iterations_max": int(it.max()),
                       "levels": rows})
        if not ok or k % 5 == 0:
            show("chunk", t, rows, it)
        if not ok or (k + 1) * TRACE_CHUNK * dt > 1.5:
            break
        good = (u, phi, t)
    # the failing chunk again, one step at a time, from the last finite state
    single = jax.jit(lambda u, phi, imm, weights: segment(u, phi, imm, weights, 1))
    u, phi, t = good
    steps, last = [], u
    for _ in range(TRACE_CHUNK):
        u, phi, hist = jax.block_until_ready(single(u, phi, imm, weights))
        t += dt
        rows = level_maxima(nst, u, nu)
        it = np.asarray(hist["iterations"])
        ok = all(r["finite"] for r in rows)
        steps.append({"t": t, "finite": ok, "iterations": it.reshape(-1).tolist(), "levels": rows})
        show("step", t, rows, it)
        if not ok:
            break
        last, good = u, (u, phi, t)
    bad = [r["level"] for r in steps[-1]["levels"] if not r["finite"]] if steps and not steps[-1]["finite"] else []
    record = {"chunk_steps": TRACE_CHUNK, "t_last_finite": good[2],
              "t_first_not_finite": steps[-1]["t"] if bad else None, "levels_not_finite_first": bad,
              "last_finite_levels": level_maxima(nst, last, nu), "chunks": chunks, "steps": steps}
    return record, last


def run_name(opts: dict) -> str:
    name = f"xa_n{opts['n']}_{opts.get('te', 'sharp')}_{ops.convection_name(opts.get('convection'))}"
    if not opts.get("wall_shift", True):
        name += "_noshift"
    if opts.get("central_levels"):
        name += f"_central{opts['central_levels']}"
    if opts.get("grow"):
        name += "_grow" + "x".join(str(v) for v in opts["grow"])
    if opts.get("reflux"):
        name += "_reflux"
    if opts.get("re") is not None and float(opts["re"]) != 1.0 / NU:
        name += f"_re{float(opts['re']):g}"
    return name


# The knobs of run (fluidcraft.harness.knobs), the route of ``fluidcraft score --spec``. The defaults are the case as
# recorded: the closed trailing edge, the wall shift, the reference layer's scheme (QUICK; central diverges on these
# nested grids), n = 90 to t = 100 (quick: n = 45 for one time unit).
KNOBS = {"run": [
    Knob("re", "float", default=1.0 / NU, recorded=(1.0 / NU,), limits=(1.0, 1e5), regime=lambda v: {"Re": v},
         doc="Reynolds number U c / nu (nu = 1 / re with c = U = 1); higher Re needs a finer finest level"),
    Knob("n", "ints", default=(90,), quick=(45,), choices=tuple(LEVELS), role="resolution", recorded=(90, 180),
         doc="cells per chord on the finest level (c/h), one run per value (45 to 360: 3 to 6 patches)"),
    Knob("te", "str", default="sharp", choices=tuple(A4), recorded=("sharp", "blunt"),
         doc="trailing edge: sharp (closed) or blunt (the standard four-digit formula)"),
    Knob("conv", "str", default=None, optional=True, choices=tuple(_CONV_NAMES), role="numerics",
         doc="convection scheme (None: the default of the reference layer)"),
    Knob("shift", "bool", default=True, recorded=(True,), role="numerics", doc="the wall shift of BDIM"),
    Knob("tol", "float", default=1e-10, recorded=(1e-10,), role="numerics", doc="pressure solver tolerance"),
    Knob("t_end", "float", default=T_END, quick=1.0, role="run", limits=(0.1, 1e4),
         doc="end time in c / U (the statistics take the last 40)"),
]}


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """The case with the values of ``KNOBS["run"]``, one run per grid of ``n``; ``spec=None`` is the case as
    recorded: the closed trailing edge with the default scheme on n = 90 (quick: n = 45 for one time unit). The
    report's ``rows`` hold every grid (``rows.<i>.statistics.c_l_mean``, ``c_d_mean``, ``frequency``).

    A ``geometry`` table in ``spec`` replaces the NACA 0012 by a geometry program."""
    k = knobs.values(KNOBS["run"], spec, quick)
    geometry = (spec or {}).get("geometry")
    extra = {} if geometry is None else {"geometry": geometry}
    sims = [simulate(int(n), te=k["te"], convection=k["conv"], wall_shift=k["shift"], t_end=k["t_end"],
                     tol=k["tol"], re=k["re"], **extra) for n in k["n"]]
    for sim in sims:
        sim.pop("history")
    checks = {"finite": all(s["finite"] for s in sims), "divergence": all(s["max_div"] < 1e-6 for s in sims)}
    out = {"case": "naca0012_2d.run", "impl": "ref", "quick": quick, "reference": REFERENCE, "rows": sims,
           "checks": checks, "passed": all(checks.values())}
    if geometry is not None:
        out["geometry"] = sims[0]["geometry"]
    return out


CASES = {"run": run}


def _parse_run(spec: str) -> dict:
    """``key=value,...`` with keys n, re (Reynolds number, default 1000), te, conv, shift, t, tol, init (state file), budget (minutes), trace, part,
    inner (finest levels that keep the central scheme), grow (level:dx:dy in UNIT), dump (times, t1:t2:...),
    reflux (the refluxed right-hand side)."""
    names = {"n": ("n", int), "te": ("te", str), "conv": ("convection", str),
             "shift": ("wall_shift", lambda v: v in ("1", "true", "True")), "t": ("t_end", float),
             "tol": ("tol", float), "init": ("init_from", str), "budget": ("budget", lambda v: 60.0 * float(v)),
             "trace": ("trace", lambda v: v in ("1", "true", "True")), "part": ("part", str),
             "inner": ("central_levels", int), "grow": ("grow", lambda v: tuple(int(x) for x in v.split(":"))),
             "dump": ("dumps", lambda v: tuple(float(x) for x in v.split(":"))),
             "reflux": ("reflux", lambda v: v in ("1", "true", "True")), "re": ("re", float)}
    out = {}
    for item in spec.split(","):
        key, value = item.split("=", 1)
        name, conv = names[key]
        out[name] = conv(value)
    return out


@_entry
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="naca0012_2d runs for the job scripts")
    parser.add_argument("runs", nargs="+", help="key=value,... (see _parse_run)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for spec in args.runs:
        opts = _parse_run(spec)
        part = opts.pop("part", None)
        name = run_name(opts) + (f"_{part}" if part else "")
        sim = simulate(log=lambda s: print(s, flush=True), save_to=args.out_dir / f"{name}_state.npz",
                       fields_to=args.out_dir / f"{name}_fields.npz", **opts)
        sim["spec"] = spec
        sim["environment"] = {"jax": jax.__version__, "backend": jax.default_backend(),
                              "devices": [str(d) for d in jax.devices()], "host": platform.node()}
        (args.out_dir / f"{name}.json").write_text(json.dumps(sim, indent=1) + "\n", encoding="utf-8")
        s = sim["statistics"] or {}
        print(f"{name}: stopped={sim['stopped']} t={sim['t_end']:g} steps={sim['steps']} "
              f"{sim['ms_per_step']:.1f} ms/step {sim['ns_per_cell_step']:.1f} ns/cell/step "
              f"cells={sim['cells_composite']} "
              + (f"C_l={s['c_l_mean']:.5f} C_d={s['c_d_mean']:.5f} St_c={s['st_chord']:.5f} periods={s['periods']}"
                 if s.get("periodic") else "not periodic in the window"), flush=True)
        for key, record in sim["first_above"].items():
            if isinstance(record, dict):
                print(f"{name}: first {key} above {sim['first_above']['threshold']} U ends at t={record['t']:.5f}: "
                      + " ".join(f"L{r['level']}:{r['max']:.3g}@({r['x']:.2f},{r['y']:.2f})" for r in record["levels"]),
                      flush=True)
        status |= int(not sim["finite"])
    return status


if __name__ == "__main__":
    raise SystemExit(main())
