"""Egg-shaped pillars on a base (3D): a staggered array of egg-shaped cylinders standing on a solid base, the micro-
cooler of the chip-micropillars-3d case. Lengths in micrometres; x along the flow, y up, z across (periodic, width
``lz``).

A pillar's outline is two half ellipses joined at its widest section: ``nose`` long upstream, ``tail`` long
downstream, ``width`` across; it stands ``height`` high on a base ``base`` thick. Rows are ``pitch_x`` apart along the
flow, pillars ``pitch_z`` apart across it, every second row shifted by half a pitch; the first row's widest section
is at ``x_first``.

The in-plane distance is the exact distance transform of the pillars' cells on a lattice of ``raster`` (built once
per parameter set over a strip ``lx`` long), read at a point by bilinear interpolation; the vertical structure (the
base below, the pillars' tops) is closed form. The normal is the central difference of the distance over half a
raster cell. A host program: the arithmetic of the distance is that of ``fluidcraft.cases.common.micropillars_3d.node_distance``,
which it reproduces bit for bit on that function's lattice.
"""

import math

import numpy as np

from fluidcraft.geometry import Param

DIM = 3
HOST = True
DIFFERENTIABLE = []
PARAMS = {
    "rows": Param(12, "int", min=1, doc="rows of pillars along the flow"),
    "x_first": Param(1100.0, "float", doc="x of the first row's widest section"),
    "lx": Param(5000.0, "float", min=0.0, doc="length of the strip the in-plane distance is built over"),
    "lz": Param(800.0, "float", min=0.0, doc="width of the periodic strip (a multiple of pitch_z)"),
    "width": Param(220.0, "float", min=0.0, doc="pillar width across the flow"),
    "nose": Param(110.0, "float", min=0.0, doc="length of the upstream half ellipse"),
    "tail": Param(230.0, "float", min=0.0, doc="length of the downstream half ellipse"),
    "height": Param(150.0, "float", min=0.0, doc="pillar height above the base"),
    "base": Param(100.0, "float", min=0.0, doc="base thickness"),
    "pitch_x": Param(383.0, "float", min=0.0, doc="distance between rows along the flow"),
    "pitch_z": Param(400.0, "float", min=0.0, doc="distance between pillars across the flow"),
    "raster": Param(1.0, "float", min=0.0, doc="lattice spacing of the in-plane distance transform"),
}
LENGTH = "width"
BOX_CUTS_BODY = True      # the base runs on beyond BOX; VOLUME is the solid inside BOX
_PAD = 400.0
_CACHE = {}


def egg(dx, dz, p):
    """Inside the pillar centred at the origin (``dx`` along the flow from the widest section)."""
    a = np.where(dx < 0.0, p["nose"], p["tail"])
    return (dx / a) ** 2 + (dz / (0.5 * p["width"])) ** 2 < 1.0


def centres(p):
    out = []
    for r in range(p["rows"]):
        x = p["x_first"] + r * p["pitch_x"]
        z = 0.5 * p["pitch_z"] * (r % 2)
        while z < p["lz"] - 1e-9:
            out.append((x, z))
            z += p["pitch_z"]
    return out


def plane_distance(p):
    """``(d, x0)``: the in-plane signed distance on the raster, ``d[i, k]`` at ``x = x0 + (i + 0.5) raster``."""
    key = tuple(sorted(p.items()))
    if key in _CACHE:
        return _CACHE[key]
    from scipy import ndimage

    raster, lz, w = p["raster"], p["lz"], p["width"]
    nx, nz = int(round((p["lx"] + 2 * _PAD) / raster)), int(round(lz / raster))
    x = -_PAD + (np.arange(nx) + 0.5) * raster
    z = (np.arange(nz) + 0.5) * raster
    solid = np.zeros((nx, nz), dtype=bool)
    for cx, cz in centres(p):
        i0, i1 = np.searchsorted(x, cx - p["nose"] - 2.0), np.searchsorted(x, cx + p["tail"] + 2.0)
        for shift in (-lz, 0.0, lz):
            dz = z[None, :] - (cz + shift)
            if np.abs(dz).min() > 0.5 * w:
                continue
            solid[i0:i1] |= egg(x[i0:i1, None] - cx, dz, p)
    tiled = np.concatenate([solid, solid, solid], axis=1)
    inside = ndimage.distance_transform_edt(~tiled)[:, nz:2 * nz]
    outside = ndimage.distance_transform_edt(tiled)[:, nz:2 * nz]
    d = np.where(solid, -(outside - 0.5), inside - 0.5) * raster
    _CACHE.clear()
    _CACHE[key] = (d, -_PAD)
    return d, -_PAD


def distance(points, p):
    from scipy import ndimage

    plane, x0 = plane_distance(p)
    raster, lz = p["raster"], p["lz"]
    x, y, z = (np.asarray(c, dtype=np.float64) for c in points)
    xi = (np.clip(x, x0 + 1.0, x0 + plane.shape[0] * raster - 1.0) - x0) / raster - 0.5
    zi = (z % lz) / raster - 0.5
    q = ndimage.map_coordinates(plane, np.stack([xi, zi]), order=1, mode="grid-wrap")
    base, top = p["base"], p["base"] + p["height"]
    below = -np.hypot(base - y, np.maximum(-q, 0.0))
    between = np.where(q > 0.0, np.minimum(q, y - base), -np.minimum(-q, top - y))
    above = np.minimum(np.hypot(np.maximum(q, 0.0), y - top), y - base)
    return np.where(y < base, below, np.where(y <= top, between, above))


def sdf(points, p):
    pts = tuple(np.asarray(c, dtype=np.float64) for c in points)
    d = distance(pts, p)
    step = 0.5 * p["raster"]
    grad = []
    for a in range(3):
        up = tuple(c + step if e == a else c for e, c in enumerate(pts))
        dn = tuple(c - step if e == a else c for e, c in enumerate(pts))
        grad.append(distance(up, p) - distance(dn, p))
    norm = np.sqrt(grad[0] ** 2 + grad[1] ** 2 + grad[2] ** 2)
    flat = norm == 0.0
    norm = np.where(flat, 1.0, norm)
    normal = [g / norm for g in grad]
    normal[1] = np.where(flat, 1.0, normal[1])
    return d, tuple(normal)


def velocity(points, t, p):
    z = np.zeros(np.asarray(points[0]).shape)
    return (z, z.copy(), z.copy())


def _x_range(p):
    last = p["x_first"] + (p["rows"] - 1) * p["pitch_x"]
    return p["x_first"] - p["nose"] - 0.5 * p["pitch_x"], last + p["tail"] + 0.5 * p["pitch_x"]


def BOX(p):
    """The pillars and the base under them (the base runs on beyond it, along the whole box)."""
    x0, x1 = _x_range(p)
    return (x0, 0.0, 0.0), (x1, p["base"] + p["height"], p["lz"])


def VOLUME(p):
    """The solid in BOX: the base under the rows and the pillars (the exact egg area times the height)."""
    x0, x1 = _x_range(p)
    area = 0.25 * math.pi * p["width"] * (p["nose"] + p["tail"])
    return (x1 - x0) * p["lz"] * p["base"] + len(centres(p)) * area * p["height"]
