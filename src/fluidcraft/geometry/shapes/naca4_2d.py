"""A symmetric NACA four-digit section (2D), NACA 00tt: chord ``chord``, thickness ``thickness`` (of the chord).

Half thickness ``y_t = 5 t (0.2969 sqrt(x) - 0.1260 x - 0.3516 x^2 + 0.2843 x^3 + a4 x^4)`` with ``x`` along the chord
from the nose: ``te = "blunt"`` is the standard formula (a4 = -0.1015, an open trailing edge), ``"sharp"`` the closed
one (a4 = -0.1036). The section is turned nose up by ``alpha_deg`` about the point ``pivot_chord`` along its chord,
and that point sits at ``pivot``.

The signed distance is exact for the outline as a closed polyline of ``2 outline`` segments (cosine spacing from the
nose), negative inside, the normal along the line to the nearest point (on the outline itself: the segment's
normal). Points farther than ``far`` chords from the section's bounding box get a positive lower bound, the
distance to that box: BDIM reads the distance only within its band. A host program (NumPy, nearest segment by
search); the arithmetic is that of ``fluidcraft.cases.flows.naca0012_2d``, which it reproduces bit for bit.
"""

import math

import numpy as np

from fluidcraft.geometry import Param

DIM = 2
HOST = True
DIFFERENTIABLE = []
COEFFS = (0.2969, -0.1260, -0.3516, 0.2843)
A4 = {"blunt": -0.1015, "sharp": -0.1036}
PARAMS = {
    "chord": Param(1.0, "float", min=0.0, doc="chord length"),
    "thickness": Param(0.12, "float", min=0.0, max=0.4, doc="largest thickness over the chord (0.12: NACA 0012)"),
    "te": Param("sharp", "choice", choices=("sharp", "blunt"), doc="closed or open trailing edge"),
    "alpha_deg": Param(0.0, "float", min=-90.0, max=90.0, doc="angle of attack, nose up, in degrees"),
    "pivot": Param((0.0, 0.0), "point", doc="where the pivot point of the section sits"),
    "pivot_chord": Param(0.25, "float", min=0.0, max=1.0, doc="the pivot point along the chord, from the nose"),
    "outline": Param(600, "int", min=8, doc="segments per surface of the outline polyline"),
    "far": Param(0.08, "float", min=0.0, doc="beyond this distance (chords) from the bounding box only a lower bound"),
}
LENGTH = "chord"


def half_thickness(x, p):
    a0, a1, a2, a3 = COEFFS
    x = np.asarray(x, dtype=np.float64)
    return 5.0 * p["thickness"] * (a0 * np.sqrt(x) + a1 * x + a2 * x ** 2 + a3 * x ** 3 + A4[p["te"]] * x ** 4)


def outline(p) -> np.ndarray:
    """The closed outline in chords, nose at the origin, counter-clockwise from the upper trailing-edge end."""
    n = p["outline"]
    x = 0.5 * (1.0 - np.cos(np.pi * np.arange(n + 1) / n))
    y = np.maximum(half_thickness(x, p), 0.0)
    upper = np.column_stack([x[::-1], y[::-1]])
    lower = np.column_stack([x[1:], -y[1:]])
    return np.concatenate([upper, lower], axis=0)


def to_section(points, p):
    """Lab coordinates -> the section's frame, in chords."""
    a, c, q = math.radians(p["alpha_deg"]), p["chord"], p["pivot"]
    rx, ry = np.asarray(points[0]) - q[0], np.asarray(points[1]) - q[1]
    return (p["pivot_chord"] + rx * math.cos(a) / c - ry * math.sin(a) / c,
            rx * math.sin(a) / c + ry * math.cos(a) / c)


def sdf(points, p):
    shape = np.asarray(points[0]).shape
    xs, ys = (np.asarray(c, dtype=np.float64).ravel() for c in to_section(points, p))
    ymax = float(np.max(half_thickness(np.linspace(0.0, 1.0, 2001), p)))
    bx = np.maximum(np.maximum(-xs, xs - 1.0), 0.0)
    by = np.maximum(np.abs(ys) - ymax, 0.0)
    box = np.hypot(bx, by)
    dist = np.maximum(box, p["far"])
    nx = np.where(box > 0.0, np.sign(xs - 0.5) * bx, 0.0)
    ny = np.where(box > 0.0, np.sign(ys) * by, 1.0)
    near = np.nonzero(box < p["far"])[0]
    if near.size:
        poly = outline(p)
        a, b = poly, np.roll(poly, -1, axis=0)
        keep = np.linalg.norm(b - a, axis=1) > 0.0          # the closed edge joins two equal points
        a, b = a[keep], b[keep]
        ab = b - a
        ab2 = np.sum(ab * ab, axis=1)
        for chunk in np.array_split(near, max(1, near.size // 1024)):
            q = np.column_stack([xs[chunk], ys[chunk]])
            aq = q[:, None, :] - a[None, :, :]
            s = np.clip(np.sum(aq * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0)
            foot = a[None, :, :] + s[:, :, None] * ab[None, :, :]
            d2 = np.sum((q[:, None, :] - foot) ** 2, axis=2)
            k = np.argmin(d2, axis=1)
            rows = np.arange(chunk.size)
            fk = foot[rows, k]
            d = np.sqrt(d2[rows, k])
            x, y = q[:, 0], q[:, 1]
            inside = (x > 0.0) & (x < 1.0) & (np.abs(y) < half_thickness(np.clip(x, 0.0, 1.0), p))
            sign = np.where(inside, -1.0, 1.0)
            seg = ab[k]
            fallback = np.column_stack([seg[:, 1], -seg[:, 0]]) / np.linalg.norm(seg, axis=1)[:, None]
            safe = np.where(d > 1e-14, d, 1.0)
            direction = np.where((d > 1e-14)[:, None], sign[:, None] * (q - fk) / safe[:, None], fallback)
            dist[chunk] = sign * d
            nx[chunk], ny[chunk] = direction[:, 0], direction[:, 1]
    norm = np.hypot(nx, ny)
    norm = np.where(norm > 0.0, norm, 1.0)
    nx, ny = nx / norm, ny / norm
    a = math.radians(p["alpha_deg"])
    lx = nx * math.cos(a) + ny * math.sin(a)
    ly = -nx * math.sin(a) + ny * math.cos(a)
    return (dist * p["chord"]).reshape(shape), (lx.reshape(shape), ly.reshape(shape))


def velocity(points, t, p):
    z = np.zeros(np.asarray(points[0]).shape)
    return (z, z.copy())


def BOX(p):
    ymax = float(np.max(half_thickness(np.linspace(0.0, 1.0, 2001), p)))
    a, c, q, pc = math.radians(p["alpha_deg"]), p["chord"], p["pivot"], p["pivot_chord"]
    xs, ys = [], []
    for x in (0.0, 1.0):
        for y in (-ymax, ymax):
            xs.append(q[0] + c * ((x - pc) * math.cos(a) + y * math.sin(a)))
            ys.append(q[1] + c * (-(x - pc) * math.sin(a) + y * math.cos(a)))
    return (min(xs), min(ys)), (max(xs), max(ys))


def VOLUME(p):
    """The area of the exact section (the outline polyline differs from it by about 1e-6 of it)."""
    a0, a1, a2, a3 = COEFFS
    integral = a0 * 2.0 / 3.0 + a1 / 2.0 + a2 / 3.0 + a3 / 4.0 + A4[p["te"]] / 5.0
    return 2.0 * 5.0 * p["thickness"] * integral * p["chord"] ** 2
