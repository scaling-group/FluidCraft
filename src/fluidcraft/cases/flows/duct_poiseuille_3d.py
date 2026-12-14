"""MC2: flow in a rectangular duct whose four immersed walls run through the inlet and the outlet.

Duct width ``W`` (y) and height ``3 W`` (z); the solid around
it is ``W / 2`` thick on every side and runs along the whole domain ``x in [0, 20 W]``, out through the
inflow and the convective outflow side. Both pairs of walls sit a third of a cell off the grid lines.
``Re = U_b D_h / nu = 100`` with ``D_h = 1.5 W``; units ``W = U_b = 1``.

Exact solution (series). Fully developed flow has only ``u_x(y, z)`` with ``nu lap u = dp/dx`` and
``u = 0`` on the walls. With half-width ``a`` (y), half-height ``b`` (z) and ``P = -dp/dx / nu``:

    u = (16 a^2 P / pi^3) sum_{n odd} (-1)^((n-1)/2) n^-3 [1 - cosh(n pi z / 2a) / cosh(n pi b / 2a)] cos(n pi y / 2a)
    Q = (4 b a^3 P / 3) [1 - (192 a / (pi^5 b)) sum_{n odd} n^-5 tanh(n pi b / 2a)]

(each term solves the equation with zero walls; the bracket of ``Q`` is the integral of the series).
:func:`series` sums it to rounding; :func:`face_mean` integrates every term exactly over a cell face,
so the inflow carries the exact flux. ``tests/suite/test_bounded_outflow.py`` checks the series: the residual of
the equation, the walls, ``Q`` against the integral of ``u``, and ``f Re -> 96`` for a wide duct.

The run itself is :func:`fluidcraft.cases.flows.plane_poiseuille.simulate` with this case's configuration (the same
quantities: step pressure, compatibility, CG counts, momentum balance, leak).

Criteria (written before any run): MC2-1 with the wall shift the
error of dp/dx in ``x in [10, 17]`` falls from 8 to 16 to 32 cells across W and is at most 1 % on 16
and 0.5 % on 32 (without the shift: reported, with its order); MC2-2 with the shift the L2 error of
u_x over the faces of that section at least 2.5 cells from the walls falls from 8 to 16 to 32 (order
reported); MC2-3 compatibility and CG as MC0-1 and MC0-2.
"""

from __future__ import annotations

import math

import numpy as np

from fluidcraft.ref.boundary import Side
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.flows import plane_poiseuille

W, UB, RE, ASPECT = 1.0, 1.0, 100.0, 3.0
LENGTH = 20.0
SECTION = (10.0, 17.0)
TERMS = 2000                    # odd n up to 3999: the point values converge like N^-3 (about 1e-11 here), means and Q faster


def _odd(terms: int = TERMS) -> np.ndarray:
    return 2.0 * np.arange(terms) + 1.0


def flow_rate(a: float, b: float, p: float = 1.0) -> float:
    """``Q`` of the duct of half-width ``a`` and half-height ``b`` for ``P = -dp/dx / nu``."""
    n = _odd()
    return 4.0 * b * a ** 3 * p / 3.0 * (1.0 - 192.0 * a / (math.pi ** 5 * b) * np.sum(np.tanh(n * math.pi * b / (2 * a)) / n ** 5))


def _ratio(k, z, b):
    """``cosh(k z) / cosh(k b)`` for ``|z| <= b`` without overflow."""
    z = np.abs(z)
    return np.exp(k * (z - b)) * (1.0 + np.exp(-2.0 * k * z)) / (1.0 + np.exp(-2.0 * k * b))


def series(y, z, a: float, b: float, p: float = 1.0):
    """The exact profile at points (``y``, ``z`` from the duct centre); zero outside the duct."""
    y, z = np.asarray(y, dtype=np.float64), np.asarray(z, dtype=np.float64)
    inside = (np.abs(y) <= a) & (np.abs(z) <= b)
    yc, zc = np.clip(y, -a, a), np.clip(z, -b, b)
    out = np.zeros(np.broadcast(yc, zc).shape)
    for n in _odd():
        k = n * math.pi / (2 * a)
        sign = 1.0 if int(n) % 4 == 1 else -1.0
        out = out + sign / n ** 3 * (1.0 - _ratio(k, zc, b)) * np.cos(k * yc)
    return np.where(inside, 16.0 * a * a * p / math.pi ** 3 * out, 0.0)


def face_mean(y0, y1, z0, z1, a: float, b: float, p: float = 1.0):
    """Mean of the profile over the rectangles ``[y0, y1] x [z0, z1]`` (zero outside the duct), term by term."""
    area = (np.asarray(y1) - np.asarray(y0)) * (np.asarray(z1) - np.asarray(z0))
    ya, yb = np.clip(y0, -a, a), np.clip(y1, -a, a)
    za, zb = np.clip(z0, -b, b), np.clip(z1, -b, b)
    total = np.zeros(np.broadcast(ya, za).shape)
    for n in _odd():
        k = n * math.pi / (2 * a)
        sign = 1.0 if int(n) % 4 == 1 else -1.0
        iy = (np.sin(k * yb) - np.sin(k * ya)) / k
        # integral of cosh(k z) / cosh(k b) over [za, zb], written with exponentials scaled by e^{-k b}
        def prim(z):
            return (np.exp(k * (z - b)) - np.exp(-k * (z + b))) / (k * (1.0 + np.exp(-2.0 * k * b)))
        iz = (zb - za) - (prim(zb) - prim(za))
        total = total + sign / n ** 3 * iy * iz
    return 16.0 * a * a * p / math.pi ** 3 * total / area


def duct_sdf(y0: float, y1: float, z0: float, z1: float):
    """Signed distance to the rectangle's walls (positive inside the duct) and its gradient."""
    def sdf(points):
        y, z = np.asarray(points[1], dtype=np.float64), np.asarray(points[2], dtype=np.float64)
        d = np.stack([y - y0, y1 - y, z - z0, z1 - z])
        inner = d.min(axis=0)
        k = d.argmin(axis=0)
        ny_in = np.select([k == 0, k == 1], [1.0, -1.0], 0.0)
        nz_in = np.select([k == 2, k == 3], [1.0, -1.0], 0.0)
        ey = np.maximum(np.maximum(y0 - y, y - y1), 0.0) * np.sign(0.5 * (y0 + y1) - y)
        ez = np.maximum(np.maximum(z0 - z, z - z1), 0.0) * np.sign(0.5 * (z0 + z1) - z)
        outer = np.hypot(ey, ez)
        safe = np.maximum(outer, 1e-300)
        out = inner >= 0.0
        dist = np.where(out, inner, -outer)
        ny = np.where(out, ny_in, ey / safe)
        nz = np.where(out, nz_in, ez / safe)
        return dist, (np.zeros_like(dist), ny, nz)
    return sdf


def configure(n: int, offset: float = 1.0 / 3.0, shift: bool = True, re: float = RE, dt_factor: float = 1.0,
              align: int = 1) -> dict:
    """``align > 1``: one more solid cell on the high side of y and z, ghost layers to a multiple of ``align``
    (as :func:`fluidcraft.cases.flows.plane_poiseuille.configure`)."""
    h = W / n
    pad = n // 2
    height = ASPECT * W
    extra = 1 if align == 1 else 2
    cells = (int(round(LENGTH * n)), n + 2 * pad + extra, int(round(height * n)) + 2 * pad + extra)
    grid = Grid.bounded(cells, h, align=align)
    y0, z0 = (pad + offset) * h, (pad + offset) * h
    y1, z1 = y0 + W, z0 + height
    yc, zc = 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    a, b = 0.5 * W, 0.5 * height
    dh = 4.0 * W * height / (2.0 * (W + height))
    nu = UB * dh / re
    q1 = flow_rate(a, b)                          # flow rate for P = 1
    p_needed = UB * W * height / q1               # P = -dp/dx / nu for the mean speed U_b
    umax = float(series(0.0, 0.0, a, b, p_needed))
    dt = dt_factor * plane_poiseuille.COURANT * h / umax

    def inflow(points):
        # the profile depends on (y, z) only: evaluate it on one x plane and broadcast
        y = np.asarray(points[1], dtype=np.float64)[:1] - yc
        z = np.asarray(points[2], dtype=np.float64)[:1] - zc
        ux = face_mean(y - 0.5 * h, y + 0.5 * h, z - 0.5 * h, z + 0.5 * h, a, b, p_needed)
        return (ux, np.zeros_like(ux), np.zeros_like(ux))

    def start():
        import jax.numpy as jnp
        ux = np.broadcast_to(inflow(grid.faces(0))[0], grid.shape)
        return (jnp.asarray(ux), jnp.zeros(grid.shape), jnp.zeros(grid.shape))

    def predict(dl):                              # dp/dx error at fixed flux when every wall moves out by dl
        return flow_rate(a, b) / flow_rate(a + dl, b + dl) - 1.0

    def offset_of(slope):                         # wall offset (table sign: negative = duct wider) from a slope
        target = UB * W * height / (abs(slope) / nu)   # Q(a + dl, b + dl) at P = 1 for the measured P
        lo, hi = -0.5 * a, 0.5 * a
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if flow_rate(a + mid, b + mid) < target:
                lo = mid
            else:
                hi = mid
        return -0.5 * (lo + hi)

    sides = ((Side("inflow", inflow), Side("outflow", speed=UB)), (Side("wall"), Side("wall")),
             (Side("wall"), Side("wall")))
    return {"case": "mc2", "n": n, "h": h, "grid": grid, "a": a, "b": b, "y0": y0, "z0": z0, "nu": nu, "dt": dt,
            "sigma": nu * dt / h ** 2, "shift": shift, "offset": offset, "re": re, "dt_factor": dt_factor,
            "bc": sides, "sdf": duct_sdf(y0, y1, z0, z1), "depth": 0, "initial": start,
            "section": SECTION, "exact_slope": -nu * p_needed, "flow_area": W * height,
            "predict": predict, "offset_of": offset_of, "umax": umax, "dh": dh, "velocity_error": velocity_error,
            "f_re": 2.0 * p_needed * nu * dh * dh / (UB * nu), "centre": (yc, zc), "p_needed": p_needed}


def velocity_error(cfg: dict, u0) -> float:
    """L2 error of u_x over the x-faces of the section at least 2.5 cells from the walls, over U_b."""
    grid, h = cfg["grid"], cfg["h"]
    x, y, z = grid.faces(0)
    d = np.asarray(cfg["sdf"]((x, y, z))[0])
    m = grid.face_mask(0) & (x >= SECTION[0]) & (x <= SECTION[1]) & (d >= plane_poiseuille.LAYER * h)
    yc, zc = cfg["centre"]
    plane = series(y[0] - yc, z[0] - zc, cfg["a"], cfg["b"], cfg["p_needed"])      # (y, z) only
    exact = np.broadcast_to(plane[None], grid.shape)
    return float(np.sqrt(np.mean((np.asarray(u0)[m] - exact[m]) ** 2))) / UB
