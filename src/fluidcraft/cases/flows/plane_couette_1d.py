"""The planar 1D analogue of taylor_couette_2d, solved exactly.

Plane Couette flow u_y(x) between two immersed walls in a periodic line: the
weighted projection does nothing for a field that depends on x only, so one
Heun step of the BDIM scheme is an affine map of u and its steady state is a
linear solve. :func:`wall_offset` gives the effective wall position (the interior
linear profile extrapolated to the wall velocity, in cells, negative inside
the body) over 40 sub-cell positions of the wall, for a second stage, a kernel
width, sigma = nu dt / h^2 and a first-moment scale; the wall-offset table of
:mod:`fluidcraft.ref.bdim` comes from it. NumPy only; the same kernels as :mod:`fluidcraft.ref.bdim`.
"""

from __future__ import annotations

import numpy as np

PI = np.pi


def _kern0(x):
    s = np.clip(x, -1.0, 1.0)
    return np.where(x <= -1.0, 0.0, np.where(x >= 1.0, 1.0, 0.5 + 0.5 * s + 0.5 * np.sin(PI * s) / PI))


def _kern1(x):
    s = np.clip(x, -1.0, 1.0)
    k = 0.25 * (1.0 - s * s) - 0.5 * (s * np.sin(PI * s) + (1.0 + np.cos(PI * s)) / PI) / PI
    return np.where(np.abs(x) >= 1.0, 0.0, k)


def _setup(n: int, a: float, c: float):
    """Points (i + 1/2) h of a unit periodic line; walls at a (at rest) and c (moving at 1)."""
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h

    def pdist(p, q):
        r = np.abs(p - q) % 1.0
        return np.minimum(r, 1.0 - r)

    da, dc = pdist(x, a), pdist(x, c)
    left = da < dc
    d = np.where((x > a) & (x < c), 1.0, -1.0) * np.minimum(da, dc)
    normal = np.where(left, 1.0, -1.0)
    body = np.where(left, 0.0, 1.0)
    return h, x, d, normal, body


def heun_map(n, a, c, eps_cells, sigma, corrector="once", mu1_scale=1.0, shift_cells=0.0):
    """``(A, c, x, d, h)`` with ``u_next = A u + c`` for one immersed Heun step.

    ``shift_cells`` is added to the signed distance (in cells) before the
    kernels are evaluated, as :func:`fluidcraft.ref.bdim.measure` does with
    ``wall_sigma``; ``d`` is returned unshifted.
    """
    h, x, d, normal, body = _setup(n, a, c)
    eps = eps_cells * h
    ds = d + shift_cells * h
    mu0 = _kern0(ds / eps)
    m1 = mu1_scale * eps * _kern1(ds / eps) * normal
    eye = np.eye(n)
    nxt, prv = np.roll(eye, 1, axis=1), np.roll(eye, -1, axis=1)   # f[i+1], f[i-1]
    lap = (nxt + prv - 2.0 * eye) / h**2
    dc = (nxt - prv) / (2.0 * h)
    w = np.diag(mu0) + np.diag(m1) @ dc           # linear part of the mixing
    c0 = (1.0 - mu0) * body - m1 * (dc @ body)    # the mixing of zero
    r = sigma * h**2 * lap                        # dt R with nu = 1
    a1, c1 = w @ (eye + r), c0
    if corrector == "remix":                      # u2 = M((u + u1 + dt R u1) / 2)
        amap = 0.5 * w @ (eye + (eye + r) @ a1)
        cmap = 0.5 * w @ ((eye + r) @ c1) + c0
    elif corrector == "once":                     # u2 = (u1 + M(u + dt R u1)) / 2
        amap = 0.5 * (a1 + w @ (eye + r @ a1))
        cmap = 0.5 * (c1 + w @ (r @ c1) + c0)
    else:
        raise ValueError(corrector)
    return amap, cmap, x, d, h


def wall_offset(n=64, eps_cells=1.0, sigma=0.2, corrector="once", mu1_scale=1.0,
                samples=40, shift_cells=0.0) -> dict:
    """Left-wall offset in cells (negative: inside the body) over ``samples`` wall positions.

    The offset is measured from the true wall, also when ``shift_cells`` moves
    the wall the kernels see.
    """
    offsets = []
    for k in range(samples):
        a, c = 0.3 + (k + 0.5) / samples / n, 0.7 + 0.37 / n
        amap, cmap, x, d, h = heun_map(n, a, c, eps_cells, sigma, corrector, mu1_scale, shift_cells)
        u = np.linalg.solve(np.eye(n) - amap, cmap)
        interior = d > 2.0 * eps_cells * h
        slope, icpt = np.polyfit(x[interior], u[interior], 1)
        offsets.append((-icpt / slope - a) / h)
    o = np.asarray(offsets)
    return {"mean": float(o.mean()), "std": float(o.std()), "min": float(o.min()),
            "max": float(o.max())}
