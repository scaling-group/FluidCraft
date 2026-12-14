"""Frame files of 3D velocity fields for pictures and movies; numpy only.

A frame is what ``examples/showcases/fish/render_swim.py`` draws: the vertical vorticity on one horizontal cell layer
over the whole computational domain, the Q criterion and the vertical vorticity at the cell centres
of a view window, and optionally the signed distance of a body. :func:`save_frame` makes one from
any staggered velocity field on a uniform grid, periodic or not; :func:`snapshot_frame` (and this
file run as a script) from a stored field:

    python src/fluidcraft/cases/common/field_frames_3d.py FIELD.npz --out DIR [--centre x,y,z] [--view x0:x1,y0:y1,z0:z1]
        [--periodic 1,1,1] [--unit 1.0] [--tunit 1.0] [--title "Sphere wake"] [--nu 0.01]

``FIELD.npz`` holds ``u0, u1, u2`` (component ``d`` on the lower ``d``-faces, arrays ``(nx, ny, nz)``),
``h``, and optionally ``sdf`` (signed distance at the cell centres, positive in the fluid), ``time``
or ``t``, ``lo``/``hi`` or ``ghost`` (the interior cells) and ``meta`` (a JSON string): the snapshots of
``fluidcraft.cases.common.field_snapshots`` and the states of the 3D benchmarks. The file is loaded without importing
the package, so the renderer can use it where JAX is not installed.

Indices in a frame are unwrapped cell indices: sample ``i`` of an array with first index ``s`` and
offset ``o`` (0 on a face or corner, 1/2 at a centre) sits at ``(s + i + o) h``. In a periodic
direction they are gathered with wrap-around; in the others they stay inside the domain and the
one-cell halo of the differences repeats the boundary values.
"""

from __future__ import annotations

import json
import math
import os
import socket
import time

import numpy as np

FORMAT = 1
Q_MAX = 6.0e4           # float16 holds up to 65504
ALL = (True, True, True)


def parse_view(text: str) -> tuple:
    out = tuple(tuple(float(v) for v in part.split(":")) for part in text.split(","))
    if len(out) != 3 or any(len(p) != 2 or p[0] >= p[1] for p in out):
        raise ValueError(f"view must be x0:x1,y0:y1,z0:z1, got {text!r}")
    return out


def span(c: float, lo: float, hi: float, n: int, h: float, periodic: bool = True) -> tuple[int, int]:
    """Unwrapped cell range covering ``[c + lo, c + hi]``: at most one period, or inside the domain."""
    i0, i1 = int(math.floor((c + lo) / h)), int(math.ceil((c + hi) / h))
    if periodic:
        return i0, min(i1, i0 + n)
    return max(i0, 0), min(i1, n)


def gather(a, ix, iy, iz, layout: str, dtype, periodic=ALL):
    """``a[ix, iy, iz]`` in the order (x, y, z); wrap-around in periodic directions, clipped in the others."""
    shape = a.shape if layout == "ref" else a.shape[::-1]
    idx = [np.asarray(i) % n if p else np.clip(np.asarray(i), 0, n - 1)
           for i, n, p in zip((ix, iy, iz), shape, periodic)]
    if layout == "ref":
        out = a[np.ix_(*idx)]
    else:                   # the device's (z, y, x)
        out = np.transpose(a[np.ix_(idx[2], idx[1], idx[0])], (2, 1, 0))
    return np.ascontiguousarray(out, dtype=dtype)


def plane_vorticity(u, layout: str, h: float, ix: tuple, iy: tuple, k: int, periodic=ALL):
    """``d_x u_y - d_y u_x`` at the corners ``ix[0]..ix[1]``, ``iy[0]..iy[1]`` of the cell layer ``k`` (float64)."""
    xs, ys = np.arange(ix[0] - 1, ix[1] + 1), np.arange(iy[0] - 1, iy[1] + 1)
    ux = gather(u[0], xs, ys, [k], layout, np.float64, periodic)[:, :, 0]
    uy = gather(u[1], xs, ys, [k], layout, np.float64, periodic)[:, :, 0]
    return ((uy[1:, 1:] - uy[:-1, 1:]) - (ux[1:, 1:] - ux[1:, :-1])) / h


def centre_q(u, layout: str, h: float, ix: tuple, iy: tuple, iz: tuple, periodic=ALL, vorticity: bool = False):
    """The Q criterion and the vertical vorticity at the centres of the cells ``ix``, ``iy``, ``iz`` (float32);
    with ``vorticity`` also the other two components ``(q, wz, wx, wy)`` (the same differences, kept).

    Diagonal gradients are face differences; the others are centred differences of the face averages.
    """
    xs, ys, zs = (np.arange(r[0] - 1, r[1] + 1) for r in (ix, iy, iz))
    a, b, c = (gather(u[d], xs, ys, zs, layout, np.float32, periodic) for d in range(3))
    inv, half = np.float32(1.0 / h), np.float32(0.5 / h)
    m = slice(1, -1)
    ac = 0.5 * (a[1:-1] + a[2:])
    bc = 0.5 * (b[:, 1:-1] + b[:, 2:])
    cc = 0.5 * (c[:, :, 1:-1] + c[:, :, 2:])
    axx = (a[2:, m, m] - a[1:-1, m, m]) * inv
    byy = (b[m, 2:, m] - b[m, 1:-1, m]) * inv
    czz = (c[m, m, 2:] - c[m, m, 1:-1]) * inv
    q = -0.5 * (axx * axx + byy * byy + czz * czz)
    del axx, byy, czz
    ay = (ac[:, 2:, m] - ac[:, :-2, m]) * half
    bx = (bc[2:, :, m] - bc[:-2, :, m]) * half
    q -= ay * bx
    wz = bx - ay
    del ay, bx
    az = (ac[:, m, 2:] - ac[:, m, :-2]) * half
    cx = (cc[2:, m, :] - cc[:-2, m, :]) * half
    q -= az * cx
    wy = az - cx if vorticity else None
    del az, cx
    bz = (bc[m, :, 2:] - bc[m, :, :-2]) * half
    cy = (cc[m, 2:, :] - cc[m, :-2, :]) * half
    q -= bz * cy
    if vorticity:
        return q, wz, cy - bz, wy
    return q, wz


def save_frame(path: str, u, layout: str, h: float, centre, view, t: float, sdf=None, sdf_start=None,
               periodic=ALL, vorticity: bool = False, **meta) -> dict:
    """One frame file from the velocity ``u`` (three whole-domain arrays in ``layout``); returns the timings.

    ``centre``: the point the pictures follow (the body centre), in the coordinates of the grid
    (cell ``i`` spans ``[i h, (i + 1) h]``); ``view``: three ``(lo, hi)`` pairs relative to it;
    ``sdf``: signed distance at the cell centres of a box whose first cell is ``sdf_start``
    (default: the whole domain); ``vorticity``: also store the other vorticity components ``wxc``, ``wyc`` and the
    magnitude ``wmag`` at the same centres as ``q`` (float16; default off, the files are as before).
    """
    shape = tuple(u[0].shape) if layout == "ref" else tuple(u[0].shape)[::-1]
    periodic = tuple(bool(p) for p in periodic)
    t0 = time.perf_counter()
    ix, iy, iz = (span(float(centre[e]), view[e][0], view[e][1], shape[e], h, periodic[e]) for e in range(3))
    k_mid = int(math.floor(float(centre[2]) / h))
    if not periodic[2]:
        k_mid = min(max(k_mid, 0), shape[2] - 1)
    px = (ix[0], ix[0] + shape[0]) if periodic[0] else (0, shape[0])
    py = (iy[0], iy[0] + shape[1]) if periodic[1] else (0, shape[1])
    wz = plane_vorticity(u, layout, h, px, py, k_mid, periodic)
    t1 = time.perf_counter()
    parts = centre_q(u, layout, h, ix, iy, iz, periodic, vorticity=vorticity)
    q, wzc = parts[0], parts[1]
    t2 = time.perf_counter()
    info = {"format": FORMAT, "cells": list(shape), "h": float(h), "length": 1.0, "period": 1.0, "t": float(t),
            "xc": [float(v) for v in centre], "k_mid": k_mid, "view": [list(v) for v in view],
            "host": socket.gethostname(), "reference_frame": "lab",
            "domain": {"cells": list(shape), "start": [0, 0, 0], "periodic": list(periodic)}}
    info.update(meta)
    arrays = {"wz": wz.astype(np.float32), "wz_start": np.asarray([px[0], py[0]]),
              "q": np.clip(q, -Q_MAX, Q_MAX).astype(np.float16), "q_start": np.asarray([ix[0], iy[0], iz[0]]),
              "wzc": np.clip(wzc, -Q_MAX, Q_MAX).astype(np.float16)}
    if vorticity:
        wx, wy = parts[2], parts[3]
        wmag = np.sqrt(wx * wx + wy * wy + wzc * wzc)
        arrays.update(wxc=np.clip(wx, -Q_MAX, Q_MAX).astype(np.float16),
                      wyc=np.clip(wy, -Q_MAX, Q_MAX).astype(np.float16),
                      wmag=np.clip(wmag, 0.0, Q_MAX).astype(np.float16))
        del wx, wy, wmag
    if sdf is not None:
        arrays["sdf"] = np.asarray(sdf, dtype=np.float32)
        arrays["sdf_start"] = np.asarray([0, 0, 0] if sdf_start is None else sdf_start)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta=json.dumps(info, default=str), **arrays)
    os.replace(tmp, path)
    t3 = time.perf_counter()
    return {"plane": t1 - t0, "q": t2 - t1, "write": t3 - t2, "bytes": os.path.getsize(path)}


def snapshot_frame(src: str, out: str, centre=None, view=None, periodic=ALL, unit: float = 1.0,
                   tunit: float = 1.0, title: str | None = None, nu: float | None = None,
                   length_name: str = "L", time_name: str = "T") -> str:
    """A frame of the stored field ``src`` (see the module text) in the folder ``out``; returns its path."""
    z = np.load(src)
    if "lo" in z.files and "hi" in z.files:             # the interior cells of a grid stored with ghost layers
        cut = tuple(slice(int(a), int(b)) for a, b in zip(z["lo"], z["hi"]))
    else:                                               # the arrays are the domain
        cut = (slice(None),) * 3
    u = [np.asarray(z[f"u{d}"])[cut] for d in range(3)]
    h = float(z["h"])
    shape = u[0].shape
    sdf = np.asarray(z["sdf"])[cut] if "sdf" in z.files else None
    t = float(z["time"]) if "time" in z.files else (float(z["t"]) if "t" in z.files else 0.0)
    stored = json.loads(str(z["meta"])) if "meta" in z.files else {}
    if centre is None:
        if sdf is not None and np.any(sdf < 0.0):
            inside = np.argwhere(sdf < 0.0)
            centre = [(float(inside[:, e].mean()) + 0.5) * h for e in range(3)]
        else:
            centre = [0.5 * n * h for n in shape]
    if view is None:
        view = [(-0.5 * n * h, 0.5 * n * h) if p else (-c, n * h - c)      # the whole domain
                for c, n, p in zip(centre, shape, periodic)]
    meta = {"title": title or stored.get("case") or os.path.splitext(os.path.basename(src))[0],
            "length": float(unit), "period": float(tunit), "res": float(unit) / h, "field": os.path.abspath(src),
            "stored_meta": stored, "length_name": length_name, "time_name": time_name}
    if nu is not None:
        meta["nu"] = float(nu)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "frame_00000.npz")
    save_frame(path, u, "ref", h, centre, view, t, sdf=sdf, periodic=periodic, **meta)
    return path
