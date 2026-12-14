"""V2: a single sphere settling in ambient fluid on the 3D core (Uhlmann & Dusek 2014, case A; valve case V2).

The setup of the immersed-boundary runs of Uhlmann & Dusek (2014, section 3) and of Rettinger & Ruede (2017,
section 4.1): a box of 5.33 d x 5.33 d laterally (periodic) and about 16 d vertically, a uniform inflow
``w0`` from below, a convective outflow at the top, the sphere (diameter d = 1) at 5.34 d above the inflow
plane, laterally in the middle. Lengths over d, velocities over u_ref = (|s - 1| g d)^(1/2), so nu = 1 / G and
the generalized external force is the weight minus buoyancy (s - 1) V g with |s - 1| g = 1. The vertical is
the device's axis 0.

The sphere starts at the inflow velocity in the uniform flow (no relative motion) and accelerates under its
weight to its terminal relative velocity ``upV = q_z - w0``. A light sphere (s < 1) has gravity reversed
(+axis 0), so that it also moves towards the inflow relative to the fluid. At G = 144 the motion is steady
and vertical for every density ratio (Jenny, Dusek & Bouchet 2004; Uhlmann & Dusek 2014, section 2.3), so the
light sphere must reach the heavy one's terminal velocity on the same grid.

``python -m fluidcraft.cases.bodies.settling_sphere_3d run --dh 24 --s 1.5 --time 60 --out <dir>``: the history (t, xc, q every
``--every`` steps) and a summary JSON, and the field at the end (``FLUIDCRAFT_FIELDS_DIR``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import boundary as bd
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import convection_scheme as _conv

G_A = 144.0
LATERAL = 5.34       # lateral period over d (the device rounds it to a multiple of 32 cells)
LENGTH = 16.0
Z0 = 5.34
W0 = 1.285           # inflow velocity: the reference's terminal velocity (Uhlmann & Dusek 2014, table 2, AL)

# the sources (case A, G = 144): |upV| and Lr
SOURCES = {
    "spectral AL (Uhlmann & Dusek 2014, table 2)": (1.285, 1.383),
    "spectral AS (Uhlmann & Dusek 2014, table 2)": (1.292, 1.385),
    "IBM D/dx = 36 (Uhlmann & Dusek 2014, table 6)": (1.2274, 1.3835),
    "LBM D/dx = 48, six couplings (Rettinger & Ruede 2017, table 1)": ((1.2182, 1.2643), (1.3540, 1.4015)),
}


def grid_for(dh: int) -> Grid:
    """Interior cells: lateral the multiple of 32 nearest LATERAL dh, vertical LENGTH dh - 2 (storage a multiple of 32
    with one ghost layer per side)."""
    h = 1.0 / dh
    nl = int(32 * round(LATERAL * dh / 32))
    nz = int(32 * round(LENGTH * dh / 32)) - 2
    return Grid.bounded((nz, nl, nl), h, periodic=(False, True, True), ghost=(1, 0, 0))


def setup(dh: int, s: float, g_number: float = G_A, w0: float = W0):
    grid = grid_for(dh)
    nu = 1.0 / g_number
    bc = ((bd.Side("inflow", lambda p: (w0 + 0.0 * p[0], 0.0 * p[0], 0.0 * p[0])), bd.Side("outflow", speed=w0)),
          None, None)
    gdir = -1.0 if s > 1.0 else 1.0                 # |s - 1| g = 1
    vol = math.pi / 6.0
    force = ((s - 1.0) * vol * gdir * (1.0 / abs(s - 1.0)), 0.0, 0.0, 0.0, 0.0, 0.0)
    xc = (Z0, 0.5 * grid.lengths[1], 0.5 * grid.lengths[2])
    h = grid.h
    dt = min(0.25 * h / 1.6, 0.1 * h * h / nu)
    return grid, bc, nu, dt, force, xc


def recirculation(u0, grid, xc, q0, radius=0.5):
    """Lr: from the sphere's rear (downstream) surface to the end of the reversed relative flow u_z - q_z < 0 on the
    vertical line through the centre (bilinear across, the axis-0 faces along)."""
    h, g = grid.h, grid.ghost[0]
    j = xc[1] / h - 0.5
    k = xc[2] / h - 0.5
    j0, k0 = int(math.floor(j)), int(math.floor(k))
    a, b = j - j0, k - k0
    n1, n2 = u0.shape[1], u0.shape[2]
    line = ((1 - a) * (1 - b) * u0[:, j0 % n1, k0 % n2] + a * (1 - b) * u0[:, (j0 + 1) % n1, k0 % n2]
            + (1 - a) * b * u0[:, j0 % n1, (k0 + 1) % n2] + a * b * u0[:, (j0 + 1) % n1, (k0 + 1) % n2])
    z = (np.arange(u0.shape[0]) - g) * h
    rel = line - q0
    rear = xc[0] + radius
    idx = np.nonzero((z > rear) & (rel < 0.0))[0]
    if idx.size == 0:
        return 0.0
    i = int(idx.max())
    if i + 1 >= z.size:
        return float("nan")
    zc = z[i] + (z[i + 1] - z[i]) * (0.0 - rel[i]) / (rel[i + 1] - rel[i])
    return float(zc - rear)


def run(dh: int, s: float, total: float, every: int, out_dir: str, mg: str = "float32", tol: float = 1e-9,
        budget: float = 1e9) -> dict:
    from fluidcraft.cuda.rigid3d import Rigid3D
    from fluidcraft.cases.common import field_snapshots

    grid, bc, nu, dt, force, xc = setup(dh, s)
    t0 = time.perf_counter()
    dev = Rigid3D(grid, nu, dt, bc, radius=0.5, xc=xc, density_ratio=s, force=force, convection="central",
                  tol=tol, mg_dtype=np.float32 if mg == "float32" else np.float64, hist_cap=max(every, 1))
    u = [np.full(grid.shape, W0), np.zeros(grid.shape), np.zeros(grid.shape)]
    u = bd.make_fill(grid, bc)(tuple(jnp.asarray(a) for a in u))
    dev.set_state(tuple(np.asarray(a) for a in u), xc=xc, q=(W0, 0.0, 0.0, 0.0, 0.0, 0.0))
    setup_s = time.perf_counter() - t0
    steps = int(math.ceil(total / dt))
    rows, status = [], "done"
    t1 = time.perf_counter()
    done = 0
    while done < steps:
        n = min(every, steps - done)
        dev.advance(n)
        done += n
        b = dev.body()
        hist = dev.history(n)
        rows.append({"t": b["t"], "xc": b["xc"].tolist(), "q": b["q"].tolist(), "force": b["force"].tolist(),
                     "iters": hist["iters"][-1].tolist()})
        if not np.all(np.isfinite(b["q"])):
            status = "nonfinite"
            break
        if dev.clear() <= 0.0:
            status = "left"
            break
        if time.perf_counter() - t1 > budget:
            status = "budget"
            break
    wall = time.perf_counter() - t1
    ts = np.asarray([r["t"] for r in rows])
    upv = np.asarray([r["q"][0] for r in rows]) - W0
    last = ts >= ts[-1] - 10.0 if ts.size else ts
    u_end, phi_end = dev.state()
    b = dev.body()
    finite = bool(np.all(np.isfinite(b["xc"])) and np.all(np.isfinite(b["q"])))
    lr = recirculation(np.asarray(u_end[0]), grid, b["xc"], float(b["q"][0])) if finite else float("nan")
    summary = {"dh": dh, "s": s, "G": G_A, "nu": nu, "dt": dt, "steps": done, "time": float(ts[-1]) if ts.size else 0.0,
               "status": status, "grid": list(grid.shape), "lateral": grid.lengths[1], "length": grid.lengths[0],
               "w0": W0, "upV_last10_mean": float(np.mean(upv[last])) if ts.size else float("nan"),
               "upV_last10_range": float(np.ptp(upv[last])) if ts.size else float("nan"),
               "upH_end": float(math.hypot(b["q"][1], b["q"][2])), "omega_end": b["q"][3:].tolist(),
               "xc_end": b["xc"].tolist(), "Lr_end": lr, "setup_s": setup_s, "wall_s": wall,
               "s_per_step": wall / max(done, 1), "sources": {k: v for k, v in SOURCES.items()}}
    os.makedirs(out_dir, exist_ok=True)
    tag = f"v2s_dh{dh}_s{s:g}"
    with open(os.path.join(out_dir, tag + "_history.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f)
    with open(os.path.join(out_dir, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(_conv.stamp(summary), f, indent=1, default=float)
    centres = grid.centres()
    sdf = np.sqrt(sum((np.asarray(c) - x) ** 2 for c, x in zip(centres, b["xc"]))) - 0.5 if finite else None
    if finite:
        field_snapshots.save("V2", tag, grid, u_end, p=phi_end, sdf=sdf, time=summary["time"], s=s, dh=dh,
                    q=b["q"].tolist(), xc=b["xc"].tolist())
    return summary


@_conv.entry
def main(argv=None) -> int:
    jax.config.update("jax_enable_x64", True)
    p = argparse.ArgumentParser(prog="fluidcraft.cases.bodies.settling_sphere_3d")
    p.add_argument("what", choices=["run"])
    p.add_argument("--dh", type=int, default=12)
    p.add_argument("--s", type=float, default=1.5)
    p.add_argument("--time", type=float, default=60.0)
    p.add_argument("--every", type=int, default=50)
    p.add_argument("--mg", default="float32")
    p.add_argument("--budget", type=float, default=1e9)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = run(a.dh, a.s, a.time, a.every, a.out, a.mg, budget=a.budget)
    print(json.dumps({k: out[k] for k in ("dh", "s", "status", "time", "upV_last10_mean", "Lr_end", "s_per_step")}))
    return 0 if out["status"] == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
