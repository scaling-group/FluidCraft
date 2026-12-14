"""MT: the multi-GPU timing on large grids (section MT). Measurement.

Cases (stored cells):

* ``fix164``: the 3D-1Z cylinder channel of fluidcraft.cases.flows.schaefer_turek_3d_1z at n = 164 (1024 x 192 x 192 = 3.77e7; the production
  fixed-body case of I1), ``Flow3D`` / ``FlowGroup3D`` with the fixed body;
* ``fix512``: the channel box of tests.checks.bounded_step3d (inflow, outflow along 0, walls along 1, slip along 2) at 512^3
  (1.34e8) with a fixed sphere at the centre of the box, of radius 0.15 of the box's extent along 1;
* ``rigid36``, ``rigid60``: the settling sphere of fluidcraft.cases.bodies.settling_sphere_3d at D/h = 36 (576 x 192 x 192 = 2.12e7; the
  rigid case of I1) and 60 (960 x 320 x 320 = 9.83e7), ``Rigid3D`` / ``RigidGroup3D`` (D/h = 64 gives 352 lateral
  cells, which do not coarsen to the coarsest level).

Every object has ``lz = plz = 32``, float64 V-cycles and the outflow sums by axis-0 chunks (``side_slab``), the same
on one GPU and on partitions. ``python -m tests.benchmarks.multigpu_3d probe --case C --out x.json`` builds the single-GPU object,
takes a few steps and records the build time, the device memory and the milliseconds per step (the measurability
check before the criteria).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import numpy as np

LZ = 32
# the production compute tolerance (cg_guard.CG_MODES["compute"]; 1e-9 is below what
# round-off allows on rigid60, M-CG's layer 3 stopped it at step 31), the same on one GPU and on partitions
TOL = 1e-6


def _mem_used_mb(dev: int = 0) -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(dev)],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out.splitlines()[0])
    except Exception:  # noqa: BLE001 (a measurement aid only)
        return float("nan")


def case(name: str) -> dict:
    """``{"kind", "cells", "make" (parts=None or n, devices=None) -> object, "start" (object) -> None}``."""
    import jax.numpy as jnp

    from fluidcraft.ref import boundary as bd

    if name == "fix164":
        from fluidcraft.cuda import step3d as c3
        from fluidcraft.ref.bdim import measure
        from fluidcraft.cases.flows import schaefer_turek_3d_1z as xc

        grid = xc.make_grid(164)
        dt, _ = xc.fixed_dt(grid)
        imm = measure(grid, xc.cylinder_sdf, xc.at_rest, xc.EPS_CELLS, xc.NU * dt / grid.h ** 2)
        bc = xc.boundary_conditions(grid.h)
        u0 = tuple(np.asarray(a) for a in bd.make_fill(grid, bc)(xc.initial_velocity(grid)))
        kw = dict(convection="central", outflow="all", imm=imm, tol=TOL, maxiter=500, mg_dtype=np.float64)
        nu = xc.NU
    elif name == "fix512":
        from fluidcraft.cuda import step3d as c3
        from fluidcraft.ref.bdim import measure
        from fluidcraft.ref.grid import Grid
        from tests.checks import bounded_step3d

        shape, ghost, sides = bounded_step3d.BOXES["channel"]
        cells = tuple(512 - 2 * g for g in ghost)
        grid = Grid.bounded(cells, 1.0 / cells[1], periodic=tuple(g == 0 for g in ghost), ghost=ghost)
        bc = tuple(sides())
        L = [c * float(grid.h) for c in grid.cells]
        sphere = bounded_step3d._sphere(0.5 * L[0], 0.5 * L[1], 0.5 * L[2], 0.15 * L[1])
        imm = measure(grid, sphere, bounded_step3d._at_rest, 1.0)
        u0 = tuple(np.asarray(a) for a in bounded_step3d.initial_state(grid, bc))
        dt = 0.25 * float(grid.h)
        kw = dict(convection="quick", outflow="all", imm=imm, tol=TOL, maxiter=500, mg_dtype=np.float64)
        # the cell numbers of d3's channel (nu = 0.01 at h = 1/30): cell Reynolds 3.3, viscous number 0.075; with
        # nu = 0.01 at h = 1/510 the explicit viscous term was unstable and the flow went to NaN (MT runs:
        # zero CG iterations per step)
        nu = 0.3 * float(grid.h)
    elif name in ("rigid36", "rigid60"):
        from fluidcraft.cuda.rigid3d import Rigid3D, RigidGroup3D
        from fluidcraft.cases.bodies import settling_sphere_3d

        dh = 36 if name == "rigid36" else 60
        grid, bc, nu, dt, force, xc0 = settling_sphere_3d.setup(dh, 1.5)
        u = [np.full(grid.shape, settling_sphere_3d.W0), np.zeros(grid.shape), np.zeros(grid.shape)]
        u0 = tuple(np.asarray(a) for a in bd.make_fill(grid, bc)(tuple(jnp.asarray(a) for a in u)))
        kw = dict(radius=0.5, xc=xc0, density_ratio=1.5, force=force, convection="central", tol=TOL, maxiter=500,
                  mg_dtype=np.float64, hist_cap=256)

        def make(parts=None, devices=None):
            if parts is None:
                return Rigid3D(grid, nu, dt, bc, lz=LZ, plz=LZ, side_slab=True, **kw)
            return RigidGroup3D(grid, nu, dt, bc, int(parts), devices=devices, lz=LZ, **kw)

        def start(obj):
            obj.set_state(u0, xc=xc0, q=(settling_sphere_3d.W0, 0.0, 0.0, 0.0, 0.0, 0.0))

        return {"kind": "rigid", "cells": int(np.prod(grid.shape)), "shape": list(grid.shape), "make": make,
                "start": start, "grid": grid}
    else:
        raise ValueError(name)

    def make(parts=None, devices=None):
        if parts is None:
            return c3.Flow3D(grid, nu, dt, bc, lz=LZ, plz=LZ, side_slab=True, hist_cap=256, **kw)
        return c3.FlowGroup3D(grid, nu, dt, int(parts), devices=devices, lz=LZ, bc=bc, hist_cap=256, **kw)

    def start(obj):
        obj.set_state(u0)

    return {"kind": "fixed", "cells": int(np.prod(grid.shape)), "shape": list(grid.shape), "make": make,
            "start": start, "grid": grid}


def probe(name: str, steps: int = 3) -> dict:
    t0 = time.perf_counter()
    c = case(name)
    t_case = time.perf_counter() - t0
    m0 = _mem_used_mb()
    t0 = time.perf_counter()
    obj = c["make"]()
    t_build = time.perf_counter() - t0
    m1 = _mem_used_mb()
    c["start"](obj)
    obj.advance(1)
    t0 = time.perf_counter()
    obj.advance(steps)
    ms = 1e3 * (time.perf_counter() - t0) / steps
    m2 = _mem_used_mb()
    out = {"case": name, "cells": c["cells"], "shape": c["shape"], "case_setup_s": t_case, "build_s": t_build,
           "mem_before_mb": m0, "mem_after_build_mb": m1, "mem_after_steps_mb": m2, "ms_per_step_rough": ms}
    print("probe", out, flush=True)
    return out


# ---------------------------------------------------------------------------------------------- timing

WARM, WINDOWS, STEPS = 5, 3, 10


def _iters(obj, kind: str, n: int):
    """Per step: (pressure iterations, influence iterations) of the last n steps (both stages summed)."""
    if kind == "rigid":
        it = np.asarray(obj.history(n)["iters"], dtype=np.int64)  # (steps, 2 stages, 1 + K)
        return it[:, :, 0].sum(axis=1), it[:, :, 1:].reshape(it.shape[0], -1).sum(axis=1)
    h = obj.history(n)
    p = np.asarray(h["iters1"], dtype=np.int64) + np.asarray(h["iters2"], dtype=np.int64)
    return p, np.zeros_like(p)


def _timed(obj, kind: str) -> dict:
    obj.advance(WARM)
    ms = []
    for _ in range(WINDOWS):
        t0 = time.perf_counter()
        obj.advance(STEPS)
        ms.append(1e3 * (time.perf_counter() - t0) / STEPS)
    p, f = _iters(obj, kind, WINDOWS * STEPS)
    if not np.all(p > 0):  # a step without pressure iterations: the state is not finite (or trivial); not a timing
        raise RuntimeError(f"steps without CG iterations ({int(np.sum(p == 0))} of {p.size}): the run is not valid")
    return {"ms_windows": ms, "ms_per_step": float(np.median(ms)),
            "spread": float((max(ms) - min(ms)) / np.median(ms)),
            "pressure_iters_per_step": float(np.mean(p)), "influence_iters_per_step": float(np.mean(f))}


def _active(mu, slabs) -> dict:
    """Live cells (some face weight of the cell non-zero, fluidcraft.ref.poisson.dead_cells) of each slab's own planes."""
    w = [np.asarray(m) for m in mu]
    live = np.zeros(w[0].shape, dtype=bool)
    for d in range(3):
        live |= w[d] != 0.0
        live |= np.roll(w[d], -1, axis=d) != 0.0
    per = [int(live[s0:s0 + own].sum()) for s0, own in slabs]
    return {"live_per_slab": per, "imbalance": float(max(per) / np.mean(per)) if per else float("nan")}


def time_case(name: str, parts: int, devices) -> dict:
    import gc

    c = case(name)
    kind = c["kind"]
    out = {"case": name, "cells": c["cells"], "shape": c["shape"], "parts": parts, "devices": devices,
           "warm": WARM, "windows": WINDOWS, "steps": STEPS}
    t0 = time.perf_counter()
    one = c["make"]()
    out["build_single_s"] = time.perf_counter() - t0
    c["start"](one)
    out["single"] = _timed(one, kind)
    print("single", out["single"], flush=True)
    del one
    gc.collect()
    t0 = time.perf_counter()
    g = c["make"](parts, devices)
    out["build_group_s"] = time.perf_counter() - t0
    c["start"](g)
    out["group"] = _timed(g, kind)
    print("group", out["group"], flush=True)
    mu = g.P.mu if kind == "fixed" else g._up["mu"]
    out["slabs"] = [list(s) for s in g.slabs]
    out["balance"] = _active(mu, g.slabs)
    del g
    gc.collect()
    t1, tn = out["single"]["ms_per_step"], out["group"]["ms_per_step"]
    n = len(devices) if devices else parts
    out["speedup"] = t1 / tn
    out["efficiency"] = t1 / tn / n
    print("summary", {k: out[k] for k in ("speedup", "efficiency")},
          out["balance"], flush=True)
    return out


def profile_case(name: str, parts: int, devices) -> dict:
    """The group alone (``parts`` 0: the single-GPU object), WARM steps, then STEPS steps between cuProfilerStart and cuProfilerStop (for nsys with
    --capture-range=cudaProfilerApi)."""
    from tests.benchmarks.step_timing_3d import _Driver

    c = case(name)
    g = c["make"]() if parts == 0 else c["make"](parts, devices)  # parts 0: the single-GPU object
    c["start"](g)
    g.advance(WARM)
    drv = _Driver()
    drv.sync()
    drv.profiler(True)
    t0 = time.perf_counter()
    g.advance(STEPS)
    drv.sync()
    ms = 1e3 * (time.perf_counter() - t0) / STEPS
    drv.profiler(False)
    out = {"case": name, "parts": parts, "devices": devices, "steps": STEPS, "ms_per_step_profiled": ms}
    print("profile", out, flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "time", "profile"])
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", type=int, default=2)
    ap.add_argument("--devices", default="")
    args = ap.parse_args(argv)
    import jax

    jax.config.update("jax_enable_x64", True)
    if args.mode == "probe":
        res = probe(args.case)
    else:
        devs = [int(v) for v in args.devices.replace("+", " ").split()] or None
        res = (time_case if args.mode == "time" else profile_case)(args.case, args.parts, devs)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
