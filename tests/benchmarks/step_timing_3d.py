"""I1: BDIM's share of the 3D core's step, measured. Measurement only.

One launch builds one case, takes its warm-up steps, then times its steps between two device synchronizations
(``cuCtxSynchronize`` of the driver API). The report holds the milliseconds per step, the CG iterations of the timed
steps (pressure and influence solves, per step) and the step's recipe.

Cases: ``fix`` (3D-1Z cylinder, ``Flow3D``), ``rigid`` (V2 settling sphere, ``Rigid3D``). ``FLUIDCRAFT_I1_QUICK=1``
takes small grids of the same cases (a pipeline check only).

``python -m tests.benchmarks.step_timing_3d I1 --case fix --out report.json``.
"""

from __future__ import annotations

import ctypes
import json
import os
import socket
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import boundary as bd
from fluidcraft.cases.common import convection_scheme as _conv

MAXITER = 500


class _Driver:
    """The CUDA driver API through ctypes: synchronize, profiler start and stop (the primary context made current)."""

    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self._check(self.lib.cuInit(0), "cuInit")
        ctx = ctypes.c_void_p()
        self._check(self.lib.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        self.retained = False
        if not ctx.value:
            dev = ctypes.c_int()
            self._check(self.lib.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
            self._check(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
            self._check(self.lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            self.retained = True

    @staticmethod
    def _check(code, what):
        if code != 0:
            raise RuntimeError(f"{what} returned CUDA error {code}")

    def sync(self):
        self._check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def profiler(self, on: bool) -> int:
        return int(self.lib.cuProfilerStart() if on else self.lib.cuProfilerStop())


def _quick() -> bool:
    return os.environ.get("FLUIDCRAFT_I1_QUICK", "0") == "1"


def case_fix() -> dict:
    from fluidcraft.cuda import step3d as c3
    from fluidcraft.ref.bdim import measure
    from fluidcraft.cases.flows import schaefer_turek_3d_1z as xc

    n = 82 if _quick() else 164
    grid = xc.make_grid(n)
    dt, _ = xc.fixed_dt(grid)
    imm = measure(grid, xc.cylinder_sdf, xc.at_rest, xc.EPS_CELLS, xc.NU * dt / grid.h ** 2)
    bc = xc.boundary_conditions(grid.h)
    u = bd.make_fill(grid, bc)(xc.initial_velocity(grid))
    warm, steps = 20, 40
    core = c3.Flow3D(grid, xc.NU, dt, bc, convection="central", outflow="all", imm=imm, tol=1e-10, maxiter=MAXITER,
                     mg_dtype=np.float64, hist_cap=warm + steps + 8)
    core.set_state(tuple(np.asarray(a) for a in u))

    def iters(k):
        h = core.history(k)
        p = np.asarray(h["iters1"], dtype=np.int64) + np.asarray(h["iters2"], dtype=np.int64)
        return p, np.zeros_like(p)

    return {"grid": list(grid.shape), "dt": dt, "tol": 1e-10, "mg": "float64", "warm": warm, "steps": steps,
            "advance": lambda k: core.advance(k, sync=False), "iters": iters, "recipe": core.recipe,
            "setting": f"3D-1Z n = {n}, cylinder with the wall shift, central, outflow all"}


def case_rigid() -> dict:
    from fluidcraft.cuda.rigid3d import Rigid3D
    from fluidcraft.cases.bodies import settling_sphere_3d

    dh = 12 if _quick() else 36
    grid, bc, nu, dt, force, xc0 = settling_sphere_3d.setup(dh, 1.5)
    warm, steps = 20, 30
    dev = Rigid3D(grid, nu, dt, bc, radius=0.5, xc=xc0, density_ratio=1.5, force=force, convection="central",
                  tol=1e-9, maxiter=MAXITER, mg_dtype=np.float64, hist_cap=warm + steps + 8)
    u = [np.full(grid.shape, settling_sphere_3d.W0), np.zeros(grid.shape), np.zeros(grid.shape)]
    u = bd.make_fill(grid, bc)(tuple(jnp.asarray(a) for a in u))
    dev.set_state(tuple(np.asarray(a) for a in u), xc=xc0, q=(settling_sphere_3d.W0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def iters(k):
        it = np.asarray(dev.history(k)["iters"], dtype=np.int64)       # (steps, 2 solves, 1 + K)
        return it[:, :, 0].sum(axis=1), it[:, :, 1:].reshape(it.shape[0], -1).sum(axis=1)

    return {"grid": list(grid.shape), "dt": dt, "tol": 1e-9, "mg": "float64", "warm": warm, "steps": steps,
            "advance": dev.advance, "iters": iters, "recipe": dev.recipe,
            "setting": f"V2 sphere D/h = {dh}, s = 1.5, central"}


CASE_FNS = {"fix": case_fix, "rigid": case_rigid}


def run_i1(case: str) -> dict:
    t_build = time.perf_counter()
    c = CASE_FNS[case]()
    build_s = time.perf_counter() - t_build
    drv = _Driver()
    warm, steps = c["warm"], c["steps"]
    c["advance"](warm)
    drv.sync()
    t0 = time.perf_counter()
    c["advance"](steps)
    drv.sync()
    ms = 1e3 * (time.perf_counter() - t0) / steps
    p, inf = c["iters"](steps)
    cells = int(np.prod(c["grid"]))
    return {"case": "I1", "which": case, "host": socket.gethostname(), "quick": _quick(),
            "setting": c["setting"], "grid": c["grid"], "cells": cells, "dt": c["dt"], "tol": c["tol"],
            "mg": c["mg"], "warm": warm, "steps": steps, "ms_per_step": ms, "ns_per_cell_step": 1e6 * ms / cells,
            "pressure_iters": p.tolist(), "influence_iters": inf.tolist(),
            "pressure_iters_per_step": float(p.mean()), "influence_iters_per_step": float(inf.mean()),
            "context_retained": drv.retained,
            "build_s": build_s, "recipe": list(c["recipe"]()), "passed": True}


@_conv.entry
def main(argv=None) -> int:
    import argparse

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.benchmarks.step_timing_3d")
    parser.add_argument("name", choices=["I1"])
    parser.add_argument("--case", required=True, choices=sorted(CASE_FNS))
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = _conv.stamp(run_i1(args.case))
    text = json.dumps(report, indent=1, default=float)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
