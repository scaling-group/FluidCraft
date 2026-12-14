"""M-L0: the float32 V-cycle by default with a float64 retry of a stalled step.

``python -m tests.checks.vcycle_fallback_3d T --case fix --mg auto|f64|f32 --out r.json``: one timing launch of I1's ``fix`` (warm-up 20
steps, 40 timed): ms per step, the per-step CG iterations, the fallbacks; with ``--mg auto`` the default
``Flow3D(mg_dtype="auto")``, ``f64`` the float64 cycle, ``f32`` the float32 cycle without the retry.

``python -m tests.checks.vcycle_fallback_3d V --out v.json``: L0-c, the V4 valve on the medium grid, 10 steps with the default and with
the float64 cycle, the state hash and iterations of every step.

``python -m tests.checks.vcycle_fallback_3d C --case fix --out c.json``: the comparison of L0-b in one process: the same 60 steps with the
default and with the float64 cycle; the relative max-norm difference of the velocity and of the potential on the live
cells (mean removed), the iteration sequences, the fallbacks.
"""

from __future__ import annotations

import argparse
import json
import socket
import time

import numpy as np

from tests.benchmarks import step_timing_3d


def build(case: str, mg, steps: int = 40):
    import jax.numpy as jnp  # noqa: F401

    from fluidcraft.cuda import step3d as c3
    from fluidcraft.ref import boundary as bd
    from fluidcraft.ref.bdim import measure
    from fluidcraft.cases.flows import schaefer_turek_3d_1z as xc

    if case == "rigid":
        return build_rigid(mg, 30 if steps == 40 else steps)
    if case not in ("fix", "fix0"):
        raise ValueError(f"unknown case {case!r}")
    n = 82 if step_timing_3d._quick() else 164
    grid = xc.make_grid(n)
    dt, _ = xc.fixed_dt(grid)
    imm = None
    if case == "fix":
        imm = measure(grid, xc.cylinder_sdf, xc.at_rest, xc.EPS_CELLS, xc.NU * dt / grid.h ** 2)
    bc = xc.boundary_conditions(grid.h)
    u = bd.make_fill(grid, bc)(xc.initial_velocity(grid))
    warm = 20
    kw = {} if mg == "auto" else {"mg_dtype": {"f64": np.float64, "f32": np.float32}[mg]}
    core = c3.Flow3D(grid, xc.NU, dt, bc, convection="central", outflow="all", imm=imm, tol=1e-10, maxiter=step_timing_3d.MAXITER,
                     hist_cap=warm + steps + 8, **kw)
    core.set_state(tuple(np.asarray(a) for a in u))
    return core, grid, warm, steps


def build_rigid(mg, steps: int = 30):
    """I1's rigid case (V2 sphere D/h = 36, s = 1.5, central, 1e-9; warm-up 20, timed 30)."""
    import jax.numpy as jnp

    from fluidcraft.cuda.rigid3d import Rigid3D
    from fluidcraft.ref import boundary as bd
    from fluidcraft.cases.bodies import settling_sphere_3d

    dh = 12 if step_timing_3d._quick() else 36
    grid, bc, nu, dt, force, xc0 = settling_sphere_3d.setup(dh, 1.5)
    warm = 20
    kw = {} if mg == "auto" else {"mg_dtype": {"f64": np.float64, "f32": np.float32}[mg]}
    dev = Rigid3D(grid, nu, dt, bc, radius=0.5, xc=xc0, density_ratio=1.5, force=force, convection="central", tol=1e-9,
                  maxiter=step_timing_3d.MAXITER, hist_cap=warm + steps + 8, **kw)
    u = [np.full(grid.shape, settling_sphere_3d.W0), np.zeros(grid.shape), np.zeros(grid.shape)]
    u = bd.make_fill(grid, bc)(tuple(jnp.asarray(a) for a in u))
    dev.set_state(tuple(np.asarray(a) for a in u), xc=xc0, q=(settling_sphere_3d.W0, 0.0, 0.0, 0.0, 0.0, 0.0))
    return dev, grid, warm, steps


def iters(core, k):
    if not hasattr(core, "imm"):  # Rigid3D: pressure and influence iterations per step
        it = np.asarray(core.history(k)["iters"], dtype=np.int64)
        return [[int(a), int(b)] for a, b in zip(it[:, :, 0].sum(axis=1), it[:, :, 1:].reshape(it.shape[0], -1).sum(axis=1))]
    h = core.history(k)
    return (np.asarray(h["iters1"], dtype=np.int64) + np.asarray(h["iters2"], dtype=np.int64)).tolist()


def timing(case: str, mg: str, out: str) -> dict:
    drv = step_timing_3d._Driver()
    t0 = time.perf_counter()
    core, grid, warm, steps = build(case, mg)
    build_s = time.perf_counter() - t0
    core.advance(warm)
    drv.sync()
    t1 = time.perf_counter()
    core.advance(steps)
    drv.sync()
    wall = time.perf_counter() - t1
    cells = int(np.prod(grid.shape))
    rep = {"case": case, "mg": mg, "mg_mode": core.mg_mode, "host": socket.gethostname(), "cells": cells, "warm": warm,
           "steps": steps, "build_seconds": build_s, "ms_per_step": 1e3 * wall / steps,
           "ns_per_cell_step": 1e9 * wall / steps / cells, "pressure_iters": iters(core, warm + steps),
           "fallbacks": core.fallbacks}
    with open(out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "pressure_iters"}))
    return rep


def _not_worse(a, b) -> bool:
    """Per step, every count of a (an int, or [pressure, influence]) at most b's."""
    return all(all(p <= q for p, q in zip(np.atleast_1d(x), np.atleast_1d(y))) for x, y in zip(a, b))


def compare(case: str, out: str) -> dict:
    import jax.numpy as jnp

    from fluidcraft.ref import boundary as bd

    res = {}
    for mg in ("auto", "f64"):
        core, grid, warm, steps = build(case, mg)
        core.advance(warm + steps)
        u, phi = core.state()
        res[mg] = {"u": u, "phi": phi, "iters": iters(core, warm + steps), "fallbacks": core.fallbacks,
                   "mode": core.mg_mode}
        if case == "rigid":  # the cells linked by a face weight >= 1e-6 at the final position (v3d's measure)
            from fluidcraft.cuda.rigid3d import immersion_of

            b = core.body()
            res[mg]["q"], res[mg]["xc"] = np.asarray(b["q"]), np.asarray(b["xc"])
            imm = immersion_of(grid, core.specs, [tuple(np.asarray(b["xc"]).ravel())], core.eps_cells)
            m = [np.asarray(w) for w in bd.poisson_weights(imm, grid)]
            live = np.maximum.reduce([np.maximum(x, np.roll(x, -1, axis=d)) for d, x in enumerate(m)]) >= 1e-6
        else:
            live = ~np.asarray(bd.dead_cells(tuple(jnp.asarray(m) for m in core.mu)))
        del core
    a, b = res["auto"], res["f64"]
    scale = max(float(np.max(np.abs(x))) for x in b["u"])
    du = max(float(np.max(np.abs(x - y))) for x, y in zip(a["u"], b["u"])) / scale
    pa, pb = a["phi"][live] - a["phi"][live].mean(), b["phi"][live] - b["phi"][live].mean()
    dphi = float(np.max(np.abs(pa - pb))) / max(float(np.max(np.abs(pb))), 1e-300)
    body_rel = None
    if case == "rigid":
        body_rel = max(float(np.max(np.abs(a[k] - b[k]))) / max(float(np.max(np.abs(b[k]))), 1e-300) for k in ("q", "xc"))
    rep = {"case": case, "steps": warm + steps, "u_rel": du, "phi_rel_live": dphi, "body_rel": body_rel,
           "iters_auto": a["iters"],
           "iters_f64": b["iters"], "iters_not_worse": _not_worse(a["iters"], b["iters"]),
           "fallbacks": a["fallbacks"], "mode_auto": a["mode"], "mode_f64": b["mode"],
           "passed": bool(du <= 1e-7 and dphi <= 1e-6 and (body_rel is None or body_rel <= 1e-7) and not a["fallbacks"]
                          and _not_worse(a["iters"], b["iters"]))}
    with open(out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if not k.startswith("iters_")}))
    return rep


def v4_run(mg: str, steps: int, level: str = "medium") -> dict:
    """L0-c: the V4 valve (revision 3 settings, the start of a cycle from rest; an earlier run's case), step by step."""
    import hashlib

    import jax.numpy as jnp

    from fluidcraft.cuda.rigid3d import Rigid3D
    from fluidcraft.ref import boundary as bd
    from fluidcraft.cases.bodies import bileaflet_valve_3d

    grid = bileaflet_valve_3d.grid_for(level)
    bc = bileaflet_valve_3d.bc_for(grid)
    sp = bileaflet_valve_3d.specs(grid)
    knots, vals = bileaflet_valve_3d.factor_table(grid, 2)
    kw = {} if mg == "auto" else {"mg_dtype": np.float64 if mg == "f64" else np.float32}
    dev = Rigid3D(grid, 1.0 / bileaflet_valve_3d.RE, bileaflet_valve_3d.DT_CELLS * grid.h, bc, bodies=sp, convection="quick", tol=bileaflet_valve_3d.TOL,
                  factor_table=(knots, vals), hist_cap=4096, check_clear=False, **kw)
    th0 = [s["angle"] for s in sp[1:]]
    u = bd.make_fill(grid, bc)(tuple(jnp.zeros(grid.shape) for _ in range(3)), vals[0])
    dev.set_state(tuple(np.asarray(a) for a in u), theta=[0.0] + th0)
    rows = []
    for _ in range(steps):
        t0 = time.perf_counter()
        dev.advance(1)
        wall = time.perf_counter() - t0
        uu, phi = dev.state()
        h = hashlib.sha256()
        for a in tuple(uu) + (phi,):
            h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
        h.update(np.asarray(dev.s.body(), dtype=np.float64).tobytes())
        it = dev.history(1)["iters"][0]
        rows.append({"hash": h.hexdigest(), "iters": np.asarray(it).astype(int).tolist(), "seconds": wall})
    return {"mg": mg, "mode": dev.mg_mode, "cells": list(grid.shape), "rows": rows,
            "fallbacks": getattr(dev, "fallbacks", [])}


def v4_check(out: str, steps: int = 10) -> dict:
    a = v4_run("auto", steps)
    b = v4_run("f64", steps)
    fb = {r["step"] for r in a["fallbacks"]}
    per = []
    lead = True
    for n in range(steps):
        same = a["rows"][n]["hash"] == b["rows"][n]["hash"]
        lead = lead and same
        per.append({"step": n + 1, "fallback": (n + 1) in fb, "same_state_as_f64": same, "iters_auto": a["rows"][n]["iters"],
                    "iters_f64": b["rows"][n]["iters"]})
    first = [p for p in per if p["step"] <= 2]
    rep = {"cells": a["cells"], "steps": steps, "fallbacks": a["fallbacks"], "per_step": per,
           "passed": bool(all(p["fallback"] and p["same_state_as_f64"] and p["iters_auto"] == p["iters_f64"]
                              for p in first))}
    with open(out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({"passed": rep["passed"], "fallbacks": len(a["fallbacks"]),
                      "per_step": [(p["step"], p["fallback"], p["same_state_as_f64"]) for p in per]}))
    return rep


def v4_timing(mg: str, out: str, start: int = 2, steps: int = 8) -> dict:
    """The known limitation: the V4 valve on the medium grid, steps 1 .. start
    untimed (the stalled start), then steps start + 1 .. start + steps timed; ms per step and the iterations of every
    solve of the timed steps."""
    import jax.numpy as jnp

    from fluidcraft.cuda.rigid3d import Rigid3D
    from fluidcraft.ref import boundary as bd
    from fluidcraft.cases.bodies import bileaflet_valve_3d

    drv = step_timing_3d._Driver()
    grid = bileaflet_valve_3d.grid_for("medium")
    bc = bileaflet_valve_3d.bc_for(grid)
    sp = bileaflet_valve_3d.specs(grid)
    knots, vals = bileaflet_valve_3d.factor_table(grid, 2)
    kw = {} if mg == "auto" else {"mg_dtype": np.float64 if mg == "f64" else np.float32}
    dev = Rigid3D(grid, 1.0 / bileaflet_valve_3d.RE, bileaflet_valve_3d.DT_CELLS * grid.h, bc, bodies=sp, convection="quick", tol=bileaflet_valve_3d.TOL,
                  factor_table=(knots, vals), hist_cap=4096, check_clear=False, **kw)
    th0 = [s["angle"] for s in sp[1:]]
    u = bd.make_fill(grid, bc)(tuple(jnp.zeros(grid.shape) for _ in range(3)), vals[0])
    dev.set_state(tuple(np.asarray(a) for a in u), theta=[0.0] + th0)
    dev.advance(start)
    drv.sync()
    t1 = time.perf_counter()
    dev.advance(steps)
    drv.sync()
    wall = time.perf_counter() - t1
    it = np.asarray(dev.history(steps)["iters"]).astype(int)  # (steps, 2 stages, 1 + K)
    rep = {"case": "v4-medium", "mg": mg, "mode": dev.mg_mode, "cells": list(grid.shape), "start": start, "steps": steps,
           "ms_per_step": 1e3 * wall / steps, "iters": it.tolist(), "mean_iters_per_solve": float(it.mean()),
           "fallbacks": getattr(dev, "fallbacks", []), "host": socket.gethostname()}
    with open(out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "iters"}))
    return rep


def main():
    import jax

    jax.config.update("jax_enable_x64", True)  # as tests.benchmarks.step_timing_3d: the initial fills and hierarchies in float64
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["T", "C", "V", "VT"])
    ap.add_argument("--case", default="fix")
    ap.add_argument("--mg", default="auto", choices=["auto", "f64", "f32"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "V":
        v4_check(a.out)
    elif a.what == "VT":
        v4_timing(a.mg, a.out)
    elif a.what == "T":
        timing(a.case, a.mg, a.out)
    else:
        compare(a.case, a.out)


if __name__ == "__main__":
    main()
