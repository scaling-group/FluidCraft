"""Outflow variants of the heart stage-1 step on a fixed body (L1-B): ``balance`` against ``weighted``.

:func:`run_fixed_sphere`: a fixed sphere in a bounded channel, the bounded immersed step with the two outflow
corrections side by side; for a body that does not move both must give the same fields and the same iterations.

``python -m tests.checks.idealized_left_ventricle_outflow --out <file>``
"""

from __future__ import annotations

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.bodies import idealized_left_ventricle_3d as lv
from fluidcraft.ref import boundary as bd
from fluidcraft.ref.grid import Grid


def _sphere(radius, xc):
    def sdf(points):
        dx = [points[e] - xc[e] for e in range(3)]
        q = jnp.sqrt(dx[0] ** 2 + dx[1] ** 2 + dx[2] ** 2)
        qs = jnp.where(q > 0.0, q, 1.0)
        return q - radius, tuple(c / qs for c in dx)
    return sdf


def run_fixed_sphere(steps: int = 8) -> dict:
    """L1-B: a fixed sphere in a bounded channel, ``balance`` against ``weighted``."""
    from fluidcraft.ref.bdim import measure
    from fluidcraft.ref.poisson import dead_cells

    h = 1.0 / 30.0
    grid = Grid.bounded((30, 30, 30), h)
    inflow = bd.Side("inflow", velocity=lambda p: (1.0 + 0.0 * p[0], 0.1 * np.sin(2 * p[1]), 0.0 * p[2]))
    bc = ((inflow, bd.Side("outflow", speed=1.0)), (bd.Side("wall"), bd.Side("wall")),
          (bd.Side("slip"), bd.Side("slip")))
    imm = measure(grid, _sphere(0.2, (0.45, 0.5, 0.5)), lambda p: (0.0 * p[0],) * 3, 1.0)
    dt = 0.005
    steps_ = {m: bd.make_bounded_immersed_step(grid, 0.01, dt, bc, convection="quick", tol=lv.TOL, outflow=m,
                                               prescribed="kept") for m in ("weighted", "balance")}
    u = tuple(jnp.zeros(grid.shape) for _ in range(3))
    state = {m: (u, jnp.zeros(grid.shape)) for m in steps_}
    mu = bd.poisson_weights(imm, grid)
    live = ~np.asarray(dead_cells(mu))
    rows = []
    for n in range(steps):
        res = {}
        for m, st in steps_.items():
            u_, p_, out = st(*state[m], imm)
            state[m] = (u_, p_)
            res[m] = (u_, p_, [int(v) for v in np.asarray(out["iterations"])])
        (ua, pa, ia), (ub, pb, ib) = res["weighted"], res["balance"]
        umax = max(float(jnp.max(jnp.abs(c))) for c in ua)
        du = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(ua, ub)) / umax
        pa_, pb_ = np.asarray(pa)[live], np.asarray(pb)[live]
        pa_, pb_ = pa_ - pa_.mean(), pb_ - pb_.mean()
        dp = float(np.max(np.abs(pa_ - pb_)) / max(np.max(np.abs(pa_)), 1e-300))
        rows.append({"step": n, "u_rel": du, "phi_rel": dp, "iters_weighted": ia, "iters_balance": ib})
    return {"rows": rows, "u_rel_max": max(r["u_rel"] for r in rows), "phi_rel_max": max(r["phi_rel"] for r in rows),
            "iterations_equal": all(r["iters_weighted"] == r["iters_balance"] for r in rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tests.checks.idealized_left_ventricle_outflow")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    res = run_fixed_sphere(args.steps)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("u_rel_max", "phi_rel_max", "iterations_equal")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
