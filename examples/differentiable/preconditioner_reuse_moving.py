"""The preconditioner of a moving body in a gradient run: the multigrid hierarchy built in every step (the steps'
default) against one hierarchy per segment of K steps, built from the geometry in the middle of the segment with the
gradient stopped and used for every Poisson solve of the segment (forward, tangent and adjoint).

The operator of every solve stays the step's own, so the converged solutions, the value and the gradient are the same
to the CG tolerance; a hierarchy that is a few steps old costs CG iterations instead. The case is the channel of the
differentiability tests (``tests/suite/test_adjoint.py``): a cylinder that heaves and rotates in prescribed motion, the
window energy behind it, its gradient with respect to the inflow amplitude, the radius, the heave amplitude and the
rotation rate.

    python examples/differentiable/preconditioner_reuse_moving.py --nx 48 --ny 24 --steps 40 --segments 1 4 10 [--out moving.json]
"""

from __future__ import annotations

import argparse
import json
import math
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from fluidcraft.ref import adjoint, boundary, ops  # noqa: E402
from fluidcraft.ref.boundary import Side, poisson_weights  # noqa: E402
from fluidcraft.ref.grid import Grid  # noqa: E402
from fluidcraft.ref.prescribed_rigid import PrescribedBody, make_prescribed_step  # noqa: E402

NU = 0.01
P0 = (1.0, 0.12, 0.05, 0.5)          # inflow amplitude, radius, heave amplitude, rotation rate


def setup(nx: int, ny: int):
    h = 1.0 / ny
    grid = Grid.bounded((nx, ny), h, align=8)
    bc = ((Side("inflow", lambda q: (4.0 * q[1] * (1.0 - q[1]), np.zeros_like(q[1]))), Side("outflow", speed=2.0 / 3.0)),
          (Side("wall"), Side("wall")))
    return grid, bc, 0.25 * h


def make_objective(nx: int, ny: int, steps: int, segment: int | None, tol: float):
    grid, bc, dt = setup(nx, ny)
    x, y = grid.centres()
    win = jnp.asarray(((x > 0.7) & (x < 1.6) & (y > 0.2) & (y < 0.8)).astype(np.float64))
    yf = grid.faces(0)[1]
    u0 = boundary.make_fill(grid, bc)((jnp.asarray(4.0 * yf * (1.0 - yf)), jnp.zeros(grid.shape)))
    h = grid.h

    def body(p):
        w = 2.0 * math.pi

        def sdf(points, xc):
            dx, dy = points[0] - xc[0], points[1] - xc[1]
            r = jnp.sqrt(dx * dx + dy * dy + 1e-300)
            return r - p[1], (dx / r, dy / r)

        return PrescribedBody(sdf, position=lambda t: (jnp.asarray(0.5), 0.5 + p[2] * jnp.sin(w * t)),
                              velocity=lambda t: jnp.stack([0.0 * t, p[2] * w * jnp.cos(w * t), p[3] + 0.0 * t]))

    def objective(p):
        step = make_prescribed_step(grid, NU, dt, bc, body(p), inflow_factor=lambda t: p[0], tol=tol,
                                    poisson=adjoint.solve_weighted_diff, convection="central")

        def energy(u):
            return 0.5 * h * h * ops.fixed_sum(win * (u[0] ** 2 + u[1] ** 2))

        def one(carry, k, pre="mg"):
            u, phi, it = carry
            u, phi, out = step(u, phi, k * dt, pre)
            return (u, phi, it + jnp.sum(out["iterations"])), energy(u)

        start = (u0, jnp.zeros(grid.shape), jnp.asarray(0, dtype=jnp.int64))
        if segment is None:
            (u, _, it), e = adjoint.rollout(one, start, steps)
        else:
            if steps % segment:
                raise ValueError("steps must be a multiple of the segment")

            def run_segment(carry, ks):
                # the K steps of the segment unrolled: the hierarchy (a closure over this trace's arrays) and the
                # solves that use it stay in one trace level (an inner scan would close over the outer one's)
                middle = (ks[0] + 0.5 * segment) * dt
                imm = step.geometry(middle)[0]
                mu = jax.tree_util.tree_map(jax.lax.stop_gradient, poisson_weights(imm, grid))
                pre = adjoint.reusable_preconditioner(mu, h, periodic=grid.periodic)
                es = []
                for j in range(segment):
                    carry, e_j = one(carry, ks[j], pre)
                    es.append(e_j)
                return carry, jnp.stack(es)

            seg = jax.checkpoint(run_segment, prevent_cse=False)
            ks = jnp.arange(steps).reshape(steps // segment, segment)
            (u, _, it), e = jax.lax.scan(seg, start, ks)
            e = e.reshape(steps)
        return jnp.mean(e) + energy(u), it

    return objective


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--nx", type=int, default=48)
    ap.add_argument("--ny", type=int, default=24)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--segments", type=int, nargs="+", default=[1, 4, 10])
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p0 = jnp.asarray(P0)
    rows = []
    for seg in [None] + list(a.segments):
        obj = make_objective(a.nx, a.ny, a.steps, seg, a.tol)
        vg = jax.jit(jax.value_and_grad(lambda p: obj(p)[0]))
        fwd = jax.jit(obj)
        v, g = vg(p0)
        jax.block_until_ready(g)
        t0 = time.perf_counter()
        v, g = vg(p0)
        jax.block_until_ready(g)
        tg = time.perf_counter() - t0
        f, it = fwd(p0)
        jax.block_until_ready(f)
        t0 = time.perf_counter()
        f, it = fwd(p0)
        jax.block_until_ready(f)
        tf = time.perf_counter() - t0
        rows.append({"segment": "per step" if seg is None else seg, "value": float(v), "grad": [float(x) for x in g],
                     "forward_cg_iterations": int(it), "forward_s": tf, "gradient_s": tg})
        print(json.dumps(rows[-1]), flush=True)
    ref = rows[0]
    for r in rows[1:]:
        r["value_rel"] = abs(r["value"] - ref["value"]) / abs(ref["value"])
        r["grad_rel"] = float(np.max(np.abs(np.subtract(r["grad"], ref["grad"]))) / np.max(np.abs(ref["grad"])))
        r["gradient_speedup"] = ref["gradient_s"] / r["gradient_s"]
        r["forward_speedup"] = ref["forward_s"] / r["forward_s"]
        print(f"segment {r['segment']}: value {r['value_rel']:.1e}, gradient {r['grad_rel']:.1e}, "
              f"CG iterations {r['forward_cg_iterations']} vs {ref['forward_cg_iterations']}, "
              f"forward {r['forward_speedup']:.2f}x, gradient {r['gradient_speedup']:.2f}x", flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"args": vars(a), "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
