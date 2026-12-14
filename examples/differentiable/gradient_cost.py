"""Cost of one gradient through many steps relative to one forward run (fluidcraft.ref.adjoint).

The channel of ``examples/differentiable/inverse_inflow.py`` (fixed cylinder, four inflow modes, bounded
projection-BDIM reference step with the differentiable Poisson solve). For each number of steps it
compiles the forward objective (``forward_plain``: the step as it is, the reference of the ratios;
``forward_scan``: with the differentiable solve; ``forward``: with the per-step checkpoint wrapper as well;
``forward_rebuild``: the plain step building its multigrid hierarchy in every step, the steps' default) and
its gradient with three tape strategies (``jax.checkpoint`` per step, segments of about ``sqrt(steps)``
steps, no checkpointing). The geometry is fixed and every run except ``forward_rebuild`` builds the
multigrid hierarchy once, before the loop (``adjoint.reusable_preconditioner``). It times the best of ``--repeats``
runs after a warm-up, and reads XLA's memory analysis of each compiled program (temporary buffers,
the working memory beyond arguments and results). The values are checked to be finite and the gradients
of the three strategies are compared (``grad_spread``). Writes ``<out>/diff_cost.json``.

    python examples/differentiable/gradient_cost.py --out <folder> --steps 100 200
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


def make(nx: int, ny: int):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from fluidcraft.ref import adjoint, bdim, boundary, ops
    from fluidcraft.ref.boundary import Side
    from fluidcraft.ref.grid import Grid

    h = 1.0 / ny
    grid = Grid.bounded((nx, ny), h, align=8)
    nu = 0.005
    dt = min(0.25 * h, 0.1 * h * h / nu)       # Courant number about 0.3, diffusion number at most 0.1
    modes = tuple((lambda k: (lambda q: (np.sin(k * np.pi * q[1]), np.zeros_like(q[1]))))(k) for k in range(1, 5))
    bc = ((Side("inflow", modes), Side("outflow", speed=0.6)), (Side("wall"), Side("wall")))

    def sdf(points):
        dx, dy = points[0] - 0.5, points[1] - 0.45
        r = np.hypot(dx, dy)
        rs = np.where(r > 0.0, r, 1.0)
        return r - 0.1, (dx / rs, dy / rs)

    imm = bdim.measure(grid, sdf, lambda p: (np.zeros_like(p[0]), np.zeros_like(p[0])))
    fill = boundary.make_fill(grid, bc)
    x, y = grid.centres()
    win = jnp.asarray(((x > 0.9) & (x < 1.8) & (y > 0.15) & (y < 0.85)).astype(np.float64))

    # built here, outside every traced function, from the concrete weights of the fixed geometry
    fixed_pre = adjoint.reusable_preconditioner(boundary.poisson_weights(imm, grid), h, periodic=grid.periodic)

    def objective(theta, steps, segment, checkpoint, poisson, aux=False, prebuilt=True):
        """Mean window energy; with ``aux``, ``(value, CG iterations of the forward pass)``.

        ``prebuilt`` (default): the multigrid hierarchy of the fixed geometry is built once, before the
        loop (``adjoint.reusable_preconditioner``); otherwise every step builds it (the steps' default).
        """
        step = boundary.make_bounded_immersed_step(grid, nu, dt, bc, inflow_factor=lambda t: theta,
                                                   poisson=poisson)
        u0 = fill((jnp.zeros(grid.shape), jnp.zeros(grid.shape)), theta)
        pre = fixed_pre if prebuilt else "mg"

        def body(carry, k):
            u, phi = carry
            u, phi, st = step(u, phi, imm, pre, k * dt)
            return (u, phi), (ops.fixed_sum(win * (u[0] ** 2 + u[1] ** 2)), jnp.sum(st["iterations"]))

        _, (e, iters) = adjoint.rollout(body, (u0, jnp.zeros(grid.shape)), steps, segment=segment,
                                        checkpoint=checkpoint)
        return (jnp.mean(e), jnp.sum(iters)) if aux else jnp.mean(e)

    return objective, adjoint


def timed(fn, arg, repeats: int):
    import jax

    jax.block_until_ready(fn(arg))                      # warm-up (compiled already)
    best = math.inf
    for _ in range(repeats):
        t = time.perf_counter()
        jax.block_until_ready(fn(arg))
        best = min(best, time.perf_counter() - t)
    return best


def memory(compiled) -> dict:
    try:
        m = compiled.memory_analysis()
    except Exception as exc:                            # noqa: BLE001 - not every backend reports it
        return {"error": str(exc)}
    if m is None:
        return {"error": "no memory analysis"}
    return {k: int(getattr(m, k)) for k in ("temp_size_in_bytes", "argument_size_in_bytes",
                                            "output_size_in_bytes", "generated_code_size_in_bytes")
            if hasattr(m, k)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--nx", type=int, default=96)
    parser.add_argument("--ny", type=int, default=48)
    parser.add_argument("--steps", type=int, nargs="+", default=[100, 200])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-plain", action="store_true", help="leave out the run without checkpointing")
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp

    objective, adjoint = make(args.nx, args.ny)
    theta = jnp.asarray([1.0, 0.3, 0.2, -0.1])
    rows = []
    for steps in args.steps:
        seg = max(d for d in range(1, int(math.isqrt(steps)) + 1) if steps % d == 0)
        variants = [("forward", None), ("grad_step", "step"), (f"grad_segment{seg}", seg)]
        plain = [("forward_plain", "plain"), ("forward_scan", "scan"), ("forward_rebuild", "rebuild")]
        if not args.skip_plain:
            variants.append(("grad_none", "none"))
        row = {"steps": steps, "grid": [args.nx, args.ny], "device": str(jax.devices()[0])}
        for name, mode in plain + variants:
            if mode == "plain":        # the step as it is (plain solve), scan without checkpoints: one forward run
                f = lambda th, s=steps: objective(th, s, None, False, None)  # noqa: E731
            elif mode == "rebuild":    # the plain step building its multigrid hierarchy in every step
                f = lambda th, s=steps: objective(th, s, None, False, None, prebuilt=False)  # noqa: E731
            elif mode == "scan":       # the differentiable solve, scan without checkpoints
                f = lambda th, s=steps: objective(th, s, None, False, adjoint.solve_weighted_diff)  # noqa: E731
            elif mode is None:
                f = lambda th, s=steps: objective(th, s, None, True, adjoint.solve_weighted_diff)  # noqa: E731
            elif mode == "step":
                f = jax.grad(lambda th, s=steps: objective(th, s, None, True, adjoint.solve_weighted_diff))
            elif mode == "none":
                f = jax.grad(lambda th, s=steps: objective(th, s, None, False, adjoint.solve_weighted_diff))
            else:
                f = jax.grad(lambda th, s=steps, k=mode: objective(th, s, k, True, adjoint.solve_weighted_diff))
            t = time.perf_counter()
            compiled = jax.jit(f).lower(theta).compile()
            compile_s = time.perf_counter() - t
            seconds = timed(compiled, theta, args.repeats)
            value = np.asarray(compiled(theta), dtype=np.float64)
            if not np.all(np.isfinite(value)):
                raise FloatingPointError(f"{name} at {steps} steps is not finite: {value}")
            row[name] = {"seconds": seconds, "compile_seconds": compile_s, "memory": memory(compiled),
                         "value": value.tolist()}
            print(steps, name, f"{seconds:.3f} s", value, row[name]["memory"], flush=True)
        grads = [np.asarray(row[name]["value"]) for name, _ in variants[1:]]
        row["grad_spread"] = float(max(np.max(np.abs(g - grads[0])) for g in grads) / np.max(np.abs(grads[0])))
        fwd = row["forward_plain"]
        for name, _ in plain[1:] + variants:
            r = row[name]
            r["time_ratio"] = r["seconds"] / fwd["seconds"]
            if "temp_size_in_bytes" in r["memory"] and fwd["memory"].get("temp_size_in_bytes"):
                r["temp_ratio"] = r["memory"]["temp_size_in_bytes"] / fwd["memory"]["temp_size_in_bytes"]
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "diff_cost.json"
    path.write_text(json.dumps(rows, indent=1))
    print(path)


if __name__ == "__main__":
    main()
