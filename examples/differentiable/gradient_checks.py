"""Gradient checks of the differentiable reference step, as tables (fluidcraft.ref.adjoint).

Uses the case of ``tests/suite/test_adjoint.py`` (channel, heaving and rotating cylinder, four parameters) and
writes ``<out>/diff_checks.json`` with, for each number of steps: the Taylor remainders
``|J(p + e d) - J(p) - e g.d|`` and the central-difference errors per parameter and ``e``, the observed
orders; the dot-product test of tangent against adjoint for the map ``u0 -> u_N``; and the gradient
error at CG tolerances 1e-6 .. 1e-12 against 1e-13. Run from the repository root:

    python examples/differentiable/gradient_checks.py --out <folder> --steps 1 10 100 200
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np


def load_case():
    path = Path(__file__).resolve().parents[2] / "tests" / "suite" / "test_adjoint.py"
    spec = importlib.util.spec_from_file_location("diff_case", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 10, 100])
    parser.add_argument("--dot-steps", type=int, nargs="+", default=[1, 10, 100])
    parser.add_argument("--tol-steps", type=int, default=10)
    parser.add_argument("--case", choices=("energy", "force", "freebody", "freebody_quick"), default="energy",
                        help="energy: window energy of the channel case; force: its mean drag plus 0.3 mean lift "
                             "(smooth force readout); freebody: the free cylinder of B14's cavity with central "
                             "convection; freebody_quick: the same with QUICK")
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    case = load_case()
    from fluidcraft.ref import adjoint, ops

    eps = [10.0 ** -k for k in range(1, 8)]
    if args.case in ("freebody", "freebody_quick"):
        conv = "central" if args.case == "freebody" else None
        objective = (lambda q, n, conv=conv: case.free_body_objective(q, n, convection=conv))
        p0 = np.asarray(case.Q0)
        names, scale = ("force", "initial vx", "initial vy"), np.asarray([100.0, 10.0, 10.0])
    else:
        objective = case.objective if args.case == "energy" else case.force_objective
        p0, names, scale = case.P0, case.NAMES, case.SCALE
    p = jnp.asarray(p0)
    out = {"device": str(jax.devices()[0]), "case": args.case, "parameters": list(names), "p0": p0.tolist(),
           "scale": scale.tolist(), "eps": eps, "taylor": [], "dot": [], "tolerance": None}
    for n in args.steps:
        t = time.perf_counter()
        f = jax.jit(lambda q, n=n: objective(q, n))
        grad = np.asarray(jax.jit(jax.grad(lambda q, n=n: objective(q, n)))(p))
        j0 = float(f(p))
        row = {"steps": n, "J": j0, "grad": grad.tolist(), "params": []}
        for i, name in enumerate(names):
            d = jnp.zeros(len(names)).at[i].set(scale[i])
            g_dot = float(grad[i] * scale[i])
            rem, fd = [], []
            for e in eps:
                jp, jm = float(f(p + e * d)), float(f(p - e * d))
                rem.append(abs(jp - j0 - e * g_dot))
                fd.append(abs((jp - jm) / (2.0 * e) - g_dot) / abs(g_dot))
            orders = [math.log10(rem[k] / rem[k + 1]) if rem[k + 1] > 0 else None for k in range(len(eps) - 1)]
            row["params"].append({"name": name, "g_dot": g_dot, "remainder": rem, "fd_rel_error": fd,
                                  "orders": orders})
            print(n, name, "rem", " ".join(f"{r:.2e}" for r in rem), "| fd", " ".join(f"{x:.1e}" for x in fd),
                  flush=True)
        row["seconds"] = time.perf_counter() - t
        out["taylor"].append(row)

    if args.case != "energy":
        args.dot_steps, args.tol_steps = [], 0
    grid = case._grid()
    faces = tuple(jnp.asarray(m) for m in grid.face_weights())
    for n in args.dot_steps:
        step = case._step(p)

        def run(u, n=n, step=step):
            def body(carry, k):
                u, phi = carry
                u, phi, _ = step(u, phi, k * case.DT)
                return (u, phi), None
            (u, _), _ = adjoint.rollout(body, (u, jnp.zeros(grid.shape)), n)
            return u

        rng = np.random.default_rng(10 + n)
        v = tuple(m * jnp.asarray(rng.standard_normal(grid.shape)) for m in faces)
        w = tuple(m * jnp.asarray(rng.standard_normal(grid.shape)) for m in faces)
        u0 = case._initial()
        _, jv = jax.jit(lambda u, t: jax.jvp(run, (u,), (t,)))(u0, v)
        _, vjp = jax.vjp(jax.jit(run), u0)
        (jtw,) = vjp(w)
        a = sum(float(ops.fixed_sum(x * y)) for x, y in zip(w, jv))
        b = sum(float(ops.fixed_sum(x * y)) for x, y in zip(jtw, v))
        out["dot"].append({"steps": n, "w_Jv": a, "JTw_v": b, "rel": abs(a - b) / max(abs(a), abs(b))})
        print("dot", n, a, b, abs(a - b) / max(abs(a), abs(b)), flush=True)

    n = args.tol_steps
    if n == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"diff_checks_{args.case}.json"
        path.write_text(json.dumps(out, indent=1))
        print(path)
        return
    ref = np.asarray(jax.jit(jax.grad(lambda q: case.objective(q, n, tol=1e-13)))(p))
    tol_rows = []
    for tol in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
        g = np.asarray(jax.jit(jax.grad(lambda q, tol=tol: case.objective(q, n, tol=tol)))(p))
        rel = np.abs(g - ref) / np.abs(ref)
        tol_rows.append({"tol": tol, "grad": g.tolist(), "rel_error": rel.tolist(), "max_rel": float(rel.max())})
        print("tol", tol, float(rel.max()), flush=True)
    out["tolerance"] = {"steps": n, "reference_tol": 1e-13, "reference": ref.tolist(), "rows": tol_rows}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "diff_checks.json"
    path.write_text(json.dumps(out, indent=1))
    print(path)


if __name__ == "__main__":
    main()
