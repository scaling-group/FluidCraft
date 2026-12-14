"""Runs of the tools ``envs`` and ``gradient`` in their own process: ``python -m fluidcraft.agent.worker
<envs|gradient> '<json arguments>'`` prints one JSON object.

``envs`` marches a batch of :class:`fluidcraft.cylinder_envs2d.CylinderEnvs2D` (the B2 channel with a cylinder that may rotate) and,
with ``check``, the first and the last environment alone with :func:`fluidcraft.cylinder_envs2d.reference_run`, and reports
the largest relative difference of their forces against the batch (the batch and the single run share the
reference step, so the difference is round-off).

``gradient`` evaluates :func:`fluidcraft.agent.gradient_channel2d.objective` and its gradient (reverse mode through the
time steps) and, with ``check``, a central difference per parameter.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np


def _vector(values, n):
    v = np.asarray(values, dtype=np.float64)
    return np.full(n, v[0]) if v.size == 1 else v


def run_envs(args: dict) -> dict:
    import jax

    jax.config.update("jax_enable_x64", True)
    from .. import cylinder_envs2d as E

    n = int(args["n"])
    re, alpha = _vector(args["re"], n), _vector(args["alpha"], n)
    start = time.perf_counter()
    case = E.CylinderChannel2D(level=int(args["level"]), re_min=float(args["re_min"]),
                             alpha_max=float(np.max(np.abs(alpha))) if alpha.size else 0.0)
    envs = E.CylinderEnvs2D(case, n=n, backend=args["backend"], control_steps=int(args["control_steps"]), probes=False)
    envs.reset(re=re, alpha=alpha)
    cd, cl, iters = [], [], []
    for _ in range(int(args["calls"])):
        obs = envs.step()
        cd.append(np.asarray(obs["c_d"]))
        cl.append(np.asarray(obs["c_l"]))
        iters.append(np.asarray(obs["iterations"]))
    cd, cl, iters = (np.concatenate(a, axis=1) for a in (cd, cl, iters))   # (n, steps[, 2])
    seconds = time.perf_counter() - start
    nsteps = cd.shape[1]
    out = {"case": "fluidcraft.cylinder_envs2d.CylinderChannel2D", "backend": args["backend"], "level": case.level,
           "h": float(case.h), "dt": float(case.dt), "n": n, "steps": nsteps, "t": float(envs.t),
           "environments": [{"re": float(re[k]), "alpha": float(alpha[k]), "c_d_last": float(cd[k, -1]),
                             "c_l_last": float(cl[k, -1]), "c_d_mean": float(cd[k].mean()),
                             "cg_iterations_mean": float(iters[k].mean())} for k in range(min(n, 64))],
           "finite": bool(np.all(np.isfinite(cd)) and np.all(np.isfinite(cl))), "seconds": round(seconds, 2)}
    if n > 64:
        out["note"] = f"the first 64 of {n} environments are listed"
    if args.get("check"):
        if not hasattr(E, "reference_run"):
            out["check"] = {"verdict": "n/a", "note": "this build has no fluidcraft.cylinder_envs2d.reference_run"}
        else:
            worst = 0.0
            for k in sorted({0, n - 1}):
                single = E.reference_run(case, float(re[k]), float(alpha[k]), nsteps, tol=envs.tol)
                f = single["force"] * case.coefficient
                for got, want in ((cd[k], f[:, 0]), (cl[k], f[:, 1])):
                    scale = max(float(np.max(np.abs(want))), 1e-300)
                    worst = max(worst, float(np.max(np.abs(got - want))) / scale)
            out["check"] = {"name": "batch.equals_single", "environments": sorted({0, n - 1}),
                            "max_relative_difference": worst, "threshold": 1e-10,
                            "verdict": "pass" if worst <= 1e-10 else "fail",
                            "note": "forces of each environment of the batch against the same environment marched "
                                    "alone by the reference step, relative to the largest force"}
    return out


def run_gradient(args: dict) -> dict:
    import jax

    jax.config.update("jax_enable_x64", True)
    from . import gradient_channel2d as G

    p = np.array([args["inflow"], args["radius"], args["heave"], args["rotation"]], dtype=np.float64)
    nsteps = int(args["nsteps"])
    start = time.perf_counter()
    value, grad = G.value_and_grad(p, nsteps)
    out = {"problem": G.PROBLEM, "parameters": dict(zip(G.NAMES, map(float, p))), "nsteps": nsteps,
           "dt": G.DT, "value": value, "gradient": dict(zip(G.NAMES, map(float, grad)))}
    if args.get("check"):
        rows = []
        for i, name in enumerate(G.NAMES):
            diffs = []
            for e in G.STEPS:
                d = np.zeros(4)
                d[i] = e * G.SCALE[i]
                fd = (G.value(p + d, nsteps) - G.value(p - d, nsteps)) / (2.0 * d[i])
                diffs.append({"step": float(d[i]), "central_difference": fd,
                              "relative_difference": abs(fd - grad[i]) / max(abs(grad[i]), 1e-300)})
            best = min(diffs, key=lambda r: r["relative_difference"])
            rows.append({"parameter": name, "gradient": float(grad[i]), "best": best, "steps": diffs})
        worst = max(r["best"]["relative_difference"] for r in rows)
        out["check"] = {"name": "grad.central_difference", "rows": rows, "max_relative_difference": worst,
                        "threshold": G.FD_THRESHOLD, "verdict": "pass" if worst <= G.FD_THRESHOLD else "fail",
                        "note": "per parameter the best agreement over five steps (truncation error falls with the "
                                "step, round-off grows), as in tests/suite/test_adjoint.py"}
    out["finite"] = bool(math.isfinite(value) and np.all(np.isfinite(grad)))
    out["seconds"] = round(time.perf_counter() - start, 2)
    return out


RUNS = {"envs": run_envs, "gradient": run_gradient}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] not in RUNS:
        print(f"usage: python -m fluidcraft.agent.worker <{'|'.join(RUNS)}> '<json arguments>'", file=sys.stderr)
        return 2
    try:
        out = RUNS[argv[0]](json.loads(argv[1]))
    except Exception as ex:     # the error as a result, so the job reports it
        print(json.dumps({"error": f"{type(ex).__name__}: {ex}"}))
        return 1
    print(json.dumps(out, indent=1))
    return 0 if out.get("finite", True) and out.get("check", {}).get("verdict") != "fail" else 1


if __name__ == "__main__":
    sys.exit(main())
