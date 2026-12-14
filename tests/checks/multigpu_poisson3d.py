"""MG2a of the multi-GPU solver: the pressure
solve of ``cuda/poisson3d`` split into slabs along axis 0 on one GPU (``fluidcraft.cuda.poisson3d.PoissonGroup3D``, loopback)
against the undivided solver with the same ``lz`` (``Poisson3D``): the solution, the CG iterations and the relative
residual bit for bit (A2 to A5).

Problems: those of D1 (``tests.checks.poisson3d_lockstep.weights`` and ``right_hand_side``). ``python -m tests.checks.multigpu_poisson3d --out x.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

from fluidcraft.cuda import poisson3d as p3
from tests.checks import poisson3d_lockstep

LZ = 32

# name, shape, geometry, cycle, tail level, partition counts
CASES = [
    ("n128_box_f32", (128, 128, 128), "box", "f32", None, (1, 2, 3, 4)),
    ("n128_sphere_f32", (128, 128, 128), "sphere", "f32", None, (1, 2, 3, 4)),
    ("n128_sphere_f64", (128, 128, 128), "sphere", "f64", None, (1, 2, 3, 4)),
    ("n128_sphere_f32_tail3", (128, 128, 128), "sphere", "f32", 3, (1, 2, 4)),
    ("n256x128x128_sphere_f32", (256, 128, 128), "sphere", "f32", None, (1, 2, 3, 4)),
    ("n256x128x128_box_f64", (256, 128, 128), "box", "f64", None, (1, 2, 4)),
]


def _sha(x) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest()


def run_case(name, shape, geometry, cycle, tail, counts, tol=1e-10, devices=None, las=(1,)) -> dict:
    mu, h = poisson3d_lockstep.weights(shape, geometry)
    rhs = poisson3d_lockstep.right_hand_side(mu, h)
    dtype = np.float32 if cycle == "f32" else np.float64
    hier = p3.hierarchy3d(mu, h, "window")
    t0 = time.perf_counter()
    one = p3.Poisson3D(mu, h, mg_dtype=dtype, tol=tol, mode="window", tail_level=tail, lz=LZ, hier=hier)
    x1, k1, r1 = one.solve(rhs)
    ref = {"sha": _sha(x1), "iterations": k1, "relres": r1, "describe": one.describe().split("\n")[0]}
    del one
    out = {"shape": list(shape), "geometry": geometry, "cycle": cycle, "tail": tail, "tol": tol, "lz": LZ,
           "single": ref, "groups": {}, "setup_s": time.perf_counter() - t0}
    ok = True
    # with devices (MG4a, criteria P1 to P4): the loopback groups of `counts` and one group of len(devices) partitions
    # with partition p on devices[p]
    # las (MG2b, criteria B1 to B3): the first global coarse level of each group
    groups = [(n, None, la) for la in las for n in counts] + ([(len(devices), devices, la) for la in las]
                                                              if devices else [])
    for n, devs, la in groups:
        g = p3.PoissonGroup3D(mu, h, n, lz=LZ, mg_dtype=dtype, tol=tol, mode="window", tail_level=tail, hier=hier,
                              devices=devs, la=la)
        runs = []
        for _ in range(2):
            x, k, r = g.solve(rhs)
            runs.append({"sha": _sha(x), "iterations": k, "relres": r, "part_iterations": g.iterations(),
                         "max_abs_diff": float(np.max(np.abs(x - x1)))})
        same = all(rr["sha"] == ref["sha"] and rr["iterations"] == k1 and rr["relres"] == r1 for rr in runs)
        consistent = all(len(set(rr["part_iterations"])) == 1 for rr in runs)
        repeat = runs[0]["sha"] == runs[1]["sha"]
        key = (str(n) if devs is None else f"{n}@peer") + ("" if la == 1 else f"_la{la}")
        out["groups"][key] = {"slabs": [list(s) for s in g.slabs], "devices": [int(d) for d in g.g.devices()],
                              "runs": runs, "bitwise_equal_single": same, "parts_consistent": consistent,
                              "repeat_bitwise": repeat}
        ok = ok and same and consistent and repeat
        print(name, key, g.slabs, runs[0], "equal" if same else "DIFFERENT", flush=True)
        del g
    out["passed"] = ok
    return out


def MG2() -> dict:
    only = os.environ.get("FLUIDCRAFT_MG2_CASES")
    sel = set(only.split()) if only else None
    # FLUIDCRAFT_MG2_DEVICES ("0 1"): also one partition per listed device (peer); FLUIDCRAFT_MG2_COUNTS: the loopback counts
    devs = [int(v) for v in os.environ.get("FLUIDCRAFT_MG2_DEVICES", "").split()] or None
    cnt = os.environ.get("FLUIDCRAFT_MG2_COUNTS")
    las = tuple(int(v) for v in os.environ.get("FLUIDCRAFT_MG2_LA", "1").split())
    res = {"case": "MG2", "cases": {}}
    for name, shape, geo, cyc, tail, counts in CASES:
        if sel and name not in sel:
            continue
        use = tuple(int(v) for v in cnt.split()) if cnt else counts
        res["cases"][name] = run_case(name, shape, geo, cyc, tail, use, devices=devs, las=las)
    res["passed"] = all(c["passed"] for c in res["cases"].values())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import jax

    jax.config.update("jax_enable_x64", True)  # the hierarchy in float64, as tests.checks.poisson3d_lockstep
    res = MG2()
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("passed", res["passed"], flush=True)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
