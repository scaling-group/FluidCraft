"""UP: host-to-device uploads followed at once by their first consumer.

A plain ``cudaMemcpy`` from ordinary host memory goes through the default stream, may return before the
data has reached the device, and is not ordered with a stream created with ``cudaStreamNonBlocking``; a
kernel launched right after it can start on the previous contents. Every case here repeats the pattern
"upload, then at once the first consumer, nothing in between" ``FLUIDCRAFT_UP_DRAWS`` times (default 200) with
two data sets in turn, and compares every result bit for bit with the reference result of its data set.
The references are computed beforehand, twice each, with the uploaded buffers read back from the device
(a device-to-host copy through the same default stream, which returns when it has completed) and a pause
between the upload and the consumer.

Cases (``python -m tests.checks.upload_order_3d UPS --out file.json``):

* ``UPS``: ``cuda/step3d`` on the periodic box (:class:`fluidcraft.cuda.step3d.Flow3D`): ``set_state`` (velocity,
  potential, time state, then the refresh kernel) then one step, adaptive time step; ``set_time`` then one step,
  fixed time step.

:func:`p3d_cases` does the same for ``cuda/poisson3d`` (:class:`fluidcraft.cuda.poisson3d.Poisson3D`; float64 and float32
V-cycle, solve graph and host loop): ``rhs`` then ``solve()`` (what ``Poisson3D.solve`` does); the coarsest inverse
``inv`` then ``solve()``; the whole hierarchy and the weights (weights last) then ``prepare()`` and ``solve()``; the
tests run it.

A case that fails to run is recorded with its error and fails the report.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
import traceback

import jax
import numpy as np
from fluidcraft.cases.common import convection_scheme as _conv

PAUSE = 0.05     # seconds between the read-back and the consumer when a reference is computed


def _digest(arrays, values) -> str:
    out = hashlib.sha256()
    for a in arrays:
        out.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    out.update(np.ascontiguousarray(np.asarray(values, dtype=np.float64)).tobytes())
    return out.hexdigest()


def _rel(arrays, ref) -> float:
    worst = 0.0
    for a, b in zip(arrays, ref):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        scale = float(np.max(np.abs(b))) if b.size else 0.0
        diff = float(np.max(np.abs(a - b))) if b.size else 0.0
        if not np.isfinite(diff):
            return float("inf")
        worst = max(worst, diff / scale if scale > 0.0 else diff)
    return worst


def stress(name: str, run, draws: int, meta: dict | None = None) -> dict:
    """``run(p, careful)`` uploads data set ``p`` (0 or 1), launches the first consumer and returns
    ``(arrays, values)``; with ``careful`` it reads the uploaded buffers back and pauses before the consumer."""
    refs = []
    for p in (0, 1):
        a = run(p, True)
        b = run(p, True)
        refs.append({"arrays": a[0], "values": [float(v) for v in a[1]], "digest": _digest(*a),
                     "repeat_equal": _digest(*a) == _digest(*b)})
    rows = []
    for i in range(draws):
        p = i % 2
        arrays, values = run(p, False)
        d = _digest(arrays, values)
        rows.append({"draw": i, "data": p, "differs": d != refs[p]["digest"],
                     "relative_difference": _rel(arrays, refs[p]["arrays"]),
                     "values_equal": [float(v) for v in values] == refs[p]["values"]})
    bad = [r for r in rows if r["differs"]]
    out = {"case": name, "draws": draws, "differing": len(bad),
           "differing_by_data": [sum(1 for r in bad if r["data"] == q) for q in (0, 1)],
           "values_differing": sum(1 for r in rows if not r["values_equal"]),
           "largest_relative_difference": max((r["relative_difference"] for r in rows), default=0.0),
           "first_differing_draws": [r["draw"] for r in bad[:8]],
           "reference_digests": [r["digest"] for r in refs],
           "reference_values": [r["values"] for r in refs],
           "references_repeat": all(r["repeat_equal"] for r in refs),
           "references_differ": refs[0]["digest"] != refs[1]["digest"]}
    out.update(meta or {})
    print(f"UP {name}: differing {out['differing']}/{draws} (by data {out['differing_by_data']}) "
          f"largest relative difference {out['largest_relative_difference']:.3e} "
          f"references repeat={out['references_repeat']} differ={out['references_differ']}", flush=True)
    return out


def _guard(name: str, fn, cases: list) -> None:
    """Runs ``fn`` (which appends to ``cases``); an exception becomes a failed case."""
    try:
        fn()
    except Exception as ex:      # noqa: BLE001 - the report must say which case could not run
        cases.append({"case": name, "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()})
        print(f"UP {name}: ERROR {type(ex).__name__}: {ex}", flush=True)


# --------------------------------------------------------------------------- cuda/poisson3d

def p3d_cases(draws: int, quick: bool = False) -> list:
    from fluidcraft.cuda import poisson3d as p3
    from tests.checks import poisson3d_lockstep

    cases = []
    variants = [((32, 32, 32), "f64", 1), ((32, 32, 32), "f64", 0), ((32, 32, 32), "f32", 1),
                ((32, 32, 32), "f32", 0)]
    if not quick:
        variants.append(((64, 64, 64), "f32", 1))

    def one(shape, cycle, graph):
        dtype = np.float64 if cycle == "f64" else np.float32
        tag = f"p3d n{shape[0]} {cycle} {'graph' if graph else 'host loop'}"
        mu, h = poisson3d_lockstep.weights(shape, "sphere")
        hier = p3.hierarchy3d(mu, h, "window")
        solver = p3.Poisson3D(mu, h, mg_dtype=dtype, tol=1e-10, mode="window", graph=graph, hier=hier)
        s = solver.s
        cast = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.float64).astype(dtype))
        get_cycle = s.get_f32 if dtype == np.float32 else s.get_f64
        rhs = [np.ascontiguousarray(poisson3d_lockstep.right_hand_side(mu, h, seed=k), dtype=np.float64) for k in (0, 1)]

        def solve():
            k = s.solve()
            return [np.asarray(s.get_f64("x", list(shape)))], [int(k)]

        def run_rhs(p, careful):
            s.set("rhs", rhs[p])
            if careful:
                assert np.array_equal(np.asarray(s.get_f64("rhs", list(shape))), rhs[p])
                time.sleep(PAUSE)
            return solve()

        _guard(f"{tag}: rhs, solve", lambda: cases.append(stress(
            f"{tag}: rhs, solve", run_rhs, draws,
            {"solver": "p3d", "transfer": "rhs", "bytes": int(rhs[0].nbytes)})), cases)

        # the coarsest inverse: the true one and half of it (a weaker coarse solve, other iterates)
        inv = [cast(hier["inverse"]), cast(0.5 * np.asarray(hier["inverse"]))]

        def run_inv(p, careful):
            s.set("inv", inv[p])
            if careful:
                assert np.array_equal(np.asarray(get_cycle("inv", list(inv[p].shape))), inv[p])
                time.sleep(PAUSE)
            return solve()

        def case_inv():
            s.set("rhs", rhs[0])
            time.sleep(PAUSE)
            cases.append(stress(f"{tag}: inv, solve", run_inv, draws,
                                {"solver": "p3d", "transfer": "inv", "bytes": int(inv[0].nbytes)}))
            s.set("inv", inv[0])
            time.sleep(PAUSE)

        _guard(f"{tag}: inv, solve", case_inv, cases)

        # the whole hierarchy of two weight fields with the same window, the weights last, then prepare and solve
        mu_b = tuple(0.5 + 0.5 * np.asarray(m) for m in mu)
        hier_b = p3.hierarchy3d(mu_b, h, "window")
        nlev = len(hier["shapes"])

        def uploads(weights, hr):
            items = []
            for k in range(1, nlev - 1):
                lev = hr["coarse"][k]
                if lev["win"].size:
                    items.append((f"coef{k}", cast(lev["win"].reshape((p3.STENCIL,) + lev["win"].shape[3:]))))
                    items.append((f"diag{k}", cast(lev["diag"])))
                    items.append((f"live{k}", cast(lev["live"])))
            items.append(("inv", cast(hr["inverse"])))
            items.append(("null", cast(hr["null"])))
            for d in range(3):
                items.append((f"w{d}", np.ascontiguousarray(weights[d], dtype=np.float64)))
            return items

        sets = [uploads(mu, hier), uploads(mu_b, hier_b)]

        def run_reload(p, careful):
            for nm, arr in sets[p]:
                s.set(nm, arr)
            if careful:
                for nm, arr in sets[p]:
                    get = s.get_f64 if arr.dtype == np.float64 else s.get_f32
                    assert np.array_equal(np.asarray(get(nm, list(arr.shape))), arr), nm
                time.sleep(PAUSE)
            s.prepare()
            return solve()

        def case_reload():
            for k in range(1, nlev):
                a, b = hier["coarse"][k], hier_b["coarse"][k]
                if a["win"].shape != b["win"].shape or tuple(a["start"]) != tuple(b["start"]):
                    raise RuntimeError(f"the two weight fields have different windows on level {k}")
            s.set("rhs", rhs[0])
            time.sleep(PAUSE)
            cases.append(stress(f"{tag}: hierarchy and weights, prepare, solve", run_reload, draws,
                                {"solver": "p3d", "transfer": "coef, diag, live, inv, null, w0..w2",
                                 "bytes": {nm: int(arr.nbytes) for nm, arr in sets[0]}}))

        _guard(f"{tag}: hierarchy and weights, prepare, solve", case_reload, cases)

    for shape, cycle, graph in variants:
        _guard(f"p3d n{shape[0]} {cycle} graph={graph}", lambda: one(shape, cycle, graph), cases)
    return cases


# --------------------------------------------------------------------------- cuda/step3d on the periodic box

def core3d_cases(draws: int, quick: bool = False) -> list:
    from tests.checks import periodic_step3d

    cases = []
    n = 32

    def state_case(cycle, geometry):
        tag = f"core3d n{n} {geometry} {cycle} adaptive"
        st, _, _ = periodic_step3d.make_core(n, geometry, cycle, "adaptive", 1.0, 1e-10, None)
        base = periodic_step3d.initial_state(n, geometry)
        data = [tuple(np.ascontiguousarray(c) for c in base),
                tuple(np.ascontiguousarray(0.5 * c) for c in base)]

        def run(p, careful):
            st.set_state(data[p])                 # u0..u2, x2, the time state, then the refresh kernel
            if careful:
                u, _ = st.state()
                assert all(np.array_equal(a, b) for a, b in zip(u, data[p]))
                time.sleep(PAUSE)
                st.s.refresh()                    # again, now that the velocity is known to be on the device
            st.advance(1)
            u, phi = st.state()
            ts = st.time_state()
            return [*u, phi], [ts["t"], ts["dt"], ts["step"], *np.asarray(st.s.history(1)).ravel()]

        cases.append(stress(f"{tag}: set_state, one step", run, draws,
                            {"solver": "core3d", "transfer": "u0..u2, x2, time state",
                             "bytes": {"u0": int(data[0][0].nbytes), "time state": 56}}))

    def time_case(cycle):
        tag = f"core3d n{n} box {cycle} fixed"
        st, _, _ = periodic_step3d.make_core(n, "box", cycle, "fixed", 0.25, 1e-10, None)
        st.set_state(periodic_step3d.initial_state(n, "box"))
        data = [(0.25, 3), (1.5, 11)]

        def run(p, careful):
            st.s.set_time(float(data[p][0]), int(data[p][1]))
            if careful:
                assert tuple(st.s.time_state())[0] == data[p][0] and tuple(st.s.time_state())[2] == data[p][1]
                time.sleep(PAUSE)
            st.s.advance(1)
            st.s.synchronize()
            t, dt, step = st.s.time_state()
            return [], [t, dt, step]          # the fluid state moves on from draw to draw; the time state does not depend on it

        cases.append(stress(f"{tag}: set_time, one step", run, draws,
                            {"solver": "core3d", "transfer": "time state", "bytes": 56}))

    for cycle in ("f64",) if quick else ("f64", "f32"):
        _guard(f"core3d n{n} sphere {cycle}: set_state, one step", lambda: state_case(cycle, "sphere"), cases)
    _guard(f"core3d n{n} box f64: set_time, one step", lambda: time_case("f64"), cases)
    return cases


# --------------------------------------------------------------------------- report

def _report(name: str, parts, quick: bool) -> dict:
    draws = int(os.environ.get("FLUIDCRAFT_UP_DRAWS", "8" if quick else "200"))
    cases = []
    for part in parts:
        cases.extend(part(draws, quick))
    ran = [c for c in cases if "error" not in c]
    checks = {"every_case_ran": len(ran) == len(cases) and len(cases) > 0,
              "no_draw_differs": all(c["differing"] == 0 for c in ran),
              "references_repeat": all(c["references_repeat"] for c in ran),
              "references_differ": all(c["references_differ"] for c in ran)}
    total = sum(c["differing"] for c in ran)
    print(f"{name} draws per case {draws}: {total} differing in {len(ran)} cases; "
          f"{len(cases) - len(ran)} cases did not run", flush=True)
    return {"case": name, "host": socket.gethostname(), "draws": draws, "pause_seconds": PAUSE, "cases": cases,
            "differing_total": total, "checks": checks, "passed": all(checks.values())}


def run_core3d(quick: bool = False) -> dict:
    return _report("UPS", [core3d_cases], quick)


CASES = {"UPS": run_core3d}


@_conv.entry
def main(argv=None) -> int:
    import argparse

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.upload_order_3d")
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--out", default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    report = _conv.stamp(CASES[args.case](quick=args.quick))
    text = json.dumps(report, indent=1, default=float)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
    print(f"{args.case} passed={report['passed']} checks={report['checks']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
