"""The ``default.bitwise`` proof: a library program, at the case's frame, against the case's original shape function.

For every default grid of an anchor (:mod:`fluidcraft.geometry.case_geometry`) the original function and the program
are evaluated on the points where the case evaluates its shape (the faces of the grid, the cell centres where
the case reads them, the finest level of nested grids, the node lattice of a raster); the distance, every normal
component and every velocity component must have the same dtype, shape and bytes. Nothing is rounded or toleranced:
one differing bit fails the proof.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

from .case_geometry import CaseGeometry, CaseGrid, find
from .program import load
from .. import case_registry


def _bytes(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a))


def _same(a, b) -> dict:
    a, b = _bytes(a), _bytes(b)
    row = {"dtype": [str(a.dtype), str(b.dtype)], "shape": list(a.shape)}
    if a.dtype != b.dtype or a.shape != b.shape:
        row.update(equal=False, why="dtype or shape differ", shape_b=list(b.shape))
        return row
    equal = a.tobytes() == b.tobytes()
    row["equal"] = equal
    if not equal:
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        ua, ub = a.view(np.uint8).reshape(a.size, -1), b.view(np.uint8).reshape(b.size, -1)
        row["differing"] = int(np.count_nonzero((ua != ub).any(axis=1)))
        row["max_abs_diff"] = float(np.nanmax(diff)) if diff.size else 0.0
    return row


def _digest(arrays) -> str:
    m = hashlib.sha256()
    for a in arrays:
        m.update(_bytes(a).tobytes())
    return m.hexdigest()


def _compare_sdf(lay: CaseGrid, prog, p) -> list:
    sdf, vel = prog.bind(p, host=lay.host)
    rows = []
    for label, pts in lay.points():
        d0, n0 = lay.original(pts)
        d1, n1 = sdf(pts)
        parts = {"distance": _same(d0, d1)}
        for k, (a, b) in enumerate(zip(n0, n1)):
            parts[f"normal_{k}"] = _same(a, b)
        if lay.original_velocity is not None:
            for k, (a, b) in enumerate(zip(lay.original_velocity(pts), vel(pts))):
                parts[f"velocity_{k}"] = _same(a, b)
        rows.append({"points": label, "count": int(np.asarray(pts[0]).size),
                     "equal": all(r["equal"] for r in parts.values()), "parts": parts,
                     "sha256": _digest([d1, *n1])})
    return rows


def _compare_moving(lay: CaseGrid, prog, p) -> list:
    import jax

    diameter = p["diameter"]
    program = jax.jit(lambda pts, xc: prog.sdf(pts, {"diameter": diameter, "centre": xc}))
    rows = []
    for t in lay.times:
        xc = lay.position(t)
        for label, pts in lay.points():
            d0, n0 = lay.original(pts, xc)
            d1, n1 = program(pts, xc)
            parts = {"distance": _same(d0, d1)}
            for k, (a, b) in enumerate(zip(n0, n1)):
                parts[f"normal_{k}"] = _same(a, b)
            rows.append({"points": f"{label}, t = {t:.6g}", "count": int(np.asarray(pts[0]).size),
                         "equal": all(r["equal"] for r in parts.values()), "parts": parts,
                         "sha256": _digest([d1, *n1])})
    return rows


def _compare_lattice(lay: CaseGrid, prog, p) -> list:
    sdf, _ = prog.bind(p, host=True)
    ref = lay.original()
    planes = []
    for label, pts in lay.points():
        d, _ = sdf(pts)
        planes.append(np.asarray(d) / lay.half)     # node_distance returns half cells
    mine = np.concatenate(planes, axis=1)
    row = _same(ref, mine)
    return [{"points": f"node lattice {list(ref.shape)} (distance in half cells)", "count": int(ref.size),
             "equal": row["equal"], "parts": {"distance": row}, "sha256": _digest([mine])}]


def prove(case: str, quick: bool = False, layouts=None) -> dict:
    """Run the proof of one anchor; ``layouts`` (names) restricts it to some of the default grids."""
    anchor: CaseGeometry = find(case)
    prog = load(anchor.program)
    out = {"case": anchor.case, "program": anchor.program, "program_sha256": prog.sha256, "grids": []}
    for lay in anchor.layouts(quick):
        if layouts and lay.name not in layouts:
            continue
        p = prog.resolve(frame=lay.frame)
        start = time.perf_counter()
        if lay.compare == "moving":
            rows = _compare_moving(lay, prog, p)
        elif lay.compare == "lattice":
            rows = _compare_lattice(lay, prog, p)
        else:
            rows = _compare_sdf(lay, prog, p)
        out["grids"].append({"grid": lay.name, "h": lay.h, "note": lay.note, "host": lay.host,
                             "equal": all(r["equal"] for r in rows), "points": sum(r["count"] for r in rows),
                             "seconds": time.perf_counter() - start, "rows": rows})
    out["equal"] = bool(out["grids"]) and all(g["equal"] for g in out["grids"])
    return out


VOLATILE = {"seconds", "compile_seconds", "measure_seconds", "ms_per_step", "ns_per_cell_step", "environment",
            "wall_s", "wall_seconds", "elapsed", "host", "geometry", "clock_seconds", "run_seconds"}


def _strip(obj):
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _diff_paths(a, b, path="", out=None, limit=20):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in one report")
            else:
                _diff_paths(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _diff_paths(x, y, f"{path}[{i}]", out, limit)
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and a != a and b != b):
        out.append(f"{path}: {a!r} != {b!r}"[:200])
    return out


def default_spec(case: str, quick: bool = True):
    """The spec that names the anchor's defaults of a bench case ``<module>.<Name>``: every declared knob at its
    default (the harness's knob resolver, where the case declares ``KNOBS``) and, for a case that reads a geometry
    spec, its own library program. ``None`` when the case's run takes no ``spec``."""
    import importlib
    import inspect

    module, name = case.split(".")
    mod = case_registry.module(module)
    run = mod.CASES[name]
    if "spec" not in inspect.signature(run).parameters:
        return run, None
    spec = {}
    table = getattr(mod, "KNOBS", None)
    if isinstance(table, dict) and table.get(name):
        from ..harness import knobs  # the knob resolver of the harness (case specs)

        spec.update(knobs.resolve(table[name], {}, quick=quick, environ={}).as_spec())
    try:
        anchor = find(case)
    except KeyError:
        anchor = None
    if anchor is not None and anchor.wired:
        spec["geometry"] = {"program": anchor.program}
    return run, spec


def case_default(case: str, quick: bool = True) -> dict:
    """``default.bitwise`` on a whole run: the case run with ``spec=None`` (the path as recorded) and with the spec
    of its anchor's defaults (:func:`default_spec`) gives reports that are equal apart from wall clocks, the
    environment and the added ``geometry`` description. Floats are compared exactly (their JSON text is the
    shortest repr, which identifies the double)."""
    import json

    case = find(case).case if "." not in case else case
    run, spec = default_spec(case, quick)
    if spec is None:
        return {"case": case, "quick": quick, "spec": None, "equal": None,
                "note": "the case's run takes no spec: its default path cannot be changed by one"}
    start = time.perf_counter()
    plain = run(quick=quick)
    specified = run(quick=quick, spec=spec)
    a = json.loads(json.dumps(_strip(plain), default=str))
    b = json.loads(json.dumps(_strip(specified), default=str))
    diffs = _diff_paths(a, b)
    return {"case": case, "quick": quick, "spec": spec, "equal": not diffs, "differences": diffs,
            "geometry": specified.get("geometry"), "compared_keys_dropped": sorted(VOLATILE),
            "report_sha256": hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest(),
            "seconds": time.perf_counter() - start}


def default_gate(toml, quick: bool = True) -> dict:
    """``default.bitwise`` of a ``case.toml``: the case-level proof of its bench case (:func:`case_default`) and,
    when the case's body has a library program, the program against the case's shape function on the default
    grids (:func:`prove`). ``equal`` is ``None`` when neither applies."""
    from pathlib import Path

    from .cli import read_case_toml

    case, _, _ = read_case_toml(Path(toml))
    try:
        anchor = find(case)
        case = anchor.case
    except KeyError:
        anchor = None
    if "." not in case:
        return {"equal": None, "value": {"case": case}, "note": "not a bench case id"}
    run = case_default(case, quick=quick)
    value = {"case": case, "run": {k: run.get(k) for k in ("equal", "differences", "spec", "report_sha256", "note")}}
    verdicts = [run["equal"]]
    if anchor is not None:
        proof = prove(case, quick=quick)
        value["program"] = {"name": proof["program"], "sha256": proof["program_sha256"],
                            "grids": {g["grid"]: g["equal"] for g in proof["grids"]}}
        verdicts.append(proof["equal"])
    known = [v for v in verdicts if v is not None]
    equal = None if not known else all(known)
    return {"equal": equal, "value": value, "note": run.get("note")}


def main(argv=None) -> int:
    import argparse
    import json

    import jax

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="python -m fluidcraft.geometry.bitwise")
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--grid", action="append", help="only these grids (names as listed)")
    parser.add_argument("--out", help="write the JSON here as well")
    parser.add_argument("--runs", action="store_true",
                        help="also run each wired case with spec=None and with its library program and compare")
    args = parser.parse_args(argv)
    results = [prove(c, args.quick, args.grid) for c in args.cases]
    for r in results:
        for g in r["grids"]:
            print(f"{r['case']:8s} {r['program']:13s} {g['grid']:12s} points {g['points']:>12,d}  "
                  f"{'bit-for-bit' if g['equal'] else 'DIFFERENT'}  ({g['seconds']:.1f} s)", flush=True)
    runs = []
    if args.runs:
        for c in args.cases:
            if find(c).wired:
                r = case_default(find(c).case, quick=True)
                runs.append(r)
                print(f"{r['case']:8s} quick run, spec=None against the library program: "
                      f"{'equal' if r['equal'] else 'DIFFERENT ' + str(r['differences'][:3])} ({r['seconds']:.0f} s)",
                      flush=True)
    ok = all(r["equal"] for r in results) and all(r["equal"] for r in runs)
    text = json.dumps({"proofs": results, "runs": runs, "equal": ok}, indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
