"""Cost model of ``fluidcraft advise`` (design section 9): steps from the time-step limits, nanoseconds per
cell-step fitted per solver path from the recorded H200 runs, and the prices of a quick run, the finest grid and a
three-grid ladder.

* Steps. ``dt = min(CFL h / U, sigma h^2 / nu)`` in units of the reference length and velocity (``U = 1``,
  ``nu = 1 / Re``): the convective limit and the explicit-viscosity limit, ``sigma = 1 / (2 d)`` (0.25 in 2D,
  1/6 in 3D). ``N_steps = T / dt`` for a run of ``T`` convective time units. At low Re on fine grids the viscous
  limit decides.
* Cost per cell-step. The catalogue's recorded runs (one H200 each) are grouped by solver path
  (:func:`path_key`); a path with points at two or more grid sizes is fitted as ``c(N) = a + b / N`` (``b`` is the
  fixed cost of a step, which dominates small grids), a path with one point uses that point, and every quote
  carries the smallest and largest recorded value of its path as its range.
* Prices. ``wall = N_steps * N_cells * c``; GPU hours = wall / 3600 on one GPU. The ladder is three grids with
  refinement ratio ``r`` (default 1.5), each priced with its own cells and steps.
* ``fluidcraft cost calibrate`` times the reference layer's periodic step on this machine (labelled "measured
  here") and, with the same measurement on record for one H200 (:data:`H200_CALIBRATION`), scales the quotes of
  the reference-layer paths to this machine. The CUDA layer is built for sm_90 and tested on H200: its paths are
  quoted for H200 only.
"""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path

from . import catalogue

CFL = 0.25
RATIO = 1.5
CALIBRATION_FILE = Path.home() / ".fluidcraft" / "calibration.json"
# The calibration step timed on one H200 (filled from a recorded run of `fluidcraft cost calibrate`; see
# docs/harness.md). None until that run exists.
H200_CALIBRATION_PATH = Path(__file__).with_name("calibration_h200.json")


def sigma(dim: int) -> float:
    return 1.0 / (2.0 * dim)


def path_dim(path: str | None, dim) -> int | None:
    """The dimension of a run: the entry's ``physics.dim``, or for a ``"generic"`` entry (one case that runs in 2D
    and 3D) the dimension named in the run's solver path (None when the path names none)."""
    if dim != "generic":
        return dim
    p = (path or "").lower()
    return 3 if "3d" in p else 2 if "2d" in p else None


def path_key(path: str, dim: int | None) -> str:
    """A solver path of a recorded run, as a group for the fit."""
    p = (path or "").lower()
    for word, key in (("deform3d", "step3d+Deform3D"), ("hinged rigid3d", "step3d+Rigid3D"),
                      ("rigid3d", "step3d+Rigid3D"), ("heat3d", "step3d+Heat3D"), ("swim", "step3d+Swim")):
        if word in p:
            return key
    if "periodic 3d cuda" in p:
        return "periodic 3D CUDA step"
    if "3d cuda core" in p or "3d cuda step" in p:
        return "step3d"
    if "2d cuda" in p:
        return "2D CUDA step"
    if "jax reference" in p:
        if "fft" in p:
            return "reference FFT periodic"
        if "nested" in p:
            return "reference nested grids"
        return f"reference {dim or '?'}D"
    return p or "unknown"


def recorded_points(entries=None) -> dict:
    """``{path key: [point]}`` with ``point = {cells, ns, label, case}`` from every recorded H200 run that has a
    cost per cell-step (recorded, or recorded milliseconds per step over cells)."""
    out = {}
    for e in entries if entries is not None else catalogue.cases():
        dim = e["physics"].get("dim")
        for r in e["cost"]["runs"]:
            if r.get("hardware") != "H200" or not r.get("cells"):
                continue
            ns = r.get("ns_per_cell_step")
            if ns is None and r.get("ms_per_step"):
                ns = 1e6 * r["ms_per_step"] / r["cells"]
            if not ns:
                continue
            out.setdefault(path_key(r.get("path"), path_dim(r.get("path"), dim)), []).append(
                {"cells": float(r["cells"]), "ns": float(ns), "label": r.get("label"), "case": e["id"]})
    return out


def fit(points: list[dict]) -> dict:
    """``c(N) = a + b / N`` by least squares over the points (a single point, or one grid size, is used as it is;
    a fit with a negative coefficient is not used)."""
    sizes = {p["cells"] for p in points}
    lo, hi = min(p["ns"] for p in points), max(p["ns"] for p in points)
    base = {"points": len(points), "min_ns": lo, "max_ns": hi}
    if len(sizes) < 2:
        return dict(base, kind="single point" if len(points) == 1 else "one grid size", a=None, b=None)
    xs = [1.0 / p["cells"] for p in points]
    ys = [p["ns"] for p in points]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    if a <= 0 or b < 0:
        return dict(base, kind="fit not used (a negative coefficient)", a=a, b=b)
    return dict(base, kind="fit a + b / N", a=a, b=b)


def ns_at(model: dict, cells: float, points: list[dict]) -> float:
    if model.get("a") is not None and model["kind"].startswith("fit a"):
        return model["a"] + model["b"] / cells
    near = min(points, key=lambda p: abs(math.log(p["cells"] / cells)))
    return near["ns"]


def steps(t_end: float, h: float, re: float | None, dim: int, cfl: float = CFL, u: float = 1.0) -> dict:
    """Time step and step count of a run of ``t_end`` convective units at spacing ``h`` (units of the
    reference length)."""
    dt_conv = cfl * h / u
    dt_visc = sigma(dim) * h * h * re if re else math.inf     # sigma h^2 / nu with nu = 1 / Re
    dt = min(dt_conv, dt_visc)
    return {"dt": dt, "limit": "viscous" if dt_visc < dt_conv else "convective", "steps": math.ceil(t_end / dt),
            "dt_convective": dt_conv, "dt_viscous": None if math.isinf(dt_visc) else dt_visc}


def calibration_h200() -> dict | None:
    try:
        return json.loads(H200_CALIBRATION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def calibration_here(path: Path | None = None) -> dict | None:
    try:
        return json.loads(Path(path or CALIBRATION_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def quote(spec: dict, entry: dict, calibration: dict | None = None) -> dict:
    """The version 2 quote for one catalogue entry. ``spec`` keys: ``dim``, ``Re``, ``cells`` (finest grid),
    ``cells_per_length`` (resolution of the finest grid in cells per reference length), ``T`` (convective time
    units; default the recorded steps of the nearest run), ``steps`` (overrides the derivation), ``cfl``,
    ``ratio``, ``path`` (override the entry's solver path)."""
    pts = recorded_points()
    runs = [r for r in entry["cost"]["runs"] if r.get("cells") and (r.get("ns_per_cell_step") or r.get("ms_per_step"))]
    run_path = runs[0]["path"] if runs else entry.get("solver_path")
    run_dim = path_dim(run_path, entry["physics"]["dim"])
    dim = spec.get("dim") or run_dim
    key = spec.get("path") or path_key(run_path, run_dim)
    out = {"path": key, "hardware": "H200 (recorded)", "kind": "estimate"}
    if key not in pts:
        out["note"] = f"no per-cell-step cost on record for the path {key}"
        out["quick"] = _quick(entry)
        return out
    model = fit(pts[key])
    out["cost_model"] = dict(model, recorded=[{k: p[k] for k in ("case", "label", "cells", "ns")} for p in pts[key]])
    if model["points"] == 1:
        out["note"] = "single point: extrapolated, error unknown"
    cells = spec.get("cells")
    cpl = spec.get("cells_per_length")
    if cells is None:
        out["quick"] = _quick(entry)
        out["note"] = (out.get("note", "") + "; " if out.get("note") else "") + "give cells (and cells_per_length, "\
            "T, Re, or steps) for the grid prices"
        return out
    if not isinstance(dim, int):
        out["note"] = (out.get("note", "") + "; " if out.get("note") else "") + "give dim (2 or 3) for the grid prices"
        return out
    ratio = float(spec.get("ratio", RATIO))
    grids = []
    for k in range(3):
        c = float(cells) / ratio ** (dim * k)
        if spec.get("steps") is not None:
            st = {"steps": math.ceil(float(spec["steps"]) / ratio ** k), "limit": "given (scaled with h)",
                  "dt": None}
        elif cpl and spec.get("T"):
            st = steps(float(spec["T"]), ratio ** k / float(cpl), spec.get("Re"), dim, float(spec.get("cfl", CFL)))
        else:
            st = None
        ns = ns_at(model, c, pts[key])
        row = {"cells": c, "ns_per_cell_step": ns, "range_ns": [model["min_ns"], model["max_ns"]], "steps": st}
        if st is not None:
            wall = st["steps"] * c * ns * 1e-9
            row.update(wall_s=wall, gpu_hours=wall / 3600.0,
                       gpu_hours_range=[st["steps"] * c * model["min_ns"] * 1e-9 / 3600.0,
                                        st["steps"] * c * model["max_ns"] * 1e-9 / 3600.0])
        grids.append(row)
    out["finest"] = grids[0]
    if all("gpu_hours" in g for g in grids):
        out["ladder"] = {"ratio": ratio, "grids": grids, "gpu_hours": sum(g["gpu_hours"] for g in grids),
                         "gpu_hours_range": [sum(g["gpu_hours_range"][0] for g in grids),
                                             sum(g["gpu_hours_range"][1] for g in grids)],
                         "factor_over_finest": sum(g["gpu_hours"] for g in grids) / grids[0]["gpu_hours"]}
    else:
        out["note"] = (out.get("note", "") + "; " if out.get("note") else "") + \
            "no step count: give steps, or T with cells_per_length (and Re for the viscous limit)"
    out["quick"] = _quick(entry)
    here = _here(key, calibration)
    if here:
        out["here"] = here
        if "factor" in here and "finest" in out and "gpu_hours" in out["finest"]:
            out["here"]["finest_hours"] = out["finest"]["gpu_hours"] * here["factor"]
            if "ladder" in out:
                out["here"]["ladder_hours"] = out["ladder"]["gpu_hours"] * here["factor"]
    return out


def _quick(entry: dict) -> dict | None:
    q = entry["cost"].get("quick")
    if not q:
        return {"note": "no quick run on record for this case"}
    return dict(q, gpu_hours=q["seconds"] / 3600.0)


def _here(key: str, calibration: dict | None) -> dict | None:
    """Scale factor of a reference-layer path to this machine (measured here / H200, same calibration step)."""
    if calibration is None or not key.startswith("reference"):
        return None
    base = calibration_h200()
    if not base or not base.get("ns_per_cell_step"):
        return {"label": "measured here", "ns_per_cell_step": calibration.get("ns_per_cell_step"),
                "note": "no H200 value of the calibration step on record: no scaling"}
    factor = calibration["ns_per_cell_step"] / base["ns_per_cell_step"]
    return {"label": "measured here", "device": calibration.get("device"), "factor": factor,
            "ns_per_cell_step_here": calibration["ns_per_cell_step"],
            "ns_per_cell_step_h200": base["ns_per_cell_step"],
            "note": f"reference-layer quotes times {factor:.3g} (calibration step here against one H200)"}


def calibrate(cells_per_side: int = 128, dim: int = 3, nsteps: int = 20, repeats: int = 3) -> dict:
    """Time the reference layer's periodic step (central scheme) on this machine: the median of ``repeats`` timed
    runs of ``nsteps`` steps after a compiling run."""
    import jax

    from ..ref import stepper
    from ..ref.grid import Grid
    from fluidcraft.cases.common import exact_solutions

    jax.config.update("jax_enable_x64", True)
    grid = Grid.periodic_box(cells_per_side, dim)
    flow = exact_solutions.abc_3d if dim == 3 else exact_solutions.taylor_green_2d
    u0 = tuple(jax.numpy.asarray(a) for a in flow(grid, 0.0, 0.01).velocity)
    step = stepper.make_step(grid.h, 0.01, 0.25 * grid.h, convection="central")
    run = jax.jit(lambda u: stepper.advance(u, step, nsteps))
    jax.block_until_ready(run(u0))
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(run(u0))
        times.append(time.perf_counter() - t0)
    times.sort()
    med = times[len(times) // 2]
    dev = jax.devices()[0]
    return {"label": "measured here", "kernel": f"reference layer periodic step, central, {dim}D",
            "cells": grid.size, "cells_per_side": cells_per_side, "steps": nsteps, "repeats": repeats,
            "seconds": times, "ns_per_cell_step": 1e9 * med / (grid.size * nsteps),
            "device": getattr(dev, "device_kind", str(dev)), "backend": jax.default_backend(),
            "jax": jax.__version__, "python": platform.python_version(),
            "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def render(q: dict) -> list[str]:
    """Lines of the version 2 quote for the text output of ``advise``."""
    lines = []
    m = q.get("cost_model")
    if m:
        how = m["kind"] if m["kind"] != "fit a + b / N" else f"fit c(N) = {m['a']:.3g} + {m['b']:.3g} / N ns"
        lines.append(f"   cost model ({q['path']}, {q['hardware']}): {how}; recorded {m['min_ns']:.3g} to "
                     f"{m['max_ns']:.3g} ns per cell-step over {m['points']} run(s)")
    qk = q.get("quick") or {}
    if qk.get("seconds") is not None:
        lines.append(f"   quick: {qk['seconds']:.0f} s on one H200 ({qk.get('source', 'recorded')})")
    f = q.get("finest")
    if f and f.get("gpu_hours") is not None:
        st = f["steps"]
        lines.append(f"   finest grid: {f['gpu_hours']:.3g} GPU-h ({f['gpu_hours_range'][0]:.3g} to "
                     f"{f['gpu_hours_range'][1]:.3g}); {f['cells']:.3g} cells, {st['steps']:,} steps "
                     f"({st['limit']} limit)")
    lad = q.get("ladder")
    if lad:
        lines.append(f"   3-grid ladder (r = {lad['ratio']:g}): {lad['gpu_hours']:.3g} GPU-h "
                     f"({lad['gpu_hours_range'][0]:.3g} to {lad['gpu_hours_range'][1]:.3g}), "
                     f"{lad['factor_over_finest']:.3g} x the finest grid")
    h = q.get("here")
    if h:
        if "factor" in h:
            lines.append(f"   measured here ({h.get('device')}): {h['note']}"
                         + (f"; finest {h['finest_hours']:.3g} h" if "finest_hours" in h else ""))
        else:
            lines.append(f"   measured here: {h['ns_per_cell_step']:.3g} ns per cell-step ({h['note']})")
    if q.get("note"):
        lines.append("   cost note: " + q["note"])
    return lines
