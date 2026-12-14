"""The setup preview: a case before anything is computed (``fluidcraft preview``, the tool ``preview``).

From a catalogue id, a ``case.toml`` or a ``compose.toml`` it writes, in seconds on the CPU (no solver, no GPU):

* ``setup.json``: the box (extents and size), the body (bounding box, centre, reference length, program and
  parameters), the grids of the case's ladder (spacing, cells per length, cells per axis and in all), the boundary
  type of every face, Re and the other knobs, the memory each grid needs on this machine's GPU, and the plan's
  estimate per step and in total;
* ``slice_xy.png``, ``slice_xz.png``, ``slice_yz.png``: slices through the body's centre with the box outline and
  its size, the body filled grey, the inflow as arrows, every face's boundary type, and the coarse grid as light
  lines (one slice for a 2D case); a composition also shows its heated, cooled and insulated walls and gravity;
* ``body_points.json``: points on the body's surface, for a 3D view.

The body comes from the geometry program (library shapes and a case's own ``geometry.py`` alike, through
``sdf(points, p)``) placed by the case's anchor (:mod:`fluidcraft.geometry.case_geometry`) and the case's knobs; a
composition's from its setup's grid and body. Nothing here imports the CUDA layer.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import png_canvas as pd
from .. import case_registry

SCHEMA = "fluidcraft-preview/1"
AXES = "xyz"
PIX = 560                     # the longer side of a slice's box, in pixels


# ----------------------------------------------------------------------------------------------- the case

def _plain(v):
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def _case_setup(target: str, root: Path) -> dict:
    """The box, sides, body and grids of a catalogue case or a case.toml."""
    from ..geometry import case_geometry
    from ..geometry.program import from_block
    from . import spec as spec_mod

    path = Path(target)
    if not path.is_absolute():
        path = root / path
    cs, knobs, block, base = None, None, None, None
    if path.suffix == ".toml" and path.exists():
        cs = spec_mod.load(path)
        knobs, block, base = dict(cs.knobs), (dict(cs.geometry) if cs.geometry else None), path.parent
        case = cs.bench
    else:
        case = target
    anchor = case_geometry.find(case)
    if knobs and anchor.for_spec is not None:
        layouts = anchor.for_spec(False, knobs, block, base)
    else:
        layouts = anchor.layouts(False)
    ladder = [lay for lay in layouts if "quick" not in lay.note] or layouts
    lay = ladder[0]
    blk = block or {"program": anchor.program}
    prog, params, _ = from_block(blk, base, frame=lay.frame)
    sdf, _ = prog.bind(params, host=True)
    grids = []
    for g in layouts:
        n = [max(1, int(round((hi - lo) / g.h))) for lo, hi in zip(g.lo, g.hi)]
        grids.append({"name": g.name, "h": g.h, "cells": n, "count": int(np.prod(n)),
                      "quick": "quick" in g.note})
    runs = None
    knob_values = dict(knobs or {})
    if cs is not None:
        from . import plan as plan_mod

        runs, _ = plan_mod.runs_of(cs, False)
        try:
            from . import knobs as knobs_mod
            import importlib

            module = case_registry.module(cs.bench.split('.')[0])
            res = spec_mod.validate(cs, knobs_mod.declaration(module, cs.bench.split(".", 1)[1]), False)
            knob_values = {k: _plain(v) for k, v in res.values.items() if k != "geometry"}
        except Exception:  # noqa: BLE001 - the knobs as written
            pass
    sides = [list(s) for s in lay.sides]
    return {"kind": "case", "case": anchor.case, "catalogue": list(anchor.catalogue), "spec": cs,
            "lo": tuple(float(v) for v in lay.lo), "hi": tuple(float(v) for v in lay.hi), "sides": sides,
            "sdf": sdf, "program": {"name": prog.name, "library": prog.path.parent.name == "shapes",
                                    "params": _plain(params)},
            "reference_length": float(prog.length(params)), "dim": int(prog.dim), "grids": grids, "runs": runs,
            "coarse_h": float(lay.h), "knobs": knob_values, "level": cs.level if cs else 0,
            "gravity": None, "heat": None, "memory_path": "step3d_periodic" if int(prog.dim) == 3 else None}


def _compose_setup(path: Path) -> dict:
    """The box, walls, body and grid of a composition (its setup, built on the CPU)."""
    from .compose import manifest as mf
    from .compose import evidence as l2run

    comp = mf.load(path)
    setup = l2run._setup_of(comp)
    grid = setup.grid
    shape = tuple(int(n) for n in grid.cells) if hasattr(grid, "cells") else tuple(grid.shape)
    h = float(grid.h if np.isscalar(grid.h) else np.asarray(grid.h).ravel()[0])
    lengths = tuple(float(n * h) for n in shape)
    lo, hi = (0.0,) * len(shape), lengths
    sides = []
    for axis in getattr(setup, "fbc", ()):
        sides.append([str(getattr(s, "kind", s)) for s in axis])
    heat = None
    if hasattr(setup, "tbc"):
        heat = []
        for axis in setup.tbc:
            row = []
            for k, s in enumerate(axis):
                kind = str(getattr(s, "kind", ""))
                v = float(getattr(s, "value", 0.0) or 0.0)
                if kind == "flux":          # the flux into the fluid: positive heats, negative cools
                    word = "insulated" if v == 0.0 else ("heated" if v > 0 else "cooled")
                else:
                    word = kind
                row.append(f"{word} ({kind} {v:g})" if kind == "flux" and v else word)
            heat.append(row)
    gravity = None
    if hasattr(setup, "buoyancy"):
        gravity = [float(g) for g in setup.buoyancy[0]]
    live = getattr(setup, "live", None)
    inside = None
    if live is not None:
        interior = np.asarray(getattr(setup, "interior", np.ones_like(live)))
        inside = (~np.asarray(live)) & interior
    ghost = tuple(int(g) for g in getattr(grid, "ghost", (0,) * len(shape)))

    own = getattr(setup, "sdf", None)        # the setup's own body, when it keeps it

    def sdf(points):
        """The setup's body: its own distance function, else its solid cells (nearest cell)."""
        if own is not None:
            return own(points)
        if inside is None:
            return np.ones_like(np.asarray(points[0])), None
        idx = []
        for d, x in enumerate(points):
            i = np.clip(np.floor(np.asarray(x) / h).astype(int), 0, shape[d] - 1) + ghost[d]
            idx.append(i)
        return np.where(inside[tuple(idx)], -1.0, 1.0), None

    n = list(shape)
    params = {k: _plain(v) for k, v in comp.params.items()}
    return {"kind": "composition", "case": comp.name, "catalogue": [], "spec": None, "lo": lo, "hi": hi,
            "sides": sides, "sdf": sdf, "program": {"name": "the composition's body", "library": False,
                                                    "params": params},
            "reference_length": None, "dim": len(shape),
            "grids": [{"name": f"n{n[0]}", "h": h, "cells": n, "count": int(np.prod(n)), "quick": False}],
            "runs": None, "coarse_h": h, "knobs": params, "level": 2, "gravity": gravity, "heat": heat,
            "modules": [m.cls for m in comp.modules],
            "memory_path": "heat3d" if any(m.cls.startswith("heat3d") for m in comp.modules) else "step3d"}


# ----------------------------------------------------------------------------------------------- the body

def _body_box(s: dict, n: int = 64):
    """The body's bounding box and surface points, sampled on an ``n``-cell grid of the box."""
    lo, hi = np.asarray(s["lo"]), np.asarray(s["hi"])
    dim = len(lo)
    axes = [np.linspace(lo[d], hi[d], n) for d in range(dim)]
    pts = np.meshgrid(*axes, indexing="ij")
    d, _ = s["sdf"](tuple(pts))
    d = np.asarray(d)
    inside = d < 0.0
    if not inside.any():                     # a body thinner than the sampling: nothing to show
        return None, None, None
    idx = np.argwhere(inside)
    step = (hi - lo) / (n - 1)
    blo = lo + idx.min(axis=0) * step
    bhi = lo + idx.max(axis=0) * step
    # refine: a grid over the bounding box (one sample spacing of margin)
    blo2, bhi2 = np.maximum(lo, blo - step), np.minimum(hi, bhi + step)
    axes = [np.linspace(blo2[k], bhi2[k], n) for k in range(dim)]
    pts = np.meshgrid(*axes, indexing="ij")
    d, _ = s["sdf"](tuple(pts))
    d = np.asarray(d)
    inside = d < 0.0
    idx = np.argwhere(inside)
    step2 = (bhi2 - blo2) / (n - 1)
    blo, bhi = blo2 + idx.min(axis=0) * step2, blo2 + idx.max(axis=0) * step2
    # surface points: inside cells with an outside neighbour
    edge = np.zeros_like(inside)
    for k in range(dim):
        for sh in (1, -1):
            edge |= inside & ~np.roll(inside, sh, axis=k)
    surf = np.argwhere(edge)
    if len(surf) > 4000:
        surf = surf[np.random.default_rng(0).choice(len(surf), 4000, replace=False)]
    points = (blo2 + surf * step2).round(5).tolist()
    # outward normals from the distance's gradient (a mask's gradient for a composition's body)
    field = d if np.unique(np.sign(d)).size > 2 else -inside.astype(float)
    grads = np.gradient(field, *[max(x, 1e-12) for x in step2])
    nrm = np.stack([gr[tuple(surf.T)] for gr in grads], axis=-1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
    return blo, bhi, {"points": points, "normals": nrm.round(3).tolist()}


# ----------------------------------------------------------------------------------------------- drawing

def _fmt(x: float) -> str:
    return f"{x:.3g}"


def _slice(s: dict, plane: tuple, centre, path: Path) -> dict:
    """One slice through ``centre`` across axes ``plane`` (horizontal, vertical): a picture without text (the box,
    the body, the coarse grid, inflow arrows, gravity), and the labels that go around it on the page."""
    a, b = plane
    lo, hi = np.asarray(s["lo"]), np.asarray(s["hi"])
    la, lb = hi[a] - lo[a], hi[b] - lo[b]
    scale = PIX / max(la, lb)
    w, h = max(1, int(round(la * scale))), max(1, int(round(lb * scale)))
    sides, heat = s["sides"], s.get("heat")
    inflow = {(axis, k) for axis in (a, b) for k in (0, 1) if axis < len(sides) and sides[axis][k] == "inflow"}
    pad = 8
    ml = 46 if (a, 0) in inflow else pad
    mr = 46 if (a, 1) in inflow else pad
    mb = 46 if (b, 0) in inflow else pad
    mt = 46 if (b, 1) in inflow else pad
    g = s.get("gravity")
    if g is not None:
        mr = max(mr, 56)
    cv = pd.Canvas(w + ml + mr, h + mt + mb)
    xa = lo[a] + (np.arange(w) + 0.5) / scale
    xb = hi[b] - (np.arange(h) + 0.5) / scale          # rows top to bottom
    A, B = np.meshgrid(xa, xb)
    pts = []
    for k in range(len(lo)):
        pts.append(A if k == a else B if k == b else np.full_like(A, centre[k]))
    d, _ = s["sdf"](tuple(pts))
    inside = np.asarray(d) < 0.0
    hc = s["coarse_h"]
    every = 1
    while hc * every * scale < 6:
        every += 1
    for length, horizontal in ((la, True), (lb, False)):
        k = 0
        while k * hc * every <= length + 1e-9:
            px = k * hc * every * scale
            if horizontal:
                cv.line(ml + px, mt, ml + px, mt + h, pd.LIGHT)
            else:
                cv.line(ml, mt + h - px, ml + w, mt + h - px, pd.LIGHT)
            k += 1
    cv.blit_mask(ml, mt, inside, (170, 176, 184))
    edge = inside & ~(np.roll(inside, 1, 0) & np.roll(inside, -1, 0) & np.roll(inside, 1, 1) & np.roll(inside, -1, 1))
    cv.blit_mask(ml, mt, edge, (90, 96, 104))
    cv.rect(ml, mt, ml + w, mt + h, pd.BLACK, width=2)
    for axis, k in inflow:
        for f in (0.15, 0.3, 0.5, 0.7, 0.85):
            if axis == a and k == 0:
                cv.arrow(ml - 40, mt + h * f, ml - 4, mt + h * f, pd.BLUE)
            elif axis == a:
                cv.arrow(ml + w + 40, mt + h * f, ml + w + 4, mt + h * f, pd.BLUE)
            elif k == 0:
                cv.arrow(ml + w * f, mt + h + 40, ml + w * f, mt + h + 4, pd.BLUE)
            else:
                cv.arrow(ml + w * f, mt - 40, ml + w * f, mt - 4, pd.BLUE)
    if g is not None and (abs(g[a]) > 0 or abs(g[b]) > 0):
        gx, gy = g[a], -g[b]
        nrm = math.hypot(gx, gy) or 1.0
        x0, y0 = ml + w + mr / 2, mt + 24
        cv.arrow(x0 - 15 * gx / nrm, y0 - 15 * gy / nrm, x0 + 15 * gx / nrm, y0 + 15 * gy / nrm, pd.RED)
    cv.save(path)

    def face(axis, k):
        word = sides[axis][k] if axis < len(sides) else "?"
        if heat and axis < len(heat):
            word = f"{word}, {heat[axis][k]}"
        return word

    other = [k for k in range(len(lo)) if k not in plane]
    return {"file": path.name, "plane": AXES[a] + AXES[b], "at": {AXES[k]: round(float(centre[k]), 4) for k in other},
            "title": f"{AXES[a]}{AXES[b]} slice" + (f" at {AXES[other[0]]} = {_fmt(centre[other[0]])}" if other else ""),
            "faces": {"left": face(a, 0), "right": face(a, 1), "bottom": face(b, 0), "top": face(b, 1)},
            "caption": f"{AXES[a]} 0 to {_fmt(la)}, {AXES[b]} 0 to {_fmt(lb)}; grid lines every {every} cell"
                       f"{'s' if every > 1 else ''} of {_fmt(hc)}" + (" (blue arrows: inflow" if inflow else "")
                       + (", red arrow: gravity)" if g is not None and inflow else ")" if inflow else
                          " (red arrow: gravity)" if g is not None else ""),
            "grid_every": every, "size": [float(la), float(lb)]}


# ----------------------------------------------------------------------------------------------- the estimate

def _gpu_total_gb() -> float | None:
    """The total memory of this machine's largest NVIDIA GPU (``nvidia-smi``), or None."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        res = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=20)
        vals = [float(x) / 1024.0 for x in res.stdout.split() if x.strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return max(vals) if vals else None


def _machine_tier() -> dict:
    """The tier from the machine's GPUs as nvidia-smi lists them (a preview never loads the CUDA layer)."""
    from .tier import TARGET_CC, nvidia_gpus

    gpus = nvidia_gpus()
    if not gpus:
        return {"tier": "C", "device": "cpu", "backend": "cpu", "device_layer": False}
    name, cc = gpus[0]
    return {"tier": "A" if str(cc) == TARGET_CC else "B", "device": name, "backend": None, "device_layer": None}


def _estimate(s: dict, target: str, root: Path) -> dict:
    out = {"plan": None, "memory": []}
    try:
        from . import plan as plan_mod

        t = _machine_tier()
        if s["kind"] == "composition":
            p = plan_mod.plan(2, compose=target, tier=t)
        elif s["spec"] is not None:
            p = plan_mod.plan(int(s["level"]) or 1, spec_path=Path(target) if Path(target).is_absolute()
                              else root / target, tier=t)
        else:
            p = None
        if p is not None:
            out["plan"] = {"message": p["message"], "total": p["total"], "tier": p.get("tier"),
                           "cheaper": p.get("cheaper") or [],
                           "stages": [{k: r.get(k) for k in ("stage", "title", "estimate_s", "range_s", "basis")}
                                      for r in p["stages"]]}
    except Exception as ex:  # noqa: BLE001 - shown, not raised
        out["plan_error"] = f"{type(ex).__name__}: {ex}"
    try:
        from .. import capacity      # the estimate alone: capacity.memory_fit would ask the CUDA layer

        have = _gpu_total_gb()       # the GPU as nvidia-smi sees it (no CUDA call)
        for g in s["grids"]:
            if not s.get("memory_path"):
                break
            try:
                needs = capacity.memory_estimate(g["count"], s["memory_path"]) / capacity.GIB
            except KeyError:
                needs = None
            fits = None if needs is None or have is None else bool(needs <= 0.9 * have)
            out["memory"].append({"grid": g["name"], "cells": g["count"], "fits": fits,
                                  "needs_gb": None if needs is None else round(needs, 2),
                                  "have_gb": None if have is None else round(have, 1)})
    except Exception as ex:  # noqa: BLE001
        out["memory_error"] = f"{type(ex).__name__}: {ex}"
    return out


# ----------------------------------------------------------------------------------------------- entry point

def preview(target: str, out_dir, root=".") -> dict:
    """Write the preview of ``target`` (a catalogue id, a case.toml or a compose.toml) into ``out_dir``; returns
    ``setup.json``'s content."""
    t0 = time.perf_counter()
    root = Path(root).resolve()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = Path(target) if Path(target).is_absolute() else root / target
    if path.suffix == ".toml" and path.exists() and path.read_text(encoding="utf-8").lstrip().startswith(
            ("[composition]", "#")) and "[composition]" in path.read_text(encoding="utf-8"):
        s = _compose_setup(path)
    else:
        s = _case_setup(target, root)
    blo, bhi, body = _body_box(s)
    lo, hi = np.asarray(s["lo"]), np.asarray(s["hi"])
    centre = ((blo + bhi) / 2.0) if blo is not None else (lo + hi) / 2.0
    planes = [(0, 1)] if s["dim"] == 2 else [(0, 1), (0, 2), (1, 2)]
    slices = [_slice(s, pl, centre, out / f"slice_{AXES[pl[0]]}{AXES[pl[1]]}.png") for pl in planes]
    inflow = [AXES[k] for k, pair in enumerate(s["sides"]) if pair and pair[0] == "inflow"]
    (out / "body_points.json").write_text(json.dumps({"box": [lo.tolist(), hi.tolist()], "inflow": inflow,
                                                      **(body or {"points": [], "normals": []})}), encoding="utf-8")
    faces = {}
    for k, pair in enumerate(s["sides"]):
        for j, word in enumerate(pair):
            faces[f"{AXES[k]}{'-+'[j]}"] = word + (f", {s['heat'][k][j]}" if s.get("heat") and k < len(s["heat"])
                                                   else "")
    knobs = s["knobs"]
    setup = {"schema": SCHEMA, "target": str(target), "kind": s["kind"], "case": s["case"],
             "catalogue": s["catalogue"], "level": s["level"],
             "box": {"lo": lo.tolist(), "hi": hi.tolist(), "size": (hi - lo).tolist()},
             "body": {"bbox_lo": None if blo is None else blo.round(6).tolist(),
                      "bbox_hi": None if bhi is None else bhi.round(6).tolist(),
                      "centre": [round(float(c), 6) for c in centre], "reference_length": s["reference_length"],
                      "program": s["program"]},
             "grids": [dict(g, cells_per_length=None if not s["reference_length"] else
                            round(s["reference_length"] / g["h"], 2)) for g in s["grids"]],
             "runs": s["runs"], "faces": faces, "re": knobs.get("re"), "knobs": knobs,
             "gravity": s.get("gravity"), "modules": s.get("modules"),
             "slices": slices, "body_points": "body_points.json",
             **_estimate(s, target, root), "seconds": None}
    setup["seconds"] = round(time.perf_counter() - t0, 2)
    (out / "setup.json").write_text(json.dumps(_plain(setup), indent=1, default=str), encoding="utf-8")
    return setup


def main(argv=None) -> int:
    import argparse

    os.environ.setdefault("JAX_PLATFORMS", "cpu")         # a preview never touches the GPU
    ap = argparse.ArgumentParser(prog="fluidcraft preview", description="the setup of a case before anything is "
                                 "computed: box, body, boundaries, grids, memory and time (seconds, on the CPU)")
    ap.add_argument("target", help="a catalogue id, a case.toml or a compose.toml")
    ap.add_argument("--out", type=Path, default=Path("preview"), help="folder for setup.json, the slices and the "
                                                                       "body points (default ./preview)")
    ap.add_argument("--root", type=Path, default=Path("."))
    a = ap.parse_args(argv)
    import jax

    jax.config.update("jax_enable_x64", True)
    s = preview(a.target, a.out, a.root)
    print(json.dumps({k: s[k] for k in ("case", "box", "body", "faces", "re")} |
                     {"grids": [{k: g[k] for k in ("name", "h", "cells", "count")} for g in s["grids"]],
                      "estimate": (s.get("plan") or {}).get("message"), "out": str(a.out),
                      "seconds": s["seconds"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
