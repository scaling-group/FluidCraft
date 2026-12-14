"""The geometry gates: checks of a geometry program on the grid a case will run it on.

Every gate returns rows in the certificate's format (``name``, ``value``, ``threshold``, ``verdict``, ...). The
sample points are random, drawn from a generator seeded by ``nonce`` (recorded in the output), so a program cannot
be tuned to a fixed set of points. The spacing ``h``, the BDIM half band ``eps = eps_cells h``, the box and its sides
come from the case's anchor (:mod:`fluidcraft.geometry.case_geometry`), never from the program.

========================  ==============================================================================
``geom.trace``            a traceable program runs under ``jax.jit`` (equal to its NumPy evaluation) and
                          ``jax.grad`` gives finite derivatives for its ``DIFFERENTIABLE`` parameters; a host
                          program declares no differentiable parameter (``n/a`` otherwise)
``geom.eikonal``          ``max | |grad d| - 1 |`` over points of the band ``|d| < 2 eps`` (central differences
                          over ``h / 64``), away from kinks (medial axis, joins: one-sided differences that
                          differ by more than 0.1), and the share of kinks
``geom.normal``           the angle between the returned normal and ``grad d / |grad d|`` there, and
                          ``| |n| - 1 |``; distance, normal and velocity finite everywhere sampled
``geom.thickness``        the wall thickness along the inward normal from a surface point (where the ray leaves
                          the body again) against ``3 h``: the share of the surface thinner than that
``geom.clearance``        the distance from the body to each side of the box over the body's reference length,
                          against the anchor's own clearance
``geom.closed``           no solid on a side of the box where the anchor has none; a non-empty inside; the
                          sign and the normal agree (stepping by ``-d n`` lands on the surface, ``d`` grows
                          along ``n``)
``geom.volume``           the volume (area in 2D) of ``d < 0`` by quadrature with a smoothed step on a lattice
                          of ``h / 4`` (or coarser on large boxes) against the program's exact ``VOLUME``
``default.bitwise``       the case's library program at the case's frame against the case's original shape
                          function on its default grids, bit for bit (:mod:`fluidcraft.geometry.bitwise`)
========================  ==============================================================================
"""

from __future__ import annotations

import math
import secrets

import numpy as np

from . import case_geometry
from .program import Program, from_block, load

THRESHOLDS = {
    "geom.eikonal": {"max_residual": 0.05, "max_kink_share": 0.05},
    "geom.normal": {"max_angle_deg": 5.0, "max_unit_error": 1e-6},
    "geom.thickness": {"min_cells": 3.0, "max_thin_share": 0.01, "anchor_allowance": 0.01},
    "geom.clearance": {"anchor_fraction": 0.85},   # a body 10% larger (the "adjacent" class of the envelope, docs/harness.md) passes
    "geom.closed": {"max_projection_cells": 0.1, "max_wrong_way_share": 0.0},
    "geom.volume": {"max_relative_error": 0.01},
    "geom.trace": {"max_relative_difference": 1e-12},
}
THRESHOLD_SOURCE = "fluidcraft.geometry.gates.THRESHOLDS"
BAND_SAMPLES = 4000
SURFACE_SAMPLES = 1500
FACE_POINTS = 40000
VOLUME_POINTS = 2_000_000
STEP_CELLS = 1.0 / 64.0        # finite-difference step of the gradient, in cells
KINK = 0.1                     # one-sided gradients further apart than this mark a kink (a smooth surface of
                               # curvature radius r gives about step / r)


def row(name, value, threshold, verdict, note=None, evidence="E3", heldout=False, source=THRESHOLD_SOURCE):
    out = {"name": name, "gate": "L1", "evidence": evidence, "source": "judge", "value": value,
           "threshold": threshold, "threshold_source": source, "verdict": verdict, "heldout": heldout}
    if note:
        out["note"] = note
    return out


# --------------------------------------------------------------------------- sampling

class Sampler:
    """The program bound to its parameters, evaluated with NumPy, and the random points of one check."""

    def __init__(self, prog: Program, p: dict, lay: case_geometry.CaseGrid, eps_cells: float, rng: np.random.Generator):
        self.prog, self.p, self.lay, self.rng = prog, p, lay, rng
        self.dim = prog.dim
        self.h = float(lay.h)
        self.eps = eps_cells * self.h
        self._sdf, self._vel = prog.bind(p, host=True)
        lo, hi = np.asarray(lay.lo, float), np.asarray(lay.hi, float)
        box = prog.box(p)
        if box is not None:
            m = 3.0 * self.eps + 2.0 * self.h
            blo = np.maximum(np.asarray(box[0], float) - m, lo)
            bhi = np.minimum(np.asarray(box[1], float) + m, hi)
            if np.all(bhi > blo):
                lo, hi = blo, bhi
        self.lo, self.hi = lo, hi

    def sdf(self, x: np.ndarray):
        """``x``: (n, dim) -> (d (n,), normal (n, dim))."""
        d, n = self._sdf(tuple(x[:, k] for k in range(self.dim)))
        return np.asarray(d, np.float64), np.stack([np.asarray(c, np.float64) for c in n], axis=1)

    def dist(self, x: np.ndarray) -> np.ndarray:
        return self.sdf(x)[0]

    def velocity(self, x: np.ndarray) -> np.ndarray:
        v = self._vel(tuple(x[:, k] for k in range(self.dim)))
        return np.stack([np.asarray(c, np.float64) for c in v], axis=1)

    def uniform(self, n: int, lo=None, hi=None) -> np.ndarray:
        lo = self.lo if lo is None else lo
        hi = self.hi if hi is None else hi
        return lo + (hi - lo) * self.rng.random((n, self.dim))

    def band(self, width: float, want: int = BAND_SAMPLES, tries: int = 40) -> np.ndarray:
        """Random points with ``|d| < width``, drawn uniformly over the body's box."""
        out, total = [], 0
        for _ in range(tries):
            x = self.uniform(max(4 * want, 20000))
            d = self.dist(x)
            keep = x[np.abs(d) < width]
            out.append(keep)
            total += keep.shape[0]
            if total >= want:
                break
        x = np.concatenate(out, axis=0) if out else np.zeros((0, self.dim))
        return x[:want]

    def gradients(self, x: np.ndarray, step: float):
        """Central, forward and backward differences of ``d``: (n, dim) each, and ``d`` itself."""
        d0 = self.dist(x)
        fwd, bwd = np.empty_like(x), np.empty_like(x)
        for k in range(self.dim):
            e = np.zeros(self.dim)
            e[k] = step
            fwd[:, k] = self.dist(x + e)
            bwd[:, k] = self.dist(x - e)
        central = (fwd - bwd) / (2.0 * step)
        forward = (fwd - d0[:, None]) / step
        backward = (d0[:, None] - bwd) / step
        return central, forward, backward, d0


# --------------------------------------------------------------------------- the gates

def gate_trace(prog: Program, p: dict, diff, s: Sampler) -> dict:
    t = THRESHOLDS["geom.trace"]
    if prog.host:
        bad = list(diff)
        if bad:
            return row("geom.trace", {"host": True, "differentiable": bad}, "a host program differentiates nothing",
                       "fail", evidence="E1")
        return row("geom.trace", {"host": True}, "traceable programs only", "n/a", evidence="E1",
                   note="host program (NumPy): not traced, nothing differentiable")
    import jax
    import jax.numpy as jnp

    x = s.uniform(512)
    pts_np = tuple(x[:, k] for k in range(s.dim))
    d_np, n_np = prog.sdf(pts_np, p)
    try:
        jitted = jax.jit(lambda pts: prog.sdf(pts, p))
        d_j, n_j = jitted(tuple(jnp.asarray(c) for c in pts_np))
    except Exception as ex:  # noqa: BLE001 (any failure to trace is the finding)
        return row("geom.trace", {"jit": f"{type(ex).__name__}: {ex}"}, "jax.jit traces sdf", "fail", evidence="E1")
    scale = max(1.0, float(np.max(np.abs(d_np))))
    diff_d = float(np.max(np.abs(np.asarray(d_j) - d_np))) / scale
    diff_n = max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in zip(n_j, n_np))
    grads, bad = {}, []
    names = list(prog.differentiable)
    if names:
        band = s.band(2.0 * s.eps, 256)
        pts = tuple(jnp.asarray(band[:, k]) for k in range(s.dim))

        def total(q):
            merged = dict(p)
            merged.update(q)
            return jnp.sum(prog.sdf(pts, merged)[0])

        q0 = {k: (jnp.asarray(p[k]) if not isinstance(p[k], tuple) else tuple(jnp.asarray(v) for v in p[k]))
              for k in names}
        try:
            g = jax.grad(total)(q0)
        except Exception as ex:  # noqa: BLE001
            return row("geom.trace", {"grad": f"{type(ex).__name__}: {ex}"}, "jax.grad of sdf", "fail", evidence="E1")
        for k in names:
            leaves = [float(v) for v in jax.tree_util.tree_leaves(g[k])]
            grads[k] = leaves
            if not all(math.isfinite(v) for v in leaves):
                bad.append(k)
    lim = t["max_relative_difference"]
    ok = diff_d <= lim and diff_n <= lim and not bad
    return row("geom.trace", {"jit_vs_numpy_distance": diff_d, "jit_vs_numpy_normal": diff_n,
                              "grad_sum_d": grads, "nonfinite_gradients": bad},
               f"jit equals NumPy within {lim:g}; finite gradients for {names}", "pass" if ok else "fail",
               evidence="E1")


def _band_analysis(s: Sampler):
    x = s.band(2.0 * s.eps)
    if x.shape[0] == 0:
        return None
    central, forward, backward, d0 = s.gradients(x, STEP_CELLS * s.h)
    kink = np.max(np.abs(forward - backward), axis=1) > KINK
    return x, central, kink, d0


def gate_eikonal_normal(s: Sampler, band) -> list:
    te, tn = THRESHOLDS["geom.eikonal"], THRESHOLDS["geom.normal"]
    if band is None:
        note = "no point of the band |d| < 2 eps inside the box: no surface found"
        return [row("geom.eikonal", None, te, "fail", note=note), row("geom.normal", None, tn, "fail", note=note)]
    x, central, kink, d0 = band
    smooth = ~kink
    mag = np.linalg.norm(central, axis=1)
    residual = np.abs(mag - 1.0)
    kink_share = float(np.mean(kink))
    res_max = float(np.max(residual[smooth])) if smooth.any() else None
    ok_e = res_max is not None and res_max <= te["max_residual"] and kink_share <= te["max_kink_share"]
    eik = row("geom.eikonal",
              {"max_residual": res_max, "p99_residual": float(np.quantile(residual[smooth], 0.99)) if smooth.any()
               else None, "kink_share": kink_share, "points": int(x.shape[0]), "step": STEP_CELLS * s.h},
              {"max_residual": te["max_residual"], "max_kink_share": te["max_kink_share"]},
              "pass" if ok_e else "fail", heldout=True)

    d, n = s.sdf(x)
    v = s.velocity(x)
    finite = bool(np.all(np.isfinite(d)) and np.all(np.isfinite(n)) and np.all(np.isfinite(v)))
    unit_err = float(np.max(np.abs(np.linalg.norm(n, axis=1) - 1.0)))
    g = central[smooth] / np.maximum(mag[smooth], 1e-300)[:, None]
    cosang = np.clip(np.sum(g * n[smooth], axis=1), -1.0, 1.0)
    angle = float(np.degrees(np.max(np.arccos(cosang)))) if smooth.any() else None
    ok_n = finite and angle is not None and angle <= tn["max_angle_deg"] and unit_err <= tn["max_unit_error"]
    nor = row("geom.normal", {"max_angle_deg": angle, "max_unit_error": unit_err, "finite": finite,
                              "points": int(smooth.sum())},
              {"max_angle_deg": tn["max_angle_deg"], "max_unit_error": tn["max_unit_error"], "finite": True},
              "pass" if ok_n else "fail", heldout=True)
    return [eik, nor]


def project(s: Sampler, x: np.ndarray, sweeps: int = 3) -> np.ndarray:
    for _ in range(sweeps):
        d, n = s.sdf(x)
        x = x - d[:, None] * n
    return x


def thickness(s: Sampler, cap_cells: float = 4.0, want: int = SURFACE_SAMPLES):
    """``(local thickness (n,), surface points)``: the wall thickness along the inward normal from a surface point,
    the distance to where the ray leaves the body again (linear interpolation of ``d`` between samples ``h / 16``
    apart; capped at ``cap_cells h``). A thin wall or a thin tail is thin; a convex corner is not."""
    x = s.band(s.eps, want)
    if x.shape[0] == 0:
        return None, x
    xs = project(s, x)
    _, n = s.sdf(xs)
    steps = np.linspace(0.0, cap_cells * s.h, int(round(16 * cap_cells)) + 1)
    tau = np.full(xs.shape[0], cap_cells * s.h)
    open_ = np.ones(xs.shape[0], dtype=bool)
    prev = s.dist(xs - steps[1] * n)
    for a, b in zip(steps[1:-1], steps[2:]):
        cur = s.dist(xs - b * n)
        out = open_ & (prev < 0.0) & (cur >= 0.0)
        tau[out] = a + (b - a) * (-prev[out]) / np.maximum(cur[out] - prev[out], 1e-300)
        open_ &= ~out
        prev = cur
    return tau, xs


def gate_thickness(s: Sampler, anchor_share: float | None) -> dict:
    t = THRESHOLDS["geom.thickness"]
    tau, _ = thickness(s)
    if tau is None:
        return row("geom.thickness", None, t, "fail", note="no surface found")
    limit = t["min_cells"] * s.h
    share = float(np.mean(tau < limit * (1.0 - 1e-9)))
    allowed = t["max_thin_share"]
    if anchor_share is not None:
        allowed = max(allowed, anchor_share + t["anchor_allowance"])
    value = {"thin_share": share, "min_cells": float(np.min(tau)) / s.h, "cap_cells": 4.0, "points": int(tau.size),
             "anchor_thin_share": anchor_share}
    note = None
    if anchor_share is not None and anchor_share > t["max_thin_share"]:
        note = "the anchor's own body is thinner than 3 cells on part of its surface; that share is allowed"
    return row("geom.thickness", value,
               {"min_cells": t["min_cells"], "max_thin_share": allowed}, "pass" if share <= allowed else "fail",
               note=note, heldout=True)


def side_distances(s: Sampler) -> dict:
    """``{"x-": min d over that side of the box, ...}`` on a lattice of the side (periodic sides skipped)."""
    lo, hi = np.asarray(s.lay.lo, float), np.asarray(s.lay.hi, float)
    out = {}
    per_axis = int(max(8, round(FACE_POINTS ** (1.0 / max(1, s.dim - 1)))))
    for a in range(s.dim):
        for side, kind in enumerate(s.lay.sides[a]):
            label = f"{'xyz'[a]}{'-+'[side]}"
            if kind == "periodic":
                continue
            axes = []
            for e in range(s.dim):
                if e == a:
                    axes.append(np.array([hi[a] if side else lo[a]]))
                else:
                    m = int(min(per_axis, max(8, round((hi[e] - lo[e]) / s.h))))
                    axes.append(lo[e] + (np.arange(m) + 0.5) * (hi[e] - lo[e]) / m)
            mesh = np.meshgrid(*axes, indexing="ij")
            x = np.stack([c.ravel() for c in mesh], axis=1)
            out[label] = {"kind": kind, "min_d": float(np.min(s.dist(x)))}
    return out


def gate_clearance(s: Sampler, sides: dict, anchor_sides: dict | None, length: float, anchor_length: float):
    frac = THRESHOLDS["geom.clearance"]["anchor_fraction"]
    value, need, ok = {}, {}, True
    for label, v in sides.items():
        c = v["min_d"] / length
        value[label] = round(c, 6)
        if anchor_sides is None or label not in anchor_sides:
            continue
        a = anchor_sides[label]["min_d"] / anchor_length
        need[label] = round(frac * a, 6) if a > 0.0 else round(a, 6)
        if c < need[label]:
            ok = False
    if anchor_sides is None:
        return row("geom.clearance", value, "the anchor's clearance", "n/a", note="no anchor to compare with")
    return row("geom.clearance", {"over_length": value, "length": length}, {"min_over_length": need,
               "rule": f"each side at least {frac:g} of the anchor's clearance (over the reference length)"},
               "pass" if ok else "fail")


def gate_closed(s: Sampler, sides: dict, anchor_sides: dict | None, band, inside_found: bool) -> dict:
    t = THRESHOLDS["geom.closed"]
    leaving = [k for k, v in sides.items() if v["min_d"] < 0.0
               and not (anchor_sides and k in anchor_sides and anchor_sides[k]["min_d"] < 0.0)]
    value = {"solid_on_sides": [k for k, v in sides.items() if v["min_d"] < 0.0], "leaving_box": leaving,
             "inside_found": inside_found}
    ok = not leaving and inside_found
    if band is not None:
        x, _, kink, _ = band
        xs = x[~kink]
        d, n = s.sdf(xs)
        proj = np.abs(s.dist(xs - d[:, None] * n)) / s.h
        grow = s.dist(xs + 0.25 * s.h * n) - d
        wrong = float(np.mean(grow <= 0.0))
        value.update(max_projection_cells=float(np.max(proj)), wrong_way_share=wrong, points=int(xs.shape[0]))
        ok = ok and float(np.max(proj)) <= t["max_projection_cells"] and wrong <= t["max_wrong_way_share"]
    else:
        ok = False
    return row("geom.closed", value, {"leaving_box": [], "inside_found": True, **t}, "pass" if ok else "fail",
               heldout=True)


def gate_volume(prog: Program, p: dict, s: Sampler) -> tuple[dict, bool]:
    t = THRESHOLDS["geom.volume"]
    box = prog.box(p)
    cuts = bool(getattr(prog.module, "BOX_CUTS_BODY", False))
    if box is None:
        lo, hi = np.asarray(s.lay.lo, float), np.asarray(s.lay.hi, float)
    else:
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
        if not cuts:
            m = 2.0 * s.h
            lo, hi = lo - m, hi + m
    span = hi - lo
    hs = 0.25 * s.h
    while np.prod(np.ceil(span / hs)) > VOLUME_POINTS:
        hs *= 1.25
    counts = [int(math.ceil(w / hs)) for w in span]
    axes = [lo[k] + (np.arange(counts[k]) + 0.5) * span[k] / counts[k] for k in range(s.dim)]
    cell = float(np.prod(span / np.asarray(counts)))
    width = float(max(span / np.asarray(counts)))
    total, inside = 0.0, False
    for i in range(counts[0]):                      # one slab at a time
        mesh = np.meshgrid(axes[0][i:i + 1], *axes[1:], indexing="ij")
        x = np.stack([c.ravel() for c in mesh], axis=1)
        d = s.dist(x)
        inside = inside or bool(np.any(d < 0.0))
        r = np.clip(-d / width, -1.0, 1.0)
        heav = 0.5 + 0.5 * r + np.sin(np.pi * r) / (2.0 * np.pi)
        total += float(np.sum(heav)) * cell
    exact = prog.volume(p)
    value = {"measured": total, "exact": exact, "lattice_spacing": width, "points": int(np.prod(counts))}
    if exact is None:
        return row("geom.volume", value, "the program's VOLUME", "n/a",
                   note="the program gives no exact volume"), inside
    rel = abs(total - exact) / abs(exact) if exact else float("inf")
    value["relative_error"] = rel
    return row("geom.volume", value, {"max_relative_error": t["max_relative_error"]},
               "pass" if rel <= t["max_relative_error"] else "fail"), inside


def gate_bitwise(case: str, quick: bool) -> dict:
    from . import bitwise

    proof = bitwise.prove(case, quick=quick)
    value = {"program": proof["program"], "grids": {g["grid"]: g["equal"] for g in proof["grids"]},
             "points": sum(g["points"] for g in proof["grids"])}
    return row("default.bitwise", value, "bit for bit on every default grid", "pass" if proof["equal"] else "fail")


# --------------------------------------------------------------------------- driver

def check(case: str, block: dict | None = None, base_dir=None, quick: bool = True, grid: str | None = None,
          nonce: str | None = None, bitwise: bool = True, knobs: dict | None = None) -> dict:
    """All geometry gates of ``block`` (a ``[geometry]`` table; ``None``: the case's own library program) on the
    case's grid ``grid`` (default: the quick grid with ``quick``, else the coarsest recorded one). ``knobs`` (a
    case.toml's ``[knobs]``) give the box for a case whose knobs change it (``CaseGeometry.for_spec``: B22's box and
    reference length); without them, or for other cases, the case's own box."""
    anchor = case_geometry.find(case)

    def all_layouts(q):
        if knobs and anchor.for_spec is not None:
            return anchor.for_spec(q, knobs, block, base_dir)
        return anchor.layouts(q)

    layouts = all_layouts(quick)
    if grid is not None:
        layouts = [lay for lay in all_layouts(False) if lay.name == grid]
        if not layouts:
            raise ValueError(f"{anchor.case}: no grid {grid!r}; have {[l.name for l in all_layouts(False)]}")
    lay = layouts[0] if (quick or grid) else ([l for l in layouts if "quick" not in l.note] or layouts)[0]
    nonce = nonce or secrets.token_hex(8)
    seed = int.from_bytes(bytes.fromhex(nonce.ljust(16, "0")[:16]), "big")
    if block is None:
        block = {"program": anchor.program}
    prog, p, diff = from_block(block, base_dir, frame=lay.frame)
    reference = load(anchor.program)
    ap = reference.resolve(frame=lay.reference_frame or lay.frame)
    if prog.dim != reference.dim:
        raise ValueError(f"{prog.name} is {prog.dim}D, the case {anchor.case} is {reference.dim}D")
    s = Sampler(prog, p, lay, anchor.eps_cells, np.random.default_rng(seed))
    a = Sampler(reference, ap, lay, anchor.eps_cells, np.random.default_rng(seed + 1))

    checks = [gate_trace(prog, p, diff, s)]
    band = _band_analysis(s)
    checks += gate_eikonal_normal(s, band)
    a_tau, _ = thickness(a)
    a_share = None if a_tau is None else float(np.mean(a_tau < THRESHOLDS["geom.thickness"]["min_cells"] * a.h
                                                       * (1.0 - 1e-9)))
    checks.append(gate_thickness(s, a_share))
    sides, a_sides = side_distances(s), side_distances(a)
    checks.append(gate_clearance(s, sides, a_sides, prog.length(p), reference.length(ap)))
    vol, inside = gate_volume(prog, p, s)
    checks.append(gate_closed(s, sides, a_sides, band, inside))
    checks.append(vol)
    if bitwise:
        checks.append(gate_bitwise(anchor.case, quick))
    verdicts = [c["verdict"] for c in checks]
    return {"geometry": {"program": str(block["program"]), "name": prog.name, "sha256": prog.sha256,
                         "params": {k: list(v) if isinstance(v, tuple) else v for k, v in p.items()},
                         "differentiable": list(diff), "host": prog.host, "dim": prog.dim},
            "case": anchor.case, "anchor_program": anchor.program, "wired": anchor.wired,
            "grid": {"name": lay.name, "h": lay.h, "eps_cells": anchor.eps_cells, "box": [list(lay.lo), list(lay.hi)],
                     "sides": [list(sd) for sd in lay.sides], "note": lay.note},
            "nonce": nonce, "checks": checks,
            "summary": {k: verdicts.count(k) for k in ("pass", "fail", "n/a")},
            "verdict": "fail" if "fail" in verdicts else "pass"}


def check_toml(path, quick: bool = False, nonce: str | None = None, thresholds: dict | None = None,
               require_geometry: bool = False) -> dict:
    """:func:`check` for a ``case.toml`` (its ``[case] bench`` names the case, its ``[geometry]`` the program).
    ``thresholds`` (``{gate: {key: value}}``, the judge's table) replace the defaults of :data:`THRESHOLDS`."""
    from pathlib import Path

    from .cli import read_case_toml

    import tomllib

    case, block, base = read_case_toml(Path(path))
    knobs = tomllib.loads(Path(path).read_text(encoding="utf-8")).get("knobs") or None
    if block is None and require_geometry:
        return {"skipped": f"{path} has no [geometry] table", "checks": []}
    saved = {k: dict(v) for k, v in THRESHOLDS.items()}
    try:
        for name, values in (thresholds or {}).items():
            if name in THRESHOLDS and isinstance(values, dict):
                THRESHOLDS[name].update(values)
        return check(case, block, base, quick=quick, nonce=nonce, bitwise=False, knobs=knobs)
    finally:
        THRESHOLDS.clear()
        THRESHOLDS.update(saved)
