"""XE: a uniform stream through one empty patch -- the edge mode at the downstream corners of a patch.

On the nested airfoil grids (:mod:`fluidcraft.cases.flows.naca0012_2d`) the central convection scheme fails after about 7
time units: at the downstream corners of every patch that uses it, the normal velocities on the two fine
faces that share one parent face of the outflow edge drift apart, with opposite sign from one parent face
to the next, while their mean (what the parent sees) stays at the free stream. This case removes the body and all
other levels: a box with
a uniform inflow (U, 0), a convective outflow and slip sides, one patch in its interior, the spacings,
viscosity and time step of level 2 of the airfoil grid with c / h = 90 (parent h = 4 c / 45, patch
h = 2 c / 45, dt = 1 / 450, nu = 1e-3: sigma = 0.001125 and Courant number 0.05 on the patch), the flow
started from the free stream plus random noise of ``noise`` U on every face.

Recorded every ``SAMPLE`` steps (:func:`edge_measures`): per patch edge the largest half-difference
within a pair of fine faces (the part of the edge velocity the parent does not see) and where it sits;
for the outflow edge also that measure away from the corners; the r.m.s. deviation from the free stream
in the interior of the patch. ``growth`` is the factor per time unit of the outflow-edge measure, from a
least-squares line through its logarithm while it is small (:func:`growth_factor`).

Variants: ``central``, ``quick`` (:func:`fluidcraft.cases.flows.naca0012_2d.make_convection`), and ``central`` with the
refluxed momentum right-hand side (``reflux``, ``nested.make_step(..., reflux=True)``), which changes how
the faces on the patch edge are advanced and leaves the ghost fill as it is.
"""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import nested, ops
from fluidcraft.ref.boundary import Side
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.flows import naca0012_2d

U = 1.0
NU = 1e-3
H_COARSE = 4.0 / 45.0
COARSE_CELLS, COARSE_GHOST = (96, 64), (16, 16)
PATCH = ((24, 16), (40, 32))          # lower corner and extent in parent cells
PER_UNIT = 450
SAMPLE = 45                            # steps between two records (0.1 time units)
NOISE = 1e-6
T_END = 8.0
CORNER_PAIRS = 4                       # pairs at each end of an edge that count as "at the corner"
SMALL = 1e-2                           # U; the growth is measured while the edge measure is below it
STOP = 10.0                            # U; a run is stopped above it


def make_nested() -> nested.NestedGrid:
    coarse = Grid.bounded(COARSE_CELLS, H_COARSE, ghost=COARSE_GHOST)
    return nested.nest(coarse, [PATCH], align=8)


def boundary_conditions():
    def stream(points):
        x = np.asarray(points[0])
        return (np.full_like(x, U), np.zeros_like(x))
    return ((Side("inflow", stream), Side("outflow", speed=U)), (Side("slip"), Side("slip")))


def edge_measures(grid: Grid, u, v) -> dict:
    """The patch-edge records of one state (numpy arrays with ghost layers).

    Per edge (``right`` and ``left``: u on the faces of that edge; ``top`` and ``bottom``: v): the
    largest half-difference within a pair of faces, the position of that pair along the edge (from its
    lower end, in units of the edge length) and the pair means' range. ``right_middle``: the largest
    half-difference of the right edge without the ``CORNER_PAIRS`` pairs at each end.
    """
    g, n = grid.ghost, grid.cells
    edges = {"right": u[g[0] + n[0], g[1]:g[1] + n[1]], "left": u[g[0], g[1]:g[1] + n[1]],
             "top": v[g[0]:g[0] + n[0], g[1] + n[1]], "bottom": v[g[0]:g[0] + n[0], g[1]]}
    out = {}
    for name, w in edges.items():
        pair = np.asarray(w, dtype=np.float64).reshape(-1, 2)
        half = 0.5 * np.abs(pair[:, 0] - pair[:, 1])
        mean = pair.mean(axis=1)
        k = int(np.argmax(half))
        out[name] = {"half_max": float(half[k]), "at": (k + 0.5) / len(half),
                     "mean_min": float(mean.min()), "mean_max": float(mean.max())}
        if name == "right":
            out["right_middle"] = float(half[CORNER_PAIRS:-CORNER_PAIRS].max())
            out["right_top_corner"] = float(half[-CORNER_PAIRS:].max())
            out["right_bottom_corner"] = float(half[:CORNER_PAIRS].max())
    inner = (slice(g[0] + 8, g[0] + n[0] - 8), slice(g[1] + 8, g[1] + n[1] - 8))
    out["interior_rms"] = float(np.sqrt(np.mean((u[inner] - U) ** 2 + v[inner] ** 2)))
    out["deviation_max"] = float(max(np.abs(u[g[0]:g[0] + n[0] + 1, g[1]:g[1] + n[1]] - U).max(),
                                     np.abs(v[g[0]:g[0] + n[0], g[1]:g[1] + n[1] + 1]).max()))
    return out


def growth_factor(t, a, t0: float = 1.0, small: float = SMALL) -> dict:
    """The factor per time unit of ``a(t)``: a least-squares line through ``ln a`` over the samples from
    ``t0`` up to the first one above ``small`` (all later ones are left out). ``ratio``: the plain
    quotient of the last and the first sample of that window, per time unit."""
    t, a = np.asarray(t, dtype=np.float64), np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a) & (a > 0.0)
    above = np.nonzero(~ok | (a > small))[0]
    end = int(above[0]) if above.size else len(a)
    sel = np.zeros(len(a), dtype=bool)
    sel[:end] = True
    sel &= (t >= t0) & ok
    out = {"window": None, "samples": int(sel.sum()), "factor_per_unit": None, "ratio_per_unit": None, "small": small}
    if sel.sum() >= 3:
        ts, ys = t[sel], np.log(a[sel])
        slope = float(np.polyfit(ts, ys, 1)[0])
        out.update({"window": [float(ts[0]), float(ts[-1])], "factor_per_unit": math.exp(slope),
                    "ratio_per_unit": float(math.exp((ys[-1] - ys[0]) / (ts[-1] - ts[0])))})
    return out


def simulate(convection: str | None = None, reflux: bool = False, noise: float = NOISE, t_end: float = T_END,
             seed: int = 0, tol: float = 1e-12, fields_to=None, log=None) -> dict:
    convection = ops.convection_name(convection)
    nst = make_nested()
    fine, top = nst.grids[0], nst.grids[-1]
    dt = 1.0 / PER_UNIT
    step = nested.make_step(nst, NU, dt, boundary_conditions(), tol=tol,
                            convection=naca0012_2d.make_convection(convection, top), reflux=reflux)
    rng = np.random.default_rng(seed)
    u = []
    for l, g in enumerate(nst.grids):
        where = np.ones(g.shape, dtype=bool)
        if l == nst.levels - 1:                     # the faces on the domain boundary keep their prescribed values
            where[:] = False
            where[g.ghost[0] + 1:g.ghost[0] + g.cells[0] - 1, g.ghost[1] + 1:g.ghost[1] + g.cells[1] - 1] = True
        u.append((jnp.asarray(U + noise * where * rng.standard_normal(g.shape)),
                  jnp.asarray(noise * where * rng.standard_normal(g.shape))))
    u = nested.average_down(nst, u)
    _, phi = nested.zeros(nst)

    def segment(u, phi, weights):
        comp = nested.CompositeProjection(nst, weights, tol)       # from traced weights (see nested.CompositeProjection)

        def body(carry, _):
            u, phi = carry
            u_new, phi, st = step(u, phi, None, comp)
            return (u_new, phi), st["iterations"]

        (u, phi), its = jax.lax.scan(body, (u, phi), None, length=SAMPLE)
        return u, phi, its

    weights = nested.poisson_weights(nst)
    start = time.perf_counter()
    run = jax.jit(segment).lower(u, phi, weights).compile()
    compile_seconds = time.perf_counter() - start

    def record(t, u, its=None):
        row = {"t": t, **edge_measures(fine, np.asarray(u[0][0]), np.asarray(u[0][1]))}
        row["finite"] = bool(all(np.all(np.isfinite(np.asarray(c))) for level in u for c in level))
        if its is not None:
            row["iterations_mean"] = float(np.asarray(its).mean())
            row["iterations_max"] = int(np.asarray(its).max())
        return row

    def save(u, t):
        arrays = {"t": t, "levels": nst.levels}
        for l, g in enumerate(nst.grids):
            arrays.update({f"h{l}": g.h, f"origin{l}": np.asarray(nst.origins[l]), f"ghost{l}": np.asarray(g.ghost),
                           f"cells{l}": np.asarray(g.cells), f"u{l}_0": np.asarray(u[l][0]), f"u{l}_1": np.asarray(u[l][1])})
        np.savez_compressed(fields_to, **arrays)

    rows = [record(0.0, u)]
    t, steps, seconds, stopped, saved_at = 0.0, 0, 0.0, "t_end", None
    samples = int(round(t_end * PER_UNIT / SAMPLE))
    for k in range(samples):
        a = time.perf_counter()
        u_new, phi, its = jax.block_until_ready(run(u, phi, weights))
        seconds += time.perf_counter() - a
        steps += SAMPLE
        t = steps * dt
        row = record(t, u_new, its)
        rows.append(row)
        if not row["finite"]:
            stopped = "not finite"
            break
        u = u_new
        # one field for the picture: the first state whose edge measure has grown past a thousandth of U
        if fields_to is not None and saved_at is None and row["right"]["half_max"] > 1e-3:
            save(u, t)
            saved_at = t
        if log is not None and (k + 1) % 10 == 0:
            log(f"xe {convection}{'+reflux' if reflux else ''} t={t:.1f} right={row['right']['half_max']:.3e} at {row['right']['at']:.3f} "
                f"middle={row['right_middle']:.3e} top={row['top']['half_max']:.3e} interior={row['interior_rms']:.3e} "
                f"it={row['iterations_mean']:.2f}")
        if row["deviation_max"] > STOP:
            stopped = "above the stop value"
            break
    if fields_to is not None and saved_at is None:
        save(u, t)
        saved_at = t
    finite = [r for r in rows if r["finite"]]
    tt = [r["t"] for r in finite]
    series = {"right": [r["right"]["half_max"] for r in finite], "right_middle": [r["right_middle"] for r in finite],
              "right_top_corner": [r["right_top_corner"] for r in finite],
              "right_bottom_corner": [r["right_bottom_corner"] for r in finite],
              "left": [r["left"]["half_max"] for r in finite], "top": [r["top"]["half_max"] for r in finite],
              "bottom": [r["bottom"]["half_max"] for r in finite], "interior_rms": [r["interior_rms"] for r in finite]}
    h = fine.h
    return {
        "case": "XE: uniform stream through one empty patch", "convection_default": ops.convection_name(),
        "convection": convection, "reflux": reflux,
        "noise": noise, "seed": seed, "tol": tol, "nu": NU, "dt": dt, "steps_per_unit": PER_UNIT, "sample_steps": SAMPLE,
        "levels": [{"level": l, "h": g.h, "cells": list(g.cells), "shape": list(g.shape), "origin": list(nst.origins[l]),
                    "sigma": NU * dt / (g.h * g.h), "courant": U * dt / g.h} for l, g in enumerate(nst.grids)],
        "patch_box": [nst.origins[0][0], nst.origins[0][0] + fine.cells[0] * h, nst.origins[0][1], nst.origins[0][1] + fine.cells[1] * h],
        "domain": list(top.lengths), "t_end": t, "steps": steps, "stopped": stopped,
        "seconds": seconds, "compile_seconds": compile_seconds, "ms_per_step": 1e3 * seconds / max(steps, 1),
        "rows": rows, "t": tt, "series": series,
        "growth": {name: growth_factor(tt, values) for name, values in series.items()},
        "final": rows[-1] if rows[-1]["finite"] else (finite[-1] if finite else None),
        "fields": None if fields_to is None else str(fields_to), "fields_t": saved_at,
    }


VARIANTS = {"central": ("central", False), "quick": ("quick", False), "central_reflux": ("central", True)}
