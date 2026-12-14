"""A drifting Taylor-Green vortex on a composite grid whose patch the vortices cross (roadmap P2).

The decaying Taylor-Green vortex of taylor_green_abc on the periodic box [0, 2 pi]^2 drifts with the uniform
velocity U0 = (1, 0.5): u = U0 + u_TG(x - U0 t, t), p = p_TG(x - U0 t, t) (Galilean invariance), so
the vortices cross the coarse-fine interface (CFI) all the time. The coarsest level has N cells per
side; one patch at spacing h / 2 covers its cells [N/4, 3N/4)^2, a quarter of the box. The time
step is the same on both levels, tied to the patch spacing (CFL 0.25 on |u| <= 2).

* Spatial order (:func:`spatial_convergence`): errors over the composite faces and cells
  (volume-weighted L2 and max), against the exact solution; the same flow on uniform grids of N and
  2N cells (:mod:`fluidcraft.ref.stepper`) brackets them.
* Speed (:func:`simulate`): ms per step and ns per composite cell and step (after compilation), and
  the BiCGStab iterations of the composite projections.

The pressure is the instantaneous composite pressure of the final state, ``D G p = D R(u)`` (one
extra solve, :func:`fluidcraft.ref.nested.make_pressure`); both it and the exact pressure are taken with
zero composite mean.
"""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import nested, ops, stepper
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common.convergence import observed_orders

U0 = (1.0, 0.5)
UMAX = 2.0                   # max |u_d| = |U0_d| + 1
# The spatial order of the nested runs has a lower bound only (1.9, the lower edge of the earlier window
# 1.9 to 2.1). The window was written for the central step; these cases run the default scheme, and an
# error that falls faster than second order is not a defect. Each report keeps one row with the central
# scheme by name beside the default.
SPATIAL_ORDER = (1.9, 2.1)        # the window of the central step, reported with the central rows
TEMPORAL_ORDER = (1.8, 2.2)
NORMS = ("l2_u", "linf_u", "l2_p", "linf_p")
BAND_CELLS = 2.0             # interface band: within this many coarse cells of the CFI
INTERFACE_GROWTH = 1.5       # the band/elsewhere error ratio may not grow by more than this over the run


def taylor_green(x, y, t: float, nu: float):
    f = math.exp(-2.0 * nu * t)
    xs, ys = x - U0[0] * t, y - U0[1] * t
    u = U0[0] + np.sin(xs) * np.cos(ys) * f
    v = U0[1] - np.cos(xs) * np.sin(ys) * f
    p = 0.25 * (np.cos(2.0 * xs) + np.cos(2.0 * ys)) * f * f
    return u, v, p


def exact_level(points_faces, points_centres, t: float, nu: float):
    """``((u, v), p)`` at the faces and centres of one grid or level."""
    u = taylor_green(*points_faces[0], t, nu)[0]
    v = taylor_green(*points_faces[1], t, nu)[1]
    p = taylor_green(*points_centres, t, nu)[2]
    return (u, v), p


def composite_grid(n: int) -> nested.NestedGrid:
    """The periodic box of ``n`` cells per side with one patch over its cells [n/4, 3n/4)^2."""
    return nested.nest(Grid.periodic_box(n, 2), [((n // 4, n // 4), (n // 2, n // 2))], align=8)


def exact(nst: nested.NestedGrid, t: float, nu: float):
    u, p = [], []
    for l in range(nst.levels):
        ul, pl = exact_level([nst.faces(l, 0), nst.faces(l, 1)], nst.centres(l), t, nu)
        u.append(tuple(jnp.asarray(c) for c in ul))
        p.append(jnp.asarray(pl))
    return u, p


def _band(nst: nested.NestedGrid, l: int, points) -> np.ndarray:
    """Points within BAND_CELLS coarse cells of the CFI (the boundary of the patch, level 0)."""
    coarse_h = nst.grids[-1].h
    lo = np.asarray(nst.origins[0])
    hi = lo + np.asarray(nst.grids[0].lengths)
    # distance to the boundary of the box [lo, hi] (inside and outside)
    inside = np.ones(points[0].shape, dtype=bool)
    gap = np.full(points[0].shape, np.inf)
    for d in range(nst.ndim):
        inside &= (points[d] >= lo[d]) & (points[d] <= hi[d])
    out = np.zeros(points[0].shape)
    for d in range(nst.ndim):
        below = np.maximum(lo[d] - points[d], 0.0)
        above = np.maximum(points[d] - hi[d], 0.0)
        out = out + (below + above) ** 2
        gap = np.minimum(gap, np.minimum(np.abs(points[d] - lo[d]), np.abs(points[d] - hi[d])))
    distance = np.where(inside, gap, np.sqrt(out))
    return distance < BAND_CELLS * coarse_h


def differences(nst: nested.NestedGrid, u, p, u_ref, p_ref) -> dict:
    """Composite L2 (volume-weighted) and max differences of velocity and pressure, and the band split.

    Both pressures are taken with zero composite mean.
    """
    pm = float(nested.composite_mean(nst, p))
    prm = float(nested.composite_mean(nst, p_ref))
    du, wu, bu, dp, wp = [], [], [], [], []
    for l, grid in enumerate(nst.grids):
        vol = grid.h ** grid.ndim
        for c in range(grid.ndim):
            mask = nested.valid_faces(nst, l, c)
            e = (np.asarray(u[l][c]) - np.asarray(u_ref[l][c]))[mask]
            du.append(e)
            wu.append(np.full(e.shape, vol))
            bu.append(_band(nst, l, nst.faces(l, c))[mask])
        mask = nested.valid_cells(nst, l)
        e = ((np.asarray(p[l]) - pm) - (np.asarray(p_ref[l]) - prm))[mask]
        dp.append(e)
        wp.append(np.full(e.shape, vol))
    du, wu, bu = np.concatenate(du), np.concatenate(wu), np.concatenate(bu)
    dp, wp = np.concatenate(dp), np.concatenate(wp)
    return {"l2_u": float(np.sqrt(np.sum(wu * du * du) / np.sum(wu))), "linf_u": float(np.max(np.abs(du))),
            "l2_p": float(np.sqrt(np.sum(wp * dp * dp) / np.sum(wp))), "linf_p": float(np.max(np.abs(dp))),
            "band_linf_u": float(np.max(np.abs(du[bu]))), "outside_linf_u": float(np.max(np.abs(du[~bu])))}


def composite_momentum(nst: nested.NestedGrid, u) -> list:
    """Total momentum per component over composite control volumes that tile the domain.

    Parent faces and interior patch faces carry their own cell-sized volumes; a patch face on the
    CFI normal to its component carries 1.5 fine cells (it reaches half a fine cell into the
    parent cell, up to the parent cell's centre, where the parent's control volume ends). A
    diagnostic of how far the momentum update is from conserving momentum exactly; host sums.
    """
    out = []
    for c in range(nst.ndim):
        total = 0.0
        for l, grid in enumerate(nst.grids):
            vol = np.full(grid.shape, grid.h ** grid.ndim)
            if l < nst.levels - 1:
                i = np.arange(grid.shape[c]).reshape(tuple(-1 if e == c else 1 for e in range(grid.ndim)))
                cfi = (i == grid.ghost[c]) | (i == grid.ghost[c] + grid.cells[c])
                vol = np.where(cfi, 1.5 * vol, vol)
            mask = nested.valid_faces(nst, l, c)
            total += float(np.sum((vol * np.asarray(u[l][c]))[mask]))
        out.append(total)
    return out


def errors(nst: nested.NestedGrid, u, p, t: float, nu: float) -> dict:
    """:func:`differences` against the exact solution at time ``t``."""
    ue, pe = exact(nst, t, nu)
    return differences(nst, u, p, ue, pe)


def uniform_errors(n: int, nu: float, t_end: float, nsteps: int, convection=None) -> dict:
    """The same flow on a uniform periodic grid of ``n`` cells per side (fluidcraft.ref.stepper)."""
    grid = Grid.periodic_box(n, 2)
    dt = t_end / nsteps
    u0, _ = exact_level([grid.faces(0), grid.faces(1)], grid.centres(), 0.0, nu)
    u0 = tuple(jnp.asarray(c) for c in u0)
    step = stepper.make_step(grid.h, nu, dt, convection=convection)
    run = jax.jit(lambda u: stepper.advance(u, step, nsteps)).lower(u0).compile()
    start = time.perf_counter()
    u = jax.block_until_ready(run(u0))
    seconds = time.perf_counter() - start
    p = np.asarray(jax.jit(stepper.make_pressure(grid.h, nu, convection=convection))(u))
    ue, pe = exact_level([grid.faces(0), grid.faces(1)], grid.centres(), t_end, nu)
    du = np.concatenate([(np.asarray(a) - b).ravel() for a, b in zip(u, ue)])
    dp = (p - p.mean()) - (pe - pe.mean())
    return {"n": n, "steps": nsteps, "l2_u": float(np.sqrt(np.mean(du * du))),
            "linf_u": float(np.max(np.abs(du))), "l2_p": float(np.sqrt(np.mean(dp * dp))),
            "linf_p": float(np.max(np.abs(dp))), "cells": grid.size,
            "ms_per_step": 1e3 * seconds / nsteps, "ns_per_cell_step": 1e9 * seconds / (grid.size * nsteps)}


def _initial(nst: nested.NestedGrid, nu: float):
    u, _ = exact(nst, 0.0, nu)
    return nested.average_down(nst, u)


def make_runner(nst: nested.NestedGrid, nu: float, dt: float, nsteps: int, interface: str = "quadratic",
                convection=None):
    """``(u, mu) -> (u, p, iterations, pressure_iterations)``, advancing ``nsteps`` steps.

    The Poisson weights ``mu`` are an argument so that the solver hierarchy is traced, not folded
    into the program as constants (:class:`fluidcraft.ref.nested.CompositeProjection`). The run starts from the
    composite projection of ``u``: the sampled Taylor-Green field is exactly divergence-free on a
    uniform MAC grid, but not on the composite grid (the parent cells next to the CFI see averaged
    fine faces), and stepping from it adds an O(h^2 dt) error. Without the projection the temporal
    self-convergence on n = 16 (nu = 0.1, 20, 40, 80 steps against 640) gave 1.88, 1.67 in the
    velocity L2 norm on a CPU node, against 2.007, 2.018 for the uniform grid with the
    same drift. Projecting a divergence-free field again (each output segment of the interface
    history) changes it only at the solver tolerance.
    """
    step = nested.make_step(nst, nu, dt, convection=convection)
    press = nested.make_pressure(nst, nu, convection=convection)

    def run(u0, mu):
        comp = nested.CompositeProjection(nst, mu, interface=interface)
        u0 = comp.project(u0)[0]
        _, phi0 = nested.zeros(nst)

        def body(carry, _):
            u, phi = carry
            u, phi, st = step(u, phi, None, comp)
            return (u, phi), st["iterations"]

        (u, _), its = jax.lax.scan(body, (u0, phi0), None, length=nsteps)
        p, pit = press(u, comp)
        return u, p, its, pit

    return run


def simulate(n: int, nu: float, t_end: float, nsteps: int, timed: bool = True,
             interface: str = "quadratic", convection=None) -> dict:
    nst = composite_grid(n)
    dt = t_end / nsteps
    u0 = _initial(nst, nu)
    mu = nested.poisson_weights(nst)
    start = time.perf_counter()
    run = jax.jit(make_runner(nst, nu, dt, nsteps, interface=interface, convection=convection)).lower(u0, mu).compile()
    compile_seconds = time.perf_counter() - start
    start = time.perf_counter()
    u, p, its, pit = jax.block_until_ready(run(u0, mu))
    seconds = time.perf_counter() - start
    its = np.asarray(its)
    row = {"n": n, "h_coarse": nst.grids[-1].h, "h_fine": nst.grids[0].h, "dt": dt, "steps": nsteps,
           "cells_composite": nst.cells(), "cells_stored": nst.stored(),
           "iterations_mean": float(its.mean()), "iterations_max": int(its.max()),
           "pressure_iterations": int(pit), "compile_seconds": compile_seconds}
    if timed:
        row.update({"seconds": seconds, "ms_per_step": 1e3 * seconds / nsteps,
                    "ns_per_cell_step": 1e9 * seconds / (nst.cells() * nsteps)})
    return {"row": row, "nested": nst, "u": u, "p": p}


def spatial_convergence(ns, nu: float, t_end: float, cfl: float, timed: bool = True,
                        uniform: bool = False, interface: str = "quadratic",
                        convection=None) -> dict:
    """``convection``: ``None`` is the default scheme; a name runs that scheme (the central rows of the reports)."""
    rows = []
    for n in ns:
        h_fine = 2.0 * math.pi / (2 * n)
        nsteps = max(1, math.ceil(t_end * UMAX / (cfl * h_fine)))
        sim = simulate(n, nu, t_end, nsteps, timed, interface, convection)
        row = sim["row"]
        row.update(errors(sim["nested"], sim["u"], sim["p"], t_end, nu))
        m0 = composite_momentum(sim["nested"], _initial(sim["nested"], nu))
        row["momentum_drift"] = [(a - b) / abs(b) for a, b in
                                 zip(composite_momentum(sim["nested"], sim["u"]), m0)]
        if uniform:
            row["uniform_coarse"] = uniform_errors(n, nu, t_end, nsteps, convection)
            row["uniform_fine"] = uniform_errors(2 * n, nu, t_end, nsteps, convection)
        rows.append(row)
    orders = {k: observed_orders([r[k] for r in rows]) for k in NORMS + ("band_linf_u", "outside_linf_u")}
    drift = [max(abs(v) for v in r["momentum_drift"]) for r in rows]
    orders["momentum_drift"] = observed_orders(drift) if all(d > 0.0 for d in drift) else []
    return {"nu": nu, "t_end": t_end, "cfl": cfl, "u0": U0, "interface": interface,
            "convection": ops.convection_name(convection), "grids": rows, "orders": orders}


def central_rows(default: dict, central: dict) -> dict:
    """The central scheme beside the default on the same grids: errors, orders, and the default's error over
    the central one on every grid (below 1: the default is the more accurate scheme there)."""
    keys = ("l2_u", "linf_u", "l2_p")
    return {"convection": central["convection"], "order_window_of_the_central_step": SPATIAL_ORDER,
            "grids": [{"n": r["n"], **{k: r[k] for k in keys}} for r in central["grids"]],
            "orders": {k: central["orders"][k] for k in keys},
            "default_over_central": [{"n": a["n"], **{k: a[k] / b[k] for k in keys}}
                                     for a, b in zip(default["grids"], central["grids"])]}

