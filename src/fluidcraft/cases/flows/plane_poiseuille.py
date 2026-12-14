"""MC0: Poiseuille flow between immersed plates that run through the inlet and the convective outlet.

Two solid plates ``y < a`` and ``y > a + G`` run along the
whole domain ``x in [0, 12 G]``, out through the inflow and the outflow side, so the outflow side has
faces over dead cells. The inflow is the exact parabola in the gap (face means), zero in the plates;
the outflow is convective. ``Re_G = U_b G / nu = 100``, Courant number 0.25 on ``1.5 U_b``; units
``G = U_b = 1``. Exact: ``dp/dx = -12 nu U_b / G^2`` in the fully developed flow.

The pressure is the step potential ``p = (phi_1 / 2 + phi_2) / dt``: in a steady state the stages give
``G phi_1 = dt R(u)`` and ``G phi_2 = dt R(u) / 2`` on every face with ``mu0 = 1``, so ``G p = R(u)``,
the discrete momentum balance (criterion MC0-5 checks it). ``make_bounded_pressure`` is reported beside it.

Quantities (all on the steady state):

* ``slope``: least-squares slope of ``p`` along x over the cells of the section ``x in [4, 8]`` whose
  centre lies at least 2.5 cells from both walls (the near-wall error layer of the pressure); ``slope_all_fluid``
  takes every cell with its centre in
  the gap;
* ``error``: ``slope / exact - 1``; ``predicted_error``: the one the mean BDIM wall offset of
  ``bdim.wall_offset_cells`` gives without the wall shift, ``(G / (G + 2 |delta|))^3 - 1``;
  ``offset_cells``: the wall offset that the measured slope implies, in the sign of that table;
* ``compat``: the largest ``|sum over live cells of the projection right-hand side|`` divided by the sum
  of its absolute values, over every stage of every step;
* ``cg_max``, ``cg_mean``: CG iterations per solve; ``momentum_balance``: the largest ``|G p - R(u)|``
  over the faces with ``mu0 = 1`` in the section, divided by the largest ``|R(u)|`` there;
* ``leak``: the largest ``|u|`` on the outflow faces with ``0 < mu0 < 0.5``, divided by ``U_b``.

Criteria (written before any run): MC0-1 ``compat <= 1e-12``
with ``outflow="live"``; MC0-2 every solve converges within ``maxiter``, at most 30 iterations per
solve in the steady phase; MC0-3 with the wall shift the error falls from 16 to 32 to 64 cells and is
at most 1 % on 32 and 0.5 % on 64; MC0-4 without the shift the error on 32 and 64 is within 20 % of
the predicted one; MC0-5 ``momentum_balance <= 1e-6``; MC0-6 ``leak <= 1e-6``. MC0-7 (five sub-cell
positions on 32 cells) and MC0-8 (half the time step on 32 cells) are reported only, as is the old
path (``outflow="all"``) on the same case.
"""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import eval_jaxpr

from fluidcraft.ref import bdim, ops, pressure_readout
from fluidcraft.ref.boundary import (Side, _momentum_parts, make_bounded_immersed_step, make_bounded_pressure,
                            make_fill, poisson_weights)
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells, make_preconditioner
from fluidcraft.cases.common import field_snapshots

G, UB, RE = 1.0, 1.0, 100.0
LENGTH = 12.0
SECTION = (4.0, 8.0)
LAYER = 2.5                  # cells kept clear of the walls in the pressure fit
COURANT = 0.25
TOL, MAXITER = 1e-10, 500
STEADY = 1e-8                # largest change of u per unit time (units of U_b) and relative change of the slope


def parabola_mean(y0, y1, a: float, gap: float = G):
    """Mean over ``[y0, y1]`` of the parabola of mean speed ``U_b`` between ``a`` and ``a + gap``."""
    def prim(y):
        e = np.clip((np.asarray(y, dtype=np.float64) - a) / gap, 0.0, 1.0)
        return 6.0 * UB * gap * (e * e / 2.0 - e ** 3 / 3.0)
    return (prim(y1) - prim(y0)) / (np.asarray(y1) - np.asarray(y0))


def channel_sdf(a: float, gap: float = G):
    """Signed distance to the walls ``y = a`` and ``y = a + gap``, positive in the gap (works in 2D and 3D)."""
    def sdf(points):
        y = np.asarray(points[1], dtype=np.float64)
        lower, upper = y - a, a + gap - y
        zero = np.zeros_like(y)
        normal = [zero] * len(points)
        normal[1] = np.where(lower < upper, 1.0, -1.0)
        return np.minimum(lower, upper), tuple(normal)
    return sdf


def at_rest(points):
    return tuple(np.zeros_like(np.asarray(points[0], dtype=np.float64)) for _ in points)


def configure(n: int, offset: float = 1.0 / 3.0, shift: bool = True, re: float = RE,
              dt_factor: float = 1.0, depth: int = 0, align: int = 1) -> dict:
    """Grid, conditions and step size for ``n`` cells across the gap; ``depth > 0``: the same in 3D, z periodic.

    ``align > 1``: the upper plate gets one more cell (so the cell count across is even) and the ghost
    layers pad every bounded direction to a multiple of ``align``, so that multigrid can halve it often
    (``Grid.bounded``). With the default the stored size across is odd and the hierarchy stops after one
    coarsening.
    """
    h = G / n
    below = n // 4
    ny = n + 2 * below + (1 if align == 1 else 2)
    nx = int(round(LENGTH * n))
    cells = (nx, ny) if depth == 0 else (nx, ny, depth)
    periodic = None if depth == 0 else (False, False, True)
    grid = Grid.bounded(cells, h, periodic=periodic, align=align)
    a = (below + offset) * h
    nu = UB * G / re
    dt = dt_factor * COURANT * h / (1.5 * UB)

    def inflow(points):
        y = np.asarray(points[1], dtype=np.float64)
        ux = parabola_mean(y - 0.5 * h, y + 0.5 * h, a)
        return (ux,) + tuple(np.zeros_like(y) for _ in points[1:])

    sides = ((Side("inflow", inflow), Side("outflow", speed=UB)), (Side("wall"), Side("wall")))
    bc = sides if depth == 0 else sides + (None,)
    return {"n": n, "h": h, "grid": grid, "a": a, "nu": nu, "dt": dt, "sigma": nu * dt / h ** 2,
            "shift": shift, "offset": offset, "re": re, "dt_factor": dt_factor, "bc": bc,
            "sdf": channel_sdf(a), "inflow": inflow, "depth": depth}


def initial(cfg: dict):
    if "initial" in cfg:                                   # another case (fluidcraft.cases.flows.duct_poiseuille_3d) gives its own
        return make_fill(cfg["grid"], cfg["bc"])(cfg["initial"]())
    grid, h = cfg["grid"], cfg["h"]
    y = grid.faces(0)[1]
    ux = np.broadcast_to(parabola_mean(y - 0.5 * h, y + 0.5 * h, cfg["a"]), grid.shape)
    u = (jnp.asarray(ux),) + tuple(jnp.zeros(grid.shape) for _ in range(grid.ndim - 1))
    return make_fill(grid, cfg["bc"])(u)


def immersion(cfg: dict):
    return bdim.measure(cfg["grid"], cfg["sdf"], at_rest, 1.0, cfg["sigma"] if cfg["shift"] else None)


def hoisted_jit(fun, *example):
    """``jax.jit`` of ``fun`` with every array it closes over passed in as an argument.

    ``jax.jit`` of a closure captures the closed-over arrays (here the immersion data and the
    multigrid hierarchy) as constants of the compiled program: 5.12 GB on the 3D duct of MC2. The program is
    traced once with ``jax.make_jaxpr``; the compiled function evaluates the
    same jaxpr with its constants as arguments. Off by default: in an earlier run it changed the last bits
    (relative 1e-14 on MC0) and made MC2's 16-cell step 2.5 times slower (373 against 146 ms); the time
    per step there follows the CG count, not the constants.
    """
    closed = jax.make_jaxpr(fun)(*example)
    out_tree = jax.tree_util.tree_structure(jax.eval_shape(fun, *example))

    def flat(consts, *args):
        out = eval_jaxpr(closed.jaxpr, consts, *jax.tree_util.tree_leaves(args))
        return jax.tree_util.tree_unflatten(out_tree, out)

    run = jax.jit(flat)
    consts = list(closed.consts)
    return lambda *args: run(consts, *args)


def compatibility(mixed, imm, live, h):
    """``|sum_live rhs| / sum_live |rhs|`` of the projection right-hand side."""
    r = jnp.where(live, ops.divergence(mixed, h) - imm.sigma, 0.0)
    return jnp.abs(ops.fixed_sum(r)) / jnp.maximum(ops.fixed_sum(jnp.abs(r)), 1e-300)


def simulate(cfg: dict, mode: str = "live", t_max: float = 400.0, t_min: float = 20.0,
             budget_minutes: float | None = None, log=print, hoist: bool = False,
             step_options: dict | None = None, final=None) -> dict:
    grid, h, dt, nu = cfg["grid"], cfg["h"], cfg["dt"], cfg["nu"]
    imm = immersion(cfg)
    step = make_bounded_immersed_step(grid, nu, dt, cfg["bc"], tol=TOL, maxiter=MAXITER, outflow=mode,
                                      **(step_options or {}))
    mu = poisson_weights(imm, grid)
    live = jnp.logical_not(dead_cells(mu))
    precond = make_preconditioner(mu, h, "mg", grid.periodic)
    per_unit = int(math.ceil(G / UB / dt))

    def unit(u, phi):
        def body(carry, _):
            u, phi, p, comp, cmax, csum = carry
            u, phi, st = step(u, phi, imm, precond)
            comp = jnp.maximum(comp, jnp.maximum(compatibility(st["mixed1"], imm, live, h),
                                                 compatibility(st["mixed2"], imm, live, h)))
            it = st["iterations"]
            p = (0.5 * st["phi1"] + st["phi2"]) / dt
            return (u, phi, p, comp, jnp.maximum(cmax, it.max().astype(jnp.int32)),
                    csum + it.sum().astype(jnp.int32)), None

        zero = jnp.zeros((), dtype=jnp.int32)
        carry = (u, phi, jnp.zeros(grid.shape), jnp.zeros(()), zero, zero)
        out, _ = jax.lax.scan(body, carry, None, length=per_unit)
        return out

    u, phi = initial(cfg), jnp.zeros(grid.shape)
    run = hoisted_jit(unit, u, phi) if hoist else jax.jit(unit)
    now, steps, history, stopped = 0.0, 0, [], "t_max"
    comp_max, cg_max, cg_sum, cg_steady_max = 0.0, 0, 0, 0
    prev_slope, seconds, wall = None, 0.0, time.perf_counter()
    p = None
    while now < t_max - 1e-9:
        a = time.perf_counter()
        u_old = u
        u, phi, p, comp, cmax, csum = jax.block_until_ready(run(u, phi))
        if steps:
            seconds += time.perf_counter() - a
        now += per_unit * dt
        steps += per_unit
        finite = bool(jnp.all(jnp.isfinite(u[0]))) and bool(jnp.all(jnp.isfinite(p)))
        comp_max = max(comp_max, float(comp))
        cg_max, cg_sum = max(cg_max, int(cmax)), cg_sum + int(csum)
        if not finite:
            stopped = "not finite"
            history.append({"t": now, "finite": False, "cg_max": int(cmax), "compat": float(comp)})
            break
        change = max(float(jnp.max(jnp.abs(a_ - b_))) for a_, b_ in zip(u, u_old)) / UB
        slope = pressure_slope(cfg, p)["slope"]
        rel = None if prev_slope is None else abs(slope / prev_slope - 1.0)
        history.append({"t": now, "change": change, "slope": slope, "slope_change": rel,
                        "cg_max": int(cmax), "compat": float(comp)})
        if now >= t_min - 1e-9:
            cg_steady_max = max(cg_steady_max, int(cmax))
        if now >= t_min - 1e-9 and rel is not None and change <= STEADY and rel <= STEADY:
            stopped = "steady"
            break
        prev_slope = slope
        if budget_minutes is not None and time.perf_counter() - wall > 60.0 * budget_minutes:
            stopped = "budget"
            break
        if len(history) % 20 == 0:
            log(f"  n={cfg['n']} t={now:.0f} change={change:.2e} slope={slope:.8f} cg={int(cmax)} compat={float(comp):.1e}")
    out = {"mode": mode, "t": now, "steps": steps, "stopped": stopped, "finite": stopped != "not finite",
           "compat": comp_max, "cg_max": cg_max, "cg_mean": cg_sum / max(2 * steps, 1),
           "cg_max_steady": cg_steady_max, "ms_per_step": 1e3 * seconds / max(steps - per_unit, 1),
           "wall_seconds": time.perf_counter() - wall, "cg_total": cg_sum,
           "device": jax.devices()[0].device_kind, "cells": int(np.prod(grid.shape)),
           "history": history[-5:]}
    if stopped == "not finite":
        return out
    out.update(diagnose(cfg, imm, precond, u, p, mode))
    if final is not None:                                  # a caller's own measures on the final state
        out.update(final(cfg, imm, precond, step, u, phi))
    if field_snapshots.enabled():
        sdf_c = np.asarray(cfg["sdf"](grid.centres())[0])
        name = f"n{cfg['n']}-{'shift' if cfg['shift'] else 'noshift'}-o{cfg['offset']:.3f}-dt{cfg['dt_factor']:g}-{mode}"
        field_snapshots.save(cfg.get("case", "mc0"), name, grid, u, p=p, sdf=sdf_c, time=now, slope=out["slope"],
                    exact_slope=out["exact"])
    return out


def pressure_slope(cfg: dict, p) -> dict:
    grid, h = cfg["grid"], cfg["h"]
    xc, yc = grid.centres()[0], grid.centres()[1]
    d = np.asarray(cfg["sdf"](grid.centres())[0])
    lo, hi = cfg.get("section", SECTION)
    inside = grid.cell_mask() & (xc >= lo) & (xc <= hi)
    p = np.asarray(p)
    out = {}
    variants = (("slope", inside & (d >= LAYER * h)), ("slope_all_fluid", inside & (d > 0.0)),
                # the read-out rule (fluidcraft.ref.pressure_readout): 3 and 4 cells
                ("slope_readout", inside & pressure_readout.interior_mask(d, h, pressure_readout.D_MIN_CELLS)),
                ("slope_readout4", inside & pressure_readout.interior_mask(d, h, 4.0)))
    for key, mask in variants:
        x, v = np.broadcast_to(xc, grid.shape)[mask], p[mask]
        out[f"{key}_cells"] = int(x.size)
        # a read-out whose core has fewer than two streamwise positions is not defined on this grid (for
        # example 4 cells from both plates on n = 8 with offset 1/3: the farthest centre is 3.83 cells away);
        # it is reported as nan with its cell count, never fitted on an empty or one-column set
        out[key] = float(np.polyfit(x, v, 1)[0]) if np.unique(x).size >= 2 else float("nan")
    return out


def diagnose(cfg: dict, imm, precond, u, p, mode: str) -> dict:
    grid, h, nu = cfg["grid"], cfg["h"], cfg["nu"]
    exact = cfg.get("exact_slope", -12.0 * nu * UB / G ** 2)
    section = cfg.get("section", SECTION)
    out = pressure_slope(cfg, p)
    out["exact"] = exact
    out["error"] = out["slope"] / exact - 1.0
    out["error_all_fluid"] = out["slope_all_fluid"] / exact - 1.0
    out["error_readout"] = out["slope_readout"] / exact - 1.0
    out["error_readout4"] = out["slope_readout4"] / exact - 1.0
    delta = bdim.wall_offset_cells(cfg["sigma"], 1.0)
    out["table_offset_cells"] = delta
    if "predict" in cfg:                                   # error of a wall moved by delta cells, and its inverse
        out["predicted_error"] = cfg["predict"](abs(delta) * h)
        out["offset_cells"] = cfg["offset_of"](out["slope"]) / h
    else:
        out["predicted_error"] = (G / (G + 2.0 * abs(delta) * h)) ** 3 - 1.0
        g_eff = (12.0 * nu * UB * G / abs(out["slope"])) ** (1.0 / 3.0)
        out["offset_cells"] = -(g_eff - G) / (2.0 * h)

    # momentum balance G p = R(u) on the faces with mu0 = 1 in the section
    _, _, rhs = _momentum_parts(grid, nu, cfg["bc"], None, None)
    r = rhs(u, imm)
    gp = ops.gradient(jnp.asarray(p), h)
    worst, scale = 0.0, 0.0
    for dd in range(grid.ndim):
        x = grid.faces(dd)[0]
        m = grid.face_mask(dd) & (np.asarray(imm.mu0[dd]) == 1.0) & (x >= section[0]) & (x <= section[1])
        m = np.broadcast_to(m, grid.shape)
        diff = np.abs(np.asarray(gp[dd]) - np.asarray(r[dd]))[m]
        worst = max(worst, float(diff.max()) if diff.size else 0.0)
        scale = max(scale, float(np.abs(np.asarray(r[dd]))[m].max()) if diff.size else 0.0)
    out["momentum_balance"] = worst / max(scale, 1e-300)

    # outflow faces in the band of the plates
    g0, n0 = grid.ghost[0], grid.cells[0]
    mu0 = np.asarray(imm.mu0[0])[g0 + n0]
    ux = np.abs(np.asarray(u[0])[g0 + n0])
    band = (mu0 > 0.0) & (mu0 < 0.5)
    out["leak"] = float(ux[band].max()) / UB if band.any() else 0.0
    out["outflow_dead_max"] = float(ux[mu0 == 0.0].max()) / UB if (mu0 == 0.0).any() else 0.0
    col = g0 + int(round(0.5 * (section[0] + section[1]) / h))
    area = cfg.get("flow_area", G * (h * cfg["depth"] if cfg["depth"] else 1.0))
    out["bulk_mid"] = float(np.asarray(u[0])[col].sum() * h ** (grid.ndim - 1) / area)

    if "velocity_error" in cfg:
        out["velocity_l2"] = cfg["velocity_error"](cfg, u[0])
    pressure = make_bounded_pressure(grid, nu, cfg["bc"], tol=TOL, maxiter=MAXITER, outflow=mode)
    pb, it = pressure(u, imm, precond)
    sb = pressure_slope(cfg, pb)
    out["bounded_pressure"] = {"slope": sb["slope"], "ratio_to_step": sb["slope"] / out["slope"],
                               "error": sb["slope"] / exact - 1.0, "cg": int(it)}
    return out
