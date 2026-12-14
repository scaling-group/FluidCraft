"""Turek & Hron (2006) CFD1 to CFD3, the rigid flag behind the cylinder of schaefer_turek_2d.

Geometry (TH06 section 2.4, in metres): a channel of height H = 0.41 with
no-slip walls; a cylinder of radius 0.05 centred at (0.2, 0.2), 0.005 below
the centre line on purpose; a flag 0.35 long and 0.02 thick clamped behind it.
The body is the union of the disc and the rectangle [0.2, 0.6] x [0.19, 0.21],
whose left end lies inside the disc. Parabolic inflow of mean speed Ubar (peak
1.5 Ubar), convective outflow, nu = 1e-3. The step works per unit density;
drag and lift are multiplied by the paper's fluid density, 1000 kg m^-3, so
they are the paper's forces in N/m on the whole body, cylinder and flag
together (TH06 section 3).

Cases (TH06 table 4), with Re = Ubar d / nu and d = 0.1:

* CFD1: Ubar = 0.2, Re = 20, steady;
* CFD2: Ubar = 1, Re = 100, steady (the flag suppresses the shedding);
* CFD3: Ubar = 2, Re = 200, periodic.

CFD3 follows TH06 p.377: over the last full period (of the lift, the body
being rigid), mean = (max + min) / 2 and amplitude = (max - min) / 2. The
frequency is the lowest significant one, the lift's, which is also what TH06
reports for the drag.

Reference values: TH06 tables 5 to 7. For the steady cases the finest level's
digits are kept (tables 5 and 6, level 6+0), which the "ref." rows round. The
paper gives no intervals. The tolerances below are the orchestrator's,
relative to these values. Turek et
al. (2010) did not compare the CFD tests, so TH06 is the only source here.

Grid family: schaefer_turek_2d's (N_y = 62 2^k cells across, D / h = 15.1 2^k) with 382 2^k
cells along. The channel is then 382 h = 2.5261 long, 0.026 longer than the
paper, so that the stored sizes 384 2^k x 64 2^k halve cleanly in the
multigrid.

Forces: the momentum exchange of :mod:`fluidcraft.cases.flows.schaefer_turek_2d` over the faces and
cells within 0.05 of the body. The scored scheme is BDIM, the production
immersion; the history-free band with the smooth switch (c1) is the baseline.

Start: Poiseuille flow at full speed. TH06 suggests a 2 s ramp for the unsteady
tests; the analysed states do not depend on the start. CFD3 adds the small
vortex of schaefer_turek_2d's 2D-2 behind the flag, so that the shedding starts early.
"""

from __future__ import annotations

import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import ops
from fluidcraft.ref.bdim import measure, wall_offset_cells
from fluidcraft.ref.boundary import make_bounded_immersed_step, make_fill, net_outflux, poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells, make_preconditioner
from fluidcraft.cases.flows import schaefer_turek_2d
from fluidcraft.cases.common import field_snapshots
from fluidcraft.cases.common.convergence import observed_orders

H = schaefer_turek_2d.H
RADIUS = 0.05
DIAMETER = 2.0 * RADIUS
CENTRE = (0.2, 0.2)
FLAG = ((0.2, 0.6), (0.19, 0.21))   # x and y extent of the flag rectangle
NU = 1e-3
RHO_PAPER = 1000.0                   # TH06's fluid density: forces in N/m
LENGTH = 2.5
NX_BASE = 382
OWN_MARGIN = 0.05                    # faces and cells within this distance of the body belong to it
PERTURB_AT = (0.7, 0.22)             # the starting vortex of CFD3, 0.1 behind the flag
EPS_CELLS = schaefer_turek_2d.EPS_CELLS

CASES_UBAR = {"CFD1": 0.2, "CFD2": 1.0, "CFD3": 2.0}
T_END = {"CFD1": 12.0, "CFD2": 15.0, "CFD3": 10.0}
T_QUICK = {"CFD1": 1.0, "CFD2": 0.5, "CFD3": 0.5}
WINDOW = 2.0                         # analysis window of the periodic state (s)
STEADY_CASES = ("CFD1", "CFD2")

REFERENCE = {
    "CFD1": {"drag": 14.2929, "lift": 1.11905},      # TH06 table 5, level 6+0 (ref. 14.29, 1.119)
    "CFD2": {"drag": 136.700, "lift": 10.5343},      # TH06 table 6, level 6+0 (ref. 136.7, 10.53)
    "CFD3": {"drag_mean": 439.45, "drag_amplitude": 5.6183, "lift_mean": -11.893,
             "lift_amplitude": 437.81, "frequency": 4.3956},   # TH06 table 7, ref.
}
# Relative tolerances of the checks; the small CFD3 drag amplitude and lift mean are reported only.
TOLERANCE = {"drag": 0.01, "lift": 0.03, "drag_mean": 0.01, "lift_amplitude": 0.02,
             "frequency": 0.01}
STEADY_RANGE = 1e-3                  # max - min over the last second, relative to the drag

SCHEMES = schaefer_turek_2d.SCHEMES
# BDIM is the production immersion: it is
# scored here, and c1, which converged from above with several times BDIM's error on CFD2 and
# CFD3, is reported beside it.
SCHEME = "bdim"
BASELINE = "hf_c1"


def make_grid(level: int, nx_base: int = NX_BASE) -> Grid:
    """Level ``k >= 0`` of the grid family; level -1 is a coarse smoke-test grid."""
    if level < 0:
        ny = 30
        h = H / ny
        nx = 2 * math.ceil(LENGTH / h / 2.0)
        return Grid.bounded((nx, ny), h, align=8)
    return schaefer_turek_2d.make_grid(level, "standard", nx_base)


def body_sdf(points):
    """Signed distance to the union of the disc and the flag rectangle (positive in the fluid) and its normal.

    Outside the body the minimum of the two distances is the exact distance to
    the union; inside, where only the band near the surface matters, it is the
    distance to the nearer of the two outlines. The normal is the unit
    gradient of the distance that is used, pointing into the fluid.
    """
    x, y = np.asarray(points[0]), np.asarray(points[1])
    dx, dy = x - CENTRE[0], y - CENTRE[1]
    r = np.hypot(dx, dy)
    rs = np.where(r > 0.0, r, 1.0)
    d_disc = r - RADIUS

    (x0, x1), (y0, y1) = FLAG
    px, py = x - 0.5 * (x0 + x1), y - 0.5 * (y0 + y1)
    sx, sy = np.where(px >= 0.0, 1.0, -1.0), np.where(py >= 0.0, 1.0, -1.0)
    qx, qy = np.abs(px) - 0.5 * (x1 - x0), np.abs(py) - 0.5 * (y1 - y0)
    ox, oy = np.maximum(qx, 0.0), np.maximum(qy, 0.0)
    out = np.hypot(ox, oy)
    d_box = out + np.minimum(np.maximum(qx, qy), 0.0)
    outside = out > 0.0
    os_ = np.where(outside, out, 1.0)
    x_major = qx >= qy
    nbx = np.where(outside, sx * ox / os_, np.where(x_major, sx, 0.0))
    nby = np.where(outside, sy * oy / os_, np.where(x_major, 0.0, sy))

    disc = d_disc <= d_box
    d = np.where(disc, d_disc, d_box)
    return d, (np.where(disc, dx / rs, nbx), np.where(disc, dy / rs, nby))


def initial_velocity(grid: Grid, ubar: float, perturb: bool):
    """Poiseuille flow everywhere; for CFD3 a small vortex behind the flag starts the shedding."""
    um = 1.5 * ubar
    _, y = grid.faces(0)
    ux = 4.0 * um * y * (H - y) / H**2
    uy = np.zeros(grid.shape)
    if perturb:
        xv, yv = grid.faces(1)
        r2 = (xv - PERTURB_AT[0]) ** 2 + (yv - PERTURB_AT[1]) ** 2
        uy = 0.5 * ubar * np.exp(-r2 / 0.03**2)
    return (jnp.asarray(ux), jnp.asarray(uy))


def simulate(level: int, case: str, t_end: float | None = None, scheme: str = SCHEME,
             nx_base: int = NX_BASE, wall_shift: bool = False,
             eps_cells: float = EPS_CELLS) -> dict:
    """March one case on one grid; returns the drag and lift histories (N/m) and the final state.

    ``wall_shift`` measures the body with the sigma-dependent shift of the
    signed distance (``measure(..., wall_sigma)``);
    ``eps_cells`` is the half-width of the BDIM band.
    """
    ubar = CASES_UBAR[case]
    um = 1.5 * ubar
    t_end = T_END[case] if t_end is None else t_end
    grid = make_grid(level, nx_base)
    h = grid.h
    bc = schaefer_turek_2d.boundary_conditions(um)
    dt_limit = min(schaefer_turek_2d.DIFFUSION_SAFETY * h * h / (4.0 * NU), schaefer_turek_2d.CFL * h / um)
    nsteps = math.ceil(t_end / dt_limit)
    dt = t_end / nsteps
    wall_sigma = NU * dt / (h * h) if wall_shift else None
    imm = measure(grid, body_sdf, schaefer_turek_2d.at_rest, eps_cells, wall_sigma)
    step = make_bounded_immersed_step(grid, NU, dt, bc, **schaefer_turek_2d.slots(scheme, grid))
    fill = make_fill(grid, bc)
    u0 = fill(initial_velocity(grid, ubar, perturb=(case == "CFD3")))

    dtype = u0[0].dtype
    own_f = [jnp.asarray(body_sdf(grid.faces(d))[0] < OWN_MARGIN, dtype=dtype) for d in range(grid.ndim)]
    own_c = jnp.asarray(body_sdf(grid.centres())[0] < OWN_MARGIN, dtype=dtype)
    vol = h ** grid.ndim

    def pressure_part(mu, phi):
        out = []
        for j in range(grid.ndim):
            flux = tuple(mu[d] if d == j else jnp.zeros_like(mu[d]) for d in range(grid.ndim))
            out.append(vol * ops.fixed_sum(own_c * phi * ops.divergence(flux, h)))
        return jnp.stack(out)

    def impulse(mu, f, mixed, phi):
        mix_part = jnp.stack([vol * ops.fixed_sum(own_f[j] * (mixed[j] - f[j])) for j in range(grid.ndim)])
        return mix_part + pressure_part(mu, phi)

    def march(u0, imm):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)

        def body(carry, _):
            u, phi, _ = carry
            u, phi, st = step(u, phi, imm, precond)
            q = 0.5 * impulse(mu, st["f1"], st["mixed1"], st["phi1"]) \
                + impulse(mu, st["w"], st["mixed2"], st["phi2"])
            p = (0.5 * st["phi1"] + st["phi2"]) / dt
            return (u, phi, p), {"force": -q / dt, "iterations": st["iterations"]}

        zero = jnp.zeros(grid.shape, dtype=dtype)
        (u, _, p), hist = jax.lax.scan(body, (u0, zero, zero), None, length=nsteps)
        return u, p, hist

    start = time.perf_counter()
    run = jax.jit(march).lower(u0, imm).compile()
    compile_seconds = time.perf_counter() - start
    start = time.perf_counter()
    u, p, hist = jax.block_until_ready(run(u0, imm))
    seconds = time.perf_counter() - start

    mu = poisson_weights(imm, grid)
    live = np.asarray(jnp.logical_not(dead_cells(mu)))
    div = np.asarray(ops.divergence(u, h))[live]
    force = RHO_PAPER * np.asarray(hist["force"])
    return {
        "case": case, "scheme": scheme, "grid": grid, "dt": dt, "steps": nsteps,
        "t": dt * (np.arange(nsteps) + 0.5),          # the force belongs to the middle of the step
        "drag": force[:, 0], "lift": force[:, 1],
        "cg_iterations": np.asarray(hist["iterations"]),
        "u_final": tuple(np.asarray(c) for c in u), "p_final": np.asarray(p),
        "seconds": seconds, "compile_seconds": compile_seconds,
        "max_div": float(np.max(np.abs(div))) * h / um,
        "net_outflux": float(net_outflux(u, grid)) / (ubar * H),
        "finite": bool(np.all(np.isfinite(force))),
        **({"wall_shift_cells": wall_offset_cells(wall_sigma, eps_cells)} if wall_shift else {}),
        **({"eps_cells": eps_cells} if eps_cells != EPS_CELLS else {}),
    }


def analyse_steady(sim: dict) -> dict:
    t, drag, lift = sim["t"], sim["drag"], sim["lift"]
    k = min(int(np.searchsorted(t, t[-1] - 1.0)), len(t) - 1)
    last = t >= t[-1] - 1.0
    return {"drag": float(drag[-1]), "lift": float(lift[-1]),
            "drift_last_second": {"drag": float(abs(drag[-1] - drag[k])),
                                  "lift": float(abs(lift[-1] - lift[k]))},
            "range_last_second": {"drag": float(np.ptp(drag[last])), "lift": float(np.ptp(lift[last]))}}


def analyse_periodic(sim: dict, window: float = WINDOW) -> dict:
    """Mean, amplitude and frequency of drag and lift over the last full lift period.

    The window never reaches into the first half of the run. The frequency is
    the mean over the complete lift periods in the window; each period's
    values are kept as well, so the periodicity can be judged.
    """
    t, drag, lift = sim["t"], sim["drag"], sim["lift"]
    sel = t >= max(t[-1] - window, 0.5 * t[-1])
    ts, ds, ls = t[sel], drag[sel], lift[sel]
    ups = schaefer_turek_2d._crossings(ts, ls - 0.5 * (ls.max() + ls.min()))
    out = {"periods_in_window": int(max(len(ups) - 1, 0))}
    keys = ("drag_mean", "drag_amplitude", "lift_mean", "lift_amplitude", "frequency")
    if len(ups) < 3:
        out.update({k: float("nan") for k in keys})
        out["periodic"] = False
        return out
    cycles = []
    for a, b in zip(ups[:-1], ups[1:]):
        c = (ts >= a) & (ts < b)
        cycles.append({"period": float(b - a),
                       "drag_mean": float(0.5 * (ds[c].max() + ds[c].min())),
                       "drag_amplitude": float(0.5 * (ds[c].max() - ds[c].min())),
                       "lift_mean": float(0.5 * (ls[c].max() + ls[c].min())),
                       "lift_amplitude": float(0.5 * (ls[c].max() - ls[c].min()))})
    last = cycles[-1]
    amplitudes = [c["lift_amplitude"] for c in cycles]
    out.update({k: last[k] for k in keys[:-1]})
    out.update({
        "frequency": float(1.0 / np.mean(np.diff(ups))),
        "frequency_last_period": float(1.0 / last["period"]),
        "per_period": cycles,
        "periodic": bool(np.ptp(amplitudes) < 1e-2 * np.mean(amplitudes)),
    })
    return out


def _history(sim: dict, every: float, since: float = 0.0) -> dict:
    t = sim["t"]
    stride = max(1, int(round(every / sim["dt"])))
    idx = np.arange(len(t) - 1, -1, -stride)[::-1]
    idx = idx[t[idx] >= since]
    return {key: [float(v) for v in sim[key][idx]] for key in ("t", "drag", "lift")}


def _snapshot(sim: dict) -> None:
    grid = sim["grid"]
    field_snapshots.save("turek_hron_cfd_2d.run", f"{sim['case']}-{sim['scheme']}-dh{DIAMETER / grid.h:.0f}", grid, sim["u_final"],
                p=sim["p_final"], sdf=body_sdf(grid.centres())[0],
                time=float(sim["steps"] * sim["dt"]), scheme=sim["scheme"],
                d_over_h=round(DIAMETER / grid.h, 1), pressure="step potential of the last step")


def _row(level: int, case: str, quick: bool, snapshot: bool = False, **options) -> dict:
    sim = simulate(level, case, T_QUICK[case] if quick else None, **options)
    if snapshot:
        _snapshot(sim)
    grid = sim["grid"]
    row = {"level": level, "scheme": sim["scheme"], "cells": list(grid.cells), "h": grid.h,
           "length": grid.lengths[0], "d_over_h": DIAMETER / grid.h, "dt": sim["dt"],
           "steps": sim["steps"], "seconds": sim["seconds"], "compile_seconds": sim["compile_seconds"],
           "ms_per_step": 1e3 * sim["seconds"] / sim["steps"],
           "cg_iterations_per_solve_mean": float(np.mean(sim["cg_iterations"])),
           "cg_iterations_per_solve_max": int(np.max(sim["cg_iterations"])),
           "max_div": sim["max_div"], "net_outflux": sim["net_outflux"], "finite": sim["finite"]}
    for k in ("wall_shift_cells", "eps_cells"):
        if k in sim:
            row[k] = sim[k]
    row.update(analyse_steady(sim) if case in STEADY_CASES else analyse_periodic(sim))
    row["history"] = _history(sim, 0.05)
    if case not in STEADY_CASES:
        row["history_last_second"] = _history(sim, 0.002, since=sim["t"][-1] - 1.0)
    return row


def _orders(values, reference: float) -> dict:
    errors = [abs(v - reference) for v in values]
    out = {"relative_error": [e / abs(reference) for e in errors],
           "order_to_reference": observed_orders(errors) if all(e > 0.0 for e in errors) else []}
    if len(values) >= 3:
        d1, d2 = values[-2] - values[-3], values[-1] - values[-2]
        if d1 != 0.0 and d2 != 0.0 and d1 * d2 > 0.0:
            p = math.log(abs(d1 / d2)) / math.log(2.0)
            out["self_order"] = p
            out["richardson"] = values[-1] + d2 / (2.0**p - 1.0) if p > 0.0 else None
        else:
            out["self_order"] = None
    return out


def _levels(quick: bool) -> tuple:
    if quick:
        return (-1,)
    override = os.environ.get("FLUIDCRAFT_TUREK_HRON_LEVELS")
    return tuple(int(v) for v in override.split()) if override else (0, 1, 2)


# The knobs of run (fluidcraft.harness.knobs): the grid levels (D/h 15.1, 30.2, 60.5, 121 for levels 0 to 3; the
# quick run uses level -1 and reads no FLUIDCRAFT_TUREK_HRON_LEVELS, as ``_levels``).
KNOBS = {"run": [
    Knob("levels", "ints", default=(0, 1, 2), quick=(-1,), env="FLUIDCRAFT_TUREK_HRON_LEVELS", env_in_quick=False,
         role="resolution", recorded_range=(0, 3), judged_min=0, doc="grid levels, each halving h"),
]}


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """CFD1 to CFD3 on grid levels 0, 1, 2 (``FLUIDCRAFT_TUREK_HRON_LEVELS="0 1 2 3"`` overrides them).

    BDIM is scored; c1 on the same grids is the baseline. ``spec``: values of ``KNOBS["run"]`` (``None``: as
    before the knobs existed).
    """
    levels = _levels(quick) if spec is None else knobs.values(KNOBS["run"], spec, quick)["levels"]
    report = {"case": "turek_hron_cfd_2d.run", "impl": "ref", "quick": quick, "scheme": SCHEME,
              "setup": {"height": H, "radius": RADIUS, "centre": CENTRE, "flag": FLAG, "nu": NU,
                        "rho": RHO_PAPER, "levels": list(levels), "eps_cells": EPS_CELLS,
                        "length_note": "channel 382 h = 2.5261 long (paper 2.5) so that the grids halve cleanly",
                        "outflow": "convective, U_c = Ubar", "start": "Poiseuille at full speed",
                        "t_end": T_QUICK if quick else T_END,
                        "forces": "on cylinder and flag together, N/m (momentum exchange)"},
              "reference": REFERENCE, "tolerance": TOLERANCE, "results": {}, "orders": {}, "checks": {},
              "baseline": {"scheme": BASELINE, "results": {}, "orders": {}}}
    for case in ("CFD1", "CFD2", "CFD3"):
        rows = [_row(level, case, quick, level == levels[-1], scheme=SCHEME) for level in levels]
        base = [_row(level, case, quick, level == levels[-1], scheme=BASELINE) for level in levels]
        report["results"][case] = rows
        report["baseline"]["results"][case] = base
        for target, runs in ((report["orders"], rows), (report["baseline"]["orders"], base)):
            target[case] = {k: _orders([r[k] for r in runs], ref) for k, ref in REFERENCE[case].items()}
        finest = rows[-1]
        for k, ref in REFERENCE[case].items():
            if k in TOLERANCE:
                value = finest[k]
                report["checks"][f"{case}_{k}_within_{TOLERANCE[k]:g}"] = bool(
                    np.isfinite(value) and abs(value - ref) <= TOLERANCE[k] * abs(ref))
        if case in STEADY_CASES:
            report["checks"][f"{case}_steady"] = bool(
                finest["range_last_second"]["drag"] <= STEADY_RANGE * abs(finest["drag"]))
        else:
            report["checks"][f"{case}_periodic"] = bool(finest.get("periodic", False))
        report["checks"][f"{case}_finite"] = all(r["finite"] for r in rows + base)
    report["passed"] = all(report["checks"].values())
    return report


CASES = {"run": run}
