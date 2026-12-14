"""heated_cylinder_2d.run: the heated circular cylinder in cross-flow, mean Nusselt number.

Uniform inflow past a cylinder at rest whose wall is held at a temperature or
gives off a uniform heat flux; steady flow (Re = 10, 20, 40), Pr = 0.7 (and
7, reported only). Units: D = U = 1, the fluid enters at the temperature 0,
the wall is at 1 or its heat flux is 1; ``nu = 1 / Re``, ``alpha = nu / Pr``.

The model: the bounded grid of :mod:`fluidcraft.ref.boundary` with a uniform
inflow, a convective outflow and slip sides, the cylinder immersed with the
standard BDIM (half band one cell), with or without the wall shift of
``bdim.measure``; the temperature of :mod:`fluidcraft.ref.heat` is advanced with
every flow step from the state and the first-stage velocity of that step.
Domain 37.5 D by 22 D with slip sides, one set-up of the literature read by
the survey; the cylinder sits 11 D from the inflow on the mid-line (our
choice). ``lu``, ``ld`` and ``height`` change the domain.

Reported: the mean Nusselt number ``Nu = Q / (pi k (T_w - T_in))`` from the
heat rate of the held cells (isothermal wall) or ``q D / (k (mean T_w - T_in))``
from the wall temperature (flux wall); the balance of that heat rate against
the heat leaving through the domain sides; local Nusselt numbers at the front
and the rear from a fit along the normal (reported only); the drag
coefficient from the impulse of the immersion; the extrema of the temperature.

Verdict: the mean Nusselt
number of the isothermal wall on the finest grid against the range of the
computations of several groups, with the grid convergence index of Celik et
al. over three grids. Everything else is reported, not judged.

Two routes: ``python -m fluidcraft.cases.heat.heated_cylinder_2d`` with spec strings (unchanged), and
``fluidcraft score heated_cylinder_2d.run`` / ``--spec case.toml`` through ``KNOBS["run"]``, whose
defaults are the validated set-up (61 D x 61 D, the cylinder 30.5 D from the
inflow, the wall shift); :func:`run` makes one run per grid of ``d``.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import heat, ops
from fluidcraft.ref.bdim import measure, wall_offset_cells
from fluidcraft.ref.boundary import make_bounded_immersed_step, make_fill, poisson_weights
from fluidcraft.ref.poisson import make_preconditioner
from fluidcraft.cases.bodies import cylinder_re100_2d
from fluidcraft.cases.common import heat_runs
from fluidcraft.cases.common import convection_scheme as convection_option

LU, LD, HEIGHT = 11.0, 26.5, 22.0
DIFFUSION_SAFETY = 0.5       # dt <= safety h^2 / (4 nu), as B2 and B18
CFL = 0.25
EPS_CELLS = 1.0
OWN_MARGIN = 0.25            # faces and cells within this distance of the cylinder count for its force
SPEED_BOUND = 1.5            # bound of the local speed over the free stream, for the Courant bound of the limiter
# Mean Nusselt number of the isothermal cylinder, Pr about 0.7: lowest and highest value over the
# computations of several groups (Bharti, Chhabra &
# Eswaran 2007, Table 3, read in the original; the fit of Lange, Durst & Breuer 1998, eq. 18,
# evaluated; Dennis, Badr and Soares as quoted in Bharti's table).
RANGE = {10.0: (1.8101, 1.8673), 20.0: (2.4087, 2.5400), 40.0: (3.2000, 3.4800)}


def cylinder_np(centre):
    def sdf(points):
        dx, dy = np.asarray(points[0]) - centre[0], np.asarray(points[1]) - centre[1]
        r = np.hypot(dx, dy)
        rs = np.where(r > 0.0, r, 1.0)
        return r - 0.5, (dx / rs, dy / rs)
    return sdf


def at_rest(points):
    return (np.zeros_like(points[0]), np.zeros_like(points[0]))


def configure(d_cells: float, re: float = 20.0, prandtl: float = 0.7, wall: str = "isothermal",
              shift: bool = True, lu: float = LU, ld: float = LD, height: float = HEIGHT,
              scheme: str = "limited", momentum: str | None = None) -> dict:
    grid = cylinder_re100_2d.make_grid(d_cells, lu, ld, height)
    h = grid.h
    nu = 1.0 / re
    dt = min(DIFFUSION_SAFETY * h * h / (4.0 * nu), CFL * h)
    return {"d_cells": d_cells, "re": re, "prandtl": prandtl, "wall": wall, "shift": bool(shift), "lu": lu,
            "ld": ld, "height": height, "grid": grid, "h": h, "nu": nu, "alpha": nu / prandtl, "dt": dt,
            "sigma": nu * dt / h**2, "centre": (lu, 0.5 * height), "scheme": scheme,
            "momentum": ops.convection_name(momentum), "momentum_named": momentum is not None,
            "courant": SPEED_BOUND * dt / h, "limiter_beta": heat.limiter_bound(SPEED_BOUND * dt / h)}


def build(cfg: dict):
    tol_flow, tol_heat, precond_heat = 1e-8, 1e-9, "jacobi"
    grid, h, dt, nu, alpha, centre = cfg["grid"], cfg["h"], cfg["dt"], cfg["nu"], cfg["alpha"], cfg["centre"]
    bc_u = cylinder_re100_2d.boundary_conditions()
    sdf = cylinder_np(centre)
    imm = measure(grid, sdf, at_rest, EPS_CELLS, cfg["sigma"] if cfg["shift"] else None)
    flow = make_bounded_immersed_step(grid, nu, dt, bc_u, convection=cfg["momentum"], tol=tol_flow)
    fill_u = make_fill(grid, bc_u)
    bc_t = ((heat.Side("dirichlet", 0.0), heat.Side("outflow")), (heat.Side("flux", 0.0), heat.Side("flux", 0.0)))
    th = heat.coefficients(grid, bc_t, kf=alpha, bodies=(heat.Body(cfg["wall"], sdf, 1.0),), eps_cells=EPS_CELLS)
    conduction = "implicit"
    if cfg["wall"] == "flux" and dt <= 0.5 * heat.explicit_limit(grid, th):
        conduction = "explicit"
    thermal = heat.make_step(grid, bc_t, th, dt, cfg["scheme"], conduction=conduction, tol=tol_heat,
                             precond=precond_heat, courant=cfg["courant"])
    op = heat.make_operators(grid, bc_t, th, cfg["scheme"], cfg["courant"])
    own_f = [jnp.asarray(sdf(grid.faces(d))[0] < OWN_MARGIN, dtype=jnp.float64) for d in range(2)]
    own_c = jnp.asarray(sdf(grid.centres())[0] < OWN_MARGIN, dtype=jnp.float64)
    vol = h * h

    def impulse(mu, f, mixed, phi):
        """x-impulse the cylinder gives the field in one stage (immersion and pressure parts, as B2)."""
        flux = (mu[0], jnp.zeros_like(mu[1]))
        return vol * ops.fixed_sum(own_f[0] * (mixed[0] - f[0])) + vol * ops.fixed_sum(own_c * phi * ops.divergence(flux, h))

    # cells whose centre lies in the fluid: the extrema are taken there (band cells inside a flux body
    # hold the continuation of the profile into the body, band cells inside an isothermal one its value)
    distance = sdf(grid.centres())[0]
    in_fluid = th.free & jnp.asarray(distance >= 0.0)

    def segment(u, phi, t, imm, steps):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)

        def body(carry, _):
            u, phi, t, lo, hi, cg_t, cg_u, drag = carry
            u_new, phi, st = flow(u, phi, imm, precond)
            t, iters = thermal(t, u, st["u1"])
            q = 0.5 * impulse(mu, st["f1"], st["mixed1"], st["phi1"]) + impulse(mu, st["w"], st["mixed2"], st["phi2"])
            return (u_new, phi, t, jnp.minimum(lo, jnp.where(in_fluid, t, jnp.inf).min()),
                    jnp.maximum(hi, jnp.where(in_fluid, t, -jnp.inf).max()),
                    jnp.maximum(cg_t, iters.max()), jnp.maximum(cg_u, st["iterations"].max().astype(jnp.int32)), -2.0 * q / dt), None

        zero = jnp.zeros((), dtype=jnp.int32)
        start = (u, phi, t, jnp.where(in_fluid, t, jnp.inf).min(), jnp.where(in_fluid, t, -jnp.inf).max(),
                 zero, zero, jnp.zeros(()))
        out, _ = jax.lax.scan(body, start, None, length=steps)
        return out

    # the start: the fluid at the inflow temperature; next to an isothermal wall the cells within the
    # band at the wall temperature, which is where their links to the held cells keep them anyway (a
    # start at the inflow temperature there makes the first implicit stage overshoot)
    start = np.zeros(grid.shape)
    if cfg["wall"] == "isothermal":
        start = np.where(np.asarray(th.free) & (distance < EPS_CELLS * h), 1.0, start)
    return {"flow": flow, "thermal": thermal, "segment": segment, "imm": imm, "th": th, "op": op, "bc_t": bc_t,
            "fill_u": fill_u, "sdf": sdf, "conduction": conduction, "start": jnp.asarray(start),
            "in_fluid": np.asarray(in_fluid)}


def measure_heat(cfg: dict, parts: dict, t, u) -> dict:
    """Nusselt numbers and the energy balance of one state."""
    grid, h, alpha, centre, th, op = cfg["grid"], cfg["h"], cfg["alpha"], cfg["centre"], parts["th"], parts["op"]
    out = {}
    angles = 2.0 * np.pi * (np.arange(360) + 0.5) / 360          # from the rear stagnation point, counter-clockwise
    def ring(radius):
        return heat.sample(grid, t, (centre[0] + radius * np.cos(angles), centre[1] + radius * np.sin(angles)))
    sides = heat.boundary_heat(grid, parts["bc_t"], th, op["conduction_flux"](t), op["convection_flux"](t, u))
    leaving = -sum(float(v) for v in sides.values())
    if cfg["wall"] == "isothermal":
        q = float(heat.heat_rate(op["residual"](t, u), th, grid))
        out["heat_rate"] = q
        out["nusselt"] = q / (math.pi * alpha)
        # local values (reported only): a parabola through the wall value and three samples outside the band
        d = np.array([1.5, 2.5, 3.5]) * h
        samples = np.stack([ring(0.5 + s) - 1.0 for s in d])                 # T - T_w
        basis = np.stack([d, d * d], axis=1)
        slope = np.linalg.lstsq(basis, samples, rcond=None)[0][0]
        local = -slope
        out["heat_balance"] = (leaving - q) / q
    else:
        wall = ring(0.5)
        out["wall_temperature_mean"] = float(wall.mean())
        out["nusselt"] = 1.0 / (alpha * float(wall.mean()))
        local = 1.0 / (alpha * wall)
        injected = float(h * h * np.sum(np.asarray(th.source)))
        out["heat_rate"] = injected
        out["surface_ratio"] = injected / math.pi
        out["heat_balance"] = (leaving - injected) / injected
    out.update({"nusselt_local_mean": float(local.mean()), "nusselt_front": float(local[len(local) // 2]),
                "nusselt_rear": float(local[0]),
                "local": {"angle_deg": np.degrees(angles[::6]).tolist(), "nusselt": local[::6].tolist()}})
    return out


def simulate(cfg: dict, t_min: float = 40.0, t_max: float = 300.0, chunk_time: float = 2.0, steady: float = 2e-7,
             budget_minutes: float | None = None, out_dir=None, tag: str = "", log=None) -> dict:
    """March flow and temperature from the free stream to the steady state.

    Steady: the relative change of the mean Nusselt number and of the drag
    coefficient between the ends of consecutive chunks (``chunk_time`` each)
    stays below ``steady`` per unit time three times in a row, not before
    ``t_min``. ``budget_minutes`` stops the run at a chunk end.
    """
    grid, dt = cfg["grid"], cfg["dt"]
    parts = build(cfg)
    per_chunk = int(math.ceil(chunk_time / dt))
    span = per_chunk * dt
    run = jax.jit(lambda u, phi, t, imm: parts["segment"](u, phi, t, imm, per_chunk))
    u = parts["fill_u"]((jnp.ones(grid.shape), jnp.zeros(grid.shape)))
    phi, t = jnp.zeros(grid.shape), parts["start"]
    now, steps, met, prev, stopped, lo, hi, cg_t, cg_u = 0.0, 0, 0, None, "t_max", math.inf, -math.inf, 0, 0
    late_lo, late_hi = math.inf, -math.inf          # the extrema after the start-up (t > 5)
    history, seconds = [], 0.0
    wall_start = time.perf_counter()
    while now < t_max - 1e-9:
        a = time.perf_counter()
        u, phi, t, clo, chi, it_t, it_u, drag = jax.block_until_ready(run(u, phi, t, parts["imm"]))
        if steps:
            seconds += time.perf_counter() - a          # the first chunk holds the compilation
        now += span
        steps += per_chunk
        lo, hi = min(lo, float(clo)), max(hi, float(chi))
        if now - span >= 5.0:
            late_lo, late_hi = min(late_lo, float(clo)), max(late_hi, float(chi))
        cg_t, cg_u = max(cg_t, int(it_t)), max(cg_u, int(it_u))
        m = measure_heat(cfg, parts, t, u)
        cur = {"t": now, "nusselt": m["nusselt"], "c_d": float(drag)}
        history.append(cur)
        if not (np.isfinite(cur["nusselt"]) and np.isfinite(cur["c_d"])):
            stopped = "not finite"
            break
        if prev is not None:
            rate = max(abs(cur[k] - prev[k]) / abs(cur[k]) for k in ("nusselt", "c_d")) / span
            cur["relative_change_per_time"] = rate
            met = met + 1 if rate < steady else 0
        prev = cur
        if met >= 3 and now >= t_min:
            stopped = "steady"
            break
        if budget_minutes is not None and time.perf_counter() - wall_start > 60.0 * budget_minutes:
            stopped = "budget"
            break
    m = measure_heat(cfg, parts, t, u)
    final = np.asarray(t)[parts["in_fluid"]]
    top = 1.0 if cfg["wall"] == "isothermal" else float(final.max())
    row = {k: cfg[k] for k in ("d_cells", "re", "prandtl", "wall", "shift", "lu", "ld", "height", "h", "dt",
                               "sigma", "scheme", "courant", "limiter_beta")}
    row.update({"stored": list(grid.shape), "cells": list(grid.cells), "conduction": parts["conduction"],
                "wall_shift_cells": wall_offset_cells(cfg["sigma"], EPS_CELLS) if cfg["shift"] else None,
                "momentum_convection": cfg["momentum"],
                "fourier": cfg["alpha"] * dt / cfg["h"] ** 2, "t_end": now, "steps": steps, "stopped": stopped,
                "ms_per_step": 1e3 * seconds / max(steps - per_chunk, 1), "cg_heat_max": cg_t, "cg_flow_max": cg_u,
                "c_d": history[-1]["c_d"], **m,
                "below_inflow": -lo, "above_wall": (hi - 1.0) if cfg["wall"] == "isothermal" else None,
                "below_inflow_after_start": -late_lo if math.isfinite(late_lo) else None,
                "above_wall_after_start": (late_hi - 1.0) if cfg["wall"] == "isothermal" and math.isfinite(late_hi) else None,
                "final_minimum": float(final.min()), "final_maximum": float(final.max()),
                "final_above_wall": float(final.max()) - top,
                "finite": stopped != "not finite", "history": history[-60:],
                "held_cells": int(np.sum(np.asarray(parts["th"].held)))})
    if log is not None:
        log(f"h3 Re={cfg['re']:g} Pr={cfg['prandtl']:g} {cfg['wall']} shift={int(cfg['shift'])} D/h={cfg['d_cells']:g}: "
            f"Nu {row['nusselt']:.5f} (local mean {row['nusselt_local_mean']:.4f}) c_d {row['c_d']:.4f} {stopped} "
            f"t={now:.0f} balance {row['heat_balance']:+.2e} {row['ms_per_step']:.1f} ms/step cg {cg_t}/{cg_u} "
            f"extrema whole run {row['below_inflow']:.1e} {row['above_wall'] if row['above_wall'] is not None else 0.0:.1e} "
            f"final state min {row['final_minimum']:.1e} above wall {row['final_above_wall']:.1e}")
    if out_dir is not None and tag:
        g, d = grid.ghost, cfg["d_cells"]
        i0, j0 = g[0] + int(round((cfg["lu"] - 3.0) * d)), g[1] + int(round((0.5 * cfg["height"] - 4.0) * d))
        win = (slice(i0, i0 + int(round(13.0 * d))), slice(j0, j0 + int(round(8.0 * d))))
        heat_runs.save_field(out_dir, tag, T=np.asarray(t)[win], sdf=parts["sdf"](grid.centres())[0][win],
                           u0=np.asarray(u[0])[win], u1=np.asarray(u[1])[win], h=cfg["h"],
                           origin=np.array([-3.0, -4.0]),
                           meta=np.array(f"H3 heated cylinder, Re {cfg['re']:g}, Pr {cfg['prandtl']:g}, {cfg['wall']} wall, "
                                         f"D/h = {d:g}, {'with' if cfg['shift'] else 'no'} wall shift, t = {now:.0f}"))
    return row


def gci(values, sizes) -> dict:
    """Observed order, extrapolated value and fine-grid convergence index (Celik et al. 2008) of three grids, coarse to fine."""
    f3, f2, f1 = values
    r21, r32 = sizes[2] / sizes[1], sizes[1] / sizes[0]
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0.0 or e32 == 0.0:
        return {"order": None, "monotone": False}
    s = math.copysign(1.0, e32 / e21)
    p = 2.0
    for _ in range(200):
        q = math.log((r21 ** p - s) / (r32 ** p - s))
        p_new = abs(math.log(abs(e32 / e21)) + q) / math.log(r21)
        if abs(p_new - p) < 1e-12:
            p = p_new
            break
        p = p_new
    ext = (r21 ** p * f1 - f2) / (r21 ** p - 1.0)
    return {"order": p, "monotone": bool(e32 / e21 > 0.0), "extrapolated": ext,
            "gci_fine": 1.25 * abs((f1 - f2) / f1) / (r21 ** p - 1.0),
            "differences": [e32, e21]}


def parse(spec: str) -> dict:
    """``d=32[,re=20][,pr=0.7][,wall=isothermal|flux][,shift=0|1][,mom=central|quick|..][,lu=..][,ld=..][,height=..][,tmax=..][,tmin=..][,budget=..]``."""
    opts = dict(item.split("=", 1) for item in spec.split(","))
    cfg = {"d_cells": float(opts.pop("d")), "re": float(opts.pop("re", 20.0)), "prandtl": float(opts.pop("pr", 0.7)),
           "wall": opts.pop("wall", "isothermal"), "shift": opts.pop("shift", "1") == "1"}
    for key in ("lu", "ld", "height"):
        if key in opts:
            cfg[key] = float(opts.pop(key))
    if "mom" in opts:
        cfg["momentum"] = opts.pop("mom")
    sim = {}
    for key, name in (("tmax", "t_max"), ("tmin", "t_min"), ("budget", "budget_minutes")):
        if key in opts:
            sim[name] = float(opts.pop(key))
    if opts:
        raise ValueError(f"unknown keys {sorted(opts)}")
    return {"cfg": cfg, "sim": sim}


def run_name(cfg: dict) -> str:
    name = f"h3_re{cfg['re']:g}_pr{cfg['prandtl']:g}_{cfg['wall']}_d{cfg['d_cells']:g}"
    if not cfg["shift"]:
        name += "_noshift"
    if cfg.get("momentum_named"):
        name += f"_{cfg['momentum']}"
    if (cfg["lu"], cfg["ld"], cfg["height"]) != (LU, LD, HEIGHT):
        name += f"_dom{cfg['lu']:g}x{cfg['ld']:g}x{cfg['height']:g}"
    return name


# The knobs of heated_cylinder_2d.run (fluidcraft.harness.knobs), the route of ``fluidcraft score --spec``. The defaults are the validated
# set-up: the 61 D x 61 D box of the source read in the original (cylinder 30.5 D from the inflow), the wall shift and
# the reference layer's momentum scheme; the quick mode is a small box for one time unit (stable, not accurate).
VALIDATED_BOX = (30.5, 30.5, 61.0)
KNOBS = {"run": [
    Knob("re", "float", default=20.0, recorded=(10.0, 20.0, 40.0), limits=(0.1, 200.0),
         regime=lambda v: {"Re": v}, doc="Reynolds number U D / nu (steady wake below about 46)"),
    Knob("pr", "float", default=0.7, recorded=(0.7, 1.0, 2.0, 5.0, 7.0, 10.0), limits=(0.01, 100.0),
         regime=lambda v: {"Pr": v}, doc="Prandtl number nu / alpha"),
    Knob("wall", "str", default="isothermal", choices=("isothermal", "flux"), recorded=("isothermal",),
         doc="isothermal wall (T = 1) or uniform heat flux"),
    Knob("d", "ints", default=(16,), quick=(8,), role="resolution", recorded_range=(16, 48), limits=(4, 512),
         doc="cells per diameter D/h, one run per value"),
    Knob("lu", "float", default=VALIDATED_BOX[0], quick=2.0, recorded=(VALIDATED_BOX[0],), role="numerics",
         limits=(1.0, 1000.0), doc="box upstream of the cylinder centre, in D"),
    Knob("ld", "float", default=VALIDATED_BOX[1], quick=4.0, recorded=(VALIDATED_BOX[1],), role="numerics",
         limits=(1.0, 1000.0), doc="box downstream of the cylinder centre, in D"),
    Knob("height", "float", default=VALIDATED_BOX[2], quick=4.0, recorded=(VALIDATED_BOX[2],), role="numerics",
         limits=(2.0, 1000.0), doc="box height in D (the cylinder on the mid-line)"),
    Knob("shift", "bool", default=True, recorded=(True,), role="numerics", doc="the wall shift of BDIM"),
    Knob("conv", "str", default=None, optional=True, choices=tuple(convection_option.NAMES), role="numerics",
         doc="momentum convection scheme (None: the default of the reference layer)"),
    Knob("t_max", "float", default=300.0, quick=1.0, role="run", limits=(0.1, 1e5),
         doc="end time if the steady criterion is not met first"),
    Knob("t_min", "float", default=40.0, quick=0.0, role="run", limits=(0.0, 1e5),
         doc="no steady stop before this time"),
]}


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """``fluidcraft score heated_cylinder_2d.run`` (or ``--spec case.toml``): one run per grid of ``d`` with the values of
    ``KNOBS["run"]`` (``None``: the defaults), to the steady state; the report's ``rows`` are the rows of
    :func:`simulate` (``rows.<i>.nusselt``: the mean Nusselt number)."""
    k = knobs.values(KNOBS["run"], spec, quick)
    rows = []
    for d in k["d"]:
        cfg = configure(float(d), re=k["re"], prandtl=k["pr"], wall=k["wall"], shift=k["shift"], lu=k["lu"],
                        ld=k["ld"], height=k["height"], momentum=k["conv"])
        rows.append(simulate(cfg, t_min=k["t_min"], t_max=k["t_max"], chunk_time=min(2.0, k["t_max"])))
    lo_hi = RANGE.get(k["re"]) if (k["wall"] == "isothermal" and abs(k["pr"] - 0.7) < 1e-9) else None
    checks = {"finite": all(r["finite"] for r in rows)}
    return {"case": "H3", "impl": "ref", "quick": quick, "rows": rows, "range": list(lo_hi) if lo_hi else None,
            "checks": checks, "passed": all(checks.values())}


CASES = {"run": run}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="heated_cylinder_2d: the heated cylinder in cross-flow")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("runs", nargs="+", help=parse.__doc__)
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    ok = True
    for spec in args.runs:
        p = parse(spec)
        cfg = configure(**p["cfg"])
        name = run_name(cfg)
        row = simulate(cfg, out_dir=args.out_dir, tag=name, log=lambda s: print(s, flush=True), **p["sim"])
        lo_hi = RANGE.get(cfg["re"]) if (cfg["wall"] == "isothermal" and abs(cfg["prandtl"] - 0.7) < 1e-9) else None
        report = {"case": "H3", "row": row, "range": lo_hi, "environment": heat_runs.environment()}
        heat_runs.write_report(args.out_dir, name, report)
        ok = ok and row["finite"]
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
