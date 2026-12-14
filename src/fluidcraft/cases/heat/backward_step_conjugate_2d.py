"""CB: backward-facing step with a conducting slab.

The case of Kanna & Das (2006) at the parameters of Ramsak (2015): a channel
of height ``H = 1`` and length 30 behind a step of height ``h = 1/2``; the
fluid enters over the upper half of the inlet plane with the parabola
``u = 12 y - 24 y^2`` (mean 1) at temperature 0; under the channel lies a slab
of thickness ``b = 4 h`` whose bottom is held at temperature 1; every other
wall and the outlet are adiabatic. ``Re = U H / nu``, ``Pr = 0.71``,
``k = k_s / k_f``. Only the steady state is of interest.

Coordinates here: ``y = 0`` is the bottom of the slab, the interface is at
``y = 2``, the top of the step at 2.5, the upper wall at 3. The grid has
``h = 1 / n``: the interface, the step and both walls lie on grid lines, as
in the published computations. The flow is solved on the rows of the channel
alone, with its four walls and the inlet as sides of that grid (no immersed
body: a body that reaches the outflow side is not something the bounded
immersed step can take, its flux correction is spread over the whole side), and is then laid into the grid of
channel and slab, on which
the temperature is solved.

Two stages, each a march to its steady state:

* ``flow``: the velocity alone. Reported: the reattachment of the primary
  eddy ``x1``, separation and reattachment of the eddy on the upper wall
  ``x2``, ``x3`` and the corner eddy ``x0``, the zeros of the wall shear
  (slope of ``u`` at the wall from a parabola through the wall value and the
  two rows next to it), over ``h``. The state is kept for the second stage.
* ``heat``: the temperature on that velocity field for one conductivity ratio
  (or the non-conjugate limit: the slab as an isothermal body). The heat
  capacity of the slab is lowered so that it settles within a few time units
  (a steady state does not depend on it). Reported: local Nusselt number
  ``Nu = q H / (k_f (T_w - T_in))`` and temperature along the interface, their
  mean and extremes, the temperature profiles at ``x = 6 h, 14 h, 30 h``, and
  the differences to the tables of Ramsak (2015) kept in
  ``data/ramsak2015_conjugate_step.json``.

Criteria (written before any run): on the finest grid ``x1 / h`` inside
12.10 to 12.20, ``x2 / h`` inside 9.63 to 9.72, ``x3 / h`` inside 20.94 to
20.98 (the range of the independent computations) counts as reliable; outside
by less than 1 % no issue, 1 to 5 % listed, above 5 % stated plainly. The
conjugate quantities are reported against the published tables, sorted the
same way; nothing is judged there.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import conjugate_heat, heat
from fluidcraft.ref.bdim import measure
from fluidcraft.ref.boundary import Side, make_bounded_immersed_step, make_fill, poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import make_preconditioner
from fluidcraft.cases.heat import thermal_entry_2d
from fluidcraft.cases.common import heat_runs

LENGTH = 30.0
Y_INTERFACE, Y_STEP, Y_TOP = 2.0, 2.5, 3.0
STEP = 0.5
CFL = 0.25                  # dt = CFL h; the inlet peak of 1.5 gives a Courant number of 0.375
SPEED_BOUND = 1.5
PRANDTL = 0.71
RANGES = {"x1": (12.10, 12.20), "x2": (9.63, 9.72), "x3": (20.94, 20.98)}
SETTLE = 2.0                # time in which the slab conducts across its thickness with the lowered capacity
DATA = Path(__file__).parents[1] / "data" / "ramsak2015_conjugate_step.json"


def slab_sdf(points):
    y = np.asarray(points[1])
    return y - Y_INTERFACE, (np.zeros_like(y), np.ones_like(y))


def at_rest(points):
    return (np.zeros_like(points[0]), np.zeros_like(points[0]))


def far_sdf(points):
    """No body at all: every face is far inside the fluid."""
    y = np.asarray(points[1])
    return np.full_like(y, 1e3), (np.zeros_like(y), np.ones_like(y))


def configure(n: int, re: float = 800.0) -> dict:
    if n % 2:
        raise ValueError("the step needs an even number of cells across the channel")
    h = 1.0 / n
    nx = int(round(LENGTH * n))
    grid = Grid.bounded((nx, 3 * n), h, align=16)
    flow_grid = Grid.bounded((nx, n), h, align=16)
    nu = 1.0 / re
    dt = min(CFL * h, 0.5 * h * h / (4.0 * nu))
    return {"n": n, "re": re, "rows": 3 * n, "nx": nx, "h": h, "grid": grid, "flow_grid": flow_grid, "nu": nu,
            "alpha": nu / PRANDTL, "dt": dt, "channel_cells": float(n), "courant": SPEED_BOUND * dt / h}


def _inlet(h: float):
    """The inlet of the channel grid (y from 0 at the lower wall): the parabola over the upper half, a wall below."""
    def velocity(points):
        y = np.asarray(points[1])
        return thermal_entry_2d._parabola_mean(y - 0.5 * h, y + 0.5 * h, STEP, STEP), np.zeros_like(y)
    return velocity


def _crossings(x, f):
    """Zeros of ``f`` along ``x`` by linear interpolation: ``(position, +1 rising or -1 falling)``."""
    out = []
    s = np.sign(f)
    for k in np.nonzero(s[:-1] * s[1:] < 0)[0]:
        out.append((float(x[k] - f[k] * (x[k + 1] - x[k]) / (f[k + 1] - f[k])), 1 if f[k + 1] > f[k] else -1))
    return out


def lengths(cfg: dict, u) -> dict:
    """``x0 .. x3`` over the step height from the wall shear of ``u`` on the channel grid (``None``: no such eddy)."""
    grid, h, nx, n = cfg["flow_grid"], cfg["h"], cfg["nx"], cfg["n"]
    gx, gy = grid.ghost
    ux = np.asarray(u[0])[gx:gx + nx + 1, gy:gy + n]
    x = np.arange(nx + 1) * h
    e1, e2 = 0.5 * h, 1.5 * h
    scale = e1 * e2 * (e2 - e1)
    lower = (ux[:, 0] * e2 * e2 - ux[:, 1] * e1 * e1) / scale
    upper = (ux[:, -1] * e2 * e2 - ux[:, -2] * e1 * e1) / scale
    inner = slice(2, nx - 2)
    low = _crossings(x[inner], lower[inner])
    up = _crossings(x[inner], upper[inner])
    out = {"x0": None, "x1": None, "x2": None, "x3": None}
    rising = [p for p, s in low if s > 0]
    falling = [p for p, s in low if s < 0]
    if rising:
        out["x1"] = rising[-1] / STEP
        before = [p for p in falling if p < rising[-1]]
        if before and before[0] > 2 * h:
            out["x0"] = before[0] / STEP
    fall = [p for p, s in up if s < 0]
    rise = [p for p, s in up if s > 0]
    if fall and rise and rise[-1] > fall[0]:
        out["x2"], out["x3"] = fall[0] / STEP, rise[-1] / STEP
    return out


def embed(cfg: dict, state) -> tuple:
    """The velocity of the channel grid laid into the grid of channel and slab (zero in the slab)."""
    big, small, n = cfg["grid"], cfg["flow_grid"], cfg["n"]
    if big.shape[0] != small.shape[0]:
        raise ValueError("the two grids must store the same columns")
    gb, gs = big.ghost[1], small.ghost[1]
    u0, u1 = np.zeros(big.shape), np.zeros(big.shape)
    u0[:, gb + 2 * n:gb + 3 * n] = np.asarray(state["u0"])[:, gs:gs + n]
    u1[:, gb + 2 * n:gb + 3 * n + 1] = np.asarray(state["u1"])[:, gs:gs + n + 1]
    return jnp.asarray(u0), jnp.asarray(u1)


def _state_file(folder, name: str) -> Path:
    return Path(folder) / "fields" / f"{name}.npz"


def run_flow(n: int, re: float = 800.0, t_max: float = 900.0, t_min: float = 60.0, chunk_time: float = 2.0,
             steady: float = 1e-6, budget_minutes: float | None = None, out_dir=None, state_dir=None, log=None) -> dict:
    """March the flow to its steady state; the state is written to ``<out_dir>/fields/cb_flow_n<n>_re<re>.npz``."""
    cfg = configure(n, re)
    grid, h, dt, nu = cfg["flow_grid"], cfg["h"], cfg["dt"], cfg["nu"]
    bc_u = ((Side("inflow", velocity=_inlet(h)), Side("outflow", speed=0.5)), (Side("wall"), Side("wall")))
    imm = measure(grid, far_sdf, at_rest, 1.0, None)
    flow = make_bounded_immersed_step(grid, nu, dt, bc_u, tol=1e-8)
    fill = make_fill(grid, bc_u)
    name = f"cb_flow_n{n}_re{re:g}"
    now, resumed = 0.0, None
    u = fill((jnp.full(grid.shape, 0.5), jnp.zeros(grid.shape)))
    phi = jnp.zeros(grid.shape)
    if state_dir is not None and _state_file(state_dir, name).exists():
        d = np.load(_state_file(state_dir, name))
        u, phi, now = (jnp.asarray(d["u0"]), jnp.asarray(d["u1"])), jnp.asarray(d["phi"]), float(d["time"])
        resumed = now
    per_chunk = int(math.ceil(chunk_time / dt))
    span = per_chunk * dt

    def segment(u, phi):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)

        def body(carry, _):
            u, phi, worst = carry
            u, phi, st = flow(u, phi, imm, precond)
            return (u, phi, jnp.maximum(worst, st["iterations"].max().astype(jnp.int32))), None

        out, _ = jax.lax.scan(body, (u, phi, jnp.zeros((), dtype=jnp.int32)), None, length=per_chunk)
        return out

    run = jax.jit(segment)
    met, prev, stopped, cg, steps, seconds, history = 0, None, "t_max", 0, 0, 0.0, []
    wall = time.perf_counter()
    while now < t_max - 1e-9:
        a = time.perf_counter()
        u, phi, worst = jax.block_until_ready(run(u, phi))
        if steps:
            seconds += time.perf_counter() - a
        now += span
        steps += per_chunk
        cg = max(cg, int(worst))
        cur = lengths(cfg, u)
        history.append({"t": now, **cur})
        if not bool(jnp.all(jnp.isfinite(u[0]))):
            stopped = "not finite"
            break
        # the eddy on the upper wall exists only at the higher Reynolds numbers: the lengths that are there decide
        both = [k for k in ("x1", "x2", "x3") if prev is not None and cur[k] is not None and prev[k] is not None]
        same = prev is not None and all((cur[k] is None) == (prev[k] is None) for k in ("x1", "x2", "x3"))
        if "x1" in both and same:
            change = max(abs(cur[k] - prev[k]) / abs(cur[k]) for k in both)
            history[-1]["relative_change"] = change
            met = met + 1 if change <= steady else 0
        else:
            met = 0
        prev = cur
        if met >= 3 and now >= t_min:
            stopped = "steady"
            break
        if budget_minutes is not None and time.perf_counter() - wall > 60.0 * budget_minutes:
            stopped = "budget"
            break
    final = lengths(cfg, u)
    if out_dir is not None:
        path = _state_file(out_dir, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, u0=np.asarray(u[0]), u1=np.asarray(u[1]), phi=np.asarray(phi), time=now, h=h,
                            stopped=np.array(stopped), source=np.array(str(Path(out_dir).name)))
    gy = grid.ghost[1]
    flux = float(np.asarray(u[0])[grid.ghost[0] + cfg["nx"] // 2, gy:gy + n].sum() * h)
    row = {k: cfg[k] for k in ("n", "re", "nx", "h", "dt", "channel_cells")}
    row.update({"stored": list(grid.shape), "t_end": now,
                "resumed_from": resumed, "steps": steps, "stopped": stopped, "cg_flow_max": cg,
                "ms_per_step": 1e3 * seconds / max(steps - per_chunk, 1), "flux_mid_channel": flux,
                "finite": stopped != "not finite", **final,
                "last_change": history[-1].get("relative_change") if history else None, "history": history[-80:]})
    if log is not None:
        log(f"cb flow n={n} Re={re:g}: x0..x3 over h {final} {stopped} t={now:.0f} {row['ms_per_step']:.1f} ms/step cg {cg}")
    return row


def judge_flow(row: dict) -> dict:
    out = {}
    for key, (lo, hi) in RANGES.items():
        v = row.get(key)
        if v is None:
            out[key] = {"value": None, "class": "missing"}
            continue
        off = 0.0 if lo <= v <= hi else (v - hi) / hi if v > hi else (v - lo) / lo
        kind = "inside the range" if off == 0.0 else "below 1 %" if abs(off) < 0.01 else "1 to 5 %" if abs(off) <= 0.05 \
            else "above 5 %"
        out[key] = {"value": v, "range": [lo, hi], "outside_by": off, "class": kind}
    return out


def run_heat(n: int, ratio: float | None, re: float = 800.0, form: str = "carried", t_max: float = 1500.0,
             t_min: float = 90.0, chunk_time: float = 2.0, steady: float = 1e-6, budget_minutes: float | None = None,
             out_dir=None, state_dir=None, log=None) -> dict:
    """The temperature on the stored steady flow, for ``k_s / k_f = ratio`` (``None``: the non-conjugate limit)."""
    cfg = configure(n, re)
    grid, h, dt, alpha = cfg["grid"], cfg["h"], cfg["dt"], cfg["alpha"]
    flow_state = np.load(_state_file(state_dir, f"cb_flow_n{n}_re{re:g}"))
    u = embed(cfg, flow_state)
    inlet = heat.Side("dirichlet", 0.0, where=lambda p: np.asarray(p[1]) + 0.5 * h > Y_STEP)
    bc_t = ((inlet, heat.Side("outflow")), (heat.Side("dirichlet", 1.0), heat.Side("flux", 0.0)))
    if ratio is None:
        th = heat.coefficients(grid, bc_t, kf=alpha, bodies=(heat.Body("isothermal", slab_sdf, 1.0),))
        cs = None
    else:
        cs = min(1.0, ratio * alpha * SETTLE / (Y_INTERFACE**2))
        th = conjugate_heat.coefficients(grid, bc_t, slab_sdf, kf=alpha, ks=ratio * alpha, cf=1.0, cs=cs, form=form)
    thermal = heat.make_step(grid, bc_t, th, dt, "limited", conduction="implicit", tol=1e-10, courant=cfg["courant"])
    op = heat.make_operators(grid, bc_t, th, "limited", cfg["courant"])
    label = "noncon" if ratio is None else f"k{ratio:g}"
    name = f"cb_heat_n{n}_re{re:g}_{label}" + ("" if form == "carried" or ratio is None else f"_{form}")
    gx, gy = grid.ghost
    cols, rows = slice(gx, gx + cfg["nx"]), slice(gy, gy + cfg["rows"])
    x = (np.arange(cfg["nx"]) + 0.5) * h
    yc = (np.arange(cfg["rows"]) + 0.5) * h
    low = int(np.nonzero(yc > Y_INTERFACE)[0][0])
    d_low = yc[low] - Y_INTERFACE
    held = np.asarray(th.held)[cols, rows]

    def interface(t):
        """Local Nusselt number and temperature of the interface, one value per column."""
        tn = np.asarray(t)[cols, rows]
        if ratio is None:
            res = np.asarray(op["residual"](t, u))[cols, rows]
            q = -h * np.where(held, res, 0.0).sum(axis=1)
            return q / alpha, np.ones_like(q)
        fy = np.asarray(op["conduction_flux"](t)[1])[cols, rows]
        q = fy[:, low]
        return q / alpha, tn[:, low] + q * d_low / alpha

    y_all = grid.centres()[1]
    start = np.where(y_all > Y_INTERFACE, 0.0, 1.0)
    now, resumed = 0.0, None
    if state_dir is not None and _state_file(state_dir, name).exists():
        d = np.load(_state_file(state_dir, name))
        start, now = d["T"], float(d["time"])
        resumed = now
    t = jnp.asarray(start)
    per_chunk = int(math.ceil(chunk_time / dt))
    span = per_chunk * dt
    in_domain = jnp.asarray(grid.cell_mask())
    march = heat_runs.march(thermal, per_chunk, in_domain)
    met, prev, stopped, cg, steps, seconds, history = 0, None, "t_max", 0, 0, 0.0, []
    wall = time.perf_counter()
    while now < t_max - 1e-9:
        a = time.perf_counter()
        t, _, _, _, iters = jax.block_until_ready(march(t, u, u, now, dt))
        if steps:
            seconds += time.perf_counter() - a
        now += span
        steps += per_chunk
        cg = max(cg, int(iters))
        nu_x, _ = interface(t)
        mean = float(nu_x.mean())
        history.append({"t": now, "nusselt_mean": mean})
        if not math.isfinite(mean):
            stopped = "not finite"
            break
        if prev is not None:
            change = abs(mean - prev) / abs(mean)
            history[-1]["relative_change"] = change
            met = met + 1 if change <= steady else 0
        prev = mean
        if met >= 3 and now >= t_min:
            stopped = "steady"
            break
        if budget_minutes is not None and time.perf_counter() - wall > 60.0 * budget_minutes:
            stopped = "budget"
            break
    nu_x, ti = interface(t)
    tn = np.asarray(t)[cols, rows]
    if out_dir is not None:
        path = _state_file(out_dir, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, T=np.asarray(t), time=now, h=h, nusselt=nu_x, interface=ti, x=x)

    def peak(values, sign):
        k = int(np.argmax(sign * values))
        k = min(max(k, 1), len(values) - 2)
        a, b, c = values[k - 1], values[k], values[k + 1]
        shift = 0.5 * (a - c) / (a - 2.0 * b + c) if (a - 2.0 * b + c) != 0.0 else 0.0
        return float(b - 0.25 * (a - c) * shift), float((x[k] + shift * h) / STEP)

    nu_max, nu_at = peak(nu_x, 1.0)
    t_min_value, t_at = peak(ti, -1.0) if ratio is not None else (1.0, None)
    stations = np.arange(0.0, 60.1, 2.0)
    profiles = {}
    y_over_h = np.round(np.arange(1.0, -5.01, -0.2), 1)
    for xs in (6.0, 14.0, 30.0):
        yy = Y_STEP + y_over_h * STEP
        values = heat.sample(grid, t, (np.full_like(yy, xs * STEP), np.clip(yy, 0.5 * h, Y_TOP - 0.5 * h)))
        k = int(np.argmin(np.abs(y_over_h + 1.0)))
        values[k] = float(np.interp(xs * STEP, x, ti))          # the point on the interface: no interpolation across the kink
        values[-1] = 1.0 if ratio is not None else values[-1]    # the bottom of the slab is the side of the domain
        profiles[f"x{xs:g}h"] = values.tolist()
    row = {k: cfg[k] for k in ("n", "re", "rows", "nx", "h", "dt", "channel_cells", "courant")}
    row.update({"ratio": ratio, "form": form if ratio is not None else None, "prandtl": PRANDTL, "solid_capacity": cs,
                "flow_time": float(flow_state["time"]), "flow_stopped": str(flow_state["stopped"]),
                "flow_run": str(flow_state["source"]), "t_end": now, "resumed_from": resumed, "steps": steps,
                "stopped": stopped, "cg_heat_max": cg, "ms_per_step": 1e3 * seconds / max(steps - per_chunk, 1),
                "finite": stopped != "not finite", "nusselt_mean": float(nu_x.mean()),
                "nusselt_max": nu_max, "nusselt_max_x_over_h": nu_at,
                "interface_min": t_min_value, "interface_min_x_over_h": t_at,
                "stations_x_over_h": stations.tolist(),
                "nusselt_at_stations": np.interp(stations * STEP, x, nu_x).tolist(),
                "interface_at_stations": np.interp(stations * STEP, x, ti).tolist(),
                "profile_y_over_h": y_over_h.tolist(), "profiles": profiles,
                "temperature_min": float(tn.min()), "temperature_max": float(tn.max()),
                "last_change": history[-1].get("relative_change") if history else None, "history": history[-80:],
                "curve": {"x_over_h": (x / STEP)[::max(1, cfg["nx"] // 600)].tolist(),
                          "nusselt": nu_x[::max(1, cfg["nx"] // 600)].tolist(),
                          "interface": ti[::max(1, cfg["nx"] // 600)].tolist()}})
    row["against_tables"] = compare(row)
    if log is not None:
        log(f"cb heat n={n} Re={re:g} {label}: mean Nu {row['nusselt_mean']:.4f} peak {nu_max:.3f} at x/h {nu_at:.2f} "
            f"interface min {t_min_value:.3f} {stopped} t={now:.0f} {row['ms_per_step']:.1f} ms/step cg {cg}")
    return row


def _class(relative: float) -> str:
    return "below 1 %" if abs(relative) < 0.01 else "1 to 5 %" if abs(relative) <= 0.05 else "above 5 %"


def compare(row: dict) -> dict:
    """Differences to the tables of Ramsak (2015) at Re 800 (empty for other Reynolds numbers and ratios)."""
    if row["re"] != 800.0 or not DATA.exists():
        return {}
    data = json.loads(DATA.read_text())
    ks = data["table3_mean_nusselt"]["k"]
    out = {}
    if row["ratio"] is None:
        ref = data["table3_mean_nusselt"]["non_conjugate"]
        out["nusselt_mean"] = {"published": ref, "relative": row["nusselt_mean"] / ref - 1.0}
        ref = data["table4_extremes"]["non_conjugate_nusselt_max"]
        out["nusselt_max"] = {"published": ref, "relative": row["nusselt_max"] / ref - 1.0,
                              "published_x_over_h": data["table4_extremes"]["non_conjugate_nusselt_max_x_over_h"]}
    elif row["ratio"] in ks:
        c = ks.index(row["ratio"])
        ref = data["table3_mean_nusselt"]["benchmark"][c]
        out["nusselt_mean"] = {"published": ref, "relative": row["nusselt_mean"] / ref - 1.0}
        ext = data["table4_extremes"]
        out["nusselt_max"] = {"published": ext["nusselt_max"][c], "relative": row["nusselt_max"] / ext["nusselt_max"][c] - 1.0,
                              "published_x_over_h": ext["nusselt_max_x_over_h"][c]}
        out["interface_min"] = {"published": ext["theta_min"][c], "difference": row["interface_min"] - ext["theta_min"][c],
                                "published_x_over_h": ext["theta_min_x_over_h"][c]}
        by = dict(zip(row["stations_x_over_h"], zip(row["nusselt_at_stations"], row["interface_at_stations"])))
        t5 = [(r[0], by[r[0]][1] - r[1 + c]) for r in data["table5_interface_temperature"]["rows"]]
        t6 = [(r[0], by[r[0]][0] / r[1 + c] - 1.0) for r in data["table6_local_nusselt"]["rows"]]
        out["interface_temperature"] = {"largest_difference": max(abs(v) for _, v in t5), "at_x_over_h": max(t5, key=lambda p: abs(p[1]))[0]}
        out["local_nusselt"] = {"largest_relative": max(abs(v) for _, v in t6), "at_x_over_h": max(t6, key=lambda p: abs(p[1]))[0]}
        for key, table in (("x6h", "table7_profile_x6h"), ("x14h", "table8_profile_x14h"), ("x30h", "table9_profile_x30h")):
            ours = dict(zip(row["profile_y_over_h"], row["profiles"][key]))
            diff = [(r[0], ours[r[0]] - r[1 + c]) for r in data[table]["rows"]]
            out[f"profile_{key}"] = {"largest_difference": max(abs(v) for _, v in diff),
                                     "at_y_over_h": max(diff, key=lambda p: abs(p[1]))[0]}
    for key, v in out.items():
        size = abs(v.get("relative", v.get("largest_relative", v.get("difference", v.get("largest_difference", 0.0)))))
        v["class"] = _class(size)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CB: backward-facing step with a conducting slab")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("flow", "heat"), required=True)
    parser.add_argument("--grids", nargs="*", type=int, default=[32, 64])
    parser.add_argument("--re", type=float, default=800.0)
    parser.add_argument("--ratios", nargs="*", default=["1", "10", "100", "1000", "noncon"])
    parser.add_argument("--form", default="carried")
    parser.add_argument("--state-dir", type=Path, default=None, help="folder with the states of earlier jobs (fields/)")
    parser.add_argument("--budget-minutes", type=float, default=None)
    parser.add_argument("--quick", action="store_true", help="a short smoke run, not the benchmark")
    parser.add_argument("--name", default="cb")
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    log = lambda s: print(s, flush=True)
    report = {"case": "CB", "stage": args.stage, "quick": args.quick, "environment": heat_runs.environment(), "rows": []}
    options = {"t_max": 4.0, "t_min": 0.0} if args.quick else {}
    grids = [16] if args.quick else args.grids
    finite = True
    for n in grids:
        if args.stage == "flow":
            row = run_flow(n, args.re, budget_minutes=args.budget_minutes, out_dir=args.out_dir,
                           state_dir=args.state_dir, log=log, **options)
            row["judged"] = judge_flow(row) if args.re == 800.0 else {}
            print(f"cb_verdict flow n={n} Re={args.re:g}: {row['stopped']} " +
                  " ".join(f"{k} {v['value']} ({v['class']})" for k, v in row["judged"].items()), flush=True)
            report["rows"].append(row)
            finite = finite and row["finite"]
            heat_runs.write_report(args.out_dir, args.name, report)
        else:
            for label in (args.ratios[:1] if args.quick else args.ratios):
                ratio = None if label == "noncon" else float(label)
                row = run_heat(n, ratio, args.re, args.form, budget_minutes=args.budget_minutes, out_dir=args.out_dir,
                               state_dir=args.state_dir if args.state_dir is not None else args.out_dir, log=log, **options)
                print(f"cb_verdict heat n={n} {label}: {row['stopped']} " +
                      " ".join(f"{k} {v['class']}" for k, v in row["against_tables"].items()), flush=True)
                report["rows"].append(row)
                finite = finite and row["finite"]
                heat_runs.write_report(args.out_dir, args.name, report)
    return int(not finite)


if __name__ == "__main__":
    raise SystemExit(main())
