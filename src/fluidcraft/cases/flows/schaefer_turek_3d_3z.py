"""The cylinder in a 3D channel with a time-dependent inflow, case 3D-3Z of Schaefer & Turek (1996).

Geometry, fluid, grids, immersion, forces and the Delta P evaluations are those of
:mod:`fluidcraft.cases.flows.schaefer_turek_3d_1z` (3D-1Z). The inflow is U(0, y, z, t) = 16 Um y z (H - y)(H - z) / H^4
sin(pi t / 8) with Um = 2.25, the flow starts from rest and runs for 0 <= t <= 8 s, so the Reynolds
number of the mean inflow velocity rises from 0 to 100 and falls back to 0. Coefficients use the
largest mean velocity, Ubar = 4 Um / 9 = 1: c_D = 2 F_x / (rho Ubar^2 D H), c_L likewise.

The inflow uses the optional time factor of the bounded step
(``make_bounded_immersed_step(..., inflow_factor=g)``, :mod:`fluidcraft.ref.boundary`). The outlet is the
convective condition with the constant speed ``Ubar`` (the step has no time-dependent speed).
Time step: ``min(SIGMA_MAX h^2 / nu, CFL h / Um)`` with the peak Um, fixed for the whole run.

Reported: c_Dmax, c_Lmax, c_Lmin with their times (a parabola through the three samples around
each extreme), Delta P at the last step, the whole histories, and, if a reference file is given
(``ref=``; the benchmark page's ``BenchValues.txt``: time, c_D, c_L, z force, every 0.005 s), the
relative L2 difference of c_D(t) and c_L(t) over 0 to 8 s on the reference's times (:func:`compare`).

Published values: FeatFlow L4
c_Dmax 3.2978, c_Lmax 0.0028, c_Lmin -0.010999; OpenFOAM L4 3.3038, 0.0012, -0.0112; CFX L4 3.3084,
0.0028, -0.0113; intervals of 1996: c_Dmax 3.20 to 3.30, c_Lmax 0.002 to 0.004, Delta P(8 s) -0.11 to -0.09.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import ops
from fluidcraft.ref.bdim import measure, wall_offset_cells
from fluidcraft.ref.boundary import Side, make_bounded_immersed_step, make_fill, net_outflux, poisson_weights
from fluidcraft.ref.poisson import dead_cells, make_preconditioner
from fluidcraft.cases.flows import schaefer_turek_2d, schaefer_turek_3d_1z
from fluidcraft.cases.common import convection_scheme as _conv

UM = 2.25
UBAR = 4.0 * UM / 9.0
T_END = 8.0
PLANES_AT = 4.0              # the planes of the picture are saved at the peak of the inflow
REFERENCE = {
    "featflow_l4": {"c_d_max": 3.2978, "c_l_max": 0.0028, "c_l_min": -0.010999},
    "openfoam_l4": {"c_d_max": 3.3038, "c_l_max": 0.0012, "c_l_min": -0.0112},
    "cfx_l4": {"c_d_max": 3.3084, "c_l_max": 0.0028, "c_l_min": -0.0113},
    "intervals_1996": {"c_d_max": (3.20, 3.30), "c_l_max": (0.002, 0.004), "delta_p_end": (-0.11, -0.09)},
}


def inflow_factor(t):
    return jnp.sin(jnp.pi * t / 8.0)


def boundary_conditions(h: float):
    wall = (Side("wall"), Side("wall"))
    return ((Side("inflow", schaefer_turek_3d_1z.inflow_profile(h, UM)), Side("outflow", speed=UBAR)), wall, wall)


def fixed_dt(h: float) -> tuple[float, int]:
    limit = min(schaefer_turek_3d_1z.SIGMA_MAX * h * h / schaefer_turek_3d_1z.NU, schaefer_turek_3d_1z.CFL * h / UM)
    per_unit = int(math.ceil(1.0 / limit - 1e-9))
    return 1.0 / per_unit, per_unit


def extreme(t, y, kind: str) -> dict:
    """The largest (``max``) or smallest value of a history, refined by a parabola through three samples."""
    t, y = np.asarray(t), np.asarray(y)
    i = int(np.argmax(y) if kind == "max" else np.argmin(y))
    i = min(max(i, 1), len(y) - 2)
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    denom = y0 - 2.0 * y1 + y2
    shift = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
    shift = float(np.clip(shift, -1.0, 1.0))
    value = y1 - 0.25 * (y0 - y2) * shift
    return {"value": float(value), "t": float(t[i] + shift * (t[i + 1] - t[i])), "sample": float(y[i])}


def load_reference(path) -> np.ndarray:
    """The reference histories of ``path`` as rows (time, c_D, c_L, z force). Lines that are not four
    numbers (the header line of the benchmark page's file) are skipped."""
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            continue
    return np.asarray(rows, dtype=float).reshape(-1, 4)


def trapezoid(y, x) -> float:
    y, x = np.asarray(y), np.asarray(x)
    return float(0.5 * np.sum((y[1:] + y[:-1]) * np.diff(x)))


def compare(t, cd, cl, path) -> dict:
    """Relative L2 difference to the reference histories of ``path`` on the reference's own times:
    from its first time after zero (the reference jumps there, the flow starts impulsively) to its last
    time inside the run and not after ``T_END``; the run is interpolated linearly to those times and
    the integrals are trapezoid sums."""
    ref = load_reference(path)
    t, cd, cl = np.asarray(t), np.asarray(cd), np.asarray(cl)
    sel = (ref[:, 0] > 0.0) & (ref[:, 0] >= t[0]) & (ref[:, 0] <= min(t[-1], T_END))
    tr = ref[sel, 0]
    out = {"file": str(path), "rows": int(len(ref)), "t_range": [float(tr[0]), float(tr[-1])],
           "samples_compared": int(sel.sum())}
    for name, y, col in (("c_d", cd, 1), ("c_l", cl, 2)):
        r = ref[sel, col]
        diff = np.interp(tr, t, y) - r
        worst = int(np.argmax(np.abs(diff)))
        out[name] = {"l2_relative": float(np.sqrt(trapezoid(diff ** 2, tr) / trapezoid(r ** 2, tr))),
                     "max_abs_difference": float(np.abs(diff[worst])), "max_abs_difference_t": float(tr[worst]),
                     "reference_max": float(ref[:, col].max()), "reference_min": float(ref[:, col].min()),
                     "reference_extremes": {"max": extreme(ref[:, 0], ref[:, col], "max"),
                                            "min": extreme(ref[:, 0], ref[:, col], "min")}}
    return out


def save_state(path, grid, u, phi, t: float, steps: int, series: dict) -> None:
    np.savez(path, u0=np.asarray(u[0]), u1=np.asarray(u[1]), u2=np.asarray(u[2]), phi=np.asarray(phi),
             h=grid.h, ghost=np.asarray(grid.ghost), shape=np.asarray(grid.shape), t=t, steps=steps,
             **{f"series_{k}": np.asarray(v) for k, v in series.items()})


def load_state(path, grid):
    data = np.load(path)
    if tuple(int(v) for v in data["shape"]) != grid.shape or abs(float(data["h"]) - grid.h) > 1e-15:
        raise ValueError("the saved state belongs to another grid")
    u = tuple(jnp.asarray(data[f"u{d}"]) for d in range(3))
    series = {k[len("series_"):]: data[k].tolist() for k in data.files if k.startswith("series_")}
    return u, jnp.asarray(data["phi"]), float(data["t"]), int(data["steps"]), series


def simulate(n: int, wall_shift: bool = False, t_end: float = T_END, eps_cells: float = schaefer_turek_3d_1z.EPS_CELLS,
             tol: float = 1e-10, init_from=None, save_to=None, planes_to=None, reference=None,
             budget: float | None = None, log=None) -> dict:
    """March 3D-3Z on grid ``n`` from rest to ``t_end`` (8 s) or until the wall-clock ``budget`` (seconds)."""
    clock0 = time.perf_counter()
    grid = schaefer_turek_3d_1z.make_grid(n)
    h = grid.h
    bc = boundary_conditions(h)
    dt, per_unit = fixed_dt(h)
    sigma = schaefer_turek_3d_1z.NU * dt / h ** 2
    imm = measure(grid, schaefer_turek_3d_1z.cylinder_sdf, schaefer_turek_3d_1z.at_rest, eps_cells, sigma if wall_shift else None)
    names = ("t", "c_d", "c_l", "c_z") + tuple(f"delta_p_{k}" for k in schaefer_turek_3d_1z.PROBES)
    if init_from is None:
        u = tuple(jnp.zeros(grid.shape) for _ in range(3))
        phi, t, steps0 = jnp.zeros(grid.shape), 0.0, 0
        series = {k: [] for k in names}
    else:
        u, phi, t, steps0, series = load_state(init_from, grid)
    prepare, impulse, block = schaefer_turek_3d_1z.make_force(grid)
    probe = schaefer_turek_3d_1z.probes(grid)
    step = make_bounded_immersed_step(grid, schaefer_turek_3d_1z.NU, dt, bc, tol=tol, inflow_factor=inflow_factor)
    fill = make_fill(grid, bc)
    scale = 2.0 / (schaefer_turek_3d_1z.RHO * UBAR ** 2 * schaefer_turek_3d_1z.DIAMETER * schaefer_turek_3d_1z.H)

    def segment(u, phi, imm, t0):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)
        weights = prepare(mu)

        def body(carry, k):
            u, phi, _ = carry
            u_new, phi, st = step(u, phi, imm, precond, t0 + k * dt)
            q = 0.5 * impulse(weights, st["f1"], st["mixed1"], st["phi1"]) \
                + impulse(weights, st["w"], st["mixed2"], st["phi2"])
            p = (0.5 * st["phi1"] + st["phi2"]) / dt
            mid = tuple(0.5 * (a + b) for a, b in zip(u, u_new))
            dp = jnp.stack([schaefer_turek_2d._evaluate(probe[m][0], p, mid) - schaefer_turek_2d._evaluate(probe[m][1], p, mid)
                            for m in schaefer_turek_3d_1z.PROBES])
            return (u_new, phi, p), {"force": -schaefer_turek_3d_1z.RHO * q / dt, "dp": dp, "iterations": st["iterations"]}

        (u, phi, p), hist = jax.lax.scan(body, (u, phi, jnp.zeros_like(phi)), jnp.arange(per_unit, dtype=jnp.float64))
        return u, phi, p, hist

    start = time.perf_counter()
    run = jax.jit(segment).lower(u, phi, imm, jnp.asarray(0.0)).compile()
    compile_seconds = time.perf_counter() - start

    seconds, steps, iters, units, stopped, p = 0.0, 0, [], [], "t_end", None
    while t < t_end - 1e-9:
        a = time.perf_counter()
        u, phi, p, hist = jax.block_until_ready(run(u, phi, imm, jnp.asarray(t)))
        unit_seconds = time.perf_counter() - a
        seconds += unit_seconds
        f = np.asarray(hist["force"]) * scale
        d = np.asarray(hist["dp"])
        series["t"].extend((t + dt * (np.arange(per_unit) + 0.5)).tolist())       # forces belong to mid-step
        for col, key in enumerate(("c_d", "c_l", "c_z")):
            series[key].extend(f[:, col].tolist())
        for col, key in enumerate(schaefer_turek_3d_1z.PROBES):
            series[f"delta_p_{key}"].extend(d[:, col].tolist())
        it = np.asarray(hist["iterations"])
        iters.append(it)
        t += 1.0
        steps += per_unit
        units.append({"t": t, "c_d": float(f[-1, 0]), "c_l": float(f[-1, 1]), "seconds": unit_seconds,
                      "cg_mean": float(it.mean())})
        if log is not None:
            log(f"3z n={n} shift={int(wall_shift)} t={t:.0f} c_d={f[-1, 0]:.5f} c_l={f[-1, 1]:.6f} "
                f"{unit_seconds:.1f}s/unit cg={it.mean():.2f}")
        if not np.all(np.isfinite(f)):
            stopped = "not finite"
            break
        if planes_to is not None and abs(t - PLANES_AT) < 1e-9:
            schaefer_turek_3d_1z.save_planes(planes_to, grid, u, p, t)
        if budget is not None and t < t_end - 1e-9 and time.perf_counter() - clock0 + 1.5 * unit_seconds > budget:
            stopped = "budget"
            break

    tt, cd, cl = (np.asarray(series[k]) for k in ("t", "c_d", "c_l"))
    dp_scored = np.asarray(series[f"delta_p_{schaefer_turek_3d_1z.SCORED_DELTA_P}"])
    mu = poisson_weights(imm, grid)
    live = np.asarray(jnp.logical_not(dead_cells(mu)))
    div = np.asarray(ops.divergence(u, h))[live]
    its = np.concatenate(iters, axis=0) if iters else np.zeros((0, 2))
    stored, cells = int(np.prod(grid.shape)), int(np.prod(grid.cells))
    finite = bool(np.all(np.isfinite(cd)) and np.all(np.isfinite(cl)))
    done = t >= t_end - 1e-9
    stride = max(1, len(tt) // 4000)
    out = {
        "case": "3D-3Z", "n": n, "d_over_h": schaefer_turek_3d_1z.DIAMETER / h, "h": h, "wall_shift": wall_shift, "eps_cells": eps_cells,
        "tol": tol, "stored": list(grid.shape), "cells": list(grid.cells), "cell_count": cells, "stored_count": stored,
        "length": grid.lengths[0], "um": UM, "ubar": UBAR, "outflow_speed": UBAR,
        "dt": dt, "steps_per_second": per_unit, "sigma": sigma, "cfl_um": dt * UM / h,
        "wall_shift_cells": wall_offset_cells(sigma, eps_cells) if wall_shift else None,
        "t_end": t, "steps": steps, "steps_before": steps0, "stopped": stopped, "complete": done,
        "init_from": None if init_from is None else str(init_from),
        "seconds": seconds, "compile_seconds": compile_seconds,
        "ms_per_step": 1e3 * seconds / max(steps, 1),
        "ns_per_stored_cell_step": 1e9 * seconds / max(steps * stored, 1),
        "cg_iterations_per_solve_mean": float(its.mean()) if its.size else None,
        "cg_iterations_per_solve_max": int(its.max()) if its.size else None,
        "max_div": float(np.max(np.abs(div))) * h / UM, "net_outflux": float(net_outflux(u, grid)) / (UBAR * schaefer_turek_3d_1z.H ** 2),
        "finite": finite, "units": units, "reference": REFERENCE,
        "history": {k: np.asarray(series[k])[::stride].tolist() for k in ("t", "c_d", "c_l", f"delta_p_{schaefer_turek_3d_1z.SCORED_DELTA_P}")},
    }
    if finite and done:
        out.update({
            "c_d_max": extreme(tt, cd, "max"), "c_l_max": extreme(tt, cl, "max"), "c_l_min": extreme(tt, cl, "min"),
            "delta_p_end": float(dp_scored[-1]), "delta_p_end_t": float(tt[-1]),
            "delta_p_end_variants": {k: float(series[f"delta_p_{k}"][-1]) for k in schaefer_turek_3d_1z.PROBES},
            "c_z_max_abs": float(np.max(np.abs(np.asarray(series["c_z"])))),
        })
        ref = REFERENCE["featflow_l4"]
        out["deviation_percent"] = {k: 100.0 * (out[k]["value"] / ref[k] - 1.0) for k in ("c_d_max", "c_l_max", "c_l_min")}
        lo, hi = REFERENCE["intervals_1996"]["c_d_max"]
        out["c_d_max_in_interval_1996"] = bool(lo <= out["c_d_max"]["value"] <= hi)
        if reference is not None and Path(reference).exists():
            out["reference_curves"] = compare(tt, cd, cl, reference)
        elif reference is not None:
            out["reference_curves"] = {"file": str(reference), "missing": True}
    if save_to is not None:
        save_state(save_to, grid, u, phi, t, steps0 + steps, series)
        out["saved_to"] = str(save_to)
        np.savez_compressed(str(save_to).replace("_state.npz", "_series.npz"),
                            **{k: np.asarray(v) for k, v in series.items()})
    if planes_to is not None:
        out["planes"] = str(planes_to)
    return out


def run_name(opts: dict) -> str:
    return f"xc3_n{opts['n']}_{'shift' if opts.get('wall_shift') else 'bdim'}"


def run(quick: bool = False) -> dict:
    """3D-3Z on D / h = 20, standard BDIM (quick: n = 20 for one second)."""
    sim = simulate(20, t_end=1.0) if quick else simulate(82)
    sim.pop("history")
    checks = {"finite": sim["finite"], "divergence": sim["max_div"] < 1e-6}
    return {"case": "schaefer_turek_3d_3z.run", "impl": "ref", "quick": quick, "reference": REFERENCE, "rows": [sim],
            "checks": checks, "passed": all(checks.values())}


CASES = {"run": run}


def _parse_run(spec: str) -> dict:
    """``key=value,...`` with keys n, shift, t, eps, tol, init (state file), ref (reference file), budget (minutes), part."""
    names = {"n": ("n", int), "shift": ("wall_shift", lambda v: v in ("1", "true", "True")), "t": ("t_end", float),
             "eps": ("eps_cells", float), "tol": ("tol", float), "init": ("init_from", str),
             "ref": ("reference", str), "budget": ("budget", lambda v: 60.0 * float(v)), "part": ("part", str)}
    out = {}
    for item in spec.split(","):
        key, value = item.split("=", 1)
        name, conv = names[key]
        out[name] = conv(value)
    return out


@_conv.entry
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="schaefer_turek_3d_3z (3D-3Z) runs for the job scripts")
    parser.add_argument("runs", nargs="+", help="key=value,... (see _parse_run)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for spec in args.runs:
        opts = _parse_run(spec)
        part = opts.pop("part", None)
        name = run_name(opts) + (f"_{part}" if part else "")
        sim = simulate(log=lambda s: print(s, flush=True), save_to=args.out_dir / f"{name}_state.npz",
                       planes_to=args.out_dir / f"{name}_planes.npz", **opts)
        sim["spec"] = spec
        _conv.stamp(sim)
        sim["environment"] = {"jax": jax.__version__, "backend": jax.default_backend(),
                              "devices": [str(d) for d in jax.devices()], "host": platform.node()}
        (args.out_dir / f"{name}.json").write_text(json.dumps(sim, indent=1) + "\n", encoding="utf-8")
        line = f"{name}: stopped={sim['stopped']} t={sim['t_end']:g} steps={sim['steps']} {sim['ms_per_step']:.1f} ms/step"
        if "c_d_max" in sim:
            line += (f" c_d_max={sim['c_d_max']['value']:.5f} (t={sim['c_d_max']['t']:.3f})"
                     f" c_l_max={sim['c_l_max']['value']:.6f} c_l_min={sim['c_l_min']['value']:.6f}"
                     f" dp_end={sim['delta_p_end']:.5f}")
        print(line, flush=True)
        status |= int(not sim["finite"])
    return status


if __name__ == "__main__":
    raise SystemExit(main())
