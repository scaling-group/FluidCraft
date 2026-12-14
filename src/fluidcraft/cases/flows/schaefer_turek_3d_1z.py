"""The cylinder in a 3D channel of Schaefer & Turek (1996), case 3D-1Z (Re 20, steady).

Definition: channel 2.5 x H x H
with H = 0.41 and four no-slip side walls; a cylinder of diameter D = 0.1 along z from wall to
wall, its axis at (x, y) = (0.5, 0.2); nu = 1e-3, rho = 1; inflow
U(0, y, z) = 16 Um y z (H - y)(H - z) / H^4 with Um = 0.45, so Ubar = 4 Um / 9 = 0.2 and
Re = Ubar D / nu = 20. Quantities: c_D = 2 F_x / (rho Ubar^2 D H), c_L = 2 F_y / (rho Ubar^2 D H)
and Delta P = p(0.45, 0.20, 0.205) - p(0.55, 0.20, 0.205).

Set-up, all of it the reference layer's bounded step (:func:`fluidcraft.ref.boundary.make_bounded_immersed_step`,
as sphere_3d): the walls and the inflow are boundary conditions of the grid, the outlet is the
convective condition (speed Ubar) with the exact flux balance, the cylinder is immersed with BDIM
(``fluidcraft.ref.bdim.mix``, half band ``EPS_CELLS``); ``wall_shift`` measures it with the
sigma-dependent shift of the signed distance. The inflow value on each face is the mean of the
profile over that face (centre value minus h^2 / 12 in each parabola), so the discrete volume
flux is Ubar H^2 exactly. The run starts from the inflow profile everywhere.

Grids (``n`` cells across H, h = H / n; the walls are grid planes): n = 82, 164 give D / h = 20,
40 with 500 n / 82 cells along the channel; n = 124 (D / h = 30.2) has 756 cells, a channel
2.4997 long, and the cylinder axis off the grid lines. Ghost layers pad the stored sizes to
512 x 96 x 96, 768 x 128 x 128 and 1024 x 192 x 192 so that the multigrid halves them.

Forces: the momentum exchange of :mod:`fluidcraft.cases.flows.schaefer_turek_2d` and :mod:`fluidcraft.cases.flows.sphere_3d` over the
flux-carrying faces and the cells within ``OWN_MARGIN`` of the surface (Q = Q_1 / 2 + Q_2 of the
two Heun stages, labelled at the middle of the step); for the final state :func:`b22.cv_force`
gives the momentum balance on a box around the cylinder that spans the channel in z (its z
sides are the walls, where it integrates the wall shear), as an independent check.

Delta P: the four evaluations of :mod:`fluidcraft.cases.flows.schaefer_turek_2d` on the step potential
(phi_1 / 2 + phi_2) / dt: ``bilinear``, ``q234``, ``q456`` and ``neumann`` (the scored one).

Steady state: the run goes on in units of one second until, at three consecutive unit ends after
``t_min``, the change over the last second is below ``STEADY`` (relative, per second) for c_D,
c_L and Delta P, or until ``t_max``. A run stops early at a unit end when the wall-clock
``budget`` is used up; it always saves its state (velocity, potential, time), from which the same
grid continues bit for bit (``init``) and a finer grid starts by trilinear interpolation of each
velocity component from its own face positions (:func:`b22.interpolate_state`; the first
projection makes the field divergence-free; the time restarts at zero).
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
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells, make_preconditioner
from fluidcraft.cases.flows import schaefer_turek_2d, sphere_3d
from fluidcraft.cases.common import convection_scheme as convection_option

H = 0.41
LENGTH = 2.5
DIAMETER = 0.1
CENTRE = (0.5, 0.2)
NU = 1e-3
RHO = 1.0
UM = 0.45
UBAR = 4.0 * UM / 9.0
FRONT, REAR = (0.45, 0.20, 0.205), (0.55, 0.20, 0.205)
FRONT_NORMAL, REAR_NORMAL = (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)      # into the fluid
OWN_MARGIN = 0.05            # faces and cells within this distance of the cylinder belong to it
SIGMA_MAX = 0.125            # explicit diffusion: Heun is stable to sigma = 1/6 in 3D
CFL = 0.25                   # dt <= CFL h / Um
EPS_CELLS = 1.0
PROBES = schaefer_turek_2d.PROBES
SCORED_DELTA_P = "neumann"
# n (cells across H): cells along the channel, ghost layers along and across
GRIDS = {20: (122, 3, 6), 40: (244, 6, 4), 82: (500, 6, 7), 124: (756, 6, 2), 164: (1000, 12, 14)}
STEADY = {"c_d": 1e-4, "c_l": 1e-3, "delta_p": 1e-4}     # relative change per second
T_MIN, T_MAX = 10.0, 40.0
CV_BOX = ((-0.15, 0.20), (-0.10, 0.10))                   # around the axis: x and y extents
REFERENCE = {
    "c_d": 6.1853267, "c_l": 9.4009839e-3, "delta_p": 0.170826996,       # John (2002), section 5
    "intervals_1996": {"c_d": (6.05, 6.25), "c_l": (0.008, 0.010), "delta_p": (0.165, 0.175)},
}


# --------------------------------------------------------------------------- geometry

def make_grid(n: int) -> Grid:
    """``n`` cells across the channel height (a key of ``GRIDS``); stored sizes that halve cleanly."""
    nx, gx, g = GRIDS[n]
    return Grid.bounded((nx, n, n), H / n, ghost=(gx, g, g))


def cylinder_sdf(points):
    dx, dy = np.asarray(points[0]) - CENTRE[0], np.asarray(points[1]) - CENTRE[1]
    r = np.hypot(dx, dy)
    rs = np.where(r > 0.0, r, 1.0)
    return r - 0.5 * DIAMETER, (dx / rs, dy / rs, np.zeros_like(r))


def at_rest(points):
    return tuple(np.zeros_like(np.asarray(points[0])) for _ in points)


def inflow_profile(h: float, um: float = UM):
    """The biparabolic profile as face means: each parabola's mean over a cell of width ``h``."""
    c = h * h / 12.0

    def velocity(points):
        y, z = np.asarray(points[1]), np.asarray(points[2])
        ux = 16.0 * um * (y * (H - y) - c) * (z * (H - z) - c) / H ** 4
        return (ux, np.zeros_like(ux), np.zeros_like(ux))
    return velocity


def boundary_conditions(h: float):
    wall = (Side("wall"), Side("wall"))
    return ((Side("inflow", inflow_profile(h)), Side("outflow", speed=UBAR)), wall, wall)


def initial_velocity(grid: Grid):
    ux = inflow_profile(grid.h)(grid.faces(0))[0]
    return (jnp.asarray(ux), jnp.zeros(grid.shape), jnp.zeros(grid.shape))


# --------------------------------------------------------------------------- forces and pressure

def make_force(grid: Grid):
    """``(prepare(mu) -> weights, impulse(weights, f, mixed, phi), block)``: the momentum exchange.

    As :func:`fluidcraft.cases.flows.sphere_3d.make_force`, over the flux-carrying faces and the interior cells
    within ``OWN_MARGIN`` of the cylinder (it reaches both z walls, so the ghost layers are cut off).
    """
    own_f = [np.asarray(cylinder_sdf(grid.faces(d))[0] < OWN_MARGIN) & grid.face_mask(d) for d in range(3)]
    own_c = np.asarray(cylinder_sdf(grid.centres())[0] < OWN_MARGIN) & grid.cell_mask()
    block = sphere_3d._block(own_f + [own_c])
    vol = grid.h ** 3
    of = [jnp.asarray(m[block], dtype=jnp.float64) for m in own_f]
    oc = jnp.asarray(own_c[block], dtype=jnp.float64)

    def prepare(mu):
        out = []
        for j in range(3):
            dmu = (jnp.roll(mu[j], -1, axis=j) - mu[j]) / grid.h
            out.append(vol * oc * dmu[block])
        return tuple(out)

    def impulse(weights, f, mixed, phi):
        mix = [vol * ops.fixed_sum(of[j] * (mixed[j][block] - f[j][block])) for j in range(3)]
        prs = [ops.fixed_sum(weights[j] * phi[block]) for j in range(3)]
        return jnp.stack(mix) + jnp.stack(prs)

    return prepare, impulse, block


def probes(grid: Grid) -> dict:
    """``{name: (front, rear)}``: the evaluations of :func:`fluidcraft.cases.flows.schaefer_turek_2d.probes` at the 3D points."""
    def pressure_only(terms):
        return {"p": terms, "u": []}

    out = {"bilinear": (pressure_only(schaefer_turek_2d._interpolation(grid, FRONT)),
                        pressure_only(schaefer_turek_2d._interpolation(grid, REAR)))}
    for name, cells in (("q234", schaefer_turek_2d.PROBE_CELLS), ("q456", schaefer_turek_2d.FAR_CELLS)):
        out[name] = (pressure_only(schaefer_turek_2d._extrapolation(grid, FRONT, FRONT_NORMAL, cells)),
                     pressure_only(schaefer_turek_2d._extrapolation(grid, REAR, REAR_NORMAL, cells)))
    out["neumann"] = (schaefer_turek_2d._neumann(grid, FRONT, FRONT_NORMAL, nu=NU), schaefer_turek_2d._neumann(grid, REAR, REAR_NORMAL, nu=NU))
    return out


def cv_box(grid: Grid):
    """The momentum-balance box in face lines: ``CV_BOX`` around the axis, the whole channel in z."""
    n = lambda v: int(round(v / grid.h))          # noqa: E731
    return ((n(CENTRE[0] + CV_BOX[0][0]), n(CENTRE[0] + CV_BOX[0][1])),
            (n(CENTRE[1] + CV_BOX[1][0]), n(CENTRE[1] + CV_BOX[1][1])), (0, grid.cells[2]))


def fixed_dt(grid: Grid) -> tuple[float, int]:
    """``(dt, steps per second)``: ``min(SIGMA_MAX h^2 / nu, CFL h / Um)`` rounded down to divide 1 s."""
    limit = min(SIGMA_MAX * grid.h ** 2 / NU, CFL * grid.h / UM)
    per_unit = int(math.ceil(1.0 / limit - 1e-9))
    return 1.0 / per_unit, per_unit


# --------------------------------------------------------------------------- states and planes

def save_state(path, grid: Grid, u, phi, t: float, steps: int) -> None:
    np.savez(path, u0=np.asarray(u[0]), u1=np.asarray(u[1]), u2=np.asarray(u[2]), phi=np.asarray(phi),
             h=grid.h, ghost=np.asarray(grid.ghost), shape=np.asarray(grid.shape), t=t, steps=steps)


def load_state(path, grid: Grid):
    """``(u, phi, t, steps, interpolated)``: the same grid continues exactly, another one is interpolated."""
    data = np.load(path)
    same = tuple(int(v) for v in data["shape"]) == grid.shape and abs(float(data["h"]) - grid.h) < 1e-15 \
        and tuple(int(v) for v in data["ghost"]) == grid.ghost
    if same:
        u = tuple(jnp.asarray(data[f"u{d}"]) for d in range(3))
        return u, jnp.asarray(data["phi"]), float(data["t"]), int(data["steps"]), False
    u = tuple(jnp.asarray(a) for a in sphere_3d.interpolate_state(path, grid))
    return u, jnp.zeros(grid.shape), 0.0, 0, True


def state_hash(u) -> str:
    return sphere_3d.state_hash(u)


def _centred(u, d: int):
    """Component ``d`` averaged from its two faces to the cell centres."""
    a = np.asarray(u[d], dtype=np.float64)
    return 0.5 * (a + np.roll(a, -1, axis=d))


def _slice(arr, grid: Grid, axis: int, coord: float):
    """Cell-centred ``arr`` on the plane ``x_axis = coord``, linear between the two nearest layers; interior only."""
    xi = coord / grid.h + grid.ghost[axis] - 0.5
    i0 = int(math.floor(xi))
    w = xi - i0
    plane = (1.0 - w) * np.take(arr, i0, axis=axis) + w * np.take(arr, i0 + 1, axis=axis)
    keep = tuple(s for e, s in enumerate(grid.interior) if e != axis)
    return plane[keep].astype(np.float32)


def save_planes(path, grid: Grid, u, p, t: float) -> None:
    """The planes z = H / 2 (x-y) and y = y_axis (x-z) of the cell-centred velocity and the pressure."""
    c = [_centred(u, d) for d in range(3)]
    p = np.asarray(p, dtype=np.float64)
    out = {"h": grid.h, "cells": np.asarray(grid.cells), "t": t}
    for tag, axis, coord in (("xy", 2, 0.5 * H), ("xz", 1, CENTRE[1])):
        for name, arr in (("ux", c[0]), ("uy", c[1]), ("uz", c[2]), ("p", p)):
            out[f"{tag}_{name}"] = _slice(arr, grid, axis, coord)
    np.savez_compressed(path, **out)


# --------------------------------------------------------------------------- the run

def simulate(n: int, wall_shift: bool = False, t_max: float = T_MAX, t_min: float = T_MIN,
             eps_cells: float = EPS_CELLS, tol: float = 1e-10, init_from=None, save_to=None,
             planes_to=None, budget: float | None = None, log=None, convection: str | None = None) -> dict:
    """March 3D-1Z on grid ``n`` until steady, ``t_max`` or the wall-clock ``budget`` (seconds).

    ``convection`` names the scheme (:func:`fluidcraft.cases.common.convection_scheme.select`; ``None``: the default scheme,
    ``"central"``: the scheme of the runs recorded before QUICK became the default).

    Returns the histories (per step: c_D, c_L, c_z, the four Delta P) and the final diagnostics.
    """
    clock0 = time.perf_counter()
    convection = convection_option.name(convection)
    grid = make_grid(n)
    h = grid.h
    bc = boundary_conditions(h)
    fill = make_fill(grid, bc)
    dt, per_unit = fixed_dt(grid)
    sigma = NU * dt / h ** 2
    start = time.perf_counter()
    imm = measure(grid, cylinder_sdf, at_rest, eps_cells, sigma if wall_shift else None)
    measure_seconds = time.perf_counter() - start
    if init_from is None:
        u, phi, t0, steps0, interpolated = fill(initial_velocity(grid)), jnp.zeros(grid.shape), 0.0, 0, False
    else:
        u, phi, t0, steps0, interpolated = load_state(init_from, grid)
        u = fill(u)
    prepare, impulse, block = make_force(grid)
    probe = probes(grid)
    step = make_bounded_immersed_step(grid, NU, dt, bc, tol=tol, **convection_option.options(convection, grid))
    scale = 2.0 / (RHO * UBAR ** 2 * DIAMETER * H)

    def segment(u, phi, imm):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)
        weights = prepare(mu)

        def body(carry, _):
            u, phi, _ = carry
            u_new, phi, st = step(u, phi, imm, precond)
            q = 0.5 * impulse(weights, st["f1"], st["mixed1"], st["phi1"]) \
                + impulse(weights, st["w"], st["mixed2"], st["phi2"])
            p = (0.5 * st["phi1"] + st["phi2"]) / dt
            mid = tuple(0.5 * (a + b) for a, b in zip(u, u_new))       # the step potential's time
            dp = jnp.stack([schaefer_turek_2d._evaluate(probe[k][0], p, mid) - schaefer_turek_2d._evaluate(probe[k][1], p, mid)
                            for k in PROBES])
            return (u_new, phi, p), {"force": -RHO * q / dt, "dp": dp, "iterations": st["iterations"]}

        (u, phi, p), hist = jax.lax.scan(body, (u, phi, jnp.zeros_like(phi)), None, length=per_unit)
        return u, phi, p, hist

    start = time.perf_counter()
    run = jax.jit(segment).lower(u, phi, imm).compile()
    compile_seconds = time.perf_counter() - start

    ts, forces, dps, iters, units = [], [], [], [], []
    seconds, steps, t = 0.0, 0, t0
    p = None
    met, steady_at, stopped = 0, None, "t_max"
    prev = None
    while t < t_max - 1e-9:
        a = time.perf_counter()
        u, phi, p, hist = jax.block_until_ready(run(u, phi, imm))
        unit_seconds = time.perf_counter() - a
        seconds += unit_seconds
        f = np.asarray(hist["force"]) * scale
        d = np.asarray(hist["dp"])
        ts.extend((t + dt * (np.arange(per_unit) + 0.5)).tolist())       # forces belong to mid-step
        forces.append(f)
        dps.append(d)
        iters.append(np.asarray(hist["iterations"]))
        t += 1.0
        steps += per_unit
        now = {"c_d": float(f[-1, 0]), "c_l": float(f[-1, 1]), "delta_p": float(d[-1, PROBES.index(SCORED_DELTA_P)])}
        row = {"t": t, **now, "seconds": unit_seconds, "cg_mean": float(iters[-1].mean())}
        if not np.all(np.isfinite(f)):
            stopped = "not finite"
            units.append(row)
            break
        if prev is not None:
            rate = {k: abs(now[k] - prev[k]) / max(abs(now[k]), 1e-300) for k in STEADY}
            row["relative_change_per_second"] = rate
            ok = all(rate[k] < STEADY[k] for k in STEADY)
            met = met + 1 if ok else 0
            if met == 0:
                steady_at = None
            elif met >= 3 and steady_at is None:
                steady_at = t
        prev = now
        units.append(row)
        if log is not None:
            log(f"n={n} shift={int(wall_shift)} t={t:.0f} c_d={now['c_d']:.6f} c_l={now['c_l']:.6f} "
                f"dp={now['delta_p']:.6f} {unit_seconds:.1f}s/unit cg={row['cg_mean']:.2f}")
        if steady_at is not None and t >= t_min - 1e-9:
            stopped = "steady"
            break
        if budget is not None and time.perf_counter() - clock0 + 1.5 * unit_seconds > budget:
            stopped = "budget"
            break

    coeff = np.concatenate(forces, axis=0)
    dp = np.concatenate(dps, axis=0)
    it = np.concatenate(iters, axis=0)
    mu = poisson_weights(imm, grid)
    live = np.asarray(jnp.logical_not(dead_cells(mu)))
    div = np.asarray(ops.divergence(u, h))[live]
    box = cv_box(grid)
    cv = sphere_3d.cv_force(u, p, grid, NU, box) * scale
    stored, cells = int(np.prod(grid.shape)), int(np.prod(grid.cells))
    out = {
        "case": "3D-1Z", "convection_default": convection_option.name(),
        "n": n, "d_over_h": DIAMETER / h, "h": h, "wall_shift": wall_shift,
        "eps_cells": eps_cells, "tol": tol, "stored": list(grid.shape), "cells": list(grid.cells),
        "ghost": list(grid.ghost), "cell_count": cells, "stored_count": stored,
        "length": grid.lengths[0], "axis_on_grid_line": [abs(c / h - round(c / h)) < 1e-9 for c in CENTRE],
        "dt": dt, "steps_per_second": per_unit, "sigma": sigma, "cfl_um": dt * UM / h,
        "wall_shift_cells": wall_offset_cells(sigma, eps_cells) if wall_shift else None,
        "t_start": t0, "t_end": t, "steps": steps, "steps_before": steps0, "interpolated_start": interpolated,
        "init_from": None if init_from is None else str(init_from),
        "stopped": stopped, "steady_at": steady_at, "steady_thresholds": STEADY, "t_min": t_min, "t_max": t_max,
        "seconds": seconds, "compile_seconds": compile_seconds, "measure_seconds": measure_seconds,
        "ms_per_step": 1e3 * seconds / max(steps, 1),
        "ns_per_cell_step": 1e9 * seconds / max(steps * cells, 1),
        "ns_per_stored_cell_step": 1e9 * seconds / max(steps * stored, 1),
        "cg_iterations_per_solve_mean": float(it.mean()), "cg_iterations_per_solve_max": int(it.max()),
        "force_block": [[s.start, s.stop] for s in block],
        "c_d": float(coeff[-1, 0]), "c_l": float(coeff[-1, 1]), "c_z": float(coeff[-1, 2]),
        "delta_p": float(dp[-1, PROBES.index(SCORED_DELTA_P)]),
        "delta_p_variants": {name: float(dp[-1, k]) for k, name in enumerate(PROBES)},
        "cv_box": [list(b) for b in box], "cv_coefficients": cv.tolist(),
        "max_div": float(np.max(np.abs(div))) * h / UM,
        "net_outflux": float(net_outflux(u, grid)) / (UBAR * H * H),
        "finite": bool(np.all(np.isfinite(coeff)) and np.all(np.isfinite(dp))),
        "state_sha256": state_hash(u), "units": units, "reference": REFERENCE,
        "series": {"t": ts, "c_d": coeff[:, 0].tolist(), "c_l": coeff[:, 1].tolist(), "c_z": coeff[:, 2].tolist(),
                   **{f"delta_p_{name}": dp[:, k].tolist() for k, name in enumerate(PROBES)}},
    }
    out["deviation_percent"] = {k: 100.0 * (out[k] / REFERENCE[k] - 1.0) for k in ("c_d", "c_l", "delta_p")}
    out["in_interval_1996"] = {k: bool(lo <= out[k] <= hi) for k, (lo, hi) in REFERENCE["intervals_1996"].items()}
    if save_to is not None:
        save_state(save_to, grid, u, phi, t, steps0 + steps)
        out["saved_to"] = str(save_to)
    if planes_to is not None:
        save_planes(planes_to, grid, u, p, t)
        out["planes"] = str(planes_to)
    return out


def run_name(opts: dict) -> str:
    name = f"xc1_n{opts['n']}_{'shift' if opts.get('wall_shift') else 'bdim'}"
    if opts.get("eps_cells", EPS_CELLS) != EPS_CELLS:
        name += f"_eps{opts['eps_cells']:g}"
    if "tol" in opts:
        name += f"_tol{opts['tol']:g}"
    return name + convection_option.suffix(opts.get("convection"))


def run(quick: bool = False) -> dict:
    """3D-1Z on D / h = 20 with standard BDIM and with the wall shift (quick: n = 20 for one second)."""
    rows = []
    for shift in (False, True):
        sim = simulate(20, shift, t_max=1.0, t_min=0.0) if quick else simulate(82, shift)
        sim.pop("series")
        rows.append(sim)
    checks = {"finite": all(r["finite"] for r in rows), "divergence": all(r["max_div"] < 1e-6 for r in rows)}
    return {"case": "schaefer_turek_3d_1z.run", "impl": "ref", "quick": quick, "reference": REFERENCE, "rows": rows,
            "checks": checks, "passed": all(checks.values())}


CASES = {"run": run}


def _parse_run(spec: str) -> dict:
    """``key=value,...`` with keys n, shift, tmax, tmin, eps, tol, init (state file), budget (minutes), part, conv."""
    names = {"n": ("n", int), "shift": ("wall_shift", lambda v: v in ("1", "true", "True")),
             "tmax": ("t_max", float), "tmin": ("t_min", float), "eps": ("eps_cells", float),
             "tol": ("tol", float), "init": ("init_from", str), "budget": ("budget", lambda v: 60.0 * float(v)),
             "part": ("part", str), "conv": ("convection", str)}
    out = {}
    for item in spec.split(","):
        key, value = item.split("=", 1)
        name, conv = names[key]
        out[name] = conv(value)
    return out


@convection_option.entry
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="schaefer_turek_3d_1z (3D-1Z) runs for the job scripts")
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
        sim["environment"] = {"jax": jax.__version__, "backend": jax.default_backend(),
                              "devices": [str(d) for d in jax.devices()], "host": platform.node()}
        (args.out_dir / f"{name}.json").write_text(json.dumps(sim, indent=1) + "\n", encoding="utf-8")
        print(f"{name}: stopped={sim['stopped']} t={sim['t_end']:g} steps={sim['steps']} "
              f"{sim['ms_per_step']:.1f} ms/step {sim['ns_per_cell_step']:.2f} ns/cell/step "
              f"c_d={sim['c_d']:.6f} c_l={sim['c_l']:.6f} dp={sim['delta_p']:.6f} "
              f"cv=({sim['cv_coefficients'][0]:.6f}, {sim['cv_coefficients'][1]:.6f})", flush=True)
        status |= int(not sim["finite"])
    return status


if __name__ == "__main__":
    raise SystemExit(main())
