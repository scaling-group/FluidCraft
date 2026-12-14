"""D3-5: the 3D channel cylinder 3D-1Z (Schafer & Turek 1996, Re 20, steady) on the 3D step in CUDA
(validation of the bounded flow with a body).

``python -m tests.checks.channel_cylinder_3d D3-5 --out <file>`` with ``FLUIDCRAFT_D3V_RUNS`` (default "82:shift 82:bdim"): each run
is a grid of ``fluidcraft.cases.flows.schaefer_turek_3d_1z.GRIDS`` (82, 124, 164 cells across the channel: D/h = 20, 30.2, 40) with or without
the wall shift, set up as the reference layer's runs: ``xc.make_grid``, ``xc.fixed_dt``, ``xc.boundary_conditions``, the
cylinder of
``bdim.measure`` (wall shift at sigma = nu dt / h^2 or none), the central scheme (the default when they ran),
CG tolerance 1e-10 with float64 V-cycles, the same start (the inflow profile on 82; the reference's final state
of the next coarser grid interpolated by ``xc.load_state`` on 124 and 164) and the same number of steps. The
device has prescribed faces "kept" and the outflow correction "all"; here the cylinder reaches neither the
inflow nor the outflow side, so both are the reference's arithmetic.

At the last step of every time unit the force coefficients (``xc.make_force``, the momentum exchange of the two
stages) and the probe pressure differences (``xc.probes``, the step potential at the middle of the step) are
taken from the device's stage fields (staged buffers) with the reference's formulas, as ``xc.simulate`` does.
The device's own steadiness verdict (``schaefer_turek_3d_1z.STEADY``, three units in a row after ``schaefer_turek_3d_1z.T_MIN``) is reported too.
"""

from __future__ import annotations

import json
import math
import os
import socket
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import boundary as bd
from fluidcraft.ref.bdim import measure
from fluidcraft.cases.flows import schaefer_turek_2d, schaefer_turek_3d_1z
from fluidcraft.cases.common import convection_scheme as _conv

REFS_ENV = "FLUIDCRAFT_D3V_REFS"


def _refs() -> Path:
    """The folder that holds the stored reference results these cases compare with (``FLUIDCRAFT_D3V_REFS``),
    as plain file names: ``xc1_n<n>_<shift|bdim>.json`` (D3-5), ``b22_re300_..._restart.json`` (D3-8)."""
    folder = os.environ.get(REFS_ENV, "")
    if not folder:
        raise RuntimeError(f"D3-5 and D3-8 compare with stored reference results: set {REFS_ENV} to the "
                           "folder that holds them")
    return Path(folder)


# the reference layer's runs, file names under FLUIDCRAFT_D3V_REFS
REFERENCE_RUNS = {
    (82, True): "xc1_n82_shift.json",
    (82, False): "xc1_n82_bdim.json",
    (124, True): "xc1_n124_shift.json",
    (124, False): "xc1_n124_bdim.json",
    (164, True): "xc1_n164_shift.json",
    (164, False): "xc1_n164_bdim.json",
}
OPENFOAM_L3 = {"c_d": 6.18825, "c_l": 0.009111, "delta_p": 0.17052}   # linear, 3.0e6 cells


def _env_list(name, default):
    v = os.environ.get(name)
    return default if not v else [s for s in v.replace(",", " ").replace("+", " ").split() if s]


def run_one(n: int, shift: bool) -> dict:
    from fluidcraft.cuda import step3d as c3

    ref = json.loads((_refs() / REFERENCE_RUNS[(n, shift)]).read_text(encoding="utf-8"))
    grid = schaefer_turek_3d_1z.make_grid(n)
    h = grid.h
    dt, per_unit = schaefer_turek_3d_1z.fixed_dt(grid)
    if abs(dt - float(ref["dt"])) > 1e-18:
        raise ValueError(f"dt {dt} differs from the reference's {ref['dt']}")
    sigma = schaefer_turek_3d_1z.NU * dt / h ** 2
    imm = measure(grid, schaefer_turek_3d_1z.cylinder_sdf, schaefer_turek_3d_1z.at_rest, schaefer_turek_3d_1z.EPS_CELLS, sigma if shift else None)
    bc = schaefer_turek_3d_1z.boundary_conditions(h)
    fill = bd.make_fill(grid, bc)
    if ref.get("init_from"):
        u, _, _, _, interpolated = schaefer_turek_3d_1z.load_state(ref["init_from"], grid)
        u = fill(u)
    else:
        u, interpolated = fill(schaefer_turek_3d_1z.initial_velocity(grid)), False
    mu = bd.poisson_weights(imm, grid)
    prepare, impulse, _ = schaefer_turek_3d_1z.make_force(grid)
    weights = prepare(mu)
    probe = schaefer_turek_3d_1z.probes(grid)
    scale = 2.0 / (schaefer_turek_3d_1z.RHO * schaefer_turek_3d_1z.UBAR ** 2 * schaefer_turek_3d_1z.DIAMETER * schaefer_turek_3d_1z.H)

    t0 = time.perf_counter()
    core = c3.Flow3D(grid, schaefer_turek_3d_1z.NU, dt, bc, convection="central", outflow="all", imm=imm, buffers="staged",
                     tol=1e-10, mg_dtype=np.float64)
    setup = time.perf_counter() - t0
    core.set_state(tuple(np.asarray(a) for a in u))
    steps_total = int(ref["steps"])
    units = steps_total // per_unit
    rows, prev, met, steady_at, wall = [], None, 0, None, 0.0
    for unit in range(units):
        a = time.perf_counter()
        core.advance(per_unit - 1)
        before, _ = core.state()
        core.advance(1)
        wall += time.perf_counter() - a
        after, _ = core.state()
        sf = core.stages()
        j = lambda x: tuple(jnp.asarray(c) for c in x)   # noqa: E731
        w = tuple(0.5 * (p + q) for p, q in zip(sf["u1"], sf["w"]))   # the device keeps the unaveraged candidate
        q = 0.5 * impulse(weights, j(sf["f1"]), j(sf["mixed1"]), jnp.asarray(sf["phi1"])) \
            + impulse(weights, j(w), j(sf["mixed2"]), jnp.asarray(sf["phi2"]))
        f = np.asarray(-schaefer_turek_3d_1z.RHO * q / dt) * scale
        p = (0.5 * jnp.asarray(sf["phi1"]) + jnp.asarray(sf["phi2"])) / dt
        mid = tuple(0.5 * (jnp.asarray(x) + jnp.asarray(y)) for x, y in zip(before, after))
        dp = {k: float(schaefer_turek_2d._evaluate(probe[k][0], p, mid) - schaefer_turek_2d._evaluate(probe[k][1], p, mid)) for k in schaefer_turek_3d_1z.PROBES}
        t = (unit + 1) * 1.0
        now = {"c_d": float(f[0]), "c_l": float(f[1]), "delta_p": dp[schaefer_turek_3d_1z.SCORED_DELTA_P]}
        row = {"t": t, **now, "dp": dp, "finite": bool(np.all(np.isfinite(f)))}
        if prev is not None:
            rate = {k: abs(now[k] - prev[k]) / max(abs(now[k]), 1e-300) for k in schaefer_turek_3d_1z.STEADY}
            row["relative_change_per_second"] = rate
            ok = all(rate[k] < schaefer_turek_3d_1z.STEADY[k] for k in schaefer_turek_3d_1z.STEADY)
            met = met + 1 if ok else 0
            if met == 0:
                steady_at = None
            elif met >= 3 and steady_at is None:
                steady_at = t
        prev = now
        rows.append(row)
        print(f"D3-5 n={n} shift={int(shift)} t={t:.0f} c_d={now['c_d']:.9f} c_l={now['c_l']:.9e} "
              f"dp={now['delta_p']:.9f} {wall:.1f}s", flush=True)
        if not row["finite"]:
            break
    hist = core.history(per_unit)
    fin = rows[-1]
    ref_vals = {k: float(ref[k]) for k in ("c_d", "c_l", "delta_p")}
    out = {"n": n, "d_over_h": schaefer_turek_3d_1z.DIAMETER / h, "wall_shift": shift, "stored": list(grid.shape),
           "ghost": list(grid.ghost), "dt": dt, "steps": units * per_unit, "units": units,
           "interpolated_start": interpolated, "init_from": ref.get("init_from"),
           "setup_s": setup, "seconds": wall, "ms_per_step": 1e3 * wall / max(units * per_unit, 1),
           "cg_last_unit": {"mean": float(np.mean(np.concatenate([hist["iters1"], hist["iters2"]]))),
                            "max": int(max(hist["iters1"].max(), hist["iters2"].max()))},
           "rows": rows, "final": {k: fin[k] for k in ("c_d", "c_l", "delta_p")}, "dp_final": fin["dp"],
           "device_steady_at": steady_at, "reference": {"file": REFERENCE_RUNS[(n, shift)], **ref_vals,
                                                       "steps": int(ref["steps"]), "steady_at": ref.get("steady_at")}}
    out["vs_reference"] = {"c_d_rel": abs(fin["c_d"] - ref_vals["c_d"]) / abs(ref_vals["c_d"]),
                           "c_l_abs_over_cd": abs(fin["c_l"] - ref_vals["c_l"]) / abs(ref_vals["c_d"]),
                           "delta_p_rel": abs(fin["delta_p"] - ref_vals["delta_p"]) / abs(ref_vals["delta_p"])}
    out["a_passed"] = bool(out["vs_reference"]["c_d_rel"] <= 1e-6 and out["vs_reference"]["c_l_abs_over_cd"] <= 1e-6
                           and out["vs_reference"]["delta_p_rel"] <= 1e-6)
    lo_hi = schaefer_turek_3d_1z.REFERENCE["intervals_1996"]
    out["in_1996_intervals"] = {k: bool(lo_hi[k][0] <= fin[k] <= lo_hi[k][1]) for k in lo_hi}
    out["vs_john_2002"] = {k: fin[k] / schaefer_turek_3d_1z.REFERENCE[k] - 1.0 for k in ("c_d", "c_l", "delta_p")}
    out["vs_openfoam_l3"] = {k: fin[k] / OPENFOAM_L3[k] - 1.0 for k in OPENFOAM_L3}
    fields = os.environ.get("FLUIDCRAFT_FIELDS_DIR")
    if fields:
        Path(fields).mkdir(parents=True, exist_ok=True)
        uu, phi = core.state()
        tag = f"d35_n{n}_{'shift' if shift else 'bdim'}"
        schaefer_turek_3d_1z.save_state(Path(fields) / f"{tag}_state.npz", grid, uu, phi, float(units), units * per_unit)
        schaefer_turek_3d_1z.save_planes(Path(fields) / f"{tag}_planes.npz", grid, uu, np.asarray(p), float(units))
    return out


def run(quick: bool = False) -> dict:
    runs = []
    for spec in _env_list("FLUIDCRAFT_D3V_RUNS", ["82:shift", "82:bdim"]):
        n, var = spec.split(":")
        try:
            r = run_one(int(n), var == "shift")
        except Exception as ex:
            import traceback
            r = {"n": int(n), "wall_shift": var == "shift", "error": f"{type(ex).__name__}: {ex}",
                 "traceback": traceback.format_exc(), "a_passed": False}
        runs.append(r)
        print("D3-5", {k: r.get(k) for k in ("n", "wall_shift", "final", "vs_reference", "a_passed", "in_1996_intervals",
                                             "vs_john_2002", "ms_per_step", "error")}, flush=True)
    checks = {"a_device_equals_reference_1e-6": all(r.get("a_passed") for r in runs)}
    return {"case": "D3-5", "host": socket.gethostname(), "runs": runs, "checks": checks,
            "passed": all(checks.values())}


# --------------------------------------------------------------------------- D3-8: B22 Re 300 on the 3D step

B22_WINDOW = 50.0          # bench3d_summary.CONTINUED_WINDOW: the continuation's last 50 time units


def _omega_z_max(u, grid, x: float) -> float:
    """max |dv/dx - du/dy| over the cell edges of the plane of x-faces nearest ``x`` (the whole y-z cross-section)."""
    h, g = grid.h, grid.ghost
    i = int(round(x / h)) + g[0]
    u0, u1 = np.asarray(u[0]), np.asarray(u[1])
    sl = (slice(g[1], grid.shape[1] - g[1] - 1), slice(g[2], grid.shape[2] - g[2]))
    w = (u1[i, sl[0], sl[1]] - u1[i - 1, sl[0], sl[1]]) / h \
        - (u0[i, g[1] + 1:grid.shape[1] - g[1], sl[1]] - u0[i, sl[0], sl[1]]) / h
    return float(np.max(np.abs(w)))


def run_one_b22(d: int, shift: bool) -> dict:
    """B22 Re 300 (fluidcraft.cases.flows.sphere_3d.simulate's settings, fixed step coef 0.25) on the 3D step: the reference's
    continuation from the same saved state for 60 time units, forces summed on the device every step;
    means, amplitudes and St by b22.analyse_periodic over the last 50 units on both series."""
    from fluidcraft.cuda import step3d as c3
    from fluidcraft.cases.flows import sphere_3d

    tag = f"b22_re300_d{d}_fixed0.25{'_shift' if shift else ''}_t60_restart"
    ref = json.loads((_refs() / f"{tag}.json").read_text(encoding="utf-8"))
    re_, t_units = 300.0, int(round(float(ref["t_end"])))
    nu = sphere_3d.U * sphere_3d.DIAMETER / re_
    grid = sphere_3d.make_grid(d)
    h = grid.h
    c = sphere_3d.centre(grid)
    sdf = sphere_3d.make_sdf(c)
    bc = sphere_3d.boundary_conditions()
    dt, per_unit = sphere_3d.fixed_dt(grid, nu, 0.25)
    if abs(dt - float(ref["dt"])) > 1e-18:
        raise ValueError(f"dt {dt} differs from the reference's {ref['dt']}")
    sigma = nu * dt / h ** 2
    imm = measure(grid, sdf, sphere_3d.at_rest, sphere_3d.EPS_CELLS, sigma if shift else None)
    fill = bd.make_fill(grid, bc)
    u0 = fill(tuple(jnp.asarray(a) for a in sphere_3d.interpolate_state(ref["init_from"], grid)))
    prepare, _, block = sphere_3d.make_force(grid, sdf)
    if [[s_.start, s_.stop] for s_ in block] != ref["force_block"]:
        raise ValueError("the force block differs from the reference's")
    own = [np.asarray(sdf(grid.faces(k))[0] < sphere_3d.OWN_MARGIN) for k in range(3)]
    weights = tuple(np.asarray(w) for w in prepare(bd.poisson_weights(imm, grid)))
    steps = t_units * per_unit

    t0 = time.perf_counter()
    core = c3.Flow3D(grid, nu, dt, bc, convection="central", outflow="all", imm=imm, tol=1e-10,
                     mg_dtype=np.float64, hist_cap=max(steps, 1), forces=(own, block, weights))
    setup = time.perf_counter() - t0
    core.set_state(tuple(np.asarray(a) for a in u0))
    x_out = grid.lengths[0]
    planes = {"x_out-2D": x_out - 2.0 * sphere_3d.DIAMETER, "x_out-1D": x_out - 1.0 * sphere_3d.DIAMETER}
    wall, omega = 0.0, {k: [] for k in planes}
    for unit in range(t_units):
        a = time.perf_counter()
        core.advance(per_unit)
        wall += time.perf_counter() - a
        uu, _ = core.state()
        for k, x in planes.items():
            omega[k].append(_omega_z_max(uu, grid, x))
        if (unit + 1) % 10 == 0:
            print(f"D3-8 d={d} shift={int(shift)} t={unit + 1} {wall:.1f}s", flush=True)
    uu, _ = core.state()
    hist = core.force_history(steps)
    vol = h ** 3
    i1 = vol * hist[:, 0, 0:3] + hist[:, 0, 3:6]
    i2 = vol * hist[:, 1, 0:3] + hist[:, 1, 3:6]
    coeff = -(0.5 * i1 + i2) / dt / (0.5 * sphere_3d.U * sphere_3d.U * sphere_3d.AREA)
    tt = dt * (np.arange(steps) + 0.5)
    rs = ref["series"]
    rt, rc = np.asarray(rs["t"]), np.stack([np.asarray(rs[k]) for k in ("c_d", "c_y", "c_z")], axis=1)
    if rt.size != steps or np.max(np.abs(rt - tt)) > 1e-9:
        raise ValueError("the reference series is on other times")
    dev = sphere_3d.analyse_periodic({"t": tt, "c_d": coeff[:, 0], "c_y": coeff[:, 1], "c_z": coeff[:, 2]}, window=B22_WINDOW)
    rfa = sphere_3d.analyse_periodic({"t": rt, "c_d": rc[:, 0], "c_y": rc[:, 1], "c_z": rc[:, 2]}, window=B22_WINDOW)
    keys = ("c_d_mean", "c_l_mean", "c_d_amplitude", "c_l_amplitude", "st")
    rel = {k: (abs(dev[k] - rfa[k]) / abs(rfa[k]) if dev.get(k) is not None and rfa.get(k) else None) for k in keys}
    it = core.history(steps)
    iters = np.concatenate([it["iters1"], it["iters2"]])
    scale = float(np.max(np.abs(rc[:, 0])))
    out = {"d": d, "wall_shift": shift, "stored": list(grid.shape), "dt": dt, "steps": steps, "sigma": sigma,
           "init_from": ref["init_from"], "setup_s": setup, "seconds": wall, "ms_per_step": 1e3 * wall / steps,
           "reference_ms_per_step": ref.get("ms_per_step"),
           "cg_mean": float(iters.mean()), "cg_max": int(iters.max()), "maxiter": 500,
           "finite": bool(np.all(np.isfinite(coeff))),
           "device": {k: v for k, v in dev.items() if k != "per_period"},
           "reference": {k: v for k, v in rfa.items() if k != "per_period"},
           "relative_difference": rel,
           "series_max_abs_over_cd": {name: float(np.max(np.abs(coeff[:, j] - rc[:, j])) / scale)
                                      for j, name in enumerate(("c_d", "c_y", "c_z"))},
           "state_sha256_device": sphere_3d.state_hash(uu), "state_sha256_reference": ref.get("state_sha256"),
           "omega_z_max": omega, "omega_planes_x": planes}
    out["a_passed"] = bool(out["finite"] and all(rel[k] is not None and rel[k] <= 1e-4
                                                  for k in ("c_d_mean", "c_l_amplitude", "st")))
    out["c_within_cap"] = bool(out["cg_max"] < 500)
    lo_hi = {"c_d_mean": (0.656, 0.671), "c_l_mean": (0.065, 0.069), "st": (0.134, 0.137)}
    out["vs_sources"] = {k: {"value": dev.get(k), "interval": v,
                             "inside": bool(dev.get(k) is not None and v[0] <= dev[k] <= v[1]),
                             "off_nearest_percent": (None if dev.get(k) is None else
                                                     100.0 * (dev[k] - min(max(dev[k], v[0]), v[1])) / v[0])}
                         for k, v in lo_hi.items()}
    return out


def run_b22(quick: bool = False) -> dict:
    runs = []
    for spec in _env_list("FLUIDCRAFT_D3V_RUNS", ["16:shift", "16:bdim"]):
        d, var = spec.split(":")
        try:
            r = run_one_b22(int(d), var == "shift")
        except Exception as ex:
            import traceback
            r = {"d": int(d), "wall_shift": var == "shift", "error": f"{type(ex).__name__}: {ex}",
                 "traceback": traceback.format_exc(), "a_passed": False, "finite": False}
        runs.append(r)
        print("D3-8", {k: r.get(k) for k in ("d", "wall_shift", "relative_difference", "series_max_abs_over_cd",
                                             "a_passed", "ms_per_step", "cg_max", "error")}, flush=True)
    checks = {"a_statistics_equal_1e-4": all(r.get("a_passed") for r in runs),
              "c_finite_and_within_cap": all(r.get("finite") and r.get("c_within_cap") for r in runs)}
    return {"case": "D3-8", "host": socket.gethostname(), "runs": runs, "checks": checks,
            "passed": all(checks.values())}


CASES = {"D3-5": run, "D3-8": run_b22}


@_conv.entry
def main(argv=None) -> int:
    import argparse

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.channel_cylinder_3d")
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = _conv.stamp(CASES[args.case](quick=args.quick))
    text = json.dumps(report, indent=1, default=float)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
