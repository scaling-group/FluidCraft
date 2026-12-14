"""The 3D Taylor-Green vortex at Re 1600 against the spectral reference.

Case C3.5 of the 1st International Workshop on High-Order CFD Methods (2012):
u = V0 sin(x/L) cos(y/L) cos(z/L), v = -V0 cos(x/L) sin(y/L) cos(z/L), w = 0
in the periodic box of edge 2 pi L, Re = V0 L / nu = 1600, time in L / V0.
Here L = V0 = 1 and the box is [0, 2 pi]^3 (the workshop's [-pi, pi]^3
shifted by pi, which only translates the flow), so t* = t and nu = 1 / 1600.
These are also the units of WaterLily's ``tgv3`` and ``tgv3acc`` cases
(``tests/comparisons/waterlily/bench.jl``: L = N / 2 pi cells, U = 1, and
``sim_time`` is t U / L).

Reference: the workshop's dealiased pseudo-spectral solution on 512^3,
``data/tgv_re1600_spectral512.dat``: peak dissipation 0.01286 at t* = 8.97, E_k(10) = 0.0745,
E_k(20) = 0.0216.

Diagnostics (volume means, rho = 1), after the first step that reaches each
multiple of ``out_every``:

* ``E_k = <|u|^2> / 2``, each component over its own faces;
* the enstrophy ``Z = <|omega|^2> / 2`` with omega on the cell edges (the MAC
  curl). On a periodic MAC grid ``nu <u, L u> = -2 nu Z`` exactly for a
  divergence-free field, so ``2 nu Z`` is the scheme's viscous dissipation and
  ``-dE_k/dt - 2 nu Z`` what the convection and the time integration add
  (negative: they feed energy in);
* ``eps = -dE_k/dt`` from consecutive samples, at their midpoints.

Metrics (:func:`metrics`): the peak of eps (parabola through the largest
sample and its neighbours) and its time, E_k at t = 10 and 20 (linear
interpolation between samples), and the relative L2 error of eps(t) over
0 <= t <= 10, ``sqrt(int (eps - eps_ref)^2 dt / int eps_ref^2 dt)`` (DeBonis's
measure, trapezoid rule on the sample midpoints, reference interpolated
linearly from its 0.01 spacing).

Projection: ``"fft"`` is the exact periodic solve of :func:`fluidcraft.ref.stepper.make_step`;
``"mg"`` is the bounded immersed step (:func:`fluidcraft.ref.boundary.make_bounded_immersed_step`)
with every direction periodic and no body (mu0 = 1), whose multigrid
hierarchy is built once and whose CG stops at 1e-10: the general path that
fixed bodies take (sphere_3d, turek_hron_cfd_2d), so its wall clock is the reference layer's for
a body-ready solver. Both are the same discretization.

Time-step policies (``policy``, ``coef``):

* ``"fixed"``: dt = coef h / U with U = V0 = 1 (fluidcraft's CFL);
* ``"adaptive"``: WaterLily's rule (Flow.jl ``CFL``), dt = coef / (F / h + 5 nu / h^2),
  where F is the largest sum over a cell of its outflow face velocities;
  coef = 1 is WaterLily's default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import ops, stepper
from fluidcraft.ref.bdim import immersion
from fluidcraft.ref.boundary import make_bounded_immersed_step, poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import make_preconditioner
from fluidcraft.cases.common import convection_scheme as _conv

RE = 1600.0
NU = 1.0 / RE
U_REF = 1.0
T_END = 10.0
OUT_EVERY = 0.05
REFERENCE_FILE = Path(__file__).parents[1] / "data" / "tgv_re1600_spectral512.dat"
# From the reference file: the peak by a parabola through the samples.
REFERENCE = {"eps_peak": 0.012858, "t_peak": 8.974, "ek_10": 0.074479, "ek_20": 0.021567}
PROJECTIONS = ("fft", "mg")
LEVELS = (64, 128, 256)
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


# --------------------------------------------------------------------------- reference

def load_reference(path: Path = REFERENCE_FILE) -> dict:
    """Columns of the spectral reference: t, E_k, eps = -dE_k/dt, enstrophy."""
    data = np.loadtxt(path, comments="#")
    return {"t": data[:, 0], "ek": data[:, 1], "eps": data[:, 2], "enstrophy": data[:, 3]}


def _peak(t, y) -> tuple[float, float]:
    """Time and value of the maximum, from the parabola through the largest sample and its neighbours."""
    k = int(np.argmax(y))
    if k == 0 or k == len(y) - 1:
        return float(t[k]), float(y[k])
    t0, t1, t2 = t[k - 1], t[k], t[k + 1]
    y0, y1, y2 = y[k - 1], y[k], y[k + 1]
    # Lagrange parabola through three (possibly unevenly spaced) points
    a = ((y2 - y1) / (t2 - t1) - (y1 - y0) / (t1 - t0)) / (t2 - t0)
    b = (y1 - y0) / (t1 - t0) - a * (t0 + t1)
    if a >= 0.0:
        return float(t1), float(y1)
    tp = -b / (2.0 * a)
    yp = y0 + (y1 - y0) / (t1 - t0) * (tp - t0) + a * (tp - t0) * (tp - t1)   # Newton form
    return float(tp), float(yp)


def _interp_at(t, y, at: float) -> float | None:
    if at < t[0] or at > t[-1]:
        return None
    return float(np.interp(at, t, y))


def metrics(t, ek, enstrophy, nu: float = NU, ref: dict | None = None, t_max: float = T_END) -> dict:
    """Peak dissipation, E_k(10, 20) and the L2 error of eps(t) on [0, t_max] against the reference.

    ``t``, ``ek`` and ``enstrophy`` are the samples (the first at t = 0).
    """
    ref = load_reference() if ref is None else ref
    t, ek, z = (np.asarray(a, dtype=np.float64) for a in (t, ek, enstrophy))
    # a step longer than the sampling interval repeats a sample (no step was taken): keep the first
    keep = np.concatenate([[True], np.diff(t) > 0.0])
    t, ek, z = t[keep], ek[keep], z[keep]
    tm = 0.5 * (t[1:] + t[:-1])
    eps = -np.diff(ek) / np.diff(t)
    visc = 2.0 * nu * 0.5 * (z[1:] + z[:-1])          # 2 nu Z at the midpoints
    tp, ep = _peak(tm, eps)
    tz, zp = _peak(t, z)
    sel = tm <= t_max + 1e-12
    ts, es, vs = tm[sel], eps[sel], visc[sel]
    eref = np.interp(ts, ref["t"], ref["eps"])

    def l2(values):
        num = _trapezoid((values - eref) ** 2, ts)
        den = _trapezoid(eref ** 2, ts)
        return float(math.sqrt(num / den))

    out = {
        "eps_peak": ep, "t_peak": tp,
        "eps_peak_error": (ep - REFERENCE["eps_peak"]) / REFERENCE["eps_peak"],
        "t_peak_error": tp - REFERENCE["t_peak"],
        "enstrophy_peak": zp, "t_enstrophy_peak": tz,
        "eps_l2_error": l2(es), "visc_l2_error": l2(vs),
        "numerical_dissipation_mean": float(_trapezoid(es - vs, ts) / (ts[-1] - ts[0])),
        "numerical_dissipation_rel": float(_trapezoid(es - vs, ts) / _trapezoid(es, ts)),
        "t_last": float(t[-1]),
    }
    for key, at in (("ek_10", 10.0), ("ek_20", 20.0)):
        v = _interp_at(t, ek, at)
        out[key] = v
        out[key + "_error"] = None if v is None else (v - REFERENCE[key]) / REFERENCE[key]
    return out


# --------------------------------------------------------------------------- flow and diagnostics

def initial_velocity(grid: Grid, dtype=jnp.float64):
    x0, y0, z0 = grid.faces(0)
    x1, y1, z1 = grid.faces(1)
    return (jnp.asarray(np.sin(x0) * np.cos(y0) * np.cos(z0), dtype=dtype),
            jnp.asarray(-np.cos(x1) * np.sin(y1) * np.cos(z1), dtype=dtype),
            jnp.zeros(grid.shape, dtype=dtype))


def kinetic_energy(u):
    """``<|u|^2> / 2`` over the faces (a fixed-order sum)."""
    cells = u[0].size
    return 0.5 * sum(ops.fixed_sum(c * c) for c in u) / cells


def enstrophy(u, h: float):
    """``<|omega|^2> / 2`` with omega_c = d_a u_b - d_b u_a on the edges ((a, b, c) cyclic)."""
    cells = u[0].size
    total = 0.0
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        w = (u[b] - jnp.roll(u[b], 1, axis=a)) / h - (u[a] - jnp.roll(u[a], 1, axis=b)) / h
        total = total + ops.fixed_sum(w * w)
    return 0.5 * total / cells


def outflow_max(u):
    """Largest sum over a cell of its outflow face velocities (WaterLily's ``flux_out``)."""
    out = sum(jnp.maximum(jnp.roll(c, -1, axis=d), 0.0) - jnp.minimum(c, 0.0) for d, c in enumerate(u))
    return jnp.max(out)


def diagnostics(u, h: float):
    """``[E_k, enstrophy, max |u_d|, max |D u|]`` as one array."""
    umax = jnp.max(jnp.stack([jnp.max(jnp.abs(c)) for c in u]))
    div = jnp.max(jnp.abs(ops.divergence(u, h)))
    return jnp.stack([kinetic_energy(u), enstrophy(u, h), umax, div])


def state_hash(u) -> str:
    """SHA-256 of the state's bytes, to check that two runs are bitwise equal."""
    m = hashlib.sha256()
    for c in u:
        m.update(np.ascontiguousarray(np.asarray(c)).tobytes())
    return m.hexdigest()


# --------------------------------------------------------------------------- time stepping

def time_step(policy: str, coef: float, h: float, nu: float):
    """``dt(u)`` of the policy (see the module docstring)."""
    if policy == "fixed":
        return lambda u: jnp.asarray(coef * h / U_REF, dtype=u[0].dtype)
    if policy == "adaptive":
        return lambda u: coef / (outflow_max(u) / h + 5.0 * nu / (h * h))
    raise ValueError(f"unknown policy {policy!r}")


def _no_body(grid: Grid, dtype):
    far = jnp.full(grid.shape, 1e6, dtype=dtype)
    zero = jnp.zeros(grid.shape, dtype=dtype)
    return immersion((far,) * 3, ((zero,) * 3,) * 3, (zero,) * 3, grid.h, zero)


def make_advance(grid: Grid, nu: float, policy: str, coef: float, projection: str):
    """``advance(state, t_next, imm) -> state``: steps until ``state["t"] >= t_next``.

    ``state`` holds the velocity ``u``, the warm-start potential ``phi`` (unused
    by ``"fft"``), the time ``t``, the step count ``k``, the CG iterations
    ``cg`` and the smallest and largest step ``dt_min``, ``dt_max``.
    """
    if projection not in PROJECTIONS:
        raise ValueError(f"unknown projection {projection!r}")
    h = grid.h
    dt_of = time_step(policy, coef, h, nu)
    bc = (None,) * grid.ndim

    def advance(state, t_next, imm):
        precond = None
        if projection == "mg":
            precond = make_preconditioner(poisson_weights(imm, grid), h, "mg", grid.periodic)

        def body(s):
            dt = dt_of(s["u"])
            if projection == "fft":
                u, phi, it = stepper.make_step(h, nu, dt)(s["u"]), s["phi"], 0
            else:
                u, phi, st = make_bounded_immersed_step(grid, nu, dt, bc)(s["u"], s["phi"], imm, precond)
                it = jnp.sum(st["iterations"]).astype(jnp.int32)
            return {"u": u, "phi": phi, "t": s["t"] + dt, "k": s["k"] + 1, "cg": s["cg"] + it,
                    "dt_min": jnp.minimum(s["dt_min"], dt), "dt_max": jnp.maximum(s["dt_max"], dt)}

        return jax.lax.while_loop(lambda s: s["t"] < t_next, body, state)

    return advance


def simulate(n: int, t_end: float = T_END, policy: str = "fixed", coef: float = 0.25,
             projection: str = "fft", out_every: float = OUT_EVERY, nu: float = NU,
             log=None) -> dict:
    """March the TGV on ``n^3`` cells to ``t_end``; diagnostics after each multiple of ``out_every``.

    ``seconds`` is the wall clock of the stepping alone (compiled, the device
    synchronized at each sample); the diagnostics and the compilation are
    timed apart.
    """
    grid = Grid.periodic_box(n, 3)
    h = grid.h
    dtype = jnp.float64
    u0 = initial_velocity(grid, dtype)
    imm = _no_body(grid, dtype) if projection == "mg" else None
    phi0 = jnp.zeros(grid.shape, dtype) if projection == "mg" else jnp.zeros((), dtype)
    state = {"u": u0, "phi": phi0, "t": jnp.asarray(0.0, dtype), "k": jnp.asarray(0, jnp.int32),
             "cg": jnp.asarray(0, jnp.int32), "dt_min": jnp.asarray(np.inf, dtype),
             "dt_max": jnp.asarray(0.0, dtype)}
    advance = make_advance(grid, nu, policy, coef, projection)
    start = time.perf_counter()
    run = jax.jit(advance).lower(state, jnp.asarray(0.0, dtype), imm).compile()
    diag = jax.jit(lambda u: diagnostics(u, h)).lower(u0).compile()
    compile_seconds = time.perf_counter() - start

    samples = [np.asarray(diag(u0))]
    times, steps, cg = [0.0], [0], [0]
    step_seconds = diag_seconds = 0.0
    nout = int(math.ceil(t_end / out_every - 1e-9))
    for j in range(1, nout + 1):
        t_next = min(j * out_every, t_end)
        t0 = time.perf_counter()
        state = jax.block_until_ready(run(state, jnp.asarray(t_next, dtype), imm))
        t1 = time.perf_counter()
        d = np.asarray(jax.block_until_ready(diag(state["u"])))
        t2 = time.perf_counter()
        step_seconds += t1 - t0
        diag_seconds += t2 - t1
        samples.append(d)
        times.append(float(state["t"]))
        steps.append(int(state["k"]))
        cg.append(int(state["cg"]))
        if not np.all(np.isfinite(d)):
            break
        if log is not None and (j % 20 == 0 or j == nout):
            log(f"n={n} {policy}:{coef:g} {projection} t={times[-1]:.3f} steps={steps[-1]} "
                f"Ek={d[0]:.6f} Z={d[1]:.4f} umax={d[2]:.4f} {step_seconds:.1f}s")
    s = np.asarray(samples)
    nsteps = steps[-1]
    return {
        "n": n, "cells": n ** 3, "h": h, "nu": nu, "policy": policy, "coef": coef,
        "projection": projection, "t_end": t_end, "out_every": out_every,
        "t": times, "ek": s[:, 0].tolist(), "enstrophy": s[:, 1].tolist(), "umax": s[:, 2].tolist(),
        "max_div": s[:, 3].tolist(), "steps_at": steps, "cg_at": cg,
        "steps": nsteps, "seconds": step_seconds, "diag_seconds": diag_seconds,
        "compile_seconds": compile_seconds,
        "ms_per_step": 1e3 * step_seconds / max(nsteps, 1),
        "ns_per_cell_step": 1e9 * step_seconds / max(nsteps * n ** 3, 1),
        "dt_min": float(state["dt_min"]), "dt_max": float(state["dt_max"]),
        "dt_mean": times[-1] / max(nsteps, 1),
        "cfl_mean": times[-1] / max(nsteps, 1) * U_REF / h,
        "sigma_mean": nu * times[-1] / max(nsteps, 1) / h ** 2,
        "cg_iterations_per_step": (cg[-1] / nsteps) if (projection == "mg" and nsteps) else None,
        "finite": bool(np.all(np.isfinite(s))),
        "state_sha256": state_hash(state["u"]),
    }


def summarize(sim: dict) -> dict:
    """The run without its long series, plus the metrics against the reference."""
    out = {k: v for k, v in sim.items() if k not in ("t", "ek", "enstrophy", "umax", "max_div",
                                                     "steps_at", "cg_at")}
    if sim["finite"] and sim["t"][-1] >= T_END - 1e-9:
        out["metrics"] = metrics(sim["t"], sim["ek"], sim["enstrophy"], sim["nu"])
    else:
        out["metrics"] = None
    return out


# --------------------------------------------------------------------------- cases

def run(quick: bool = False) -> dict:
    """CFL 0.25 with the FFT projection on 64^3, 128^3, 256^3 (quick: 16^3 and 32^3 to t = 1).

    Passed when every run is finite, E_k never rises, and the L2 error of
    eps(t) falls with every refinement.
    """
    levels = (16, 32) if quick else LEVELS
    t_end = 1.0 if quick else T_END
    rows = []
    for n in levels:
        sim = simulate(n, t_end)
        row = summarize(sim)
        if quick:
            row["metrics_partial"] = {"ek_end": sim["ek"][-1], "enstrophy_end": sim["enstrophy"][-1]}
        row["ek_monotone"] = bool(np.all(np.diff(sim["ek"]) <= 1e-15))
        rows.append(row)
    checks = {"finite": all(r["finite"] for r in rows), "ek_monotone": all(r["ek_monotone"] for r in rows)}
    if not quick:
        errs = [r["metrics"]["eps_l2_error"] if r["metrics"] else math.inf for r in rows]
        checks["eps_l2_error_falls"] = all(b < a for a, b in zip(errs, errs[1:]))
    return {"case": "taylor_green_re1600_3d.run", "impl": "ref", "quick": quick, "reference": REFERENCE,
            "setup": {"box": "[0, 2 pi]^3 periodic", "Re": RE, "nu": NU, "U": U_REF,
                      "policy": "fixed CFL 0.25", "projection": "fft", "out_every": OUT_EVERY},
            "rows": rows, "checks": checks, "passed": all(checks.values())}


CASES = {"run": run}


# --------------------------------------------------------------------------- command line (jobs)

def _parse_run(spec: str) -> dict:
    """``N:policy:coef[:projection[:t_end]]``, e.g. ``128:adaptive:1:fft:10``."""
    parts = spec.split(":")
    out = {"n": int(parts[0]), "policy": parts[1], "coef": float(parts[2])}
    if len(parts) > 3:
        out["projection"] = parts[3]
    if len(parts) > 4:
        out["t_end"] = float(parts[4])
    return out


@_conv.entry
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="taylor_green_re1600_3d runs for the job scripts")
    parser.add_argument("runs", nargs="+", help="N:policy:coef[:projection[:t_end]]")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--repeat", action="store_true",
                        help="run each spec twice and record whether the final states are bitwise equal")
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for spec in args.runs:
        opts = _parse_run(spec)
        name = f"b21_{opts['n']}_{opts['policy']}{opts['coef']:g}_{opts.get('projection', 'fft')}"
        if "t_end" in opts:
            name += f"_t{opts['t_end']:g}"
        name += args.tag
        sim = simulate(log=lambda s: print(s, flush=True), **opts)
        report = {"case": "taylor_green_re1600_3d.run", "convection_default": _conv.name(), "spec": spec, "series": {k: sim[k] for k in (
            "t", "ek", "enstrophy", "umax", "max_div", "steps_at", "cg_at")}, **summarize(sim)}
        if args.repeat:
            again = simulate(**opts)
            report["repeat"] = {"state_sha256": again["state_sha256"],
                                "bitwise_equal": again["state_sha256"] == sim["state_sha256"],
                                "seconds": again["seconds"]}
            status |= int(not report["repeat"]["bitwise_equal"])
        report["environment"] = {"jax": jax.__version__, "backend": jax.default_backend(),
                                 "devices": [str(d) for d in jax.devices()], "host": platform.node()}
        (args.out_dir / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        m = report["metrics"]
        print(f"{name}: steps={sim['steps']} {sim['ms_per_step']:.2f} ms/step "
              + (f"eps_peak={m['eps_peak']:.5f} t_peak={m['t_peak']:.3f} l2={m['eps_l2_error']:.4f}" if m else "")
              + (f" repeat_equal={report['repeat']['bitwise_equal']}" if args.repeat else ""), flush=True)
        status |= int(not sim["finite"])
    return status


if __name__ == "__main__":
    raise SystemExit(main())
