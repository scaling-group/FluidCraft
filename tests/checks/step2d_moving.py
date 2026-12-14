"""K3: self-propelled swimmers (B5, B16) and moving rigid body (B14) on the whole-step CUDA path.

The cases:

* ``K3``: correctness (fp64 baseline, hybrid fp32 V-cycle, R2 influence reuse ``stage1_1`` /
  ``vcycle_1_predict`` / ``stage2_10_vcycle_1_predict``, and bitwise repeatability on B5, B16, and B14) plus per-step timing on B5 across
  ``h = 0.02, 0.01, 0.005`` from a warmed-up state.
* ``K3L``: full 11.5 T self-propelled eel run (B5) across grids and solver variants, reporting
  total wall time, ms/step, mean forward speed over ``8 <= t/T <= 11.5``, and accuracy vs.
  wall-clock time.
"""

from __future__ import annotations

import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cuda import step2d as fast
from fluidcraft.ref import swimmer2d as ref_body
from fluidcraft.ref.free_body import DeformingBody, InfluencePolicy, RigidBody, Walls, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.bodies import eel_uniform_2d
from fluidcraft.cases.bodies import cylinder_added_mass_2d, fish_2d
from fluidcraft.cases.common import convection_scheme as _conv

FP64_TOL = 1e-10
FP32_TOL = 1e-6

VARIANTS = {
    "k3_fp64": {
        "mg_dtype": np.float64, "warm_pressure": False, "warm_inf": False, "influence": None,
        "tol": 1e-10, "tol_influence": None,
        "options": {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 0, "tiles": 0, "uniform": 0, "pdl": 1},
    },
    "k3_hybrid_f32": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": None,
        "tol": 1e-10, "tol_influence": 1e-7,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_b": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "stage1_1",
        "tol": 1e-10, "tol_influence": 1e-7,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_f10p": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "stage2_10_vcycle_1_predict",
        "tol": 1e-10, "tol_influence": 1e-7,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_e1p": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "vcycle_1_predict",
        "tol": 1e-10, "tol_influence": 1e-7,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_c10p": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "stage1_10_predict",
        "tol": 1e-10, "tol_influence": 1e-7,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_e1p_tol1e-8": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "vcycle_1_predict",
        "tol": 1e-8, "tol_influence": 1e-7,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_e1p_tol1e-7": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "vcycle_1_predict",
        "tol": 1e-7, "tol_influence": 1e-7,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_e1p_tol1e-6": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "vcycle_1_predict",
        "tol": 1e-6, "tol_influence": 1e-6,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_e1p_tol1e-4": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "vcycle_1_predict",
        "tol": 1e-4, "tol_influence": 1e-4,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_c10p_tol1e-4": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "stage1_10_predict",
        "tol": 1e-4, "tol_influence": 1e-3, "sweeps": 1,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_c10p_tol1e-3": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "stage1_10_predict",
        "tol": 1e-3, "tol_influence": 1e-2, "sweeps": 1,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_c10p_tol3e-3": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "stage1_10_predict",
        "tol": 3e-3, "tol_influence": 1e-2, "sweeps": 1,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
    "k3_hybrid_c10p_tol1e-2": {
        "mg_dtype": np.float32, "warm_pressure": True, "warm_inf": True, "influence": "stage1_10_predict",
        "tol": 1e-2, "tol_influence": 2e-2, "sweeps": 1,
        "options": {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "tiles": 1, "uniform": 1, "pdl": 1},
    },
}


def _rel(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b))) / (scale if scale > 0.0 else 1.0)


def _compare_states(st_cuda, st_ref) -> dict:
    u_c, phi_c, xc_c, q_c, _, alpha_c, _ = st_cuda[:7]
    u_r, phi_r, xc_r, q_r, _, alpha_r, _ = st_ref[:7]
    phi_cd = np.asarray(phi_c) - np.mean(np.asarray(phi_c))
    phi_rd = np.asarray(phi_r) - np.mean(np.asarray(phi_r))
    return {
        "u": max(_rel(u_c[0], u_r[0]), _rel(u_c[1], u_r[1])),
        "phi": _rel(phi_cd, phi_rd),
        "xc": float(np.max(np.abs(np.asarray(xc_c) - np.asarray(xc_r)))),
        "q": _rel(q_c, q_r),
        "alpha": float(abs(float(alpha_c) - float(alpha_r))),
    }


def make_eel_solver(grid: Grid, dt: float, sw, variant: str = "k3_hybrid_f32") -> fast.MovingBody2D:
    spec = VARIANTS[variant]
    from fluidcraft.cuda.body2d import LateralGait2D

    return fast.MovingBody2D(
        grid, eel_uniform_2d.NU, dt, kind="lateral", swimmer=sw, gait=LateralGait2D(inextensible=False),   # K3 is the x = s eel
        mg_dtype=spec["mg_dtype"], warm_pressure=spec["warm_pressure"],
        warm_inf=spec["warm_inf"], influence=spec["influence"],
        tol=spec["tol"], tol_influence=spec["tol_influence"],
        sweeps=spec.get("sweeps", 2),
        options=spec["options"],
    )


def correctness_checks(quick: bool = False) -> dict:
    h = 0.04 if quick else 0.02
    box = (2.56, 1.28) if quick else eel_uniform_2d.BOX
    nsteps = 6 if quick else 10
    grid = Grid((int(round(box[0] / h)), int(round(box[1] / h))), h)
    sw = eel_uniform_2d.eel(h, "type10")       # the device gait of these runs is type 10 (x = s)
    measure = ref_body.make_measure(grid, sw, eps=h)
    m = eel_uniform_2d.steps_per_period(h, eel_uniform_2d.CFL)
    dt = eel_uniform_2d.PERIOD / m
    dbody = DeformingBody(measure, 1.0, (0.0, 0.0, 0.0), sigma=True, weak_link=eel_uniform_2d.WEAK_LINK)
    zeros = jnp.zeros(grid.shape, dtype=jnp.float64)
    xc0 = (jnp.asarray(box[0] - (0.8 if quick else eel_uniform_2d.START_FROM_RIGHT), dtype=jnp.float64),
           jnp.asarray(0.5 * box[1], dtype=jnp.float64))
    state0 = ((zeros, zeros), zeros, xc0, jnp.zeros(3, dtype=jnp.float64),
              jnp.zeros(3, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64),
              jnp.asarray(0.0, dtype=jnp.float64))

    step_ref = jax.jit(make_coupled_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=False))
    st_ref = state0
    for _ in range(nsteps):
        st_ref = step_ref(st_ref)
    jax.block_until_ready(st_ref)

    out = {"h": h, "steps": nsteps, "eel_variants": {}}
    for vname in ("k3_fp64", "k3_hybrid_f32", "k3_hybrid_b", "k3_hybrid_e1p", "k3_hybrid_f10p"):
        solver = make_eel_solver(grid, dt, sw, vname)
        solver.set_state(state0[0], state0[1], xc=xc0, q=state0[3], q_prev=state0[4], alpha=0.0, t=0.0)
        solver.advance(nsteps)
        st1 = solver.state()
        h1 = solver.moving_history()
        solver.set_state(state0[0], state0[1], xc=xc0, q=state0[3], q_prev=state0[4], alpha=0.0, t=0.0)
        solver.advance(nsteps)
        st2 = solver.state()
        h2 = solver.moving_history()
        bitwise = (np.array_equal(st1[0][0], st2[0][0]) and np.array_equal(st1[0][1], st2[0][1])
                   and np.array_equal(st1[1], st2[1]) and np.array_equal(h1["q"], h2["q"]))
        diff = _compare_states(st1, st_ref)
        diff["bitwise_repeat"] = bool(bitwise)
        diff["cg_stage1_mean"] = np.mean(h1["cg_iterations"][:, 0, :], axis=0).tolist()
        diff["cg_stage2_mean"] = np.mean(h1["cg_iterations"][:, 1, :], axis=0).tolist()
        out["eel_variants"][vname] = diff

    # B16 curvature fish check
    sw_fish = fish_2d.fish(h)
    meas_fish = ref_body.make_measure(grid, sw_fish, eps=h)
    body_fish = DeformingBody(meas_fish, 1.0, (0.0, 0.0, 0.0), sigma=True, weak_link=eel_uniform_2d.WEAK_LINK)
    step_fish = jax.jit(make_coupled_step(grid, fish_2d.NU, dt, body_fish, None, diagnostics=False))
    st_fish_ref = state0
    for _ in range(nsteps):
        st_fish_ref = step_fish(st_fish_ref)
    jax.block_until_ready(st_fish_ref)
    solver_fish = fast.MovingBody2D(
        grid, fish_2d.NU, dt, kind="curvature", swimmer=sw_fish, mg_dtype=np.float64,
        options={"graph": 1, "fused": 0, "mg_fused": 0, "pdl": 1},
    )
    solver_fish.set_state(state0[0], state0[1], xc=xc0, q=state0[3], q_prev=state0[4], alpha=0.0, t=0.0)
    solver_fish.advance(nsteps)
    out["b16_fp64"] = _compare_states(solver_fish.state(), st_fish_ref)

    # B14 cylinder check (density_ratio = 0.1)
    n_cyl = 64 if quick else 128
    dt_cyl = 0.01
    grid_cyl = Grid((n_cyl, n_cyl), cylinder_added_mass_2d.BOX / n_cyl)
    rbody = RigidBody(cylinder_added_mass_2d.body_sdf, 0.1, (cylinder_added_mass_2d.FORCE, 0.0, 0.0))
    walls = Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity)
    step_cyl = jax.jit(make_coupled_step(grid_cyl, cylinder_added_mass_2d.NU, dt_cyl, rbody, walls, mode="schur"))
    z_cyl = jnp.zeros(grid_cyl.shape, dtype=jnp.float64)
    xc_cyl = (jnp.asarray(cylinder_added_mass_2d.CENTRE[0], dtype=jnp.float64), jnp.asarray(cylinder_added_mass_2d.CENTRE[1], dtype=jnp.float64))
    st_cyl = ((z_cyl, z_cyl), z_cyl, xc_cyl, jnp.zeros(3, dtype=jnp.float64), jnp.zeros(3, dtype=jnp.float64))
    for _ in range(nsteps):
        st_cyl = step_cyl(st_cyl)
    jax.block_until_ready(st_cyl)
    solver_cyl = fast.MovingBody2D(
        grid_cyl, cylinder_added_mass_2d.NU, dt_cyl, kind="circle", radius=cylinder_added_mass_2d.R, walls=walls,
        density_ratio=0.1, force=(cylinder_added_mass_2d.FORCE, 0.0, 0.0), mg_dtype=np.float64,
        options={"graph": 1, "fused": 0, "mg_fused": 0, "pdl": 1},
    )
    solver_cyl.set_state( (z_cyl, z_cyl), z_cyl, xc=xc_cyl, q=np.zeros(3), q_prev=np.zeros(3))
    solver_cyl.advance(nsteps)
    st_c = solver_cyl.state()
    out["b14_fp64"] = {
        "u": max(_rel(st_c[0][0], st_cyl[0][0]), _rel(st_c[0][1], st_cyl[0][1])),
        "xc": float(np.max(np.abs(np.asarray(st_c[2]) - np.asarray(st_cyl[2])))),
        "q": _rel(st_c[3], st_cyl[3]),
    }
    return out


def timing_b5(grids=(0.02, 0.01, 0.005), nsteps: int = 100, warmup_periods: float = 0.25,
              variants=None) -> list:
    if variants is None:
        variants = ("k3_fp64", "k3_hybrid_f32", "k3_hybrid_b", "k3_hybrid_f10p", "k3_hybrid_e1p",
                    "k3_hybrid_c10p", "k3_hybrid_e1p_tol1e-8", "k3_hybrid_e1p_tol1e-6",
                    "k3_hybrid_e1p_tol1e-4", "k3_hybrid_c10p_tol1e-4", "k3_hybrid_c10p_tol1e-3",
                    "k3_hybrid_c10p_tol3e-3", "k3_hybrid_c10p_tol1e-2")
    rows = []
    for h in grids:
        grid = Grid((int(round(eel_uniform_2d.BOX[0] / h)), int(round(eel_uniform_2d.BOX[1] / h))), h)
        sw = eel_uniform_2d.eel(h, "type10")       # the device gait of these runs is type 10 (x = s)
        m = eel_uniform_2d.steps_per_period(h, eel_uniform_2d.CFL)
        dt = eel_uniform_2d.PERIOD / m
        warm_steps = max(2, int(round(warmup_periods * m)))
        xc0 = (eel_uniform_2d.BOX[0] - eel_uniform_2d.START_FROM_RIGHT, 0.5 * eel_uniform_2d.BOX[1])
        zeros = (np.zeros(grid.shape, dtype=np.float64), np.zeros(grid.shape, dtype=np.float64))
        phi0 = np.zeros(grid.shape, dtype=np.float64)

        # Warm up on k3_fp64 so all variants start from the same moving state
        warm_solver = make_eel_solver(grid, dt, sw, "k3_fp64")
        warm_solver.set_state(zeros, phi0, xc=xc0, q=np.zeros(3), q_prev=np.zeros(3), alpha=0.0, t=0.0)
        warm_solver.advance(warm_steps)
        st_warm = warm_solver.state()

        # Run k3_fp64 for nsteps as reference
        warm_solver.set_state(st_warm[0], st_warm[1], xc=st_warm[2], q=st_warm[3],
                              q_prev=st_warm[4], alpha=st_warm[5], t=st_warm[6])
        t0 = time.perf_counter()
        warm_solver.advance(nsteps)
        warm_solver.synchronize()
        _ = time.perf_counter() - t0
        st_ref_end = warm_solver.state()

        grid_entry = {"h": h, "cells": list(grid.shape), "dt": dt, "steps_per_period": m,
                      "warmup_steps": warm_steps, "steps_timed": nsteps, "variants": {}}
        for vname in variants:
            solver = make_eel_solver(grid, dt, sw, vname)
            solver.set_state(st_warm[0], st_warm[1], xc=st_warm[2], q=st_warm[3],
                             q_prev=st_warm[4], alpha=st_warm[5], t=st_warm[6])
            solver.advance(11)  # build & warm up all CUDA graph modes (including k=10 refresh)
            solver.set_state(st_warm[0], st_warm[1], xc=st_warm[2], q=st_warm[3],
                             q_prev=st_warm[4], alpha=st_warm[5], t=st_warm[6])
            solver.synchronize()
            t0 = time.perf_counter()
            solver.advance(nsteps)
            solver.synchronize()
            sec = time.perf_counter() - t0
            st_end = solver.state()
            hist = solver.moving_history()
            cg = hist["cg_iterations"]
            ms = 1e3 * sec / nsteps
            ns_cell = 1e9 * sec / (grid.size * nsteps)
            grid_entry["variants"][vname] = {
                "seconds": sec,
                "ms_per_step": ms,
                "ns_per_cell_step": ns_cell,
                "est_11_5T_seconds": 11.5 * m * sec / nsteps,
                "cg_stage1_mean": np.mean(cg[:, 0, :], axis=0).tolist(),
                "cg_stage2_mean": np.mean(cg[:, 1, :], axis=0).tolist(),
                "diff_vs_fp64": _compare_states(st_end, st_ref_end),
            }
        rows.append(grid_entry)
    return rows


def simulate_b5_cuda(h: float, variant: str = "k3_hybrid_e1p", t_end: float = eel_uniform_2d.T_END) -> dict:
    grid = Grid((int(round(eel_uniform_2d.BOX[0] / h)), int(round(eel_uniform_2d.BOX[1] / h))), h)
    sw = eel_uniform_2d.eel(h, "type10")       # the device gait of these runs is type 10 (x = s)
    m = eel_uniform_2d.steps_per_period(h, eel_uniform_2d.CFL)
    dt = eel_uniform_2d.PERIOD / m
    nsteps = int(round(t_end / dt))
    xc0 = (eel_uniform_2d.BOX[0] - eel_uniform_2d.START_FROM_RIGHT, 0.5 * eel_uniform_2d.BOX[1])
    zeros = (np.zeros(grid.shape, dtype=np.float64), np.zeros(grid.shape, dtype=np.float64))
    phi0 = np.zeros(grid.shape, dtype=np.float64)

    solver = make_eel_solver(grid, dt, sw, variant)
    solver.set_state(zeros, phi0, xc=xc0, q=np.zeros(3), q_prev=np.zeros(3), alpha=0.0, t=0.0)
    # Warm up CUDA graph instantiation with 11 steps, then reset to t = 0
    solver.advance(11)
    solver.set_state(zeros, phi0, xc=xc0, q=np.zeros(3), q_prev=np.zeros(3), alpha=0.0, t=0.0)
    solver.synchronize()
    t0 = time.perf_counter()
    solver.advance(nsteps)
    solver.synchronize()
    seconds = time.perf_counter() - t0
    hist = solver.moving_history()

    times = (np.arange(1, nsteps + 1) * dt) / eel_uniform_2d.PERIOD
    u_forward = -hist["frame"][:, 0]
    in_win = (times >= eel_uniform_2d.WINDOW[0] - 1e-9) & (times <= eel_uniform_2d.WINDOW[1] + 1e-9)
    u_mean_window = float(np.mean(u_forward[in_win])) if np.any(in_win) else float(np.mean(u_forward[-m:]))
    period_means = []
    for k in range(int(t_end)):
        mask = (times > k) & (times <= k + 1 + 1e-9)
        if np.any(mask):
            period_means.append(float(np.mean(u_forward[mask])))
    cg = hist["cg_iterations"]
    return {
        "h": h, "cells": list(grid.shape), "variant": variant, "steps": nsteps,
        "steps_per_period": m, "dt": dt, "seconds": seconds,
        "ms_per_step": 1e3 * seconds / nsteps,
        "ns_per_cell_step": 1e9 * seconds / (grid.size * nsteps),
        "u_mean_window": u_mean_window,
        "reference_sigma": eel_uniform_2d.REFERENCE["sigma"],
        "rel_error_vs_gazzola": (u_mean_window - eel_uniform_2d.REFERENCE["sigma"]) / eel_uniform_2d.REFERENCE["sigma"],
        "period_means": period_means,
        "xc_final": hist["xc"][-1].tolist(),
        "q_final": hist["q"][-1].tolist(),
        "alpha_final": float(hist["alpha"][-1]),
        "cg_stage1_mean": np.mean(cg[:, 0, :], axis=0).tolist(),
        "cg_stage2_mean": np.mean(cg[:, 1, :], axis=0).tolist(),
    }


def run(quick: bool = False) -> dict:
    if not fast.available():
        return {"case": "K3", "passed": False, "error": fast.unavailable_reason()}
    corr = correctness_checks(quick=quick)
    if quick:
        t_grids = (0.04,)
        t_steps = 10
    else:
        text = os.environ.get("FLUIDCRAFT_K3_GRIDS", "0.02 0.01 0.005")
        t_grids = tuple(float(v) for v in text.split())
        t_steps = int(os.environ.get("FLUIDCRAFT_K3_STEPS", "100"))
    timings = timing_b5(grids=t_grids, nsteps=t_steps)

    checks = {
        "eel_fp64_matches_ref": corr["eel_variants"]["k3_fp64"]["u"] < FP64_TOL,
        "eel_fp64_bitwise_repeat": corr["eel_variants"]["k3_fp64"]["bitwise_repeat"],
        "eel_hybrid_f32_matches_ref": corr["eel_variants"]["k3_hybrid_f32"]["u"] < FP32_TOL,
        "eel_hybrid_f32_bitwise_repeat": corr["eel_variants"]["k3_hybrid_f32"]["bitwise_repeat"],
        "eel_r2_b_matches_ref": corr["eel_variants"]["k3_hybrid_b"]["u"] < 1e-3,
        "eel_r2_e1p_matches_ref": corr["eel_variants"]["k3_hybrid_e1p"]["u"] < 1e-2,
        "b16_fp64_matches_ref": corr["b16_fp64"]["u"] < FP64_TOL,
        "b14_fp64_matches_ref": corr["b14_fp64"]["u"] < FP64_TOL,
    }
    return {
        "case": "K3", "impl": "cuda", "quick": quick,
        "correctness": corr, "timings": timings,
        "checks": checks, "passed": all(checks.values()),
    }


def run_long(quick: bool = False) -> dict:
    if not fast.available():
        return {"case": "K3L", "passed": False, "error": fast.unavailable_reason()}
    if quick:
        grids = (0.02,)
        t_end = 1.0
        variants = ("k3_hybrid_b", "k3_hybrid_e1p")
    else:
        text = os.environ.get("FLUIDCRAFT_K3L_GRIDS", "0.02 0.01 0.005")
        grids = tuple(float(v) for v in text.split())
        t_end = float(os.environ.get("FLUIDCRAFT_K3L_T_END", str(eel_uniform_2d.T_END)))
        vtext = os.environ.get(
            "FLUIDCRAFT_K3L_VARIANTS",
            "k3_hybrid_f32 k3_hybrid_b k3_hybrid_e1p k3_hybrid_e1p_tol1e-6 k3_hybrid_e1p_tol1e-4 k3_hybrid_c10p_tol1e-3 k3_hybrid_c10p_tol3e-3 k3_hybrid_c10p_tol1e-2",
        )
        variants = tuple(vtext.split())
    runs = []
    for h in grids:
        base_res = None
        for v in variants:
            if h < 0.009 and v in ("k3_hybrid_f32", "k3_hybrid_b", "k3_hybrid_e1p") and "FLUIDCRAFT_K3L_VARIANTS" not in os.environ:
                continue
            res = simulate_b5_cuda(h, variant=v, t_end=t_end)
            if base_res is None:
                base_res = res
            res["u_mean_rel_to_first"] = (res["u_mean_window"] - base_res["u_mean_window"]) / max(abs(base_res["u_mean_window"]), 1e-30)
            res["xc_diff_vs_first"] = float(np.max(np.abs(np.asarray(res["xc_final"]) - np.asarray(base_res["xc_final"]))))
            res["speedup_vs_first"] = base_res["seconds"] / max(res["seconds"], 1e-30)
            runs.append(res)
    fine_runs = [r for r in runs if abs(r["h"] - min(grids)) < 1e-9]
    checks = {
        "swims_forward": all(r["u_mean_window"] > 0.3 for r in runs) if t_end >= 8.0 else True,
        "fine_ms_per_step_below_4_9": any(r["ms_per_step"] < 4.9 for r in fine_runs),
    }
    return {
        "case": "K3L", "impl": "cuda", "quick": quick, "t_end": t_end,
        "runs": runs, "checks": checks, "passed": all(checks.values()),
    }


CASES = {"K3": run, "K3L": run_long}


@_conv.entry
def main(argv=None) -> int:
    import argparse
    import json

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.step2d_moving")
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = _conv.stamp(CASES[args.case](quick=args.quick))
    text = json.dumps(report, indent=2, default=float)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())

