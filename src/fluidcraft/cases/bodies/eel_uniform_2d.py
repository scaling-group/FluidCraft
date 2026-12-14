"""B5: the 2D eel of Kern & Koumoutsakos (2006) swimming freely, Re = L^2 / (nu T) = 7142.

Kinematics and profile follow the IB-LBM eel benchmark
(local ``eel_benchmark`` folder, not in this repository: README.md,
make_eel_mesh.py and the solver patch's ``wall_mov.c`` type 10):

* midline in the body frame ``x = s``, ``y = A (s/L + 0.03125) / 1.03125
  sin(2 pi (s/L - t/T)) h(t/T)``, ``A = 0.125 L``, head at ``s = 0``, amplitude
  ramp ``h(x) = x - sin(2 pi x) / (2 pi)`` over the first period;
* half width ``sqrt(2 w_h s - s^2)`` up to ``s_b``, linear to ``w_t`` at
  ``s_t``, linear to zero at the tail, ``w_h = s_b = 0.04 L``,
  ``s_t = 0.95 L``, ``w_t = 0.01 L``;
* neutrally buoyant, from rest in quiescent fluid, heading towards -x.

The outline is ``midline +- w n`` with the exact normal (the IB-LBM used
backward differences between markers), shifted to its centroid; the body
frame moves with the coupled rigid velocity (:mod:`fluidcraft.ref.free_body`).
``kinematics="inextensible"`` takes the same lateral displacement on an
inextensible midline (``theta = arcsin dy/ds``); ``fluidcraft.geometry.swimmers2d.DEFAULT_KINEMATICS``
names the one taken when none is given.

Domain: a periodic box of 10.24 L x 3.84 L in the lab frame (512 x 192 cells
at dx = 0.02 L, sizes of the form 2^k or 3 * 2^k for the multigrid). The
eel starts 2 L from the right edge and covers about 5.5 L in 11.5 periods;
at the end its head is still 3.5 L from the periodic image of its starting
wake. A swimmer in a box starting from rest needs no inflow and no moving
frame, and the periodic box keeps the total momentum exactly (zero for a
neutrally buoyant body).

Reference (Gazzola et al. 2011, Fig. 12a, 2D; curves in the benchmark's
``reference/`` folder): the mean forward speed over ``8 <= t/T <= 11.5`` is
0.5501 L/T with the divergence treatment of the deformation and 0.5031 L/T
without it; the finite-volume curve of Kern & Koumoutsakos gives 0.5429.
"""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.geometry import swimmers2d
from fluidcraft.geometry.swimmers2d import (AMPLITUDE, DEFAULT_KINEMATICS, LENGTH, PERIOD, RAMP_PERIODS, S_B, S_T, W_H,
                                          W_T, eel, eel_lateral, eel_width)
from fluidcraft.ref import swimmer2d
from fluidcraft.ref.free_body import DeformingBody, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import field_snapshots

RE = 7142.0
NU = LENGTH**2 / (RE * PERIOD)

BOX = (10.24, 3.84)
START_FROM_RIGHT = 2.0
T_END = 11.5
WINDOW = (8.0, 11.5)
CFL = 0.25                     # dt = CFL h / (L/T), rounded to an even number of steps per period
WEAK_LINK = 1e-6               # DeformingBody.weak_link: keeps the run without sigma well posed

# Gazzola et al. (2011) Fig. 12a, means over WINDOW and over each period k <= t/T <= k + 1
REFERENCE = {"sigma": 0.5501, "no_sigma": 0.5031, "kern2006": 0.5429}


def steps_per_period(h: float, cfl: float = CFL) -> int:
    return 2 * int(math.ceil(PERIOD / (2.0 * cfl * h)))


def simulate(h: float, sigma: bool = True, t_end: float = T_END, box=BOX,
             kinematics: str | None = None, extension: str = "rigid", cfl: float = CFL,
             swimmer=None, nu: float = NU, weak_link: float = WEAK_LINK, snapshot=None) -> dict:
    """Run one self-propelled swimmer from rest; histories per step and timings.

    ``snapshot = (case, name)`` keeps the final velocity, potential and body
    outline through :func:`fluidcraft.cases.common.field_snapshots.save` (only when
    ``FLUIDCRAFT_FIELDS_DIR`` is set).
    """
    kinematics = swimmers2d.DEFAULT_KINEMATICS if kinematics is None else kinematics
    grid = Grid((int(round(box[0] / h)), int(round(box[1] / h))), h)
    sw = eel(h, kinematics) if swimmer is None else swimmer
    measure = swimmer2d.make_measure(grid, sw, eps=h, extension=extension)
    m = steps_per_period(h, cfl)
    dt = PERIOD / m
    nsteps = int(round(t_end / dt))
    dbody = DeformingBody(measure, 1.0, (0.0, 0.0, 0.0), sigma=sigma, weak_link=weak_link)
    step = make_coupled_step(grid, nu, dt, dbody, None, diagnostics=True)
    zeros = jnp.zeros(grid.shape)
    xc0 = (jnp.asarray(box[0] - START_FROM_RIGHT), jnp.asarray(0.5 * box[1]))
    state = ((zeros, zeros), zeros, xc0, jnp.zeros(3), jnp.zeros(3), jnp.asarray(0.0),
             jnp.asarray(0.0))

    def body_fn(carry, _):
        carry, info = step(carry)
        u = carry[0]
        out = {"xc": jnp.stack(carry[2]), "q": carry[3], "alpha": carry[5],
               "frame": info["frame_velocity"], "correction": info["correction"][0],
               "cg": info["cg_iterations"], "residual": jnp.max(info["cg_residual"]),
               "source": info["net_source"][1],
               "weakest": jnp.min(info["weakest_cell"]), "weak_rhs": jnp.max(info["weak_rhs"]),
               "extent": info["extent"], "momentum": info["momentum"],
               "umax": jnp.maximum(jnp.max(jnp.abs(u[0])), jnp.max(jnp.abs(u[1])))}
        return carry, out

    def march(st):
        return jax.lax.scan(body_fn, st, None, length=nsteps)

    start = time.perf_counter()
    run = jax.jit(march).lower(state).compile()
    compile_seconds = time.perf_counter() - start
    start = time.perf_counter()
    final, hist = jax.block_until_ready(run(state))
    seconds = time.perf_counter() - start
    hist = {k: np.asarray(v) for k, v in hist.items()}
    if snapshot is not None and field_snapshots.enabled():
        u, phi, xc, _, _, orientation, t = final
        field_snapshots.save(snapshot[0], snapshot[1], grid, u, p=phi,
                    sdf=measure(xc, orientation, t).dist_c, time=float(t), h=h, sigma=sigma,
                    kinematics=kinematics, extension=extension, p_kind="step potential",
                    length_unit="L", time_unit="T")
    return {"grid": grid, "h": h, "dt": dt, "steps": nsteps, "steps_per_period": m,
            "sigma": sigma, "kinematics": kinematics, "extension": extension, "box": list(box),
            "window": list(measure.window), "reach": measure.reach, "radius": measure.radius,
            "points": int(sw.s.size), "x0": [float(c) for c in xc0], "hist": hist,
            "weak_link": weak_link, "seconds": seconds, "compile_seconds": compile_seconds}


def _x_at(sim: dict, t: float) -> np.ndarray:
    """Centroid at time t (a step boundary), the start for t = 0."""
    k = int(round(t / sim["dt"]))
    if k == 0:
        return np.asarray(sim["x0"])
    return sim["hist"]["xc"][k - 1]


def mean_speed(sim: dict, a: float, b: float) -> float:
    """Mean forward speed (towards -x) over a <= t <= b, from the centroid's displacement."""
    return float(-(_x_at(sim, b)[0] - _x_at(sim, a)[0]) / (b - a))


def summary(sim: dict, every: float = 0.05, window=WINDOW) -> dict:
    hist, dt = sim["hist"], sim["dt"]
    t_end = sim["steps"] * dt
    finite = bool(all(np.all(np.isfinite(v)) for v in hist.values()))
    periods = [mean_speed(sim, k, k + 1) for k in range(int(math.floor(t_end + 1e-9)))]
    m = sim["steps_per_period"]
    # the momentum velocity q (end of each step) and the rigid part c removed from u_def
    momentum_periods = [float(np.mean(-hist["q"][k * m:(k + 1) * m, 0])) for k in range(len(periods))]
    correction_periods = [float(np.mean(hist["correction"][k * m:(k + 1) * m, 0]))
                          for k in range(len(periods))]
    stride = max(1, int(round(every / dt)))
    sel = slice(stride - 1, None, stride)
    cg = hist["cg"]
    cells = sim["grid"].size
    full = t_end >= window[1] - 1e-9
    w0, w1 = (int(round(window[0] / dt)), int(round(window[1] / dt))) if full else (0, 0)
    row = {
        "h": sim["h"], "sigma": sim["sigma"], "kinematics": sim["kinematics"],
        "extension": sim["extension"], "box": sim["box"], "weak_link": sim["weak_link"],
        "cells": list(sim["grid"].shape), "midline_points": sim["points"],
        "dt": dt, "steps": sim["steps"], "t_end": t_end,
        "u_mean_window": mean_speed(sim, *window) if full else None,
        "u_momentum_mean_window": float(np.mean(-hist["q"][w0:w1, 0])) if full else None,
        "u_mean_last_period": periods[-1] if periods else None,
        "u_momentum_last_period": momentum_periods[-1] if periods else None,
        "lateral_drift": float(_x_at(sim, t_end)[1] - sim["x0"][1]),
        "heading_mean_last_period_deg": float(np.degrees(np.mean(
            hist["alpha"][-sim["steps_per_period"]:]))),
        "finite": finite,
        "umax_max": float(np.max(hist["umax"])),
        "momentum_abs_max": float(np.max(np.abs(hist["momentum"]))),
        "correction_linear_abs_max": float(np.max(np.abs(hist["correction"][:, :2]))),
        "correction_angular_abs_max": float(np.max(np.abs(hist["correction"][:, 2]))),
        "extent_max": float(np.max(hist["extent"])), "reach": sim["reach"],
        "cg_iterations_mean": float(np.mean(cg)), "cg_iterations_max": int(np.max(cg)),
        "cg_residual_max": float(np.max(hist["residual"])),
        "net_source_abs_max": float(np.max(np.abs(hist["source"]))),
        "weakest_live_cell": float(np.min(hist["weakest"])),
        "weak_cell_rhs_max": float(np.max(hist["weak_rhs"])),
        "seconds": sim["seconds"], "compile_seconds": sim["compile_seconds"],
        "ms_per_step": 1e3 * sim["seconds"] / sim["steps"],
        "ns_per_cell_step": 1e9 * sim["seconds"] / (cells * sim["steps"]),
    }
    history = {"t": (dt * np.arange(1, sim["steps"] + 1))[sel].tolist(),
               "u_forward": (-hist["frame"][sel, 0]).tolist(),
               "v_lateral": hist["frame"][sel, 1].tolist(),
               "omega": hist["frame"][sel, 2].tolist(),
               "alpha": hist["alpha"][sel].tolist(),
               "correction_x": hist["correction"][sel, 0].tolist(),
               "cg_max": np.max(hist["cg"], axis=(1, 2))[sel].tolist()}
    return {"row": row, "period_means": periods, "momentum_period_means": momentum_periods,
            "correction_x_period_means": correction_periods, "history": history}


