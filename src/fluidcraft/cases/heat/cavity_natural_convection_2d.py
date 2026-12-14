"""cavity_natural_convection_2d.run: the differentially heated square cavity.

Air (Pr = 0.71) in a square cavity of height H = 1, the wall x = 0 at theta = +1/2,
the wall x = 1 at -1/2, top and bottom adiabatic, no slip on all four walls.
Units of Le Quere (1991, p. 30): velocity (kappa / H) Ra^0.5, time
(H^2 / kappa) Ra^-0.5, so ``nu = Pr / sqrt(Ra)``, ``kappa = 1 / sqrt(Ra)`` and
the buoyancy ``a = Pr theta e_z``. Velocities are reported times sqrt(Ra), in
the units kappa / H of de Vahl Davis (1983) and Hortmann et al. (1990).

* ``walls="domain"`` (reported as case ``N1``): the four walls are the sides of the grid.
* ``walls="immersed"`` (reported as case ``N1B``): the hot and the cold wall are immersed
  isothermal bodies (temperature: the isothermal bodies of
  :mod:`fluidcraft.ref.heat`; velocity: BDIM with the wall shift), placed
  ``offset`` cells off the faces; ``margin`` cells of body on either side.
  Top and bottom stay sides of the grid.
* ``walls="stratified"`` / ``"stratified_immersed"`` (NH, the fluid at rest; run by the tests):
  top at +1/2, bottom at -1/2, the vertical walls adiabatic (sides of the grid
  or immersed adiabatic bodies), start at rest on the linear profile.

Quantities (section 6.1): local Nusselt number on the hot wall from the
discrete wall flux (domain walls: ``2 (theta_w - theta_1) / h``; immersed
walls: the heat rate of the held cells per row), its mean ``Nu0`` and the
cold-wall and mid-plane means; the maximum of the local Nusselt number and of
the velocities on the mid-lines from a parabola through the largest grid value
and its two neighbours; stream function at the centre and its maximum.

Verdict (finest grid; section 7): inside the range of the sources counts as
reliable; outside, the relative distance to the nearest end is sorted below
1 %, 1 to 5 %, above 5 %; positions inside the range widened by 0.0005, else
the absolute distance sorted at 0.002 and 0.01. Ra = 1e3 has one source and
is reported only. Observed order, extrapolated value and GCI over the three
grids, E and u_val are reported.

Two routes: ``python -m fluidcraft.cases.heat.cavity_natural_convection_2d`` (unchanged), and ``fluidcraft score
cavity_natural_convection_2d.run`` / ``--spec case.toml`` through ``KNOBS["run"]`` (:func:`run`: the grids of
``n`` coarse to fine, each finer one started from the coarser state, as
:func:`run_ra`).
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

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import buoyancy, heat
from fluidcraft.ref.bdim import measure, wall_offset_cells
from fluidcraft.ref.boundary import Side, make_bounded_immersed_step, make_fill, poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import make_preconditioner
from fluidcraft.cases.common import convection_scheme as _conv
from fluidcraft.cases.common import heat_runs
from fluidcraft.cases.heat.heated_cylinder_2d import gci

PRANDTL = 0.71
SPEED_BOUND = 0.3          # bound of |u| in the units here (the sources give at most 0.221)
COURANT = 0.25
DIFFUSION_SAFETY = 0.5     # dt <= safety h^2 / (4 nu)
EPS_CELLS = 1.0
GRIDS = {1e3: (32, 64, 128), 1e4: (64, 128, 256), 1e5: (64, 128, 256), 1e6: (128, 256, 512)}
T_MAX = {1e3: 200.0, 1e4: 400.0, 1e5: 600.0, 1e6: 800.0, 1e7: 1500.0, 1e8: 2500.0}

# Published values, velocities in kappa / H, positions in H; Nu on the hot wall x = 0.
# dVD: de Vahl Davis (1983), Table V, p. 256. HPS: Hortmann, Peric
# & Scheuerer (1990), Table IV, p. 202 (positions: Table III, finest grid, pp. 201-202; Nu_max on the
# cold wall, the hot-wall position is 1 - y_Nu). LQ: Le Quere (1991), Table 1, p. 33 (72 modes) times
# sqrt(Ra); Tables 2 and 3 for Ra = 1e7 and 1e8 (finest column).
SOURCES = {
    1e3: {"dVD": {"nu0": 1.117, "nu_max": (1.505, 0.092), "u_max": (3.649, 0.813), "w_max": (3.697, 0.178),
                  "nu_bar": 1.118, "nu_half": 1.118, "psi_mid": 1.174, "nu_min": (0.692, 1.0)}},
    1e4: {"dVD": {"nu0": 2.238, "nu_max": (3.528, 0.143), "u_max": (16.178, 0.823), "w_max": (19.617, 0.119),
                  "nu_bar": 2.243, "nu_half": 2.243, "psi_mid": 5.071, "nu_min": (0.586, 1.0)},
          "HPS": {"nu0": 2.24475, "nu_max": (3.53087, 1.0 - 0.85399), "u_max": (16.1802, 0.82551),
                  "w_max": (19.6295, 0.12009)}},
    1e5: {"dVD": {"nu0": 4.509, "nu_max": (7.717, 0.081), "u_max": (34.73, 0.855), "w_max": (68.59, 0.066),
                  "nu_bar": 4.519, "nu_half": 4.519, "psi_mid": 9.111, "psi_max": 9.612, "nu_min": (0.729, 1.0)},
          "HPS": {"nu0": 4.52164, "nu_max": (7.72013, 1.0 - 0.91767), "u_max": (34.7399, 0.85535),
                  "w_max": (68.6396, 0.06602)}},
    1e6: {"dVD": {"nu0": 8.817, "nu_max": (17.925, 0.0378), "u_max": (64.63, 0.850), "w_max": (219.36, 0.0379),
                  "nu_bar": 8.800, "nu_half": 8.799, "psi_mid": 16.32, "psi_max": 16.750, "nu_min": (0.989, 1.0)},
          "HPS": {"nu0": 8.82513, "nu_max": (17.536, 1.0 - 0.96098), "u_max": (64.8367, 0.85036),
                  "w_max": (220.461, 0.03887)},
          "LQ": {"nu0": 8.8252, "nu_max": (17.5360, 0.039), "u_max": (64.8344, 0.850), "w_max": (220.559, 0.038),
                 "nu_half": 8.8252, "psi_mid": 16.3864, "nu_min": (0.97946, 1.0)}},
    1e7: {"LQ": {"nu0": 16.523, "nu_max": (39.3947, 0.018), "u_max": (4.69862e-2 * 10 ** 3.5, 0.879),
                 "w_max": (0.221118 * 10 ** 3.5, 0.021)}},
    1e8: {"LQ": {"nu0": 30.225, "nu_max": (87.2355, 0.008), "u_max": (3.21875e-2 * 1e4, 0.928),
                 "w_max": (0.222239 * 1e4, 0.012)}},
}
DVD_ERROR = {1e3: 1e-3, 1e4: 2e-3, 1e5: 3e-3, 1e6: 1e-2}      # dVD Table VII, p. 261
# the accuracy each source states for its own values (reported beside the verdict, not used in it)
SOURCE_ERRORS = {
    "dVD": "estimated error 0.1 %, 0.2 %, 0.3 %, 1 % at Ra = 1e3 to 1e6 (Table VII, p. 261); Nu_max at 1e6 "
           "from a separate extrapolation the author calls exceptionally sensitive (p. 255)",
    "HPS": "believed accurate to within 0.01 % (summary and p. 203); positions are grid-node values of the finest grid",
    "LQ": "Table 4 (p. 37) restricted to the third decimal, all digits believed exact; Table 1 converged to the "
          "printed digits between 64 and 72 modes; positions to +-0.0005 (p. 34)",
}
JUDGED = ("nu0", "nu_max", "u_max", "w_max")


# ----------------------------------------------------------------------------- set-up


def configure(ra: float, n: int, walls: str = "domain", prandtl: float = PRANDTL, offset: float = 0.3,
              momentum: str | None = None, scheme: str = "limited", tol_flow: float = 1e-9) -> dict:
    margin, tol_heat = 8, 1e-10      # cells of body on either side of an immersed cavity; temperature solve tolerance
    if walls not in ("domain", "immersed", "stratified", "stratified_immersed"):
        raise ValueError(f"unknown walls {walls!r}")
    h = 1.0 / n
    nu, kappa = prandtl / math.sqrt(ra), 1.0 / math.sqrt(ra)
    dt = min(DIFFUSION_SAFETY * h * h / (4.0 * nu), COURANT * h / SPEED_BOUND)
    immersed = walls in ("immersed", "stratified_immersed")
    if immersed:
        grid = Grid.bounded((n + 2 * margin, n), h, align=16)
        x0 = (margin + offset) * h
    else:
        grid = Grid.bounded((n, n), h, align=16)
        x0 = 0.0
    return {"ra": ra, "n": n, "walls": walls, "immersed": immersed, "prandtl": prandtl, "offset": offset if immersed else 0.0,
            "margin": margin if immersed else 0, "grid": grid, "h": h, "nu": nu, "kappa": kappa, "dt": dt,
            "sigma": nu * dt / h**2, "x0": x0, "momentum": momentum, "scheme": scheme,
            "courant": SPEED_BOUND * dt / h, "limiter_beta": heat.limiter_bound(SPEED_BOUND * dt / h),
            "tol_flow": tol_flow, "tol_heat": tol_heat, "fourier": kappa * dt / h**2}


def _slab(sign: float, x_wall: float):
    """SDF of the half plane beyond a vertical wall, positive in the cavity: ``sign (x - x_wall)``."""
    def sdf(points):
        x = np.asarray(points[0], dtype=np.float64)
        return sign * (x - x_wall), (np.full_like(x, sign), np.zeros_like(x))
    return sdf


def _cavity_sdf(x0: float):
    def sdf(points):
        x = np.asarray(points[0], dtype=np.float64)
        dh, dc = x - x0, x0 + 1.0 - x
        hot = dh <= dc
        return np.where(hot, dh, dc), (np.where(hot, 1.0, -1.0), np.zeros_like(x))
    return sdf


def _far(points):
    return (np.full_like(np.asarray(points[0], dtype=np.float64), 1e3),
            (np.ones_like(points[0]), np.zeros_like(points[0])))


def _at_rest(points):
    return (np.zeros_like(points[0]), np.zeros_like(points[0]))


def build(cfg: dict) -> dict:
    grid, h, dt, x0 = cfg["grid"], cfg["h"], cfg["dt"], cfg["x0"]
    walls = cfg["walls"]
    bc_u = ((Side("wall"), Side("wall")), (Side("wall"), Side("wall")))
    stratified = walls.startswith("stratified")
    if stratified:
        bc_t = ((heat.Side("flux", 0.0), heat.Side("flux", 0.0)),
                (heat.Side("dirichlet", -0.5), heat.Side("dirichlet", 0.5)))
    else:
        bc_t = ((heat.Side("dirichlet", 0.5), heat.Side("dirichlet", -0.5)),
                (heat.Side("flux", 0.0), heat.Side("flux", 0.0)))
    bodies = ()
    if cfg["immersed"]:
        imm = measure(grid, _cavity_sdf(x0), _at_rest, EPS_CELLS, cfg["sigma"])
        kind = "flux" if stratified else "isothermal"
        bodies = (heat.Body(kind, _slab(1.0, x0), 0.0 if stratified else 0.5),
                  heat.Body(kind, _slab(-1.0, x0 + 1.0), 0.0 if stratified else -0.5))
    else:
        imm = measure(grid, _far, _at_rest, EPS_CELLS)
    th = heat.coefficients(grid, bc_t, kf=cfg["kappa"], bodies=bodies, eps_cells=EPS_CELLS)
    flow = make_bounded_immersed_step(grid, cfg["nu"], dt, bc_u, convection=cfg["momentum"], tol=cfg["tol_flow"])
    stages = heat.make_stages(grid, bc_t, th, dt, cfg["scheme"], conduction="implicit", tol=cfg["tol_heat"],
                              precond="jacobi", courant=cfg["courant"])
    force = buoyancy.face_force(grid, (0.0, -1.0), beta=cfg["prandtl"])
    step = buoyancy.make_step(flow, stages, force)
    op = heat.make_operators(grid, bc_t, th, cfg["scheme"], cfg["courant"])
    xc, yc = grid.centres()
    xs = xc - x0                                    # cavity coordinate
    fluid = np.asarray(th.free) & (xs > 0.0) & (xs < 1.0)

    def segment(u, phi, t, steps):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)

        def body(carry, _):
            u, phi, t, lo, hi, cg_t, cg_u, sum_t, sum_u = carry
            u, phi, t, info = step(u, phi, t, imm, precond)
            it_t = info["heat_iterations"].astype(jnp.int32)
            it_u = info["flow"]["iterations"].astype(jnp.int32)
            return (u, phi, t, jnp.minimum(lo, jnp.where(fluid, t, jnp.inf).min()),
                    jnp.maximum(hi, jnp.where(fluid, t, -jnp.inf).max()),
                    jnp.maximum(cg_t, it_t.max()), jnp.maximum(cg_u, it_u.max()),
                    sum_t + it_t.sum().astype(jnp.int32), sum_u + it_u.sum().astype(jnp.int32)), None

        zero = jnp.zeros((), dtype=jnp.int32)
        start = (u, phi, t, jnp.full((), jnp.inf, dtype=t.dtype), jnp.full((), -jnp.inf, dtype=t.dtype), zero, zero,
                 zero, zero)
        out, _ = jax.lax.scan(body, start, None, length=steps)
        return out

    if stratified:
        start_t = np.clip(yc - 0.5, -0.5, 0.5)
    else:
        start_t = np.clip(0.5 - xs, -0.5, 0.5)
    fill_u = make_fill(grid, bc_u)
    return {"flow": flow, "stages": stages, "step": step, "segment": segment, "imm": imm, "th": th, "op": op,
            "bc_t": bc_t, "bc_u": bc_u, "fill_u": fill_u, "fluid": fluid, "force": force,
            "start_t": jnp.asarray(np.where(np.asarray(th.held), np.asarray(th.value), start_t)),
            "start_u": fill_u((jnp.zeros(grid.shape), jnp.zeros(grid.shape)))}


# ----------------------------------------------------------------------------- measurements


def vertex(values, positions) -> tuple[float, float, int]:
    """Largest value of a sampled curve and its position, from a parabola through the largest sample and its neighbours."""
    v = np.asarray(values, dtype=np.float64)
    k = int(np.argmax(v))
    if k == 0 or k == len(v) - 1:
        return float(v[k]), float(positions[k]), k
    fm, f0, fp = v[k - 1], v[k], v[k + 1]
    den = fm - 2.0 * f0 + fp
    delta = 0.5 * (fm - fp) / den if den != 0.0 else 0.0
    step = positions[k + 1] - positions[k]
    return float(f0 - 0.25 * (fm - fp) * delta), float(positions[k] + delta * step), k


def measure_state(cfg: dict, parts: dict, u, t) -> dict:
    grid, h, kappa, x0, n = cfg["grid"], cfg["h"], cfg["kappa"], cfg["x0"], cfg["n"]
    g0, g1 = grid.ghost
    scale = math.sqrt(cfg["ra"])
    tn = np.asarray(t)
    un, vn = np.asarray(u[0]), np.asarray(u[1])
    rows = slice(g1, g1 + n)
    z = (np.arange(n) + 0.5) * h
    out = {}
    if not cfg["immersed"]:
        local_hot = 2.0 * (0.5 - tn[g0, rows]) / h
        local_cold = 2.0 * (tn[g0 + n - 1, rows] + 0.5) / h
    else:
        res = np.asarray(parts["op"]["residual"](t, u))
        held = np.asarray(parts["th"].held)
        xs = grid.centres()[0] - x0
        hot, cold = held & (xs < 0.5), held & (xs > 0.5)
        local_hot = -h * np.where(hot, res, 0.0).sum(axis=0)[rows] / kappa
        local_cold = h * np.where(cold, res, 0.0).sum(axis=0)[rows] / kappa
        out["nu0_heat_rate"] = float(heat.heat_rate(jnp.asarray(res), parts["th"], grid, jnp.asarray(hot))) / kappa
    # the face column at (or, immersed, nearest below) the vertical mid-line, and the weight to the next one
    xf = (cfg["margin"] + 0.5 * n) * h if cfg["immersed"] else 0.5
    i_mid = g0 + int(round(xf / h))
    flux = un[i_mid, rows] * 0.5 * (tn[i_mid - 1, rows] + tn[i_mid, rows]) - kappa * (tn[i_mid, rows] - tn[i_mid - 1, rows]) / h
    out.update({"nu0": float(h * local_hot.sum()), "nu_cold": float(h * local_cold.sum()),
                "nu_half": float(h * flux.sum() / kappa), "nu_half_x": float(xf - x0)})
    val, pos, _ = vertex(local_hot, z)
    out["nu_max"] = [val, pos]
    k = int(np.argmin(local_hot))
    out["nu_min"] = [float(local_hot[k]), float(z[k])]
    # u on the vertical mid-line x = x0 + 1/2: faces at x = (i - g0) h
    s = (x0 + 0.5) / h
    i_a = g0 + int(math.floor(s + 1e-12))
    w = s - math.floor(s + 1e-12)
    u_line = (1.0 - w) * un[i_a, rows] + w * un[i_a + 1, rows]
    val, pos, _ = vertex(u_line * scale, z)
    out["u_max"] = [val, pos]
    # w on the horizontal mid-line z = 1/2: the y-faces of row g1 + n/2, at the cell centres in x
    j_mid = g1 + n // 2
    xcell = (np.arange(grid.shape[0]) - g0 + 0.5) * h - x0
    inside = (xcell > 0.0) & (xcell < 1.0)
    val, pos, _ = vertex(vn[inside, j_mid] * scale, xcell[inside])
    out["w_max"] = [val, pos]
    # stream function on the grid nodes of the face columns inside the cavity, zero on the bottom
    cols = np.nonzero(((np.arange(grid.shape[0]) - g0) * h - x0 > -1e-12)
                      & ((np.arange(grid.shape[0]) - g0) * h - x0 < 1.0 + 1e-12))[0]
    psi = np.concatenate([np.zeros((len(cols), 1)), np.cumsum(un[cols][:, rows], axis=1) * h], axis=1) * scale
    psi_line = np.concatenate([[0.0], np.cumsum(u_line) * h]) * scale
    out["psi_mid"] = float(abs(psi_line[n // 2]))
    out["psi_max"] = float(np.abs(psi).max())
    fluid = parts["fluid"]
    out["theta_min"], out["theta_max"] = float(tn[fluid].min()), float(tn[fluid].max())
    out["local"] = {"z": z.tolist(), "nu_hot": local_hot.tolist(), "nu_cold": local_cold.tolist(),
                    "u_mid": (u_line * scale).tolist(),
                    "x": xcell[inside].tolist(), "w_mid": (vn[inside, j_mid] * scale).tolist()}
    return out


# ----------------------------------------------------------------------------- marching


def _sample(grid: Grid, a, points, offset) -> np.ndarray:
    """Multilinear interpolation of a stored array whose samples sit at ``(index - ghost + offset_d) h``."""
    a = np.asarray(a)
    index, weight = [], []
    for d in range(grid.ndim):
        x = np.asarray(points[d], dtype=np.float64) / grid.h - offset[d] + grid.ghost[d]
        i0 = np.clip(np.floor(x).astype(np.int64), 0, grid.shape[d] - 2)
        index.append(i0)
        weight.append(np.clip(x - i0, 0.0, 1.0))
    out = np.zeros(np.shape(index[0]))
    for corner in np.ndindex(*(2,) * grid.ndim):
        w = np.ones_like(out)
        idx = []
        for d, c in enumerate(corner):
            w = w * (weight[d] if c else 1.0 - weight[d])
            idx.append(index[d] + c)
        out = out + w * a[tuple(idx)]
    return out


def transfer(cfg_from: dict, parts_from: dict, u, t, cfg_to: dict, parts_to: dict):
    """The state of one grid interpolated onto another (cavity coordinates); the first step projects it."""
    gf, gt = cfg_from["grid"], cfg_to["grid"]
    shift = cfg_from["x0"] - cfg_to["x0"]
    tf = parts_from["op"]["state"](t)
    xc, yc = gt.centres()
    tt = _sample(gf, tf, (xc + shift, yc), (0.5, 0.5))
    held = np.asarray(parts_to["th"].held)
    tt = np.where(held, np.asarray(parts_to["th"].value), tt)
    uu = []
    for d in range(2):
        xf, yf = gt.faces(d)
        off = (0.0, 0.5) if d == 0 else (0.5, 0.0)
        uu.append(jnp.asarray(_sample(gf, u[d], (xf + shift, yf), off)))
    return parts_to["fill_u"](tuple(uu)), jnp.asarray(tt)


def simulate(cfg: dict, parts: dict, u=None, t=None, t_min: float = 20.0, t_max: float | None = None,
             chunk_time: float = 2.0, steady: float = 1e-7, budget_minutes: float | None = None, log=None):
    """March to the steady state; returns ``(row, u, t)``.

    Steady: the relative changes of ``nu0``, ``nu_cold``, ``u_max`` and ``w_max``
    between the ends of consecutive chunks, per unit time, all below
    ``steady`` three times in a row, not before ``t_min``.
    """
    grid, dt = cfg["grid"], cfg["dt"]
    t_max = T_MAX.get(cfg["ra"], 800.0) if t_max is None else t_max
    per_chunk = int(math.ceil(chunk_time / dt))
    span = per_chunk * dt
    run = jax.jit(lambda u, phi, t: parts["segment"](u, phi, t, per_chunk))
    u = parts["start_u"] if u is None else u
    t = parts["start_t"] if t is None else t
    phi = jnp.zeros(grid.shape)
    now, steps, met, prev, stopped = 0.0, 0, 0, None, "t_max"
    lo, hi, cg_t, cg_u, sum_t, sum_u = math.inf, -math.inf, 0, 0, 0, 0
    history, seconds = [], 0.0
    wall_start = time.perf_counter()
    while now < t_max - 1e-9:
        a = time.perf_counter()
        u, phi, t, clo, chi, it_t, it_u, s_t, s_u = jax.block_until_ready(run(u, phi, t))
        if steps:
            seconds += time.perf_counter() - a
        now += span
        steps += per_chunk
        lo, hi = min(lo, float(clo)), max(hi, float(chi))
        cg_t, cg_u = max(cg_t, int(it_t)), max(cg_u, int(it_u))
        sum_t, sum_u = sum_t + int(s_t), sum_u + int(s_u)
        m = measure_state(cfg, parts, u, t)
        cur = {"t": now, "nu0": m["nu0"], "nu_cold": m["nu_cold"], "u_max": m["u_max"][0], "w_max": m["w_max"][0]}
        history.append(cur)
        if not all(np.isfinite(cur[k]) for k in ("nu0", "nu_cold", "u_max", "w_max")):
            stopped = "not finite"
            break
        if prev is not None:
            rate = max(abs(cur[k] - prev[k]) / max(abs(cur[k]), 1e-300) for k in ("nu0", "nu_cold", "u_max", "w_max")) / span
            cur["relative_change_per_time"] = rate
            met = met + 1 if rate < steady else 0
        prev = cur
        if met >= 3 and now >= t_min:
            stopped = "steady"
            break
        if budget_minutes is not None and time.perf_counter() - wall_start > 60.0 * budget_minutes:
            stopped = "budget"
            break
    m = measure_state(cfg, parts, u, t)
    row = {k: cfg[k] for k in ("ra", "n", "walls", "prandtl", "offset", "margin", "h", "nu", "kappa", "dt", "sigma",
                               "x0", "scheme", "courant", "limiter_beta", "fourier", "tol_flow", "tol_heat")}
    from fluidcraft.ref import ops
    row.update({"momentum_convection": ops.convection_name(cfg["momentum"]), "stored": list(grid.shape),
                "wall_shift_cells": wall_offset_cells(cfg["sigma"], EPS_CELLS) if cfg["immersed"] else None,
                "t_end": now, "steps": steps, "stopped": stopped, "steady": stopped == "steady",
                "ms_per_step": 1e3 * seconds / max(steps - per_chunk, 1), "wall_seconds": time.perf_counter() - wall_start,
                "cg_heat_max": cg_t, "cg_flow_max": cg_u,
                "cg_heat_mean_per_solve": sum_t / max(2 * steps, 1), "cg_flow_mean_per_solve": sum_u / max(2 * steps, 1),
                "solves_per_step": {"heat": 2, "flow": 2}, "compile_and_first_chunk_excluded": True,
                "device": str(jax.devices()[0].device_kind) if jax.devices() else None,
                "below_cold_whole_run": -0.5 - lo, "above_hot_whole_run": hi - 0.5,
                "history": history[-40:], **m})
    row["nu_balance"] = (row["nu0"] - row["nu_cold"]) / row["nu0"]
    if log is not None:
        log(f"n1 Ra={cfg['ra']:.0e} {cfg['walls']} N={cfg['n']}: Nu0 {m['nu0']:.5f} cold {m['nu_cold']:.5f} "
            f"half {m['nu_half']:.5f} Numax {m['nu_max'][0]:.4f}@{m['nu_max'][1]:.4f} umax {m['u_max'][0]:.4f}@{m['u_max'][1]:.4f} "
            f"wmax {m['w_max'][0]:.4f}@{m['w_max'][1]:.4f} {stopped} t={now:.0f} steps={steps} {row['ms_per_step']:.2f} ms/step "
            f"cg {cg_t}/{cg_u} extrema {row['below_cold_whole_run']:.1e} {row['above_hot_whole_run']:.1e}")
    return row, u, t


# ----------------------------------------------------------------------------- verdict


def tier(rel: float) -> str:
    a = abs(rel)
    return "below 1%" if a < 0.01 else ("1 to 5%" if a <= 0.05 else "above 5%")


def judge(ra: float, values: dict) -> dict:
    """The verdict of one finest-grid row against the sources (section 7)."""
    src = SOURCES.get(ra, {})
    single = len(src) < 2
    # an accuracy verdict needs three independent sources (only Ra = 1e6 here). An earlier
    # version read "at least two", so the reports of Ra = 1e4 and 1e5 carry judged = true.
    out = {"sources": sorted(src), "judged": len(src) >= 3 and ra <= 1e6}
    for q in JUDGED:
        vals, poss = [], []
        for name, table in src.items():
            if q not in table:
                continue
            item = table[q]
            if isinstance(item, tuple):
                vals.append(item[0])
                poss.append(item[1])
            else:
                vals.append(item)
        s = values[q][0] if isinstance(values[q], list) else values[q]
        lo, hi = min(vals), max(vals)
        entry = {"value": s, "range": [lo, hi]}
        if lo <= s <= hi:
            entry.update({"inside": True, "relative_outside": 0.0, "tier": "inside"})
        else:
            end = hi if s > hi else lo
            rel = (s - end) / end
            entry.update({"inside": False, "relative_outside": rel, "tier": tier(rel)})
        entry["relative_to_each"] = {name: (s - (t[q][0] if isinstance(t[q], tuple) else t[q])) /
                                     (t[q][0] if isinstance(t[q], tuple) else t[q]) for name, t in src.items() if q in t}
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        if single and "dVD" in src and ra in DVD_ERROR:
            half = DVD_ERROR[ra] * abs(lo)
        entry["E"] = s - mid
        entry["u_D"] = half
        if poss:
            p = values[q][1]
            plo, phi_ = min(poss) - 5e-4, max(poss) + 5e-4
            if plo <= p <= phi_:
                pe = {"inside": True, "distance": 0.0, "tier": "inside"}
            else:
                dist = p - phi_ if p > phi_ else p - plo
                pe = {"inside": False, "distance": dist,
                      "tier": "no issue" if abs(dist) <= 0.002 else ("listed" if abs(dist) <= 0.01 else "stated")}
            pe.update({"position": p, "range": [min(poss), max(poss)]})
            entry["position"] = pe
        out[q] = entry
    return out


def convergence(rows: list) -> dict:
    """Observed order, extrapolated value and fine-grid GCI over three grids, per judged quantity."""
    sizes = [r["n"] for r in rows]
    out = {}
    for q in JUDGED + ("nu_half", "nu_cold", "psi_mid", "psi_max"):
        vals = [r[q][0] if isinstance(r[q], list) else r[q] for r in rows]
        out[q] = {"values": vals, **gci(vals, sizes)} if len(rows) == 3 else {"values": vals}
        if q in JUDGED and isinstance(rows[0][q], list):
            out[q + "_position"] = {"values": [r[q][1] for r in rows]}
    return out


# ----------------------------------------------------------------------------- driver


def run_ra(ra: float, walls: str = "domain", grids=None, offset: float = 0.3, momentum=None,
           out_dir=None, budget_minutes=None, t_max=None, start_from=None, log=print,
           prandtl: float = PRANDTL) -> dict:
    """Coarse to fine on the grids of ``ra``: the finest of each a start for the next. A Rayleigh number
    without sources (``SOURCES``) gets no verdict."""
    grids = GRIDS[ra] if grids is None else grids
    rows, prev = [], None
    tag = f"n1_ra{ra:.0e}_{walls}" + (f"_off{offset:g}" if walls == "immersed" else "")
    if momentum is not None:
        tag += f"_{momentum}"
    if start_from is not None:
        # the rows of an earlier report on the coarser grids, and the kept field of its finest grid as the start
        earlier = json.loads(Path(start_from).read_text(encoding="utf-8"))
        rows = list(earlier["rows"])
        n_prev = rows[-1]["n"]
        cfg_prev = configure(ra, n_prev, walls, prandtl=prandtl, offset=offset, momentum=momentum)
        parts_prev = build(cfg_prev)
        kept = np.load(Path(start_from).parent / "fields" / f"{tag}_n{n_prev}.npz")
        prev = (cfg_prev, parts_prev, (jnp.asarray(kept["u0"], dtype=jnp.float64), jnp.asarray(kept["u1"], dtype=jnp.float64)),
                jnp.asarray(kept["T"], dtype=jnp.float64))
    for k, n in enumerate(grids):
        cfg = configure(ra, n, walls, prandtl=prandtl, offset=offset, momentum=momentum)
        parts = build(cfg)
        u0 = t0 = None
        if prev is not None:
            u0, t0 = transfer(prev[0], prev[1], prev[2], prev[3], cfg, parts)
        budget = None if budget_minutes is None else budget_minutes[k] if isinstance(budget_minutes, (list, tuple)) else budget_minutes
        row, u, t = simulate(cfg, parts, u0, t0, budget_minutes=budget, t_max=t_max, log=log)
        row["started_from"] = None if prev is None else prev[0]["n"]
        rows.append(row)
        prev = (cfg, parts, u, t)
        if out_dir is not None:
            g0, g1 = cfg["grid"].ghost
            heat_runs.save_field(out_dir, f"{tag}_n{n}", T=np.asarray(t), u0=np.asarray(u[0]), u1=np.asarray(u[1]),
                               h=cfg["h"], x0=cfg["x0"], ghost=np.array([g0, g1]), n=n,
                               held=np.asarray(parts["th"].held),
                               meta=np.array(f"N1 cavity, Ra {ra:.0e}, {walls} walls, N = {n}, t = {row['t_end']:.0f}"))
    report = {"case": "N1B" if walls == "immersed" else "N1", "ra": ra, "walls": walls, "rows": rows,
              "convergence": convergence(rows), "source_errors": {k: SOURCE_ERRORS[k] for k in SOURCES.get(ra, {})},
              "environment": heat_runs.environment(), "sources": {k: {q: list(v) if isinstance(v, tuple) else v
                                                                for q, v in t.items()} for k, t in SOURCES.get(ra, {}).items()}}
    fine = rows[-1]
    verdict = judge(ra, fine) if ra in SOURCES else {"sources": [], "judged": False}
    for q in JUDGED:
        c = report["convergence"].get(q, {})
        if q in verdict and c.get("gci_fine") is not None:
            u_num = c["gci_fine"] * abs(verdict[q]["value"])
            verdict[q]["u_num"] = u_num
            verdict[q]["u_val"] = math.sqrt(u_num**2 + verdict[q]["u_D"] ** 2)
    verdict["finest_steady"] = fine["steady"]
    verdict["all_finite"] = all(r["stopped"] != "not finite" for r in rows)
    report["verdict"] = verdict
    if log is not None and ra in SOURCES:
        log(f"n1_verdict Ra={ra:.0e} {walls} N={fine['n']}: " + "; ".join(
            f"{q} {verdict[q]['value']:.5g} {verdict[q]['tier']}"
            + (f" pos {verdict[q]['position']['position']:.4f} {verdict[q]['position']['tier']}" if "position" in verdict[q] else "")
            for q in JUDGED) + f"; steady={fine['steady']} judged={verdict['judged']}")
    if out_dir is not None:
        heat_runs.write_report(out_dir, tag, report)
    return report


# The knobs of cavity_natural_convection_2d.run (fluidcraft.harness.knobs), the route of ``fluidcraft score --spec``. The defaults are the judged
# case (Ra 1e6, domain walls, the reference layer's momentum scheme); the quick mode is N = 16 for one time unit.
KNOBS = {"run": [
    Knob("ra", "float", default=1e6, recorded=(1e3, 1e4, 1e5, 1e6), limits=(1.0, 1e9),
         regime=lambda v: {"Ra": v}, doc="Rayleigh number"),
    Knob("pr", "float", default=PRANDTL, recorded=(PRANDTL,), limits=(0.01, 100.0), regime=lambda v: {"Pr": v},
         doc="Prandtl number"),
    Knob("walls", "str", default="domain", choices=("domain", "immersed"), recorded=("domain", "immersed"),
         role="numerics", doc="hot and cold walls as sides of the grid or immersed isothermal bodies"),
    Knob("n", "ints", default=(128,), quick=(16,), role="resolution", recorded_range=(32, 512), limits=(8, 4096),
         doc="cells per side, one run per value, coarse to fine (each finer one started from the coarser state)"),
    Knob("conv", "str", default=None, optional=True, choices=tuple(_conv.NAMES), role="numerics",
         doc="momentum convection scheme (None: the default of the reference layer)"),
    Knob("t_max", "float", default=None, quick=1.0, optional=True, role="run", limits=(0.1, 1e5),
         doc="end time if the steady criterion is not met first (None: T_MAX of the Rayleigh number)"),
]}


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """``fluidcraft score cavity_natural_convection_2d.run`` (or ``--spec case.toml``): :func:`run_ra` on the grids of ``n`` with the values of
    ``KNOBS["run"]`` (``None``: the defaults). The report's ``rows`` hold every grid (``rows.<i>.nu0``,
    ``rows.<i>.nu_max.0``, ``rows.<i>.u_max.0``, ``rows.<i>.w_max.0``)."""
    k = knobs.values(KNOBS["run"], spec, quick)
    rep = run_ra(k["ra"], k["walls"], tuple(k["n"]), momentum=k["conv"], t_max=k["t_max"], log=None,
                 prandtl=k["pr"])
    checks = {"finite": bool(rep["verdict"]["all_finite"])}
    rep.update(impl="ref", quick=quick, checks=checks, passed=all(checks.values()))
    return rep


CASES = {"run": run}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="cavity_natural_convection_2d: the differentially heated square cavity")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ra", type=float, nargs="+", required=True)
    parser.add_argument("--walls", default="domain", choices=("domain", "immersed"))
    parser.add_argument("--grids", type=int, nargs="+", default=None)
    parser.add_argument("--offset", type=float, default=0.3)
    parser.add_argument("--momentum", default=None)
    parser.add_argument("--budget-minutes", type=float, nargs="+", default=None)
    parser.add_argument("--t-max", type=float, default=None)
    parser.add_argument("--start-from", default=None,
                        help="an earlier n1 report: its rows are kept and its finest kept field starts the first grid here")
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    ok = True
    for ra in args.ra:
        budget = None if args.budget_minutes is None else (args.budget_minutes if len(args.budget_minutes) > 1 else args.budget_minutes[0])
        rep = run_ra(ra, args.walls, tuple(args.grids) if args.grids else None, args.offset, args.momentum,
                     args.out_dir, budget, args.t_max, start_from=args.start_from, log=lambda s: print(s, flush=True))
        ok = ok and rep["verdict"]["all_finite"]
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
