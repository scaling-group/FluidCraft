"""Channel flow around a cylinder (Schaefer & Turek 1996), tests 2D-1 (Re 20) and 2D-2 (Re 100).

Channel of height H = 0.41 with no-slip walls, parabolic inflow
U(0, y) = 4 Um y (H - y) / H^2, convective outflow; a fixed cylinder of
diameter D = 0.1 centred at (0.2, 0.2) is immersed in the grid; nu = 1e-3,
rho = 1. Re and the coefficients use the mean inflow velocity Ubar = 2 Um / 3
(Re = Ubar D / nu): c_D = 2 F_x / (rho Ubar^2 D), c_L = 2 F_y / (rho Ubar^2 D),
St = D f / Ubar with f the lift frequency, and the pressure difference
Delta P = p(0.15, 0.2) - p(0.25, 0.2) between the front and rear points of
the cylinder. In 2D-2, c_Dmax and c_Lmax are maxima over the periodic state
and Delta P is taken half a period after the instant of c_Lmax (the
definitions of the original paper, section 2.2).

Grid family: N_y = 62 2^k cells across the channel, h = H / N_y, and
N_x = 334 2^k cells along it, so the channel is 334 h = 2.2087 long: the
outflow part is 0.0087 longer than in the paper so that every grid halves
cleanly in the multigrid (stored sizes 336 2^k x 64 2^k with 2^k ghost cells
per side). k = 0, 1, 2, 3 gives D / h = 15.1, 30.2, 60.5 and 121. The
diagnostic family ``"paper"`` has the paper's length 2.2 exactly: 440 2^k x
82 2^k cells (D / h = 20 2^k) with 4 2^k and 7 2^k ghost cells, so the stored
sizes 448 2^k x 96 2^k halve as well.

Immersion: ``run`` scores the history-free band with the smooth switch
(:func:`fluidcraft.ref.bdim.history_free` with ``switch="c1"``, one cell wide)
and reports the BDIM step (mixing, WaterLily's second stage) as the
baseline; ``"hf"`` is the C0 prototype.

Forces come from the momentum exchange, as in
:func:`fluidcraft.ref.free_body.make_coupled_step`: the velocity change that the
immersion and the weighted projection apply to the faces and cells the
cylinder owns, ``Q = Q_1 / 2 + Q_2`` over the two Heun stages, with the
pressure part summed by parts as ``<own D(mu e_j), phi>``; the force on the
cylinder is ``-rho Q / dt``. Q is the Heun average of the stage rates, so the
force belongs to the middle of the step, ``t_n + dt / 2``, and is labelled so.

Pressure, two ways:

* ``step``: the step potential ``(phi_1 / 2 + phi_2) / dt``, the pressure the
  step applies; a Heun average of the stage pressures, centred at
  ``t_n + dt / 2`` like the force;
* ``extra``: the instantaneous pressure of the state at the end of the step
  from one extra Poisson solve (:func:`fluidcraft.ref.boundary.make_bounded_pressure`),
  computed in the last part of the run that the analysis reads.

In a steady state the step potential satisfies ``G p = R`` on every fluid
face, so pressure differences in the fluid are path integrals of the
momentum right-hand side and do not depend on the band; the extra solve
``D(mu0 G p) = D(L R)`` lacks the forcing that holds the band and differs
from it by a discrete harmonic field (Delta P 16-21 % low with
BDIM, 1-3 % off with the history-free band).

Each is evaluated at the two points in four ways (:func:`probes`):
``bilinear`` interpolation of the cell values, which straddles the wall (the
cells inside the body hold whatever the weighted Poisson problem gives
them); ``q234`` and ``q456``, quadratic extrapolation along the normal from
bilinear samples at 2, 3, 4 and at 4, 5, 6 cells; and ``neumann``, a fit on
3.5 to 6.5 cells anchored by the wall condition ``dp/dn = nu d^2 u_n / dn^2``.
Samples nearer than about 3 cells sit in the layer where the momentum
balance reads the interpolated band values, whose O(h^2) error enters the
viscous term at O(1) and the pressure at O(h). The scored Delta P is the
step potential with ``neumann``; every combination is reported.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import bdim, ops
from fluidcraft.ref.bdim import measure
from fluidcraft.ref.boundary import (Side, make_bounded_immersed_step, make_bounded_pressure, make_fill,
                            net_outflux, poisson_weights)
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells, make_preconditioner
from fluidcraft.cases.common import field_snapshots
from fluidcraft.cases.common.convergence import observed_orders

H = 0.41
DIAMETER = 0.1
CENTRE = (0.2, 0.2)
NU = 1e-3
RHO = 1.0
FRONT, REAR = (0.15, 0.2), (0.25, 0.2)
FRONT_NORMAL, REAR_NORMAL = (-1.0, 0.0), (1.0, 0.0)   # into the fluid
BASE_NY, BASE_NX = 62, 334
PAPER_NY, PAPER_NX, PAPER_GHOST = 82, 440, (4, 7)
OWN_MARGIN = 0.05            # faces and cells within this distance of the cylinder belong to it
DIFFUSION_SAFETY = 0.5       # dt <= safety h^2 / (4 nu)
CFL = 0.25                   # dt <= CFL h / Um (peak speeds reach about 1.5 Um near the cylinder)
EPS_CELLS = 1.0              # half-width of the band, in cells
PROBE_CELLS = (2.0, 3.0, 4.0)  # fluid samples of the near wall extrapolation, in cells from the wall
FAR_CELLS = (4.0, 5.0, 6.0)    # samples of the extrapolation from beyond the closure's error layer
NEUMANN_CELLS = (3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5)   # samples of the Neumann-anchored fit

CASES_UM = {"2D-1": 0.3, "2D-2": 1.5}
T_END = {"2D-1": 12.0, "2D-2": 10.0}
WINDOW_2D2 = 2.0             # analysis window of the periodic state (s)
EXTRA_MARGIN = 0.5           # the extra pressure solve starts this long before the window (s)
REFERENCE = {
    "2D-1": {"c_d": (5.57, 5.59), "c_l": (0.0104, 0.0110), "delta_p": (0.1172, 0.1176)},
    "2D-2": {"c_d_max": (3.22, 3.24), "c_l_max": (0.99, 1.01), "st": (0.295, 0.305),
             "delta_p": (2.46, 2.50)},
}

SCHEMES = ("hf", "hf_c1", "bdim")
SCHEME = "hf_c1"             # scored: the history-free band with the smooth switch
BASELINE = "bdim"            # BDIM mixing, reported
PROBES = ("bilinear", "q234", "q456", "neumann")
SCORED_DELTA_P = "step_neumann"


def make_grid(level: int, family: str = "standard", nx_base: int = BASE_NX) -> Grid:
    """Level ``k >= 0`` of a grid family; level -1 is a coarse smoke-test grid.

    ``family="standard"`` has ``nx_base 2^k`` cells along the channel
    (``nx_base`` even, so the stored size halves); ``"paper"`` is the 2.2 long
    channel of the paper.
    """
    if level < 0:
        ny = 30
        h = H / ny
        nx = 2 * math.ceil(2.2 / h / 2.0)
        return Grid.bounded((nx, ny), h, align=8)
    scale = 2 ** level
    if family == "standard":
        if nx_base % 2:
            raise ValueError("nx_base must be even")
        return Grid.bounded((nx_base * scale, BASE_NY * scale), H / (BASE_NY * scale),
                            ghost=(scale, scale))
    if family == "paper":
        return Grid.bounded((PAPER_NX * scale, PAPER_NY * scale), H / (PAPER_NY * scale),
                            ghost=(PAPER_GHOST[0] * scale, PAPER_GHOST[1] * scale))
    raise ValueError(f"unknown grid family {family!r}")


def inflow_profile(um: float):
    def velocity(points):
        y = points[1]
        return (4.0 * um * y * (H - y) / H**2, np.zeros_like(y))
    return velocity


def boundary_conditions(um: float, outflow_factor: float = 1.0):
    """Inflow, convective outflow at ``outflow_factor * Ubar``, no-slip walls."""
    ubar = 2.0 * um / 3.0
    return ((Side("inflow", inflow_profile(um)), Side("outflow", speed=outflow_factor * ubar)),
            (Side("wall"), Side("wall")))


def cylinder_sdf(points):
    dx, dy = points[0] - CENTRE[0], points[1] - CENTRE[1]
    r = np.hypot(dx, dy)
    rs = np.where(r > 0.0, r, 1.0)
    return r - 0.5 * DIAMETER, (dx / rs, dy / rs)


def at_rest(points):
    return tuple(np.zeros_like(points[0]) for _ in points)


def geometry_frame() -> dict:
    """Where this case puts a geometry program's body: its parameters ``centre`` and ``diameter``."""
    return {"centre": CENTRE, "diameter": DIAMETER}


def body_shape(geometry: dict | None):
    """``(sdf, velocity, info)`` of the body: the cylinder of this module (``geometry=None``, ``info`` None) or a
    case spec's ``[geometry]`` table bound over :func:`geometry_frame`, evaluated on the host as the cylinder is."""
    if geometry is None:
        return cylinder_sdf, at_rest, None
    from fluidcraft.geometry import bind_block

    return bind_block(geometry, geometry_frame())


HF_SWITCH = {"hf": "c0", "hf_c1": "c1"}


def slots(scheme: str, grid: Grid) -> dict:
    """The immersion and closure slots of ``scheme`` for the bounded step."""
    if scheme in HF_SWITCH:
        return bdim.history_free(EPS_CELLS * grid.h, HF_SWITCH[scheme])
    if scheme == "bdim":
        return {}
    raise ValueError(f"unknown scheme {scheme!r}")


def _interpolation(grid: Grid, point):
    """Static indices and weights of bilinear interpolation of cell-centred values at ``point``."""
    idx, wts = [], []
    for d in range(grid.ndim):
        xi = point[d] / grid.h + grid.ghost[d] - 0.5
        i0 = int(math.floor(xi))
        a = xi - i0
        idx.append((i0, i0 + 1))
        wts.append((1.0 - a, a))
    terms = []
    for corner in np.ndindex(*(2,) * grid.ndim):
        w = float(np.prod([wts[d][c] for d, c in enumerate(corner)]))
        terms.append((tuple(idx[d][c] for d, c in enumerate(corner)), w))
    return terms


def _lagrange_at_zero(nodes) -> list[float]:
    out = []
    for k, xk in enumerate(nodes):
        num, den = 1.0, 1.0
        for j, xj in enumerate(nodes):
            if j != k:
                num *= -xj
                den *= xk - xj
        out.append(num / den)
    return out


def _extrapolation(grid: Grid, point, normal, cells=PROBE_CELLS):
    """Terms of the polynomial extrapolation to the wall ``point`` from samples along ``normal``."""
    terms = []
    for c, w in zip(cells, _lagrange_at_zero(cells)):
        sample = tuple(p + c * grid.h * n for p, n in zip(point, normal))
        terms += [(i, w * v) for i, v in _interpolation(grid, sample)]
    return terms


def _face_interpolation(grid: Grid, point, d: int):
    """Static indices and weights of bilinear interpolation of the ``d``-face component at ``point``."""
    idx, wts = [], []
    for e in range(grid.ndim):
        xi = point[e] / grid.h + grid.ghost[e] - (0.0 if e == d else 0.5)
        i0 = int(math.floor(xi))
        a = xi - i0
        idx.append((i0, i0 + 1))
        wts.append((1.0 - a, a))
    terms = []
    for corner in np.ndindex(*(2,) * grid.ndim):
        w = float(np.prod([wts[e][c] for e, c in enumerate(corner)]))
        terms.append((tuple(idx[e][c] for e, c in enumerate(corner)), w))
    return terms


def _least_squares_row(columns, x):
    """Row of the pseudo-inverse that gives the first coefficient of a least-squares fit."""
    return np.linalg.pinv(np.stack([f(x) for f in columns], axis=1))[0]


def _neumann(grid: Grid, point, normal, cells=NEUMANN_CELLS, nu: float = NU) -> dict:
    """Wall pressure anchored by the Neumann condition the no-slip wall implies.

    At a wall at rest u = 0, so the normal momentum equation there reads
    ``dp/dn = nu d^2 u_n / dn^2`` (the convective term, the tangential
    derivatives and the curvature terms of the Laplacian all vanish with u and
    its tangential derivatives; continuity gives ``du_n/dn = 0``). Along the
    normal, ``u_n = a s^2 + b s^3`` is fitted to the normal velocity and
    ``p = p_w + 2 nu a s + c s^2 + e s^3`` to the pressure, both by least
    squares on samples ``cells`` (in cells from the wall) beyond the error
    layer of the momentum closure. ``p_w`` is linear in the samples; returns
    its pressure terms ``"p"`` and velocity terms ``"u"`` (component, index,
    weight).
    """
    s = np.asarray(cells, dtype=float) * grid.h
    gamma = _least_squares_row([lambda x: x**2, lambda x: x**3], s)                   # a
    eta = _least_squares_row([np.ones_like, lambda x: x**2, lambda x: x**3], s)       # p_w
    slope = 2.0 * nu * float(np.dot(eta, s))
    p_terms, u_terms = [], []
    for k, sk in enumerate(s):
        sample = tuple(p + sk * n for p, n in zip(point, normal))
        p_terms += [(i, float(eta[k]) * w) for i, w in _interpolation(grid, sample)]
        for d in range(grid.ndim):
            if normal[d] != 0.0:
                u_terms += [(d, i, -slope * float(gamma[k]) * normal[d] * w)
                            for i, w in _face_interpolation(grid, sample, d)]
    return {"p": p_terms, "u": u_terms}


def probes(grid: Grid) -> dict:
    """``{name: (front, rear)}`` linear functionals of ``(p, u)`` for the evaluations of Delta P.

    * ``bilinear``: the cell values interpolated at the points (straddles the wall);
    * ``q234``: quadratic extrapolation along the normal from 2, 3, 4 cells;
    * ``q456``: the same from 4, 5, 6 cells, beyond the layer next to the band
      where the closure's interpolation error enters the momentum balance;
    * ``neumann``: the fit of :func:`_neumann` on 3.5 to 6.5 cells.
    """
    def pressure_only(terms):
        return {"p": terms, "u": []}

    out = {"bilinear": (pressure_only(_interpolation(grid, FRONT)),
                        pressure_only(_interpolation(grid, REAR)))}
    for name, cells in (("q234", PROBE_CELLS), ("q456", FAR_CELLS)):
        out[name] = (pressure_only(_extrapolation(grid, FRONT, FRONT_NORMAL, cells)),
                     pressure_only(_extrapolation(grid, REAR, REAR_NORMAL, cells)))
    out["neumann"] = (_neumann(grid, FRONT, FRONT_NORMAL), _neumann(grid, REAR, REAR_NORMAL))
    return out


def _interp(p, terms):
    return sum(w * p[i] for i, w in terms)


def _evaluate(functional, p, u):
    value = _interp(p, functional["p"])
    for d, i, w in functional["u"]:
        value = value + w * u[d][i]
    return value


def initial_velocity(grid: Grid, um: float, perturb: bool):
    """Poiseuille flow everywhere; for 2D-2 a vortex behind the cylinder starts the shedding."""
    x, y = grid.faces(0)
    ux = 4.0 * um * y * (H - y) / H**2
    uy = np.zeros(grid.shape)
    if perturb:
        xv, yv = grid.faces(1)
        r2 = (xv - 0.35) ** 2 + (yv - 0.22) ** 2
        uy = 0.5 * (2.0 * um / 3.0) * np.exp(-r2 / 0.03**2)
    return (jnp.asarray(ux), jnp.asarray(uy))


def simulate(level: int, case: str, t_end: float | None = None, scheme: str = SCHEME,
             family: str = "standard", nx_base: int = BASE_NX, outflow_factor: float = 1.0,
             diffusion_safety: float = DIFFUSION_SAFETY, window: float = WINDOW_2D2,
             wall_shift: bool = False,
             eps_cells: float = EPS_CELLS, geometry: dict | None = None) -> dict:
    """March one case on one grid; returns histories and final diagnostics (numpy).

    The extra pressure solve runs in the last ``window + EXTRA_MARGIN``
    seconds of 2D-2 and on the final state of 2D-1.
    ``wall_shift`` measures the cylinder
    with the sigma-dependent shift of the signed distance (``measure(...,
    wall_sigma)``); ``eps_cells`` is the
    half-width of the BDIM band (the history-free slots keep ``EPS_CELLS``).

    ``geometry`` (default ``None``: the cylinder of this module) is a case spec's ``[geometry]`` table: the body is
    that program (:mod:`fluidcraft.geometry`) with ``centre`` and ``diameter`` defaulting to this case's
    (:func:`geometry_frame`), measured once on the host. The coefficients keep the cylinder's diameter as the
    reference length, and the pressure-difference probes stay at the cylinder's front and rear points.
    """
    um = CASES_UM[case]
    ubar = 2.0 * um / 3.0
    t_end = T_END[case] if t_end is None else t_end
    grid = make_grid(level, family, nx_base)
    h = grid.h
    bc = boundary_conditions(um, outflow_factor)
    dt_limit = min(diffusion_safety * h * h / (4.0 * NU), CFL * h / um)
    nsteps = math.ceil(t_end / dt_limit)
    dt = t_end / nsteps
    if case == "2D-1":
        n_extra = 1
    else:
        n_extra = min(nsteps, math.ceil((window + EXTRA_MARGIN) / dt))
    wall_sigma = NU * dt / (h * h) if wall_shift else None
    sdf, body_velocity, geometry_info = body_shape(geometry)
    imm = measure(grid, sdf, body_velocity, eps_cells, wall_sigma)
    slot = slots(scheme, grid)
    step = make_bounded_immersed_step(grid, NU, dt, bc, **slot)
    pressure = make_bounded_pressure(grid, NU, bc, **slot)
    fill = make_fill(grid, bc)
    u0 = fill(initial_velocity(grid, um, perturb=(case == "2D-2")))

    own_f = []
    for d in range(grid.ndim):
        own_f.append(jnp.asarray(sdf(grid.faces(d))[0] < OWN_MARGIN, dtype=u0[0].dtype))
    own_c = jnp.asarray(sdf(grid.centres())[0] < OWN_MARGIN, dtype=u0[0].dtype)
    vol = h ** grid.ndim
    probe = probes(grid)

    def pressure_part(mu, phi):
        """``<own phi, D(mu e_j)>``: the pressure impulse (or force, for a pressure) on the cylinder."""
        out = []
        for j in range(grid.ndim):
            flux = tuple(mu[d] if d == j else jnp.zeros_like(mu[d]) for d in range(grid.ndim))
            out.append(vol * ops.fixed_sum(own_c * phi * ops.divergence(flux, h)))
        return jnp.stack(out)

    def impulse(mu, f, mixed, phi):
        """Generalized impulse the cylinder gives the field in one stage (x and y)."""
        mix_part = jnp.stack([vol * ops.fixed_sum(own_f[j] * (mixed[j] - f[j]))
                              for j in range(grid.ndim)])
        return mix_part + pressure_part(mu, phi)

    def delta_p(p, u):
        return jnp.stack([_evaluate(probe[k][0], p, u) - _evaluate(probe[k][1], p, u)
                          for k in PROBES])

    def march(u0, imm):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)

        def advance(u, phi):
            u_new, phi, st = step(u, phi, imm, precond)
            q = 0.5 * impulse(mu, st["f1"], st["mixed1"], st["phi1"]) \
                + impulse(mu, st["w"], st["mixed2"], st["phi2"])
            p = (0.5 * st["phi1"] + st["phi2"]) / dt
            mid = tuple(0.5 * (a + b) for a, b in zip(u, u_new))   # the step potential's time
            out = {"force": -RHO * q / dt, "force_p": -RHO * pressure_part(mu, p),
                   "dp": delta_p(p, mid), "iterations": st["iterations"]}
            return u_new, phi, p, out

        def body(carry, _):
            u, phi = carry
            u, phi, _, out = advance(u, phi)
            return (u, phi), out

        def body_extra(carry, _):
            u, phi, p_prev, _ = carry
            u, phi, p_step, out = advance(u, phi)
            p, iters = pressure(u, imm, precond, p_prev)
            out.update({"dp_extra": delta_p(p, u), "force_p_extra": -RHO * pressure_part(mu, p),
                        "iterations_extra": iters})
            return (u, phi, p, p_step), out

        zero = jnp.zeros(grid.shape)
        (u, phi), hist = jax.lax.scan(body, (u0, zero), None, length=nsteps - n_extra)
        (u, phi, p, p_step), hist_extra = jax.lax.scan(body_extra, (u, phi, zero, zero), None,
                                                        length=n_extra)
        return u, phi, p, p_step, hist, hist_extra

    start = time.perf_counter()
    run = jax.jit(march).lower(u0, imm).compile()
    compile_seconds = time.perf_counter() - start
    start = time.perf_counter()
    u, phi, p, p_step, hist, hist_extra = jax.block_until_ready(run(u0, imm))
    seconds = time.perf_counter() - start

    mu = poisson_weights(imm, grid)
    live = np.asarray(jnp.logical_not(dead_cells(mu)))
    div = np.asarray(ops.divergence(u, h))[live]
    scale = 2.0 / (RHO * ubar**2 * DIAMETER)

    def cat(key):
        return np.concatenate([np.asarray(hist[key]), np.asarray(hist_extra[key])])

    force, force_p = cat("force"), cat("force_p")
    dp = cat("dp")
    t_mid = dt * (np.arange(nsteps) + 0.5)          # step averages: forces, step potential
    t_end_of_step = dt * np.arange(1, nsteps + 1)
    t_extra = t_end_of_step[nsteps - n_extra:]        # the extra pressure belongs to the state
    series = {}
    for k, name in enumerate(PROBES):
        series[f"step_{name}"] = {"t": t_mid, "v": dp[:, k]}
        series[f"extra_{name}"] = {"t": t_extra, "v": np.asarray(hist_extra["dp_extra"])[:, k]}
    force_p_extra = np.asarray(hist_extra["force_p_extra"])
    finite = bool(np.all(np.isfinite(force)) and all(np.all(np.isfinite(s["v"]))
                                                      for s in series.values()))
    return {
        "p_step_final": np.asarray(p_step), "p_extra_final": np.asarray(p),
        "u_final": tuple(np.asarray(c) for c in u),
        "grid": grid, "dt": dt, "steps": nsteps, "t": t_mid, "scheme": scheme,
        "c_d": scale * force[:, 0], "c_l": scale * force[:, 1],
        "c_d_pressure_step": scale * force_p[:, 0],
        "c_d_pressure_extra": {"t": t_extra, "v": scale * force_p_extra[:, 0]},
        "delta_p": dp[:, 0], "delta_p_series": series,
        "cg_iterations": cat("iterations"),
        "cg_iterations_extra": np.asarray(hist_extra["iterations_extra"]),
        "seconds": seconds, "compile_seconds": compile_seconds,
        "max_div": float(np.max(np.abs(div))) * h / um,
        "net_outflux": float(net_outflux(u, grid)) / (ubar * H),
        "finite": finite,
        **({"wall_shift_cells": bdim.wall_offset_cells(wall_sigma, eps_cells)} if wall_shift else {}),
        **({"eps_cells": eps_cells} if eps_cells != EPS_CELLS else {}),
        **({"geometry": geometry_info, "body_sdf": sdf} if geometry_info is not None else {}),
    }


def _grid_info(sim: dict) -> dict:
    grid = sim["grid"]
    extra = {k: sim[k] for k in ("wall_shift_cells", "eps_cells") if k in sim}
    return {**extra, "cells": list(grid.cells), "shape": list(grid.shape), "ghost": list(grid.ghost),
            "h": grid.h, "length": grid.lengths[0], "d_over_h": DIAMETER / grid.h,
            "dt": sim["dt"], "steps": sim["steps"], "sigma": NU * sim["dt"] / grid.h**2,
            "cg_iterations_per_solve_mean": float(np.mean(sim["cg_iterations"])),
            "cg_iterations_per_solve_max": int(np.max(sim["cg_iterations"])),
            "cg_iterations_per_solve_last_100": float(np.mean(sim["cg_iterations"][-100:])),
            "cg_iterations_extra_mean": float(np.mean(sim["cg_iterations_extra"])),
            "cg_iterations_extra_max": int(np.max(sim["cg_iterations_extra"])),
            "seconds": sim["seconds"], "compile_seconds": sim["compile_seconds"],
            "ms_per_step": 1e3 * sim["seconds"] / sim["steps"],
            "max_div": sim["max_div"], "net_outflux": sim["net_outflux"], "finite": sim["finite"]}


def _history(sim: dict, every: float, since: float = 0.0) -> dict:
    """Samples of the force and step-pressure histories every ``every`` seconds after ``since``."""
    t = sim["t"]
    stride = max(1, int(round(every / sim["dt"])))
    idx = np.arange(len(t) - 1, -1, -stride)[::-1]
    idx = idx[t[idx] >= since]
    out = {key: [float(v) for v in sim[key][idx]] for key in ("t", "c_d", "c_l")}
    out["delta_p_step_bilinear"] = [float(v) for v in sim["delta_p_series"]["step_bilinear"]["v"][idx]]
    return out


def analyse_steady(sim: dict) -> dict:
    t, n = sim["t"], sim["steps"]
    k = min(int(np.searchsorted(t, t[-1] - 1.0)), n - 1)
    variants = {name: float(s["v"][-1]) for name, s in sim["delta_p_series"].items()}
    out = {"c_d": float(sim["c_d"][-1]), "c_l": float(sim["c_l"][-1]),
           "delta_p": variants[SCORED_DELTA_P], "delta_p_variants": variants,
           "c_d_pressure_step": float(sim["c_d_pressure_step"][-1]),
           "c_d_pressure_extra": float(sim["c_d_pressure_extra"]["v"][-1])}
    step_dp = sim["delta_p_series"]["step_bilinear"]["v"]
    out["drift_last_second"] = {"c_d": float(abs(sim["c_d"][-1] - sim["c_d"][k])),
                                "c_l": float(abs(sim["c_l"][-1] - sim["c_l"][k])),
                                "delta_p_step": float(abs(step_dp[-1] - step_dp[k]))}
    return out


def _crossings(t, y):
    """Times of upward zero crossings of ``y``, linearly interpolated."""
    s = np.where((y[:-1] < 0.0) & (y[1:] >= 0.0))[0]
    return t[s] - y[s] * (t[s + 1] - t[s]) / (y[s + 1] - y[s])


def _series(sim: dict) -> dict:
    """``{name: (t, values)}`` of the Delta P histories.

    ``sim["delta_p_series"]`` holds every evaluation with its own time axis;
    without it, ``sim["delta_p"]`` is one history on ``sim["t"]``.
    """
    if "delta_p_series" in sim:
        return {name: (np.asarray(s["t"]), np.asarray(s["v"]))
                for name, s in sim["delta_p_series"].items()}
    dp = sim["delta_p"]
    return {SCORED_DELTA_P: (sim["t"], np.asarray(dp))}


def analyse_periodic(sim: dict, window: float = WINDOW_2D2) -> dict:
    """c_Dmax, c_Lmax, St and Delta P(t0 + 1 / 2f) from the last ``window`` seconds.

    The window never reaches into the first half of the run, which holds the
    impulsive start. Each Delta P history is interpolated on its own time axis.
    """
    t, cd, cl = sim["t"], sim["c_d"], sim["c_l"]
    sel = t >= max(t[-1] - window, 0.5 * t[-1])
    ts, cds, cls = t[sel], cd[sel], cl[sel]
    mean = 0.5 * (cls.max() + cls.min())
    ups = _crossings(ts, cls - mean)
    out = {"periods_in_window": int(max(len(ups) - 1, 0))}
    series = _series(sim)
    if len(ups) < 3:
        out.update({"c_d_max": float(cds.max()), "c_l_max": float(cls.max()),
                    "st": float("nan"), "delta_p": float("nan"),
                    "delta_p_variants": {name: float("nan") for name in series},
                    "periodic": False})
        return out
    period = float(np.mean(np.diff(ups)))
    freq = 1.0 / period
    ubar = 2.0 * CASES_UM["2D-2"] / 3.0
    # c_Lmax of the last complete cycle, refined by a parabola through the three top samples
    last = (ts >= ups[-2]) & (ts < ups[-1])
    i = np.where(last)[0][np.argmax(cls[last])]
    i = min(max(i, 1), len(ts) - 2)
    y0, y1, y2 = cls[i - 1], cls[i], cls[i + 1]
    denom = y0 - 2.0 * y1 + y2
    shift = 0.5 * (y0 - y2) / denom if denom != 0.0 else 0.0
    t0 = ts[i] + shift * (ts[i + 1] - ts[i])
    target = t0 - 0.5 * period if t0 + 0.5 * period > ts[-1] else t0 + 0.5 * period
    variants = {}
    for name, (tv, v) in series.items():
        inside = tv[0] <= target <= tv[-1]
        variants[name] = float(np.interp(target, tv, v)) if inside else float("nan")
    cyc = [float(cls[(ts >= a) & (ts < b)].max()) for a, b in zip(ups[:-1], ups[1:])]
    out.update({
        "c_d_max": float(cds.max()), "c_l_max": float(cls.max()),
        "st": DIAMETER * freq / ubar, "period": period,
        "delta_p": variants.get(SCORED_DELTA_P, float("nan")), "delta_p_variants": variants,
        "t0_c_l_max": float(t0), "t_delta_p": float(target),
        "c_l_max_per_cycle": cyc, "c_l_mean": float(mean),
        "periodic": bool(np.ptp(cyc) < 1e-2 * max(abs(np.mean(cyc)), 1e-12)),
    })
    if "c_d_pressure_extra" in sim:
        extra = sim["c_d_pressure_extra"]
        keep = extra["t"] >= ts[0]
        out["c_d_pressure_extra_max"] = float(np.max(extra["v"][keep])) if keep.any() else float("nan")
        out["c_d_pressure_step_max"] = float(np.max(sim["c_d_pressure_step"][sel]))
    return out


def _orders(values, bounds) -> dict:
    mid = 0.5 * (bounds[0] + bounds[1])
    errors = [abs(v - mid) for v in values]
    out = {"error_to_reference_mid": errors, "order_to_reference": observed_orders(errors)
           if all(e > 0.0 for e in errors) else []}
    if len(values) >= 3:
        d1, d2 = values[-2] - values[-3], values[-1] - values[-2]
        if d1 != 0.0 and d2 != 0.0 and d1 * d2 > 0.0:
            p = math.log(abs(d1 / d2)) / math.log(2.0)
            out["self_order"] = p
            out["richardson"] = values[-1] + d2 / (2.0**p - 1.0) if p > 0.0 else None
        else:
            out["self_order"] = None
    return out


def _snapshot(sim: dict, case: str) -> None:
    """Final state of one run for the field archive (:mod:`fluidcraft.cases.common.field_snapshots`)."""
    grid = sim["grid"]
    tag = ""                                    # a geometry variant never takes the recorded snapshot's name
    if "geometry" in sim:
        tag = "-geometry-" + hashlib.sha256(json.dumps(sim["geometry"], sort_keys=True).encode()).hexdigest()[:8]
    field_snapshots.save("schaefer_turek_2d.run", f"{case}-{sim['scheme']}-dh{DIAMETER / grid.h:.0f}{tag}", grid, sim["u_final"],
                p=sim["p_step_final"], sdf=sim.get("body_sdf", cylinder_sdf)(grid.centres())[0],
                time=float(sim["steps"] * sim["dt"]), scheme=sim["scheme"],
                d_over_h=round(DIAMETER / grid.h, 1),
                pressure="step potential of the last step")


def _row(level: int, case: str, quick: bool, snapshot: bool = False, **options) -> dict:
    t_end = (2.0 if case == "2D-1" else 1.0) if quick else options.pop("t_end", None)
    sim = simulate(level, case, t_end, **options)
    if snapshot:
        _snapshot(sim, case)
    row = _grid_info(sim)
    row["level"] = level
    row["scheme"] = sim["scheme"]
    row.update(analyse_steady(sim) if case == "2D-1" else analyse_periodic(sim))
    row["history"] = _history(sim, 0.05)
    if case == "2D-2":
        row["history_last_second"] = _history(sim, 0.005, since=sim["t"][-1] - 1.0)
        short = analyse_periodic(sim, window=1.0)          # sensitivity to the analysis window
        row["window_1s"] = {k: short.get(k) for k in ("c_d_max", "c_l_max", "st", "delta_p",
                                                      "periods_in_window")}
    return row


def _case_orders(case: str, rows: list) -> dict:
    out = {k: _orders([r[k] for r in rows], REFERENCE[case][k]) for k in REFERENCE[case]}
    variants = rows[0]["delta_p_variants"].keys()
    out["delta_p_variants"] = {name: _orders([r["delta_p_variants"][name] for r in rows],
                                             REFERENCE[case]["delta_p"]) for name in variants}
    return out


def _levels(quick: bool) -> tuple:
    override = os.environ.get("FLUIDCRAFT_SCHAEFER_TUREK_2D_LEVELS")
    if quick:
        return (-1,)
    return tuple(int(v) for v in override.split()) if override else (0, 1, 2)


# The knobs of run (fluidcraft.harness.knobs): the grid levels (D/h 15.1, 30.2, 60.5 for levels 0, 1, 2; the
# quick run uses level -1 and reads no FLUIDCRAFT_SCHAEFER_TUREK_2D_LEVELS, as ``_levels``).
KNOBS = {"run": [
    Knob("levels", "ints", default=(0, 1, 2), quick=(-1,), env="FLUIDCRAFT_SCHAEFER_TUREK_2D_LEVELS", env_in_quick=False,
         role="resolution", recorded_range=(0, 2), judged_min=2,
         doc="grid levels, each halving h (level 2: D/h 60.5, the judged grid)"),
]}


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """Both tests on grid levels 0, 1, 2 (``FLUIDCRAFT_SCHAEFER_TUREK_2D_LEVELS="0 1 2 3"`` overrides them).

    The history-free band is scored; the BDIM step on the same grids is the baseline. ``spec``: values of
    ``KNOBS["run"]`` (``None``: as before the knobs existed) and an optional ``geometry`` table, which replaces the
    cylinder by a geometry program (:func:`simulate`).
    """
    levels = _levels(quick) if spec is None else knobs.values(KNOBS["run"], spec, quick)["levels"]
    geometry = (spec or {}).get("geometry")
    shape = {} if geometry is None else {"geometry": geometry}
    report = {"case": "schaefer_turek_2d.run", "impl": "ref", "quick": quick, "scheme": SCHEME,
              "setup": {"height": H, "diameter": DIAMETER, "centre": CENTRE, "nu": NU, "rho": RHO,
                        "front": FRONT, "rear": REAR, "length_note":
                        "channel 334 h = 2.2087 long (paper 2.2) so that the grids halve cleanly",
                        "outflow": "convective, U_c = Ubar, exact flux balance",
                        "eps_cells": EPS_CELLS, "scored_delta_p": SCORED_DELTA_P,
                        "probe_cells": PROBE_CELLS, "levels": list(levels),
                        "t_end": {"2D-1": 2.0, "2D-2": 1.0} if quick else T_END},
              "reference": REFERENCE, "results": {}, "orders": {}, "checks": {},
              "baseline": {"scheme": BASELINE, "results": {}, "orders": {}}}
    for case in ("2D-1", "2D-2"):
        rows = [_row(level, case, quick, level == levels[-1], scheme=SCHEME, **shape) for level in levels]
        base = [_row(level, case, quick, level == levels[-1], scheme=BASELINE, **shape) for level in levels]
        report["results"][case] = rows
        report["baseline"]["results"][case] = base
        report["orders"][case] = _case_orders(case, rows)
        report["baseline"]["orders"][case] = _case_orders(case, base)
        finest = rows[-1]
        for k, (lo, hi) in REFERENCE[case].items():
            value = finest[k]
            report["checks"][f"{case}_{k}_in_reference"] = bool(np.isfinite(value) and lo <= value <= hi)
        report["checks"][f"{case}_finite"] = all(r["finite"] for r in rows + base)
    report["passed"] = all(report["checks"].values())
    if geometry is not None:
        report["geometry"] = body_shape(geometry)[2]
    return report


CASES = {"run": run}
