"""conduction_concentric_cylinders_2d: conduction between concentric cylinders, both immersed.

The geometry of B13 (:mod:`fluidcraft.cases.flows.taylor_couette_2d`): a periodic box of side 2.5,
cylinders of radius 0.5 and 1 about its centre. Exact solution with the inner
wall at 1 and the outer at 0: ``T = 1 - ln(r / R1) / ln(R2 / R1)``, heat rate
per unit depth ``2 pi k / ln(R2 / R1)``.

(a) ``conduction``: both walls isothermal, one linear solve per grid;
(b) ``offsets``: the axis at five sub-cell positions on one grid;
(c) ``flux``: the inner wall with a given heat flux, the outer isothermal:
    ``T = (q R1 / k) ln(R2 / r)``, wall temperature ``(q R1 / k) ln(R2 / R1)``;
(d) ``rotation``: the inner cylinder turns (the flow of B13, from the immersed
    step of :mod:`fluidcraft.ref.stepper`), marched from the exact conduction
    field; the flow is along the isotherms, so the temperature must not change.

Criteria (written before any run): (a) L2 error outside the band (wall
distance at least eps) and both heat rates of order at least 1.8 on the last
two grid pairs, heat-rate error at most 0.5 % on 128 cells; (b) spread of the
heat rate at most 0.25 %; (c) error of the mean wall temperature of order at
least 1.8 on the last two pairs; (d) L2 outside the band and heat-rate error
fall monotonically over 64, 128, 256 and the heat-rate error on 256 cells is
at most 0.5 % (orders reported: the velocity wall of BDIM is first order).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import bdim, heat, ops, stepper
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.flows import taylor_couette_2d
from fluidcraft.cases.common import heat_runs

BOX, R1, R2 = taylor_couette_2d.BOX, taylor_couette_2d.R1, taylor_couette_2d.R2
KF = 1.0
EPS_CELLS = 1.0
Q_EXACT = 2.0 * math.pi * KF / math.log(R2 / R1)


def _polar(points, centre):
    dx, dy = np.asarray(points[0]) - centre[0], np.asarray(points[1]) - centre[1]
    r = np.hypot(dx, dy)
    return dx, dy, r, np.where(r > 0.0, r, 1.0)


def inner_sdf(centre):
    def sdf(points):
        dx, dy, r, rs = _polar(points, centre)
        return r - R1, (dx / rs, dy / rs)
    return sdf


def outer_sdf(centre):
    def sdf(points):
        dx, dy, r, rs = _polar(points, centre)
        return R2 - r, (-dx / rs, -dy / rs)
    return sdf


def exact_isothermal(r):
    return np.where(r <= R1, 1.0, np.where(r >= R2, 0.0, 1.0 - np.log(np.maximum(r, 1e-300) / R1) / math.log(R2 / R1)))


def _measure(grid: Grid, th, t, exact, centre, eps_cells: float) -> dict:
    """Error norms over the free cells: outside the band, inside it, and all fluid cells."""
    _, _, r, _ = _polar(grid.centres(), centre)
    wall = np.minimum(r - R1, R2 - r)
    free = np.asarray(th.free)
    diff = np.asarray(t) - exact
    out = free & (wall >= eps_cells * grid.h)
    band = free & (wall < eps_cells * grid.h)
    fluid = free & (wall > 0.0)
    res = {}
    for name, mask in (("out", out), ("band", band), ("fluid", fluid)):
        res.update({f"{k}_{name}": v for k, v in heat_runs.norms(diff[mask]).items()})
    return res


def _rates(grid: Grid, bc, th, t, u, centre, scheme="limited", courant=None) -> dict:
    op = heat.make_operators(grid, bc, th, scheme, courant)
    res = op["residual"](t, u)
    _, _, r, _ = _polar(grid.centres(), centre)
    mid = 0.5 * (R1 + R2)
    return {"q_inner": float(heat.heat_rate(res, th, grid, r < mid)),
            "q_outer": float(heat.heat_rate(res, th, grid, r >= mid))}


def run_conduction(n: int, offset=(0.0, 0.0), eps_cells: float = EPS_CELLS, tol: float = 1e-11,
                   floor: float = heat.FLOOR) -> dict:
    grid = Grid((n, n), BOX / n)
    centre = (0.5 * BOX + offset[0] * grid.h, 0.5 * BOX + offset[1] * grid.h)
    bodies = (heat.Body("isothermal", inner_sdf(centre), 1.0), heat.Body("isothermal", outer_sdf(centre), 0.0))
    th = heat.coefficients(grid, None, kf=KF, bodies=bodies, eps_cells=eps_cells, floor=floor)
    t, iters, rel = heat.solve_steady(grid, None, th, tol=tol)
    _, _, r, _ = _polar(grid.centres(), centre)
    exact = exact_isothermal(r)
    rates = _rates(grid, None, th, t, None, centre)
    row = {"n": n, "h": grid.h, "gap_cells": (R2 - R1) / grid.h, "offset_cells": list(offset),
           "eps_cells": eps_cells, "floor": floor, "tol": tol, "cg": int(iters), "residual": float(rel),
           **_measure(grid, th, t, exact, centre, eps_cells), **rates,
           "q_exact": Q_EXACT, "q_inner_error": rates["q_inner"] / Q_EXACT - 1.0,
           "q_outer_error": -rates["q_outer"] / Q_EXACT - 1.0,
           "balance": (rates["q_inner"] + rates["q_outer"]) / Q_EXACT,
           "held_cells": int(np.sum(np.asarray(th.held))), "free_cells": int(np.sum(np.asarray(th.free))),
           "t_min": float(np.asarray(t).min()), "t_max": float(np.asarray(t).max())}
    return row


def run_flux(n: int, q: float = 1.0, eps_cells: float = EPS_CELLS, tol: float = 1e-11) -> dict:
    grid = Grid((n, n), BOX / n)
    centre = (0.5 * BOX, 0.5 * BOX)
    bodies = (heat.Body("flux", inner_sdf(centre), q), heat.Body("isothermal", outer_sdf(centre), 0.0))
    th = heat.coefficients(grid, None, kf=KF, bodies=bodies, eps_cells=eps_cells)
    t, iters, rel = heat.solve_steady(grid, None, th, tol=tol)
    t = np.asarray(t)
    _, _, r, _ = _polar(grid.centres(), centre)
    exact = np.where(r >= R2, 0.0, q * R1 / KF * np.log(R2 / np.maximum(r, 1e-300)))
    wall = np.minimum(r - R1, R2 - r)
    free = np.asarray(th.free)
    out = free & (wall >= eps_cells * grid.h)
    angles = 2.0 * np.pi * (np.arange(360) + 0.5) / 360
    def ring(radius):
        return heat.sample(grid, t, (centre[0] + radius * np.cos(angles), centre[1] + radius * np.sin(angles)))
    tw_exact = q * R1 / KF * math.log(R2 / R1)
    direct = ring(R1)
    # from outside the band, with the known slope -q / k at the wall
    probes = [ring(R1 + s * grid.h) + q / KF * s * grid.h for s in (1.5, 2.5, 3.5)]
    extrapolated = np.mean(probes, axis=0)
    rates = _rates(grid, None, th, jnp.asarray(t), None, centre)
    area = float(grid.h**2 * np.sum(np.asarray(th.source))) / q
    row = {"n": n, "h": grid.h, "gap_cells": (R2 - R1) / grid.h, "cg": int(iters), "residual": float(rel),
           **{f"{k}_out": v for k, v in heat_runs.norms((t - exact)[out]).items()},
           "tw_exact": tw_exact, "tw_mean": float(direct.mean()), "tw_mean_error": float(direct.mean() / tw_exact - 1.0),
           "tw_max_error": float(np.max(np.abs(direct - tw_exact)) / tw_exact),
           "tw_extrapolated_mean_error": float(extrapolated.mean() / tw_exact - 1.0),
           "surface_ratio": area / (2.0 * np.pi * R1), "q_outer": rates["q_outer"],
           "q_outer_error": -rates["q_outer"] / (2.0 * np.pi * R1 * q) - 1.0,
           "nusselt_error": float(tw_exact / direct.mean() - 1.0)}
    return row


def run_rotation(n: int, prandtl: float, wall_shift: bool, decay_times: float = 3.0,
                 safety: float = 0.2, scheme: str = "limited", tol: float = 1e-10, momentum: str | None = None) -> dict:
    """The Couette flow of B13 (standard BDIM) carrying the conduction field for ``decay_times`` thermal decay times.

    Both fields start from their exact solutions; the time span is
    ``decay_times`` times the slowest decay time of the conduction across the
    gap, ``(R2 - R1)^2 / (pi^2 alpha)``, at least five viscous decay times.
    ``momentum`` names the convection scheme of the flow step (default: the
    step's own default, ``ops.DEFAULT_CONVECTION``).
    """
    grid = Grid((n, n), BOX / n)
    centre = (0.5 * BOX, 0.5 * BOX)
    nu = taylor_couette_2d.NU
    alpha = nu / prandtl
    t_end = max(decay_times * (R2 - R1) ** 2 / (np.pi**2 * alpha), 5.0 * (R2 - R1) ** 2 / (np.pi**2 * nu))
    steps = math.ceil(t_end / (safety * grid.h**2 / nu))
    dt = t_end / steps
    sigma = nu * dt / grid.h**2
    imm = bdim.measure(grid, taylor_couette_2d.signed_distance, taylor_couette_2d.body_velocity, EPS_CELLS, sigma if wall_shift else None)
    flow = stepper.make_immersed_step(grid.h, nu, dt, convection=momentum)
    bodies = (heat.Body("isothermal", inner_sdf(centre), 1.0), heat.Body("isothermal", outer_sdf(centre), 0.0))
    th = heat.coefficients(grid, None, kf=alpha, bodies=bodies, eps_cells=EPS_CELLS)
    courant = taylor_couette_2d.OMEGA * R1 * dt / grid.h            # the fastest fluid is at the turning wall
    thermal = heat.make_step(grid, None, th, dt, scheme, tol=tol, precond="jacobi", courant=courant)
    _, _, r, _ = _polar(grid.centres(), centre)
    exact = exact_isothermal(r)
    steady, _, _ = heat.solve_steady(grid, None, th, tol=1e-12)

    def march(u, phi, t, imm):
        def body(_, carry):
            u, phi, t, lo, hi, worst = carry
            u_new, phi_new, _, _ = flow(u, phi, imm)
            # the temperature step reads the velocity at both ends of the step
            t, iters = thermal(t, u, u_new)
            return (u_new, phi_new, t, jnp.minimum(lo, t.min()), jnp.maximum(hi, t.max()),
                    jnp.maximum(worst, iters.max()))

        start = (u, phi, t, t.min(), t.max(), jnp.zeros((), dtype=jnp.int32))
        return jax.lax.fori_loop(0, steps, body, start)

    u0 = tuple(jnp.asarray(taylor_couette_2d.exact_velocity(grid.faces(d))[d]) for d in range(2))
    u, phi, t, lo, hi, iters = jax.jit(march)(u0, jnp.zeros(grid.shape), steady, imm)
    rates = _rates(grid, None, th, t, u, centre, scheme, courant)
    still = _rates(grid, None, th, steady, None, centre, scheme, courant)
    q_exact = 2.0 * math.pi * alpha / math.log(R2 / R1)
    drift = np.asarray(t) - np.asarray(steady)
    free = np.asarray(th.free)
    row = {"n": n, "prandtl": prandtl, "wall_shift": wall_shift, "dt": dt, "steps": steps, "sigma": sigma,
           "t_end": t_end, "peclet": float(taylor_couette_2d.OMEGA * R1 * (R2 - R1) / alpha), "cg_max": int(iters),
           "scheme": scheme, "courant": courant, "limiter_beta": heat.limiter_bound(courant) if scheme == "limited" else None,
           "momentum_convection": ops.convection_name(momentum),
           **_measure(grid, th, t, exact, centre, EPS_CELLS),
           "q_inner": rates["q_inner"], "q_outer": rates["q_outer"], "q_exact": q_exact,
           "q_inner_error": rates["q_inner"] / q_exact - 1.0, "q_outer_error": -rates["q_outer"] / q_exact - 1.0,
           "q_inner_error_at_rest": still["q_inner"] / q_exact - 1.0,
           "change_by_flow_linf": float(np.max(np.abs(drift[free]))),
           "change_by_flow_l2": float(np.sqrt(np.mean(drift[free] ** 2))),
           "below_cold": -float(lo), "above_hot": float(hi) - 1.0,
           "finite": bool(np.all(np.isfinite(np.asarray(t))))}
    return row
