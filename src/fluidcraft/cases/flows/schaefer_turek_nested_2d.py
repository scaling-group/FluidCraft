"""The Schaefer-Turek channel of schaefer_turek_2d on nested grids, the c1 immersion on the finest level (roadmap P2).

Geometry, conditions, time step, immersion (``bdim.history_free(eps, switch="c1")``, one cell wide),
forces (momentum exchange) and the scored Delta P (step potential, Neumann-anchored fit) are those of
:mod:`fluidcraft.cases.flows.schaefer_turek_2d`; only the grid differs. The coarsest level is its level-0 grid (334 x 62
cells, D/h = 15.1, h = H / 62); finer levels are patches with half the spacing of their parent, the
cylinder and the probes inside the finest one:

* box ``A`` (spacing h / 2): x in [0.053, 1.085], y in [0.026, 0.384], the channel up to five
  diameters behind the cylinder, three coarse cells from the walls;
* box ``B``: x in [0.099, 0.602], y in [0.099, 0.304], the cylinder and four diameters of near wake.

Level ``k`` of the family has the finest spacing of schaefer_turek_2d level ``k`` (D/h = 15.1 2^k), so the time
steps are identical: ``k = 1`` is the coarse grid plus ``B`` at h / 2; ``k = 2`` adds ``A`` at h / 2
and puts ``B`` at h / 4. (schaefer_turek_2d level 0 has no nested counterpart: the next coarser grid, 167 x 31
cells, would not coarsen in multigrid.) The same dt holds on every level.

:func:`simulate` runs one level; :func:`_compare` sets the seven quantities beside the uniform schaefer_turek_2d (scheme
``hf_c1``) on the grid of the same finest spacing (:data:`UNIFORM_REFERENCE`).
"""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import bdim, nested, ops
from fluidcraft.cases.flows import schaefer_turek_2d

QUANTITIES = {"2D-1": ("c_d", "c_l", "delta_p"), "2D-2": ("c_d_max", "c_l_max", "st", "delta_p")}
# Uniform schaefer_turek_2d (scheme hf_c1) from an earlier run, which a later
# integration reproduces bit for bit; kept for cross-checking the in-job uniform runs.
UNIFORM_REFERENCE = {
    1: {"2D-1": {"c_d": 5.688767956435609, "c_l": 0.01095789511923333, "delta_p": 0.11808730924715832},
        "2D-2": {"c_d_max": 3.726682334392153, "c_l_max": 1.2483539771735295, "st": 0.290395931592654,
                 "delta_p": 2.611904272452528}},
    2: {"2D-1": {"c_d": 5.597935363147016, "c_l": 0.01080271433652917, "delta_p": 0.11764226256049229},
        "2D-2": {"c_d_max": 3.2836649632727295, "c_l_max": 0.9848012111327309, "st": 0.29993600661543907,
                 "delta_p": 2.495340939983217}},
}


LAYOUTS = ("compact", "wide")


def make_nested(level: int, layout: str = "compact") -> nested.NestedGrid:
    """The nested grid whose finest spacing is that of schaefer_turek_2d level ``level`` (1 or 2; -1: smoke test).

    ``layout="wide"`` (level 2 only) is a control on the size of the finest box: box ``A`` as in
    the compact layout, the finest box x in [0.066, 0.899], y in [0.046, 0.364] (seven diameters of
    wake and most of the channel height) instead of ``B``.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}")
    if level == -1:
        coarse = schaefer_turek_2d.make_grid(-1)                     # 30 cells across the channel
        return nested.nest(coarse, [((4, 3), (28, 24))], align=8)
    coarse = schaefer_turek_2d.make_grid(0)                          # 334 x 62 cells, h = H / 62
    box_b = ((15, 15), (76, 31))                      # in cells of h: x 0.0992 - 0.6017, y 0.0992 - 0.3042
    if level == 1 and layout == "compact":
        return nested.nest(coarse, [box_b], align=8)
    if level == 2:
        box_a = ((8, 4), (156, 54))                   # in cells of h: x 0.0529 - 1.0845, y 0.0265 - 0.3835
        if layout == "compact":
            fine = ((2 * (15 - 8), 2 * (15 - 4)), (2 * 76, 2 * 31))
        else:
            fine = ((4, 6), (252, 96))                # in cells of h / 2: x 0.0661 - 0.8993, y 0.0463 - 0.3637
        return nested.nest(coarse, [box_a, fine], align=8)
    raise ValueError(f"schaefer_turek_nested_2d has levels 1 and 2 (the wide layout only 2; -1 for smoke tests), got {level}, {layout}")


def measure(nst: nested.NestedGrid) -> bdim.Immersion:
    """The cylinder's BDIM data on the faces of level 0 (physical coordinates)."""
    grid = nst.grids[0]
    distance, normal, body = [], [], []
    for d in range(grid.ndim):
        dist, n_d = schaefer_turek_2d.cylinder_sdf(nst.faces(0, d))
        distance.append(jnp.asarray(dist))
        normal.append(tuple(jnp.asarray(c) for c in n_d))
        body.append(jnp.zeros(grid.shape))
    return bdim.immersion(distance, normal, body, schaefer_turek_2d.EPS_CELLS * grid.h, jnp.zeros(grid.shape))


def probes(grid, origin) -> dict:
    """The Delta P functionals of :func:`fluidcraft.cases.flows.schaefer_turek_2d.probes` on a patch whose interior starts at ``origin``."""
    def shift(point):
        return tuple(a - o for a, o in zip(point, origin))

    front, rear = shift(schaefer_turek_2d.FRONT), shift(schaefer_turek_2d.REAR)
    out = {"bilinear": ({"p": schaefer_turek_2d._interpolation(grid, front), "u": []},
                        {"p": schaefer_turek_2d._interpolation(grid, rear), "u": []})}
    for name, cells in (("q234", schaefer_turek_2d.PROBE_CELLS), ("q456", schaefer_turek_2d.FAR_CELLS)):
        out[name] = ({"p": schaefer_turek_2d._extrapolation(grid, front, schaefer_turek_2d.FRONT_NORMAL, cells), "u": []},
                     {"p": schaefer_turek_2d._extrapolation(grid, rear, schaefer_turek_2d.REAR_NORMAL, cells), "u": []})
    out["neumann"] = (schaefer_turek_2d._neumann(grid, front, schaefer_turek_2d.FRONT_NORMAL), schaefer_turek_2d._neumann(grid, rear, schaefer_turek_2d.REAR_NORMAL))
    return out


def initial_velocity(nst: nested.NestedGrid, um: float, perturb: bool) -> list:
    """Poiseuille flow on every level; for 2D-2 the vortex of schaefer_turek_2d behind the cylinder."""
    u = []
    for l in range(nst.levels):
        _, y = nst.faces(l, 0)
        ux = 4.0 * um * y * (schaefer_turek_2d.H - y) / schaefer_turek_2d.H ** 2
        xv, yv = nst.faces(l, 1)
        uy = np.zeros(xv.shape)
        if perturb:
            uy = 0.5 * (2.0 * um / 3.0) * np.exp(-((xv - 0.35) ** 2 + (yv - 0.22) ** 2) / 0.03 ** 2)
        u.append((jnp.asarray(ux), jnp.asarray(uy)))
    return nested.average_down(nst, u)


def simulate(level: int, case: str, t_end: float | None = None, layout: str = "compact") -> dict:
    """March one case on the nested grid of one level; histories and diagnostics as in :func:`b2.simulate`."""
    um = schaefer_turek_2d.CASES_UM[case]
    ubar = 2.0 * um / 3.0
    t_end = schaefer_turek_2d.T_END[case] if t_end is None else t_end
    nst = make_nested(level, layout)
    fine = nst.grids[0]
    h = fine.h
    bc = schaefer_turek_2d.boundary_conditions(um)
    dt_limit = min(schaefer_turek_2d.DIFFUSION_SAFETY * h * h / (4.0 * schaefer_turek_2d.NU), schaefer_turek_2d.CFL * h / um)
    nsteps = math.ceil(t_end / dt_limit)
    dt = t_end / nsteps
    imm = measure(nst)
    slot = bdim.history_free(schaefer_turek_2d.EPS_CELLS * h, "c1")
    step = nested.make_step(nst, schaefer_turek_2d.NU, dt, bc, **slot)
    u0 = initial_velocity(nst, um, perturb=(case == "2D-2"))

    sdf_f = [schaefer_turek_2d.cylinder_sdf(nst.faces(0, d))[0] for d in range(fine.ndim)]
    own_f = [jnp.asarray(s < schaefer_turek_2d.OWN_MARGIN, dtype=u0[0][0].dtype) for s in sdf_f]
    own_c = jnp.asarray(schaefer_turek_2d.cylinder_sdf(nst.centres(0))[0] < schaefer_turek_2d.OWN_MARGIN, dtype=u0[0][0].dtype)
    vol = h ** fine.ndim
    probe = probes(fine, nst.origins[0])

    def pressure_part(mu, phi):
        out = []
        for j in range(fine.ndim):
            flux = tuple(mu[d] if d == j else jnp.zeros_like(mu[d]) for d in range(fine.ndim))
            out.append(vol * ops.fixed_sum(own_c * phi * ops.divergence(flux, h)))
        return jnp.stack(out)

    def impulse(mu, f, mixed, phi):
        mix_part = jnp.stack([vol * ops.fixed_sum(own_f[j] * (mixed[j] - f[j])) for j in range(fine.ndim)])
        return mix_part + pressure_part(mu, phi)

    def delta_p(p, u):
        return jnp.stack([schaefer_turek_2d._evaluate(probe[k][0], p, u) - schaefer_turek_2d._evaluate(probe[k][1], p, u)
                          for k in schaefer_turek_2d.PROBES])

    def march(u0, imm, weights):
        # the weights are an argument, so the solver hierarchy is traced (nested.CompositeProjection)
        comp = nested.CompositeProjection(nst, weights)
        mu = weights[0]

        def body(carry, _):
            u, phi, _ = carry
            u_new, phi, st = step(u, phi, imm, comp)
            q = 0.5 * impulse(mu, st["f1"][0], st["mixed1"][0], st["phi1"][0]) \
                + impulse(mu, st["w"][0], st["mixed2"][0], st["phi2"][0])
            p = (0.5 * st["phi1"][0] + st["phi2"][0]) / dt
            mid = tuple(0.5 * (a + b) for a, b in zip(u[0], u_new[0]))
            out = {"force": -schaefer_turek_2d.RHO * q / dt, "force_p": -schaefer_turek_2d.RHO * pressure_part(mu, p),
                   "dp": delta_p(p, mid), "iterations": st["iterations"]}
            return (u_new, phi, p), out

        _, phi0 = nested.zeros(nst)
        (u, phi, p_last), hist = jax.lax.scan(body, (u0, phi0, jnp.zeros(fine.shape)), None, length=nsteps)
        return u, phi, hist, p_last

    weights = nested.poisson_weights(nst, imm.mu0)
    start = time.perf_counter()
    run = jax.jit(march).lower(u0, imm, weights).compile()
    compile_seconds = time.perf_counter() - start
    start = time.perf_counter()
    u, phi, hist, p_last = jax.block_until_ready(run(u0, imm, weights))
    seconds = time.perf_counter() - start

    from fluidcraft.ref.poisson import dead_cells
    live = [nested.valid_cells(nst, l) & ~np.asarray(dead_cells(weights[l])) for l in range(nst.levels)]
    div = nested.divergence(nst, u)
    max_div = max(float(np.max(np.abs(np.asarray(d)[m]))) for d, m in zip(div, live)) * h / um
    from fluidcraft.ref.boundary import net_outflux
    scale = 2.0 / (schaefer_turek_2d.RHO * ubar ** 2 * schaefer_turek_2d.DIAMETER)
    force, force_p, dp = (np.asarray(hist[k]) for k in ("force", "force_p", "dp"))
    t_mid = dt * (np.arange(nsteps) + 0.5)
    series = {f"step_{name}": {"t": t_mid, "v": dp[:, k]} for k, name in enumerate(schaefer_turek_2d.PROBES)}
    finite = bool(np.all(np.isfinite(force)) and np.all(np.isfinite(dp)))
    its = np.asarray(hist["iterations"])
    return {
        "nested": nst, "layout": layout, "u_final": [tuple(np.asarray(c) for c in ul) for ul in u],
        "p_step_final": np.asarray(p_last), "level": level, "dt": dt, "steps": nsteps, "t": t_mid,
        "c_d": scale * force[:, 0], "c_l": scale * force[:, 1], "c_d_pressure_step": scale * force_p[:, 0],
        "c_d_pressure_extra": {"t": np.array([np.nan]), "v": np.array([np.nan])},
        "delta_p": dp[:, schaefer_turek_2d.PROBES.index("neumann")], "delta_p_series": series,
        "iterations": its, "seconds": seconds, "compile_seconds": compile_seconds,
        "max_div": max_div, "net_outflux": float(net_outflux(u[-1], nst.grids[-1])) / (ubar * schaefer_turek_2d.H),
        "finite": finite,
    }


def _grid_info(sim: dict) -> dict:
    nst = sim["nested"]
    its = sim["iterations"]
    levels = []
    for l, g in enumerate(nst.grids):
        levels.append({"level": l, "h": g.h, "d_over_h": schaefer_turek_2d.DIAMETER / g.h, "cells": list(g.cells),
                       "shape": list(g.shape), "origin": list(nst.origins[l]),
                       "valid_cells": int(nested.valid_cells(nst, l).sum())})
    return {"levels": levels, "d_over_h": schaefer_turek_2d.DIAMETER / nst.grids[0].h, "dt": sim["dt"], "steps": sim["steps"],
            "cells_composite": nst.cells(), "cells_stored": nst.stored(),
            "iterations_per_solve_mean": float(np.mean(its)), "iterations_per_solve_max": int(np.max(its)),
            "iterations_per_solve_last_100": float(np.mean(its[-100:])),
            "seconds": sim["seconds"], "compile_seconds": sim["compile_seconds"],
            "ms_per_step": 1e3 * sim["seconds"] / sim["steps"],
            "ns_per_cell_step": 1e9 * sim["seconds"] / (nst.cells() * sim["steps"]),
            "max_div": sim["max_div"], "net_outflux": sim["net_outflux"], "finite": sim["finite"]}


def _analyse(sim: dict, case: str) -> dict:
    return schaefer_turek_2d.analyse_steady(sim) if case == "2D-1" else schaefer_turek_2d.analyse_periodic(sim)


def _compare(nested_row: dict, uniform_row: dict, case: str) -> dict:
    out = {}
    for k in QUANTITIES[case]:
        a, b = nested_row.get(k), uniform_row.get(k)
        rel = abs(a - b) / abs(b) if (a is not None and b is not None and np.isfinite(a) and np.isfinite(b)
                                      and b != 0.0) else float("nan")
        out[k] = {"nested": a, "uniform": b, "relative_difference": rel}
    return out


