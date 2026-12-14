"""Taylor-Couette flow between two BDIM cylinders.

The inner cylinder (radius R1) rotates at OMEGA, the outer one (radius R2) is
at rest; both walls are immersed with BDIM in a periodic box. The steady
solution is u_theta = A r + B / r with A = -OMEGA R1^2 / (R2^2 - R1^2) and
B = OMEGA R1^2 R2^2 / (R2^2 - R1^2); the fluid exerts the torque
-4 pi rho nu B on the inner cylinder (per unit depth).

Besides the error on all fluid faces, every grid reports the error split into
the interior (d > 2 eps) and the band (0 < d <= 2 eps), and the effective wall
radii of the Couette profile fitted to the interior field (in cells, positive
when the wall sits inside the fluid). ``run`` scores the history-free band
(``SCHEME``) and reports the BDIM step as a baseline; the check
``tests.checks.taylor_couette_2d_wall_shift`` runs the BDIM step with and without
the wall shift.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import bdim, stepper
from fluidcraft.ref.bdim import measure
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import field_snapshots
from fluidcraft.cases.common.convergence import observed_orders

BOX = 2.5
CENTRE = (1.25, 1.25)
R1, R2 = 0.5, 1.0
OMEGA = 1.0
NU = 0.1
L2_ORDER_MIN = 1.8


def _polar(points):
    x, y = points
    dx, dy = x - CENTRE[0], y - CENTRE[1]
    return dx, dy, np.hypot(dx, dy)


def signed_distance(points, r1=R1, r2=R2):
    """Distance to the nearer wall, positive in the gap; normal points into the fluid."""
    dx, dy, r = _polar(points)
    r_safe = np.where(r > 0.0, r, 1.0)
    inner, outer = r - r1, r2 - r
    d = np.minimum(inner, outer)
    sign = np.where(inner < outer, 1.0, -1.0)
    return d, (sign * dx / r_safe, sign * dy / r_safe)


def exact_velocity(points, r1=R1, r2=R2):
    """Couette profile in the gap, rigid rotation inside R1, rest outside R2."""
    dx, dy, r = _polar(points)
    r_safe = np.where(r > 0.0, r, 1.0)
    a = -OMEGA * r1**2 / (r2**2 - r1**2)
    b = OMEGA * r1**2 * r2**2 / (r2**2 - r1**2)
    ut = np.where(r < r1, OMEGA * r, np.where(r > r2, 0.0, a * r + b / r_safe))
    return (-ut * dy / r_safe, ut * dx / r_safe)


def body_velocity(points, r1=R1, r2=R2):
    """Rigid rotation of the inner cylinder; the outer cylinder is at rest."""
    dx, dy, r = _polar(points)
    inner = r < 0.5 * (r1 + r2)
    return (np.where(inner, -OMEGA * dy, 0.0), np.where(inner, OMEGA * dx, 0.0))


def exact_torque(nu: float = NU, rho: float = 1.0, r1=R1, r2=R2) -> float:
    b = OMEGA * r1**2 * r2**2 / (r2**2 - r1**2)
    return -4.0 * np.pi * rho * nu * b


def effective_walls(grid: Grid, u, eps_cells: float, r1=R1, r2=R2) -> tuple[float, float]:
    """Wall radii of the Couette profile ``A r + B / r`` fitted to the interior faces.

    Returns ``((R1_eff - R1) / h, (R2 - R2_eff) / h)``: positive when the
    effective wall lies inside the fluid gap; NaN when the gap has fewer than
    two interior faces (``d > 2 eps``).
    """
    rows, rhs = [], []
    for d in range(2):
        points = grid.faces(d)
        dist, _ = signed_distance(points, r1, r2)
        dx, dy, r = _polar(points)
        keep = dist > 2.0 * eps_cells * grid.h
        rsq = np.where(keep, r * r, 1.0)
        if d == 0:   # u_x = -A dy - B dy / r^2
            rows.append(np.stack([-dy[keep], -dy[keep] / rsq[keep]], axis=1))
        else:        # u_y = A dx + B dx / r^2
            rows.append(np.stack([dx[keep], dx[keep] / rsq[keep]], axis=1))
        rhs.append(np.asarray(u[d])[keep])
    matrix = np.concatenate(rows)
    if matrix.shape[0] < 2:
        return float("nan"), float("nan")
    (a, b), *_ = np.linalg.lstsq(matrix, np.concatenate(rhs), rcond=None)
    r1_eff = math.sqrt(b / (OMEGA - a)) if b / (OMEGA - a) > 0 else float("nan")
    r2_eff = math.sqrt(-b / a) if a != 0.0 and -b / a > 0 else float("nan")
    return (r1_eff - r1) / grid.h, (r2 - r2_eff) / grid.h


def _norms(diff):
    if diff.size == 0:
        return float("nan"), float("nan")
    return float(np.sqrt(np.mean(diff * diff))), float(np.max(np.abs(diff)))


HF_SWITCH = {"hf": "c0", "hf_c1": "c1"}


def run_grid(n: int, eps_cells: float = 1.0, decay_times: float = 5.0,
             safety: float = 0.2, corrector: str = "once", band: str = "mix",
             mu1_scale: float = 1.0, band_iters: int = 60, r1: float = R1,
             r2: float = R2, snapshot: tuple[str, str] | None = None,
             wall_shift: bool = False) -> dict:
    """March from the exact field for ``decay_times`` slowest viscous decay times.

    ``corrector`` and ``band`` pick the second Heun stage and the immersion:
    ``"mix"`` (BDIM), ``"constrain"`` (fixed point of the mixing), ``"hf"``
    (band rebuilt from the fluid every stage, momentum read through the
    wall-consistent ghost field: the C0 prototype) or ``"hf_c1"`` (the same
    with the smooth switch, :func:`fluidcraft.ref.bdim.rebuild_c1`);
    ``mu1_scale`` scales the first moment; ``r1`` and ``r2`` are the wall radii.
    ``snapshot = (case, name)`` keeps the final state in the field archive
    (:mod:`fluidcraft.cases.common.field_snapshots`). ``wall_shift`` measures the weights with the
    sigma-dependent shift of the signed distance (``measure(..., wall_sigma)``).
    """
    grid = Grid((n, n), BOX / n)
    sdf = functools.partial(signed_distance, r1=r1, r2=r2)
    t_end = decay_times * (r2 - r1) ** 2 / (np.pi**2 * NU)
    nsteps = math.ceil(t_end / (safety * grid.h**2 / NU))
    dt = t_end / nsteps
    wall_sigma = NU * dt / grid.h**2 if wall_shift else None
    imm = measure(grid, sdf, functools.partial(body_velocity, r1=r1, r2=r2), eps_cells, wall_sigma)
    if mu1_scale != 1.0:
        imm = bdim.scale_mu1(imm, mu1_scale)
    closure = None
    if band == "mix":
        immerse = bdim.mix
    elif band == "constrain":
        immerse = functools.partial(bdim.constrain, iters=band_iters)
    elif band in HF_SWITCH:
        slots = bdim.history_free(eps_cells * grid.h, HF_SWITCH[band])
        immerse, closure = slots["immerse"], slots["closure"]
    else:
        raise ValueError(f"unknown band treatment {band!r}")
    u0 = tuple(jnp.asarray(exact_velocity(grid.faces(d), r1, r2)[d]) for d in range(2))
    step = stepper.make_immersed_step(grid.h, NU, dt, immerse=immerse, corrector=corrector,
                                      closure=closure)

    def march(u, imm):
        # imm is an argument, not a captured constant: XLA would otherwise try
        # to constant-fold the geometry work (slow for the probe windows)
        def body(_, state):
            v, p = state
            v, p, _, _ = step(v, p, imm)
            return v, p

        return jax.lax.fori_loop(0, nsteps - 1, body, (u, jnp.zeros(grid.shape)))

    u, phi = jax.jit(march)(u0, imm)
    u, phi, impulse, iters = jax.jit(step)(u, phi, imm)
    # The velocity the scheme represents: the BDIM state itself, or, with a
    # momentum closure, the closure field (the band state is then only the
    # immersed field the projection acts on).
    vel = u if closure is None else jax.jit(lambda v, m: closure(v, m, grid.h))(u, imm)
    if snapshot is not None:
        field_snapshots.save(snapshot[0], snapshot[1], grid, vel, p=phi, sdf=sdf(grid.centres())[0],
                    time=t_end, band=band, n=n, gap_cells=round((r2 - r1) / grid.h, 1),
                    velocity="the velocity the scheme represents (closure field for the band)")

    diffs, states, interior, torque = [], [], [], 0.0
    for d in range(2):
        points = grid.faces(d)
        dist, _ = sdf(points)
        fluid = dist > 0.0
        exact = exact_velocity(points, r1, r2)[d]
        diffs.append((np.asarray(vel[d]) - exact)[fluid])
        states.append((np.asarray(u[d]) - exact)[fluid])
        interior.append((dist > 2.0 * eps_cells * grid.h)[fluid])
        dx, dy, r = _polar(points)
        lever = -dy if d == 0 else dx  # (x - c) x I, z-component
        torque += float(np.sum(np.where(r < 0.5 * (r1 + r2), lever * np.asarray(impulse[d]), 0.0)))
    diff = np.concatenate(diffs)
    inside = np.concatenate(interior)
    torque = -torque * grid.h**2 / dt  # torque of the fluid on the inner cylinder (rho = 1)
    l2, linf = _norms(diff)
    l2_int, linf_int = _norms(diff[inside])
    l2_band, linf_band = _norms(diff[~inside])
    l2_state, linf_state = _norms(np.concatenate(states))
    off_in, off_out = effective_walls(grid, u, eps_cells, r1, r2)
    exact_t = exact_torque(r1=r1, r2=r2)
    return {
        "n": n, "h": grid.h, "dt": dt, "steps": nsteps, "eps_cells": eps_cells,
        "gap_cells": (r2 - r1) / grid.h,
        "sigma": NU * dt / grid.h**2, "corrector": corrector, "band": band, "mu1_scale": mu1_scale,
        "l2_u": l2, "linf_u": linf, "l2_int": l2_int, "linf_int": linf_int,
        "l2_band": l2_band, "linf_band": linf_band,
        "l2_state": l2_state, "linf_state": linf_state,
        "wall_in_cells": off_in, "wall_out_cells": off_out,
        "torque": torque, "torque_exact": exact_t,
        "torque_error": abs(torque - exact_t) / abs(exact_t),
        "constraint_residual": float(bdim.constraint_residual(u, imm, grid.h)),
        "cg_iterations_last_step": int(iters),
        **({"wall_shift_cells": bdim.wall_offset_cells(wall_sigma, eps_cells)} if wall_shift else {}),
    }


ORDER_KEYS = ("l2_u", "linf_u", "l2_int", "linf_int", "l2_band", "linf_band", "l2_state",
              "torque_error")


# The scored immersion: the history-free band with the wall-consistent momentum
# closure and the smooth switch (c1; "hf" is the C0 prototype). The
# default BDIM step (mixing, WaterLily's second stage) stays first order here
# for any time step and is reported as the baseline.
SCHEME = {"band": "hf_c1", "corrector": "once"}
BASELINE = {"band": "mix", "corrector": "once"}


def run(quick: bool = False, eps_cells: float = 1.0) -> dict:
    ns = (32, 64, 128) if quick else (32, 64, 128, 256)
    def snap(n, opts):
        return ("taylor_couette_2d.run", f"{opts['band']}-n{n}") if n == ns[-1] else None

    rows = [run_grid(n, eps_cells, snapshot=snap(n, SCHEME), **SCHEME) for n in ns]
    orders = {k: observed_orders([r[k] for r in rows]) for k in ORDER_KEYS}
    base = [run_grid(n, eps_cells, snapshot=snap(n, BASELINE), **BASELINE) for n in ns]
    checks = {"l2_u_order": orders["l2_u"][-1] >= L2_ORDER_MIN,
              "torque_error_order": orders["torque_error"][-1] >= L2_ORDER_MIN}
    return {
        "case": "taylor_couette_2d.run", "impl": "ref", "quick": quick, "scheme": SCHEME,
        "setup": {"box": BOX, "r1": R1, "r2": R2, "omega": OMEGA, "nu": NU},
        "criteria": {"l2_u_order_min": L2_ORDER_MIN, "torque_error_order_min": L2_ORDER_MIN},
        "grids": rows, "orders": orders,
        "baseline": {"scheme": BASELINE, "grids": base,
                     "orders": {k: observed_orders([r[k] for r in base]) for k in ORDER_KEYS}},
        "checks": checks, "passed": all(checks.values()),
    }


CASES = {"run": run}
