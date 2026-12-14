"""Checks of the valve case before the hinged leaflet, steps 2 to 4.

``VF1`` (the stop): the hinged plate of VB1 in fluid at rest inside the container at rest. A constant
torque pushes it onto a lower limit of its angle; then the torque is reversed. Checked: the angle is
never below the limit by more than 1e-12 rad; on the stop the angular velocity is exactly zero; the
stop's torque equals minus the sum of the external and the fluid torque to round-off; the plate
leaves the stop in the first step after the reversal; a stop without limits gives the bits of the
step without the option.

``VF2`` (report): a barrier of 4 cells' thickness closes a plane channel down to a gap of g cells.
Reported: the flux over the plane Poiseuille flux of that gap at the measured pressure difference,
for g = 4, 3, 2, 1.5, and for the same gaps on a grid twice as fine. The pressure is the step potential
``(phi_1 / 2 + phi_2) / dt``, which closes the steady momentum balance to round-off; the instantaneous
pressure of ``make_bounded_pressure`` does not with prescribed velocities at both ends (both are reported).

``VE1``: the oscillating flow between two plane walls at a prescribed flux Q0 sin(omega t) (Womersley's
solution for a channel). Both ends prescribe the exact profile, two profiles times two time factors.
Checked: the L2 error of the velocity over one period, on three grids. ``VE2`` (report): the same with
plug flow at both ends; the distance from the inlet at which the exact profile is recovered.

``VG1``: Poiseuille flow between two immersed plane walls in a bounded box, the parabola prescribed at
the inlet and at the outlet, on the coupled step with walls and domain conditions (a locked circle
buried in the upper wall is the step's rigid body). G0: the same step against the fixed-geometry
bounded step with the same immersed boundary, with a pulsating inflow factor, bit for bit. G1: the
pressure gradient against the exact one on three grids; per run the largest sum of the projection's
right-hand side over the live cells relative to the inlet flux, and the CG iterations.
"""

from __future__ import annotations

import hashlib
import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import ops
from fluidcraft.ref.bdim import immersion, measure, wall_offset_cells
from fluidcraft.ref.boundary import Side, make_bounded_immersed_step, make_bounded_pressure, make_fill, poisson_weights
from fluidcraft.ref.free_body import Mount, RigidBody, AngleStop, Walls, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.boundary import convection_for
from fluidcraft.ref.poisson import make_preconditioner
from fluidcraft.ref.stepper import make_rhs
from fluidcraft.cases.common import convection_scheme as convection_option
from fluidcraft.cases.common import field_snapshots
from fluidcraft.cases.bodies import cylinder_shear_2d
from tests.checks import rotating_bodies_2d


def _hash(*arrays) -> str:
    m = hashlib.sha256()
    for a in arrays:
        m.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return m.hexdigest()


def _bounded(nx: int, ny: int, h: float) -> Grid:
    return Grid.bounded((nx, ny), h, ghost=(cylinder_shear_2d._ghost(nx), cylinder_shear_2d._ghost(ny)))


def _orders(values, hs):
    if not all(v > 0.0 for v in values):
        return []
    return [math.log(values[k] / values[k + 1]) / math.log(hs[k] / hs[k + 1]) for k in range(len(values) - 1)]


def momentum_balance(u, p, grid: Grid, nu: float, mask, conv=None) -> dict:
    """How well a pressure closes the steady x-momentum balance ``R_x(u) = dp/dx`` on the faces of ``mask``.

    ``R`` is the momentum right-hand side of the step (viscous minus convective term, the step's
    own operators), ``dp/dx`` the step's gradient. Returns the largest ``|R_x - dp/dx|`` and the
    largest ``|dp/dx|`` over the masked x-faces.
    """
    r = make_rhs(grid.h, nu, convection_for(grid, conv))(u)[0]
    g = ops.gradient(p, grid.h)[0]
    m = jnp.asarray(mask)
    return {"residual_max": float(jnp.max(jnp.abs(jnp.where(m, r - g, 0.0)))),
            "gradient_max": float(jnp.max(jnp.abs(jnp.where(m, g, 0.0))))}


def _bulk(grid: Grid, x0: float, x1: float, y0: float, y1: float):
    """x-faces with ``x0 <= x <= x1`` and ``y0 <= y <= y1`` (domain coordinates)."""
    x, y = grid.faces(0)
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)


# --------------------------------------------------------------------------- VF1

F1_NU = 0.01
F1_TORQUE = 0.05
F1_LOWER = 0.1
F1_PUSH, F1_BACK = 2.0, 0.5
F1_CRITERIA = {"overshoot": 1e-12, "torque_balance": 1e-12}


def _at_rest(points):
    return tuple(jnp.zeros_like(points[0]) for _ in points)


def f1_setup(n: int, conv=None):
    grid = Grid((n, n), rotating_bodies_2d.B1_BOX / n)
    dt = min(0.125 * grid.h ** 2 / F1_NU, 0.004 * 128.0 / n)
    centre = (0.5 * rotating_bodies_2d.B1_BOX, 0.5 * rotating_bodies_2d.B1_BOX)
    mount = Mount((0.0, 0.0), (0.0, 0.0), centre, (False, False, True))
    walls = Walls(rotating_bodies_2d.container_sdf, _at_rest)

    def make(torque, stop):
        body = RigidBody(rotating_bodies_2d.plate_sdf, 1.0, (0.0, 0.0, torque), oriented=True)
        return make_coupled_step(grid, F1_NU, dt, body, walls, mount=mount, tol=1e-10, stop=stop,
                                 **convection_option.options(conv, grid))

    def state(stop_keys: bool):
        zeros = jnp.zeros(grid.shape)
        ext = initial_extra(grid, 3, solved=1, orientation=rotating_bodies_2d.B1_ANGLE0, stop=stop_keys)
        return ((zeros, zeros), zeros, tuple(jnp.asarray(np.float64(c)) for c in centre), jnp.zeros(3),
                jnp.zeros(3), ext)

    return grid, dt, make, state


def _f1_march(step, state, nsteps):
    def body_fn(carry, _):
        carry = step(carry)
        e = carry[5]
        return carry, jnp.stack([carry[3][2], e["orientation"], e["stop"], e["stop_side"].astype(e["t"].dtype),
                                 e["force"][2], jnp.max(e["res"]), jnp.max(e["cg"]).astype(e["t"].dtype)])

    final, rows = jax.jit(lambda st: jax.lax.scan(body_fn, st, None, length=nsteps))(state)
    return final, np.asarray(rows)


def f1_run(n: int = 128, push: float = F1_PUSH, back: float = F1_BACK, conv=None, bits_steps: int = 40) -> dict:
    grid, dt, make, state = f1_setup(n, conv)
    stop = AngleStop(lower=F1_LOWER)
    n1, n2 = int(round(push / dt)), int(round(back / dt))
    mid, rows1 = _f1_march(make(-F1_TORQUE, stop), state(True), n1)
    end, rows2 = _f1_march(make(F1_TORQUE, stop), mid, n2)
    rows = np.concatenate([rows1, rows2])
    omega, angle, reaction, side, fluid = (rows[:, k] for k in range(5))
    ext_torque = np.concatenate([np.full(n1, -F1_TORQUE), np.full(n2, F1_TORQUE)])
    on = side != 0.0
    resting = on.copy()
    resting[1:] &= on[:-1]                       # on the stop at both ends of the step
    resting[0] = False
    landing = int(np.argmax(on)) if on.any() else -1
    balance = np.abs(reaction + ext_torque + fluid)[resting]
    # a stop without limits against the step without the option, bit for bit
    free_a = jax.jit(lambda st: jax.lax.fori_loop(0, bits_steps, lambda _, c: make(-F1_TORQUE, None)(c), st))(state(False))
    free_b = jax.jit(lambda st: jax.lax.fori_loop(0, bits_steps, lambda _, c: make(-F1_TORQUE, AngleStop())(c), st))(state(True))
    sha_a = _hash(*free_a[0], free_a[1], free_a[3], free_a[5]["orientation"])
    sha_b = _hash(*free_b[0], free_b[1], free_b[3], free_b[5]["orientation"])
    checks = {
        "finite": bool(np.all(np.isfinite(rows))),
        "lands": landing >= 0,
        "never_past_the_limit": float(np.max(F1_LOWER - angle)) <= F1_CRITERIA["overshoot"],
        "at_rest_on_the_stop": bool(on.any() and np.all(omega[on] == 0.0)),
        "stop_torque_balances": bool(resting.any() and np.max(balance) <= F1_CRITERIA["torque_balance"] * F1_TORQUE),
        "leaves_in_the_first_step": bool(rows2[0, 3] == 0.0 and rows2[0, 0] > 0.0 and rows2[0, 1] > F1_LOWER),
        "no_limits_same_bits": sha_a == sha_b,
    }
    time = dt * np.arange(1, n1 + n2 + 1)
    if field_snapshots.enabled():
        points = tuple(jnp.asarray(p) for p in grid.centres())
        sdf = np.minimum(np.asarray(rotating_bodies_2d.plate_sdf(points, mid[2], mid[5]["orientation"])[0]),
                         np.asarray(rotating_bodies_2d.container_sdf(points)[0]))
        field_snapshots.save("VF1", f"on_stop_n{n}", grid, mid[0], p=mid[1], sdf=sdf, time=n1 * dt, n=n)
    return {"n": n, "h": grid.h, "dt": dt, "steps_push": n1, "steps_back": n2, "torque": F1_TORQUE,
            "lower": F1_LOWER, "angle0": rotating_bodies_2d.B1_ANGLE0,
            "landing_step": landing, "landing_time": float(time[landing]) if landing >= 0 else None,
            "steps_on_stop": int(on.sum()), "overshoot_max": float(np.max(F1_LOWER - angle)),
            "omega_on_stop_max": float(np.max(np.abs(omega[on]))) if on.any() else None,
            "balance_max": float(np.max(balance)) if resting.any() else None,
            "stop_torque_min_resting": float(np.min(reaction[resting])) if resting.any() else None,
            "stop_torque_end_of_push": float(rows1[-1, 2]), "fluid_torque_end_of_push": float(rows1[-1, 4]),
            "first_step_back": {"side": float(rows2[0, 3]), "omega": float(rows2[0, 0]),
                                "angle_minus_limit": float(rows2[0, 1] - F1_LOWER)},
            "angle_end": float(angle[-1]), "omega_end": float(omega[-1]),
            "residual_max": float(np.max(rows[:, 5])), "cg_max": int(np.max(rows[:, 6])),
            "free_sha256": sha_a, "no_limits_sha256": sha_b, "checks": checks,
            "series": {"time": time.tolist(), "omega": omega.tolist(), "angle": angle.tolist(),
                       "stop": reaction.tolist(), "side": side.tolist(), "fluid": fluid.tolist(),
                       "external": ext_torque.tolist()}}


def vf1(quick: bool = False) -> dict:
    if quick:
        row = f1_run(64, push=0.2, back=0.05, bits_steps=3)
        checks = {"finite": row["checks"]["finite"]}
        return {"case": "VF1", "impl": "ref", "quick": True, "grids": [row], "checks": checks,
                "passed": all(checks.values())}
    rows = [f1_run(n) for n in (128, 192)]
    checks = {f"n{r['n']}_{k}": v for r in rows for k, v in r["checks"].items()}
    return {"case": "VF1", "impl": "ref", "quick": False, "criteria": F1_CRITERIA, "grids": rows, "checks": checks,
            "passed": all(checks.values())}


# --------------------------------------------------------------------------- VF2

F2_NU = 1.0
F2_THICK = 0.125             # barrier thickness over the channel height: 4 cells on 32
F2_LENGTH = 2.0
F2_GAPS = (4.0, 3.0, 2.0, 1.5)   # in cells of the 32-cell grid


def _parabola(height: float, y0: float = 0.0, mean: float = 1.0):
    def profile(points):
        s = (np.asarray(points[1]) - y0) / height
        return (np.where((s > 0.0) & (s < 1.0), 6.0 * mean * s * (1.0 - s), 0.0), np.zeros_like(points[1]))

    return profile


def f2_run(n: int, gap: float, t_end: float = 0.4) -> dict:
    """``gap`` over the channel height; the barrier hangs from the upper wall at the middle of the channel."""
    nx = int(round(F2_LENGTH * n))
    grid = _bounded(nx, n, 1.0 / n)
    h = grid.h
    dt = 0.125 * h * h / F2_NU
    nsteps = int(math.ceil(t_end / dt))
    x0, x1 = 0.5 * F2_LENGTH - 0.5 * F2_THICK, 0.5 * F2_LENGTH + 0.5 * F2_THICK
    cx, hx = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
    cy, hy = gap + 1.0, 1.0                                   # the box [x0, x1] x [gap, gap + 2]

    def barrier(points):
        qx, qy = jnp.abs(points[0] - cx) - hx, jnp.abs(points[1] - cy) - hy
        ox, oy = jnp.maximum(qx, 0.0), jnp.maximum(qy, 0.0)
        outside = jnp.hypot(ox, oy)
        d = outside + jnp.minimum(jnp.maximum(qx, qy), 0.0)
        safe = jnp.where(outside > 0.0, outside, 1.0)
        nx_ = jnp.where(outside > 0.0, ox / safe, jnp.where(qx > qy, 1.0, 0.0)) * jnp.sign(points[0] - cx)
        ny_ = jnp.where(outside > 0.0, oy / safe, jnp.where(qx > qy, 0.0, 1.0)) * jnp.sign(points[1] - cy)
        return d, (nx_, ny_)

    profile = _parabola(1.0)
    bc = ((Side("inflow", profile), Side("inflow", profile)), (Side("wall"), Side("wall")))
    fill = make_fill(grid, bc)
    imm = measure(grid, barrier, _at_rest, 1.0)
    step = make_bounded_immersed_step(grid, F2_NU, dt, bc, tol=1e-10)
    pressure = make_bounded_pressure(grid, F2_NU, bc, tol=1e-10)
    yc = np.asarray(grid.centres()[1])
    u0 = fill((jnp.asarray(np.broadcast_to(profile(grid.faces(0))[0], grid.shape).copy()), jnp.zeros(grid.shape)))
    gx, gy = grid.ghost
    i1, i2 = gx + int(round((cx - 0.5) * n)), gx + int(round((cx + 0.5) * n))   # half a height either side
    rows_y = slice(gy, gy + n)

    def run(u):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)

        def body_fn(carry, _):
            u, phi = carry
            u, phi, st = step(u, phi, imm, precond)
            p = (0.5 * st["phi1"] + st["phi2"]) / dt
            dp = jnp.mean(p[i1, rows_y]) - jnp.mean(p[i2, rows_y])
            return (u, phi), jnp.stack([dp, jnp.max(st["iterations"]).astype(dp.dtype)])

        (u, phi), hist = jax.lax.scan(body_fn, (u, jnp.zeros(grid.shape)), None, length=nsteps)
        p, iters = pressure(u, imm, precond)
        return u, p, hist, iters

    def last(u):                                               # one more step: its potentials at the steady state
        mu = poisson_weights(imm, grid)
        _, _, st = step(u, jnp.zeros(grid.shape), imm, make_preconditioner(mu, h, "mg", grid.periodic))
        return (0.5 * st["phi1"] + st["phi2"]) / dt

    u, p, hist, iters = jax.jit(run)(u0)
    bulk = _bulk(grid, 0.25, 0.6, 0.2, 0.8)                    # well upstream of the barrier, away from the walls
    balance = {"instantaneous": momentum_balance(u, p, grid, F2_NU, bulk),
               "step_potential": momentum_balance(u, jax.jit(last)(u), grid, F2_NU, bulk)}
    hist = np.asarray(hist)
    p = np.asarray(p)
    dp = float(np.mean(p[i1, rows_y]) - np.mean(p[i2, rows_y]))
    channel = 12.0 * F2_NU * (1.0 - F2_THICK)                 # the open channel's own drop between the two sections
    # the step potential is the pressure that closes the steady momentum balance (VP1 and the balance below)
    poiseuille = (float(hist[-1, 0]) - channel) * gap ** 3 / (12.0 * F2_NU * F2_THICK)
    poiseuille_inst = (dp - channel) * gap ** 3 / (12.0 * F2_NU * F2_THICK)
    un = np.asarray(u[0])
    column = gx + int(round(cx * n))
    live = (yc[column, rows_y] < gap)
    flux_gap = float(np.sum(un[column, rows_y][live]) * h)
    if field_snapshots.enabled():
        field_snapshots.save("VF2", f"n{n}_gap{gap * 32:g}", grid, u, p=p, sdf=np.asarray(barrier(tuple(jnp.asarray(c) for c in grid.centres()))[0]),
                    time=nsteps * dt, n=n, gap=gap)
    tail = hist[int(0.9 * nsteps):, 0]
    return {"n": n, "h": h, "gap": gap, "gap_cells": gap * n, "thickness_cells": F2_THICK * n, "steps": nsteps,
            "dt": dt, "finite": bool(np.all(np.isfinite(hist)) and np.all(np.isfinite(p))),
            "pressure_drop": dp, "pressure_drop_step_potential": float(hist[-1, 0]),
            "pressure_used": "step potential", "flux_over_poiseuille_instantaneous": 1.0 / poiseuille_inst,
            "drift_last_tenth": float((tail[-1] - tail[0]) / tail[-1]),
            "flux": 1.0, "flux_below_gap_height": flux_gap, "gap_velocity_mean": 1.0 / gap,
            "flux_over_poiseuille": 1.0 / poiseuille, "cg_max": int(np.max(hist[:, 1])), "cg_pressure": int(iters),
            "momentum_balance": balance}


def vf2(quick: bool = False) -> dict:
    if quick:
        rows = [f2_run(16, 4.0 / 32.0, t_end=0.01)]
    else:
        rows = [f2_run(n, g / 32.0) for n in (32, 64) for g in F2_GAPS]
    checks = {"finite": all(r["finite"] for r in rows)}
    return {"case": "VF2", "impl": "ref", "quick": quick, "report_only": True,
            "setup": {"nu": F2_NU, "thickness": F2_THICK, "length": F2_LENGTH},
            "grids": rows, "checks": checks, "passed": all(checks.values())}


# --------------------------------------------------------------------------- VE1, VE2

E_LENGTH = 4.0
E1_LEVELS = (16, 32, 64)
E1_CASES = ((2.0, 2, 1), (6.0, 12, 1))     # (Womersley number, periods before the measured one, measured periods)
E1_CRITERIA = {"order_min": 1.8, "order_max": 2.2, "transverse": 1e-10}
# Before the first run (the clause "transverse velocity below 1e-10" above presumes
# end profiles that are the discrete solution; the analytic ones differ from it by O(h^2), which
# continuity turns into a transverse velocity in an adjustment zone at each end). The original clause
# stays evaluated as written. Replacement: the largest transverse velocity falls with an observed
# order of at least 1.8 over the three grids; on the finest grid in a channel of length 16 H (case
# VE1L) it is below 1e-10 of the peak axial velocity in the middle third. Reported: its decay rate
# along the channel against pi / H.
E1_ADDED = {"date": "2026-11-20", "added_before_the_run": True, "transverse_order_min": 1.8,
            "middle_third_over_peak": 1e-10, "long_channel": 16.0}


def womersley(y, wo: float, nu: float = 1.0, height: float = 1.0, flux: float = 1.0):
    """``(A, B, omega)`` with ``u(y, t) = A cos(omega t) + B sin(omega t)`` and the flux ``flux sin(omega t)``.

    Between walls at ``y = 0`` and ``y = height``; ``wo = (height / 2) sqrt(omega / nu)``.
    """
    a = 0.5 * height
    omega = nu * (wo / a) ** 2
    lam = np.sqrt(1j * omega / nu)
    shape = 1.0 - np.cosh(lam * (np.asarray(y) - a)) / np.cosh(lam * a)
    c = -1j * flux / (height - 2.0 * np.tanh(lam * a) / lam)
    uhat = c * shape
    return uhat.real, -uhat.imag, omega


def e_run(n: int, wo: float, develop: int, measure_periods: int = 1, plug: bool = False, nu: float = 1.0,
          omega: float | None = None, length: float = E_LENGTH, conv=None, snapshot: str | None = None) -> dict:
    """The oscillating channel flow; ``plug``: uniform profiles at both ends in place of the exact ones."""
    nx = int(round(length * n))
    grid = _bounded(nx, n, 1.0 / n)
    h = grid.h
    if omega is None:
        omega = nu * (2.0 * wo) ** 2
    else:
        wo = 0.5 * math.sqrt(omega / nu)
    period = 2.0 * math.pi / omega
    per = int(math.ceil(period / min(0.125 * h * h / nu, 0.25 * h / 1.6)))
    dt = period / per

    def exact_a(points):
        return womersley(points[1], wo, nu)[0], np.zeros_like(points[1])

    def exact_b(points):
        return womersley(points[1], wo, nu)[1], np.zeros_like(points[1])

    def uniform(points):
        return np.ones_like(points[1]), np.zeros_like(points[1])

    if plug:
        side = Side("inflow", uniform)
        factor = lambda t: jnp.sin(omega * t)
    else:
        side = Side("inflow", (exact_a, exact_b))
        factor = lambda t: jnp.stack([jnp.cos(omega * t), jnp.sin(omega * t)])
    bc = ((side, side), (Side("wall"), Side("wall")))
    fill = make_fill(grid, bc)

    def far(points):
        return np.full(np.shape(points[0]), 1e3), (np.zeros_like(points[0]), np.ones_like(points[0]))

    imm = measure(grid, far, lambda points: tuple(np.zeros_like(points[0]) for _ in points), 1.0)
    step = make_bounded_immersed_step(grid, nu, dt, bc, tol=1e-12, inflow_factor=factor,
                                      **convection_option.options(conv, grid))
    yu = np.asarray(grid.faces(0)[1])
    a_field, b_field, _ = womersley(yu, wo, nu)
    inside = (yu > 0.0) & (yu < 1.0)
    a_field, b_field = jnp.asarray(np.where(inside, a_field, 0.0)), jnp.asarray(np.where(inside, b_field, 0.0))
    gx, gy = grid.ghost
    mask = np.zeros(grid.shape, dtype=bool)
    mask[gx:gx + nx + 1, gy:gy + n] = True                     # every u-face of the channel, the ends included
    mask_u = jnp.asarray(mask)
    mask_v = jnp.asarray(grid.face_mask(1))
    count = float(mask.sum())
    u0 = fill((a_field, jnp.zeros(grid.shape)), factor(0.0))

    def exact(t):
        return a_field * jnp.cos(omega * t) + b_field * jnp.sin(omega * t)

    def march(u, phi, k0, nsteps):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)

        def body_fn(carry, k):
            u, phi, e2, col, vcol, peak = carry
            u, phi, st = step(u, phi, imm, precond, t=(k0 + k) * dt)
            err = jnp.where(mask_u, u[0] - exact((k0 + k + 1) * dt), 0.0) ** 2
            e2 = e2 + ops.fixed_sum(err)
            col = jnp.maximum(col, jnp.sqrt(jnp.sum(err, axis=1) * h))      # per column: L2 over the height
            vcol = jnp.maximum(vcol, jnp.max(jnp.abs(jnp.where(mask_v, u[1], 0.0)), axis=1))
            peak = jnp.maximum(peak, jnp.max(jnp.abs(jnp.where(mask_u, u[0], 0.0))))
            return (u, phi, e2, col, vcol, peak), jnp.max(st["iterations"])

        zero = jnp.zeros((), dtype=u[0].dtype)
        zeros = jnp.zeros(grid.shape[0], dtype=u[0].dtype)
        carry, iters = jax.lax.scan(body_fn, (u, phi, zero, zeros, zeros, zero), jnp.arange(nsteps))
        return carry, jnp.max(iters)

    run = jax.jit(march, static_argnums=(3,))
    u, phi, it0 = u0, jnp.zeros(grid.shape), 0
    if develop:
        (u, phi, _, _, _, _), it0 = run(u, phi, 0, develop * per)
    (u, phi, e2, col, vcol, peak), it1 = run(u, phi, develop * per, measure_periods * per)
    l2 = math.sqrt(float(e2) / (count * measure_periods * per))
    col = np.asarray(col)[gx:gx + nx + 1]
    vcol = np.asarray(vcol)[gx:gx + nx]                        # the columns of cells, centres at (i + 1/2) h
    vmax, peak = float(np.max(vcol)), float(peak)
    xv = (np.arange(nx) + 0.5) * h
    third = (xv > length / 3.0) & (xv < 2.0 * length / 3.0)
    # decay of the transverse velocity along the channel: ln(max |v|) against x between 0.25 H and 1.5 H
    fit = (xv >= 0.25) & (xv <= 1.5) & (vcol > 0.0)
    decay = float(-np.polyfit(xv[fit], np.log(vcol[fit]), 1)[0]) if fit.sum() >= 3 else None
    out = {"n": n, "h": h, "dt": dt, "womersley": wo, "nu": nu, "omega": omega, "length": length, "plug": plug,
           "steps_per_period": per, "periods_before": develop, "periods_measured": measure_periods,
           "finite": bool(np.isfinite(float(e2)) and np.all(np.isfinite(np.asarray(u[0])))),
           "l2_error": l2, "transverse_max": vmax, "axial_peak": peak,
           "transverse_middle_third_max": float(np.max(vcol[third])),
           "transverse_middle_third_over_peak": float(np.max(vcol[third])) / peak if peak > 0.0 else None,
           "transverse_decay_rate": decay, "pi_over_height": math.pi,
           "cg_max": int(max(int(it0), int(it1))),
           "transverse_series": {"x": xv.tolist(), "v_max": vcol.tolist()}}
    if plug:
        x = np.arange(nx + 1) * h
        half = x <= 0.5 * length
        below = lambda level: next((float(xx) for xx, c in zip(x[half], col[half]) if c < level), None)
        out.update(column_error_mid=float(col[nx // 2]), recovered_1pct_at=below(0.01), recovered_5pct_at=below(0.05),
                   series={"x": x.tolist(), "column_error": col.tolist()})
    if snapshot is not None and field_snapshots.enabled():
        field_snapshots.save("VE", snapshot, grid, u, p=phi, time=(develop + measure_periods) * period, n=n, womersley=wo)
    return out


def ve1(quick: bool = False) -> dict:
    if quick:
        rows = [e_run(8, 2.0, 0, 1, length=2.0)]
        checks = {"finite": rows[0]["finite"]}
        return {"case": "VE1", "impl": "ref", "quick": True, "grids": rows, "checks": checks, "passed": all(checks.values())}
    rows, orders, checks = [], {}, {}
    for wo, develop, measured in E1_CASES:
        level = [e_run(n, wo, develop, measured) for n in E1_LEVELS]
        rows += level
        hs = [r["h"] for r in level]
        o = _orders([r["l2_error"] for r in level], hs)
        orders[f"wo{wo:g}"] = {"l2": o, "transverse": _orders([r["transverse_max"] for r in level], hs)}
        checks[f"wo{wo:g}_finite"] = all(r["finite"] for r in level)
        checks[f"wo{wo:g}_order"] = bool(o) and all(E1_CRITERIA["order_min"] <= v <= E1_CRITERIA["order_max"] for v in o)
        checks[f"wo{wo:g}_transverse"] = max(r["transverse_max"] for r in level) <= E1_CRITERIA["transverse"]
        ot = orders[f"wo{wo:g}"]["transverse"]
        checks[f"wo{wo:g}_transverse_order_added"] = bool(ot) and min(ot) >= E1_ADDED["transverse_order_min"]
    return {"case": "VE1", "impl": "ref", "quick": False, "criteria": E1_CRITERIA, "criteria_added": E1_ADDED,
            "setup": {"length": E_LENGTH, "nu": 1.0, "flux": 1.0, "levels": list(E1_LEVELS)},
            "grids": rows, "orders": orders, "checks": checks, "passed": all(checks.values())}


def ve1l(quick: bool = False) -> dict:
    """The finest grid of VE1 in a channel of length 16 H: the transverse velocity in the middle third."""
    if quick:
        rows = [e_run(8, 2.0, 0, 1, length=4.0)]
        checks = {"finite": rows[0]["finite"]}
    else:
        rows = [e_run(E1_LEVELS[-1], wo, develop, measured, length=E1_ADDED["long_channel"])
                for wo, develop, measured in E1_CASES]
        checks = {f"wo{r['womersley']:g}_finite": r["finite"] for r in rows}
        checks.update({f"wo{r['womersley']:g}_middle_third_added":
                       r["transverse_middle_third_over_peak"] <= E1_ADDED["middle_third_over_peak"] for r in rows})
    return {"case": "VE1L", "impl": "ref", "quick": quick, "criteria_added": E1_ADDED, "grids": rows, "checks": checks,
            "passed": all(checks.values())}


def ve2(quick: bool = False) -> dict:
    """Plug flow at both ends (report): the Stokes-like flow of VE1 and the numbers of the leaflet's case 3."""
    if quick:
        rows = [e_run(8, 2.0, 0, 1, plug=True, length=2.0)]
    else:
        omega3 = 2.0 * math.pi * 0.055                         # Sr = 0.055 with H = V = 1
        rows = [e_run(32, 6.0, 12, 1, plug=True, length=8.0),
                e_run(64, 0.0, 2, 1, plug=True, nu=1.0 / 750.0, omega=omega3, length=8.0, snapshot="case3_plug_n64")]
    checks = {"finite": all(r["finite"] for r in rows)}
    return {"case": "VE2", "impl": "ref", "quick": quick, "report_only": True, "grids": rows, "checks": checks,
            "passed": all(checks.values())}


# --------------------------------------------------------------------------- VG1

G_MARGIN = 0.25              # wall thickness over the channel height, either side
G_LENGTH = 2.0
G_NU = 0.1
G_LEVELS = (40, 80, 160)
G_TIME = 0.3                 # in H^2 / nu
G1_CRITERIA = {"finest_deviation": 0.02, "order_min": 1.0, "flux_sum": 1e-12}
G_BURIED = ((0.5 * G_LENGTH, G_MARGIN + 1.0 + 0.125), 0.0625)      # a circle inside the upper wall


def g_walls(points):
    lower, upper = points[1] - G_MARGIN, G_MARGIN + 1.0 - points[1]
    low = lower < upper
    return jnp.where(low, lower, upper), (jnp.zeros_like(points[0]), jnp.where(low, 1.0, -1.0))


def g_circle(points, xc):
    dx, dy = points[0] - xc[0], points[1] - xc[1]
    r = jnp.hypot(dx, dy)
    rs = jnp.where(r > 0.0, r, 1.0)
    return r - G_BURIED[1], (dx / rs, dy / rs)


def g_setup(n: int, factor=None, conv=None, maxiter: int = 500):
    nx, ny = int(round(G_LENGTH * n)), int(round((1.0 + 2.0 * G_MARGIN) * n))
    grid = _bounded(nx, ny, 1.0 / n)
    dt = 0.125 * grid.h ** 2 / G_NU
    profile = _parabola(1.0, G_MARGIN)
    bc = ((Side("inflow", profile), Side("inflow", profile)), (Side("wall"), Side("wall")))
    body = RigidBody(g_circle, 1.0, (0.0, 0.0, 0.0))
    mount = Mount((0.0, 0.0), (0.0, 0.0), G_BURIED[0], (False, False, False))
    step = make_coupled_step(grid, G_NU, dt, body, Walls(g_walls, _at_rest), mount=mount, bc=bc, tol=1e-10,
                             maxiter=maxiter, inflow_factor=factor, **convection_option.options(conv, grid))
    fill = make_fill(grid, bc)
    u0 = fill((jnp.asarray(np.broadcast_to(profile(grid.faces(0))[0], grid.shape).copy()), jnp.zeros(grid.shape)),
              None if factor is None else factor(0.0))
    state = (u0, jnp.zeros(grid.shape), tuple(jnp.asarray(np.float64(c)) for c in G_BURIED[0]), jnp.zeros(3),
             jnp.zeros(3), initial_extra(grid, 3, solved=0, flux=True))
    return grid, dt, bc, step, state


def g_immersion(grid: Grid, xc):
    """The immersed boundary of the walls and the buried circle at rest, as the coupled step forms it."""
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(2)]
    dist, normal = [], []
    for d in range(2):
        db, nb = g_circle(faces[d], xc)
        wd, wn = g_walls(faces[d])
        o = db < wd
        dist.append(jnp.where(o, db, wd))
        normal.append(tuple(jnp.where(o, a, b) for a, b in zip(nb, wn)))
    zero = tuple(jnp.zeros(grid.shape) for _ in range(2))
    return immersion(dist, normal, zero, grid.h, jnp.zeros(grid.shape))


def g0_run(n: int = 40, steps: int = 4, conv=None) -> dict:
    """The coupled step with walls, domain conditions and everything locked against the fixed-geometry step."""
    factor = lambda t: 1.0 + 0.5 * jnp.sin(40.0 * t)
    grid, dt, bc, step, state = g_setup(n, factor, conv)
    imm = g_immersion(grid, state[2])
    fixed = make_bounded_immersed_step(grid, G_NU, dt, bc, tol=1e-10, inflow_factor=factor,
                                       **convection_option.options(conv, grid))

    def run_fixed(u):
        phi, t = jnp.zeros(grid.shape), jnp.asarray(0.0)
        for _ in range(steps):
            u, phi, _ = fixed(u, phi, imm, "mg", t=t)
            t = t + dt                                           # the time as the coupled step's state carries it
        return u, phi

    def run_coupled(st):
        for _ in range(steps):
            st = step(st)
        return st

    ua, pa = jax.jit(run_fixed)(state[0])
    end = jax.jit(run_coupled)(state)
    diff = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(ua, end[0]))
    same = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(ua, end[0]))
    return {"n": n, "steps": steps, "same_bits": bool(same), "max_difference": diff,
            "potential_difference": float(jnp.max(jnp.abs(pa - end[1]))),
            "velocity_scale": float(jnp.max(jnp.abs(ua[0]))),
            "fixed_sha256": _hash(*ua), "coupled_sha256": _hash(*end[0])}


def g1_run(n: int, time: float = G_TIME, conv=None, snapshot: str | None = None, maxiter: int = 500) -> dict:
    grid, dt, bc, step, state = g_setup(n, None, conv, maxiter)
    h = grid.h
    nsteps = int(math.ceil(time / G_NU / dt))
    gx, gy = grid.ghost
    i1, i2 = gx + int(round(0.5 * n)), gx + int(round(1.5 * n))
    j0 = gy + int(round(G_MARGIN * n))
    rows_y = slice(j0 + 2, j0 + n - 2)
    inlet_flux = 1.0                                             # mean velocity 1 over the height 1

    def body_fn(carry, _):
        carry = step(carry)
        e = carry[5]
        p = carry[1] / dt
        grad = jnp.mean(p[i2, rows_y]) - jnp.mean(p[i1, rows_y])
        return carry, jnp.stack([grad, jnp.max(jnp.abs(e["rhs_sum"])) * h * h / inlet_flux,
                                 jnp.max(e["cg"]).astype(grad.dtype), jnp.max(e["res"])])

    final, rows = jax.jit(lambda st: jax.lax.scan(body_fn, st, None, length=nsteps))(state)
    rows = np.asarray(rows)
    exact = -12.0 * G_NU
    tail = rows[int(0.9 * nsteps):, 0]
    grad = float(np.mean(rows[-2:, 0]))
    sigma = G_NU * dt / (h * h)
    offset = wall_offset_cells(sigma, 1.0)
    u = np.asarray(final[0][0])
    flux_mid = float(np.sum(u[gx + n, gy:gy + grid.cells[1]]) * h)
    # the instantaneous pressure of the same state, and how each pressure closes the steady balance
    pressure = make_bounded_pressure(grid, G_NU, bc, tol=1e-10, **convection_option.options(conv, grid))
    p_inst, _ = jax.jit(lambda uu: pressure(uu, g_immersion(grid, final[2])))(final[0])
    grad_inst = float(jnp.mean(p_inst[i2, rows_y]) - jnp.mean(p_inst[i1, rows_y]))
    bulk = _bulk(grid, 0.5, 1.5, G_MARGIN + 0.1, G_MARGIN + 0.9)
    balance = {"step_potential": momentum_balance(final[0], final[1] / dt, grid, G_NU, bulk, conv),
               "instantaneous": momentum_balance(final[0], p_inst, grid, G_NU, bulk, conv)}
    if snapshot is not None and field_snapshots.enabled():
        points = tuple(jnp.asarray(c) for c in grid.centres())
        sdf = np.minimum(np.asarray(g_walls(points)[0]), np.asarray(g_circle(points, final[2])[0]))
        field_snapshots.save("VG1", snapshot, grid, final[0], p=np.asarray(final[1]) / dt, sdf=sdf, time=nsteps * dt, n=n)
    return {"n": n, "h": h, "dt": dt, "steps": nsteps, "sigma": sigma, "finite": bool(np.all(np.isfinite(rows))),
            "pressure_gradient": grad, "exact": exact, "deviation": grad / exact - 1.0,
            "pressure_gradient_instantaneous": grad_inst, "deviation_instantaneous": grad_inst / exact - 1.0,
            "momentum_balance": balance, "pressure_used": "step potential (0.5 phi1 + phi2) / dt, at the steady state phi / dt",
            "drift_last_tenth": float((tail[-1] - tail[0]) / tail[-1]),
            "wall_offset_cells": offset, "deviation_from_offset_estimate": (1.0 - 2.0 * offset * h) ** -3 - 1.0,
            "flux_mid_channel": flux_mid, "rhs_sum_over_inlet_flux_max": float(np.max(rows[:, 1])),
            "cg_max": int(np.max(rows[:, 2])), "cg_last": int(rows[-1, 2]), "residual_max": float(np.max(rows[:, 3])),
            "maxiter": maxiter}


def vg1(quick: bool = False) -> dict:
    if quick:
        rows = [g1_run(16, time=0.002)]
        g0 = g0_run(16, 2)
        checks = {"finite": rows[0]["finite"] and math.isfinite(g0["max_difference"])}
        return {"case": "VG1", "impl": "ref", "quick": True, "grids": rows, "g0": g0, "checks": checks,
                "passed": all(checks.values())}
    g0 = g0_run()
    rows = [g1_run(n, snapshot=f"n{n}" if n == G_LEVELS[-1] else None) for n in G_LEVELS]
    dev = [abs(r["deviation"]) for r in rows]
    orders = _orders(dev, [r["h"] for r in rows])
    checks = {"g0_same_bits": g0["same_bits"],
              "finite": all(r["finite"] for r in rows),
              "falls_with_the_grid": dev[0] > dev[1] > dev[2],
              "order": bool(orders) and min(orders) >= G1_CRITERIA["order_min"],
              "finest_deviation": dev[-1] <= G1_CRITERIA["finest_deviation"],
              "compatible": max(r["rhs_sum_over_inlet_flux_max"] for r in rows) <= G1_CRITERIA["flux_sum"],
              "solves_converge": all(r["cg_max"] < r["maxiter"] and r["residual_max"] <= 1e-10 for r in rows)}
    return {"case": "VG1", "impl": "ref", "quick": False, "criteria": G1_CRITERIA,
            "setup": {"margin": G_MARGIN, "length": G_LENGTH, "nu": G_NU, "time": G_TIME, "buried": list(G_BURIED[0]) + [G_BURIED[1]]},
            "g0": g0, "grids": rows, "orders": orders, "checks": checks, "passed": all(checks.values())}


# --------------------------------------------------------------------------- VP1

def p1_run(n: int, steps: int = 400, nu: float = G_NU) -> dict:
    """Poiseuille flow between the no-slip sides of the box (no immersed boundary): both pressures against the exact drop."""
    grid = _bounded(2 * n, n, 1.0 / n)
    h = grid.h
    dt = 0.125 * h * h / nu
    profile = _parabola(1.0)
    bc = ((Side("inflow", profile), Side("inflow", profile)), (Side("wall"), Side("wall")))
    fill = make_fill(grid, bc)

    def far(points):
        return np.full(np.shape(points[0]), 1e3), (np.zeros_like(points[0]), np.ones_like(points[0]))

    imm = measure(grid, far, lambda points: tuple(np.zeros_like(points[0]) for _ in points), 1.0)
    step = make_bounded_immersed_step(grid, nu, dt, bc, tol=1e-12)
    pressure = make_bounded_pressure(grid, nu, bc, tol=1e-12)
    u0 = fill((jnp.asarray(np.broadcast_to(profile(grid.faces(0))[0], grid.shape).copy()), jnp.zeros(grid.shape)))

    def run(u):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)
        phi = jnp.zeros(grid.shape)
        st = None
        (u, phi), _ = jax.lax.scan(lambda c, _: (step(c[0], c[1], imm, precond)[:2], None), (u, phi), None, length=steps)
        u, phi, st = step(u, phi, imm, precond)
        return u, (0.5 * st["phi1"] + st["phi2"]) / dt, pressure(u, imm, precond)[0]

    u, p_step, p_inst = jax.jit(run)(u0)
    gx, gy = grid.ghost
    i1, i2 = gx + n // 2, gx + 3 * n // 2
    rows_y = slice(gy, gy + n)
    exact = -12.0 * nu
    bulk = _bulk(grid, 0.5, 1.5, 0.1, 0.9)
    out = {"n": n, "steps": steps, "exact": exact,
           "change_from_parabola_max": float(jnp.max(jnp.abs(u[0] - u0[0])))}
    for name, p in (("step_potential", p_step), ("instantaneous", p_inst)):
        grad = float(jnp.mean(p[i2, rows_y]) - jnp.mean(p[i1, rows_y]))
        out[name] = dict(momentum_balance(u, p, grid, nu, bulk), gradient=grad, deviation=grad / exact - 1.0)
    return out


def vp1(quick: bool = False) -> dict:
    """Which pressure closes the steady momentum balance: the step potential and the instantaneous pressure (report)."""
    rows = [p1_run(16, 20)] if quick else [p1_run(n) for n in (16, 32, 64)]
    checks = {"finite": all(math.isfinite(r[k]["gradient"]) for r in rows for k in ("step_potential", "instantaneous"))}
    return {"case": "VP1", "impl": "ref", "quick": quick, "report_only": True, "grids": rows, "checks": checks,
            "passed": all(checks.values())}


CASES = {"VP1": vp1, "VF1": vf1, "VF2": vf2, "VE1": ve1, "VE1L": ve1l, "VE2": ve2, "VG1": vg1}
