"""Checks of the valve case before the hinged leaflet.

``VB1``: a plate hinged at the centre of a rotating container. A circular
immersed wall of radius 1 turns at the rate Omega = 1 and the fluid starts in
rigid rotation. A stadium-shaped plate (half thickness ``PLATE_R``, its
midline from the hinge to ``PLATE_LENGTH``, so the centroid is 0.3 from the
hinge) is hinged at the centre of the container: translations locked, rotation
free, the body an oriented :class:`fluidcraft.ref.free_body.RigidBody` whose
reference point is the hinge. The exact solution is the rigid rotation of
everything: the plate turns at Omega and its angle is the starting angle plus
Omega t. Reported per grid: the largest deviation of the plate's angular
velocity from Omega over two turns, the error of the angle at the end, and
the angle of the centroid of the cells inside the plate at the end (it tests
that the signed distance follows the orientation). Criteria: the
deviation falls with the grid with an observed order of at least 1 and is at
most 1 % on the finest level; the angle is within 0.02 rad after two turns.

``VC1``: the added inertia of an elliptic cylinder at an impulsive start. A
massless ellipse (semi-axes a = 1 and b) at rest in fluid at rest, in a
periodic box of side ``BOX``, is turned by a constant torque equal to its
added inertia in unbounded potential flow, (pi / 8) (a^2 - b^2)^2, so the exact angular acceleration is 1.
Reported:
the acceleration of the first step and the mean over the first five, per
grid and aspect ratio. Criterion: within 2 % on the finest level, falling
monotonically over the three levels. The ellipse's signed distance is the
first-order one, ``F / |grad F|`` with ``F = |x / r|``, exact on the surface
and to first order across the band.

``VD1``: VB1 with a thin plate. The plate's thickness is a fixed number of cells on
every grid, 4 and 3 (half thickness 2 h and 1.5 h), so the plate thins as the grid is refined; the
exact solution is the same rigid rotation. Criteria as VB1 for the plate of 4 cells; the plate of 3
cells is thinner than twice the band of the immersed boundary plus a cell and is reported only.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref.free_body import Mount, RigidBody, Walls, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import convection_scheme as convection_option
from fluidcraft.cases.common import field_snapshots
from fluidcraft.cases.common.ellipse_2d import (  # noqa: F401  (moved there; kept importable from here)
    _rotate, _to_lab, make_ellipse_sdf)

# --------------------------------------------------------------------------- VB1

B1_BOX = 3.2                 # periodic box; the container has radius 1 at its centre
B1_OMEGA = 1.0
B1_NU = 0.01                 # Omega R^2 / nu = 100
PLATE_R = 0.1
PLATE_LENGTH = 0.6
B1_ANGLE0 = 0.3
B1_TURNS = 2.0
B1_LEVELS = (128, 192, 256)  # cells per box side: the plate is 8, 12 and 16 cells thick
B1_DENSITY = (1.0, 0.1)
B1_CRITERIA = {"finest_deviation": 0.01, "order_min": 1.0, "angle_error": 0.02}


def make_plate_sdf(radius: float = PLATE_R):
    """A stadium: the points within ``radius`` of the segment from the hinge to ``PLATE_LENGTH`` along the body's x."""

    def sdf(points, xc, angle):
        bx, by = _rotate(points[0] - xc[0], points[1] - xc[1], angle)
        px = bx - jnp.clip(bx, 0.0, PLATE_LENGTH)
        r = jnp.hypot(px, by)
        rs = jnp.where(r > 0.0, r, 1.0)
        nx, ny = _to_lab(px / rs, by / rs, angle)
        return r - radius, (nx, ny)

    return sdf


plate_sdf = make_plate_sdf()             # the plate of VB1 and VF1: half thickness ``PLATE_R``


def container_sdf(points):
    dx, dy = points[0] - 0.5 * B1_BOX, points[1] - 0.5 * B1_BOX
    r = jnp.hypot(dx, dy)
    rs = jnp.where(r > 0.0, r, 1.0)
    return 1.0 - r, (-dx / rs, -dy / rs)


def rigid_rotation(points):
    return (-B1_OMEGA * (points[1] - 0.5 * B1_BOX), B1_OMEGA * (points[0] - 0.5 * B1_BOX))


def b1_run(n: int, density_ratio: float, turns: float = B1_TURNS, conv=None, snapshot: str | None = None,
           plate_cells: float | None = None, case: str = "VB1") -> dict:
    """One grid of VB1; with ``plate_cells`` the plate is that many cells thick (VD1) in place of ``2 PLATE_R``."""
    grid = Grid((n, n), B1_BOX / n)
    h = grid.h
    plate_r = PLATE_R if plate_cells is None else 0.5 * plate_cells * h
    shape = plate_sdf if plate_cells is None else make_plate_sdf(plate_r)
    # the wall's velocity field reaches the box corner, at the distance sqrt(2) BOX / 2 from the centre
    dt = min(0.125 * h * h / B1_NU, 0.25 * h / (B1_OMEGA * 0.5 * math.sqrt(2.0) * B1_BOX))
    nsteps = int(math.ceil(turns * 2.0 * math.pi / (B1_OMEGA * dt)))
    centre = (0.5 * B1_BOX, 0.5 * B1_BOX)
    body = RigidBody(shape, density_ratio, (0.0, 0.0, 0.0), oriented=True)
    mount = Mount((0.0, 0.0), (0.0, 0.0), centre, (False, False, True))
    step = make_coupled_step(grid, B1_NU, dt, body, Walls(container_sdf, rigid_rotation), mount=mount,
                             tol=1e-10, **convection_option.options(conv, grid))
    u0 = tuple(jnp.asarray(c) for c in (rigid_rotation(grid.faces(0))[0], rigid_rotation(grid.faces(1))[1]))
    q0 = jnp.asarray([0.0, 0.0, B1_OMEGA])
    ext = initial_extra(grid, 3, solved=1, orientation=B1_ANGLE0)
    state = (u0, jnp.zeros(grid.shape), tuple(jnp.asarray(np.float64(c)) for c in centre), q0, q0, ext)

    def body_fn(carry, _):
        carry = step(carry)
        return carry, jnp.stack([carry[3][2], carry[5]["orientation"], jnp.max(carry[5]["res"])])

    final, rows = jax.jit(lambda st: jax.lax.scan(body_fn, st, None, length=nsteps))(state)
    rows = np.asarray(rows)
    t_end = nsteps * dt
    angle_exact = B1_ANGLE0 + B1_OMEGA * t_end
    angle = float(final[5]["orientation"])
    points = tuple(jnp.asarray(p) for p in grid.centres())
    inside = np.asarray(shape(points, final[2], final[5]["orientation"])[0]) < 0.0
    cx = float(np.mean(np.asarray(points[0])[inside]) - centre[0])
    cy = float(np.mean(np.asarray(points[1])[inside]) - centre[1])
    centroid_angle = math.atan2(cy, cx)
    wrapped = (angle_exact - centroid_angle + math.pi) % (2.0 * math.pi) - math.pi
    if snapshot is not None and field_snapshots.enabled():
        sdf = np.minimum(np.asarray(shape(points, final[2], final[5]["orientation"])[0]),
                         np.asarray(container_sdf(points)[0]))
        field_snapshots.save(case, snapshot, grid, final[0], p=final[1], sdf=sdf, time=t_end, n=n,
                    density_ratio=density_ratio, angle=angle)
    return {"n": n, "h": h, "dt": dt, "steps": nsteps, "density_ratio": density_ratio,
            "plate_cells": 2.0 * plate_r / h, "plate_r": plate_r, "finite": bool(np.all(np.isfinite(rows))),
            "omega_deviation_max": float(np.max(np.abs(rows[:, 0] / B1_OMEGA - 1.0))),
            "omega_end": float(rows[-1, 0]), "angle_end": angle, "angle_exact": angle_exact,
            "angle_error": angle - angle_exact, "centroid_radius": math.hypot(cx, cy),
            "centroid_angle_error": wrapped, "residual_max": float(np.max(rows[:, 2]))}


def vb1(quick: bool = False) -> dict:
    """Quick: one coarse level for a tenth of a turn, checked only for finite values."""
    if quick:
        rows = [b1_run(64, 1.0, turns=0.1)]
        checks = {"finite": rows[0]["finite"]}
        return {"case": "VB1", "impl": "ref", "quick": True, "grids": rows, "checks": checks,
                "passed": all(checks.values())}
    rows, checks, orders = [], {}, {}
    for s in B1_DENSITY:
        level = [b1_run(n, s, snapshot=f"s{s:g}_n{n}" if n == B1_LEVELS[-1] else None) for n in B1_LEVELS]
        rows += level
        dev = [r["omega_deviation_max"] for r in level]
        order = ([math.log(dev[k] / dev[k + 1]) / math.log(level[k]["h"] / level[k + 1]["h"])
                  for k in range(len(dev) - 1)] if all(d > 0.0 for d in dev) else [])
        orders[f"{s:g}"] = order
        checks[f"s{s:g}_finite"] = all(r["finite"] for r in level)
        checks[f"s{s:g}_finest_deviation"] = dev[-1] <= B1_CRITERIA["finest_deviation"]
        # a deviation at round-off on every level has no order to observe: the exact state is then held
        checks[f"s{s:g}_order"] = (max(dev) < 1e-9) or (bool(order) and min(order) >= B1_CRITERIA["order_min"])
        checks[f"s{s:g}_angle"] = abs(level[-1]["angle_error"]) <= B1_CRITERIA["angle_error"]
        checks[f"s{s:g}_centroid_angle"] = abs(level[-1]["centroid_angle_error"]) <= B1_CRITERIA["angle_error"]
    return {"case": "VB1", "impl": "ref", "quick": False, "criteria": B1_CRITERIA,
            "setup": {"box": B1_BOX, "omega": B1_OMEGA, "nu": B1_NU, "plate_r": PLATE_R,
                      "plate_length": PLATE_LENGTH, "angle0": B1_ANGLE0, "turns": B1_TURNS},
            "grids": rows, "orders": orders, "checks": checks, "passed": all(checks.values())}


# --------------------------------------------------------------------------- VD1

D1_CELLS = (4.0, 3.0)        # plate thickness in cells, the same on every grid
D1_JUDGED = 4.0              # the plate of 3 cells is reported only


def vd1(quick: bool = False) -> dict:
    """Quick: the plate of 4 cells on one coarse level for a tenth of a turn, checked only for finite values."""
    if quick:
        rows = [b1_run(64, 1.0, turns=0.1, plate_cells=D1_CELLS[0], case="VD1")]
        checks = {"finite": rows[0]["finite"]}
        return {"case": "VD1", "impl": "ref", "quick": True, "grids": rows, "checks": checks,
                "passed": all(checks.values())}
    rows, checks, reported, orders = [], {}, {}, {}
    for cells in D1_CELLS:
        for s in B1_DENSITY:
            level = [b1_run(n, s, plate_cells=cells, case="VD1",
                            snapshot=f"t{cells:g}_s{s:g}_n{n}" if n == B1_LEVELS[-1] else None) for n in B1_LEVELS]
            rows += level
            dev = [r["omega_deviation_max"] for r in level]
            order = ([math.log(dev[k] / dev[k + 1]) / math.log(level[k]["h"] / level[k + 1]["h"])
                      for k in range(len(dev) - 1)] if all(d > 0.0 for d in dev) else [])
            key = f"t{cells:g}_s{s:g}"
            orders[key] = order
            into = checks if cells == D1_JUDGED else reported
            into[f"{key}_finite"] = all(r["finite"] for r in level)
            into[f"{key}_finest_deviation"] = dev[-1] <= B1_CRITERIA["finest_deviation"]
            into[f"{key}_order"] = (max(dev) < 1e-9) or (bool(order) and min(order) >= B1_CRITERIA["order_min"])
            into[f"{key}_angle"] = abs(level[-1]["angle_error"]) <= B1_CRITERIA["angle_error"]
            into[f"{key}_centroid_angle"] = abs(level[-1]["centroid_angle_error"]) <= B1_CRITERIA["angle_error"]
    return {"case": "VD1", "impl": "ref", "quick": False, "criteria": B1_CRITERIA,
            "setup": {"box": B1_BOX, "omega": B1_OMEGA, "nu": B1_NU, "plate_cells": list(D1_CELLS),
                      "judged_plate_cells": D1_JUDGED, "plate_length": PLATE_LENGTH, "angle0": B1_ANGLE0,
                      "turns": B1_TURNS},
            "grids": rows, "orders": orders, "checks": checks, "checks_reported_only": reported,
            "passed": all(checks.values())}


# --------------------------------------------------------------------------- VC1

C1_BOX = 16.0                # periodic box side over the semi-major axis a = 1
C1_NU = 1e-4
C1_ASPECTS = (4.0, 10.0)     # a / b
C1_LEVELS = (32, 48, 64)     # cells per semi-major axis
C1_STEPS = 5
C1_CRITERIA = {"finest_error": 0.02}


def added_inertia(b: float, a: float = 1.0) -> float:
    """(pi / 8) (a^2 - b^2)^2 per unit fluid density."""
    return math.pi * (a * a - b * b) ** 2 / 8.0


def added_inertia_by_quadrature(b: float, a: float = 1.0, m: int = 16384) -> float:
    """The same from the potential on the surface: ``2 T / Omega^2`` with ``T = -(1/2) oint phi dpsi``.

    With ``z = zeta + lam2 / zeta`` on ``|zeta| = R`` and ``w = -i lam2 R^2 / zeta^2`` (unit rate),
    ``phi + i psi`` is sampled at ``m`` angles and the integral taken by the rectangle rule with the
    derivative of ``psi`` by central differences: a check of the closed form that does not use it.
    """
    r, lam2 = 0.5 * (a + b), 0.25 * (a * a - b * b)
    theta = 2.0 * np.pi * np.arange(m) / m
    w = -1j * lam2 * r * r / (r * np.exp(1j * theta)) ** 2
    phi, psi = w.real, w.imag
    dpsi = (np.roll(psi, -1) - np.roll(psi, 1)) / (2.0 * (theta[1] - theta[0]))
    return float(-np.sum(phi * dpsi) * (theta[1] - theta[0]))


def c1_run(cells: int, aspect: float, box: float = C1_BOX, steps: int = C1_STEPS, conv=None) -> dict:
    n = int(round(box * cells))
    grid = Grid((n, n), 1.0 / cells)
    h = grid.h
    b = 1.0 / aspect
    inertia = added_inertia(b)
    dt = 0.05 * h                    # the angular velocity after five steps is 0.25 h: nothing convects
    body = RigidBody(make_ellipse_sdf(b), 0.0, (0.0, 0.0, inertia), oriented=True)
    centre = (0.5 * box, 0.5 * box)
    mount = Mount((0.0, 0.0), (0.0, 0.0), centre, (False, False, True))
    step = make_coupled_step(grid, C1_NU, dt, body, None, mount=mount, tol=1e-10,
                             **convection_option.options(conv, grid))
    zeros = jnp.zeros(grid.shape)
    state = ((zeros, zeros), zeros, tuple(jnp.asarray(np.float64(c)) for c in centre), jnp.zeros(3), jnp.zeros(3),
             initial_extra(grid, 3, solved=1, orientation=0.37))

    def body_fn(carry, _):
        carry = step(carry)
        return carry, carry[3][2]

    _, omega = jax.jit(lambda st: jax.lax.scan(body_fn, st, None, length=steps))(state)
    omega = np.asarray(omega)
    first, mean = float(omega[0] / dt), float(omega[-1] / (steps * dt))
    return {"cells": cells, "h": h, "aspect": aspect, "box": box, "grid": n, "dt": dt, "added_inertia": inertia,
            "thickness_cells": 2.0 * b / h, "finite": bool(np.all(np.isfinite(omega))),
            "acceleration_first": first, "acceleration_mean": mean,
            "error_first": first - 1.0, "error_mean": mean - 1.0}


def vc1(quick: bool = False) -> dict:
    """Quick: one coarse level in a small box, checked only for finite values."""
    if quick:
        rows = [c1_run(8, 4.0, box=8.0, steps=2)]
        checks = {"finite": rows[0]["finite"]}
        return {"case": "VC1", "impl": "ref", "quick": True, "grids": rows, "checks": checks,
                "passed": all(checks.values())}
    rows, checks = [], {}
    for aspect in C1_ASPECTS:
        level = [c1_run(c, aspect) for c in C1_LEVELS]
        rows += level
        err = [abs(r["error_first"]) for r in level]
        checks[f"aspect{aspect:g}_finite"] = all(r["finite"] for r in level)
        checks[f"aspect{aspect:g}_finest"] = err[-1] <= C1_CRITERIA["finest_error"]
        checks[f"aspect{aspect:g}_monotone"] = err[0] > err[1] > err[2]
    box_check = [c1_run(C1_LEVELS[0], C1_ASPECTS[0], box=8.0)]        # the influence of the box, reported
    closed = {f"{a:g}": {"closed_form": added_inertia(1.0 / a), "quadrature": added_inertia_by_quadrature(1.0 / a)}
              for a in C1_ASPECTS}
    return {"case": "VC1", "impl": "ref", "quick": False, "criteria": C1_CRITERIA,
            "setup": {"box": C1_BOX, "nu": C1_NU, "steps": C1_STEPS}, "grids": rows, "box_8": box_check,
            "added_inertia": closed, "checks": checks, "passed": all(checks.values())}


CASES = {"VB1": vb1, "VC1": vc1, "VD1": vd1}
