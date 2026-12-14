"""Bounded 3D flow on the 3D step in CUDA: the pieces the tests and the other checks share.

* the boxes of :mod:`fluidcraft.harness.operators.device_check3d` (importable from here) and the component checks of the
  device step against :mod:`fluidcraft.ref.boundary`: the velocity fill against ``make_fill`` (:func:`check_fill`,
  equal bit for bit) and the outflow correction against ``make_outflow`` (:func:`check_correct`, "all" and "live");
* the Ethier & Steinman (1994) Beltrami flow on [-1, 1]^3 with every side an inflow of the face-averaged exact
  values (:func:`es_grid`, :func:`es_bc`);
* the device's force sums on the 3D-1Z cylinder (:func:`xc_force_setup`, :func:`device_coefficients`), used by
  :mod:`tests.checks.channel_cylinder_3d` and :mod:`tests.checks.time_order_3d`.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import boundary as bd
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common.box_flow_3d import (  # noqa: F401  (moved there; kept importable from here)
    _at_rest, _sphere, state_hash)
from fluidcraft.harness.operators.device_check3d import (  # noqa: F401  (moved there; kept importable from here)
    _jnp, _live, body_immersion, box_bc, box_grid, BOXES, check_rhs, DT, FACTORS, initial_state, lockstep, NU,
    random_field)


# --------------------------------------------------------------------------- components

def check_fill(box: str, factor=None) -> dict:
    from fluidcraft.cuda import step3d as c3

    grid, bc = box_grid(box), box_bc(box, profiles=factor == "profiles")
    g = FACTORS[factor]
    core = c3.Flow3D(grid, NU, DT, bc, inflow_factor=g, factor_steps=8 if g else 0, mg_dtype=np.float64)
    fill = bd.make_fill(grid, bc)
    u = random_field(grid)
    rows = []
    for step, which in ((0, 0), (3, 1), (5, 0)):
        t = step * DT + (DT if which else 0.0)
        ref = fill(_jnp(u), None if g is None else g(t))
        dev = core.fill(u, which, step)
        rows.append({"step": step, "which": which,
                     "bitwise": all(np.array_equal(dev[d], np.asarray(ref[d])) for d in range(3)),
                     "max_abs": max(float(np.max(np.abs(dev[d] - np.asarray(ref[d])))) for d in range(3))})
    return {"box": box, "factor": factor, "rows": rows, "passed": all(r["bitwise"] for r in rows)}


def check_correct(box: str, mode: str) -> dict:
    from fluidcraft.cuda import step3d as c3

    grid, bc = box_grid(box), box_bc(box)
    core = c3.Flow3D(grid, NU, DT, bc, outflow=mode, mg_dtype=np.float64)
    _, correct = bd.make_outflow(grid, bc)
    u = random_field(grid, 1)
    if mode == "all":
        ref = correct(_jnp(u))
    elif mode == "live":
        ref = correct(_jnp(u), jnp.asarray(_live(grid)))
    else:
        ref = correct(_jnp(u), jnp.asarray(_live(grid)), tuple(jnp.ones(grid.shape) for _ in range(3)))
    dev = core.correct(u)
    scale = max(float(np.max(np.abs(a))) for a in u)
    rel = max(float(np.max(np.abs(dev[d] - np.asarray(ref[d])))) for d in range(3)) / scale
    flux = abs(float(bd.net_outflux(_jnp(dev), grid)))
    return {"box": box, "mode": mode, "rel": rel, "net_flux_after": flux, "scale": scale,
            "passed": bool(rel <= 1e-14)}


# --------------------------------------------------------------------------- Ethier & Steinman

ES_A, ES_D = math.pi / 4.0, math.pi / 2.0


def _avg_exp(c, s, h):
    """Mean of exp(c t) over [s - h/2, s + h/2]."""
    return np.exp(c * s) * (np.sinh(c * h / 2.0) / (c * h / 2.0))


def es_face_mean(c: int, p, h):
    """Component c of the Ethier-Steinman profile averaged over the face of size h x h centred at p (the
    two directions other than c), so that the boundary flux balances to rounding. Each term is a product of
    an exponential in one coordinate and a sine or cosine of a sum of two, and the face average of
    sin(alpha s + beta t) over a square is sin(alpha s0 + beta t0) times the two sincs (and the same for
    cosine), with the exponential averaged along its own coordinate when that coordinate is tangential."""
    a, d = ES_A, ES_D
    x = list(p)
    tang = [e for e in range(3) if e != c]

    def avg_exp(e):
        return _avg_exp(a, x[e], h) if e in tang else np.exp(a * x[e])

    def sinc(k, e):
        return np.sin(k * h / 2.0) / (k * h / 2.0) if e in tang else 1.0

    def term(fn, e_exp, i, ki, j, kj):
        # exp(a x_e) * fn(ki x_i + kj x_j); when e_exp is one of i, j the average does not factor, so the
        # midpoint value of that product times the other factor's sinc is used (second order)
        if e_exp in (i, j):
            return np.exp(a * x[e_exp]) * fn(ki * x[i] + kj * x[j]) * (sinc(ki, i) if i != e_exp else 1.0) \
                * (sinc(kj, j) if j != e_exp else 1.0)
        return avg_exp(e_exp) * fn(ki * x[i] + kj * x[j]) * sinc(ki, i) * sinc(kj, j)

    if c == 0:
        return -a * (term(np.sin, 0, 1, a, 2, d) + term(np.cos, 2, 0, a, 1, d))
    if c == 1:
        return -a * (term(np.sin, 1, 2, a, 0, d) + term(np.cos, 0, 1, a, 2, d))
    return -a * (term(np.sin, 2, 0, a, 1, d) + term(np.cos, 1, 2, a, 0, d))


def es_grid(n: int) -> Grid:
    """[-1, 1]^3 with n interior cells, ghost layers so that n + 2 g is a multiple of 32."""
    g = 1
    while (n + 2 * g) % 32:
        g += 1
    return Grid.bounded((n, n, n), 2.0 / n, ghost=(g, g, g))


def es_bc(grid: Grid):
    h = grid.h

    def velocity(points):
        p = [q - 1.0 for q in points]   # grid coordinates start at 0
        return tuple(es_face_mean(c, p, h) for c in range(3))

    sides = (bd.Side("inflow", velocity), bd.Side("inflow", velocity))
    return (sides, sides, sides)


# --------------------------------------------------------------------------- device force sums (C3b)

def xc_force_setup(grid, imm):
    """``(own faces, box, weights, vol)`` of fluidcraft.cases.flows.schaefer_turek_3d_1z.make_force for the device's force sums."""
    from fluidcraft.cases.flows import sphere_3d, schaefer_turek_3d_1z

    own_f = [np.asarray(schaefer_turek_3d_1z.cylinder_sdf(grid.faces(d))[0] < schaefer_turek_3d_1z.OWN_MARGIN) & grid.face_mask(d) for d in range(3)]
    own_c = np.asarray(schaefer_turek_3d_1z.cylinder_sdf(grid.centres())[0] < schaefer_turek_3d_1z.OWN_MARGIN) & grid.cell_mask()
    block = sphere_3d._block(own_f + [own_c])
    prepare, _, block2 = schaefer_turek_3d_1z.make_force(grid)
    assert block == block2
    weights = tuple(np.asarray(w) for w in prepare(bd.poisson_weights(imm, grid)))
    return own_f, block, weights, grid.h ** 3


def device_coefficients(hist, vol, dt):
    """c_D, c_L per step from the device's force history (xc's scale: 2 / (rho Ubar^2 D H))."""
    from fluidcraft.cases.flows import schaefer_turek_3d_1z

    i1 = vol * hist[:, 0, 0:3] + hist[:, 0, 3:6]
    i2 = vol * hist[:, 1, 0:3] + hist[:, 1, 3:6]
    f = -schaefer_turek_3d_1z.RHO * (0.5 * i1 + i2) / dt * (2.0 / (schaefer_turek_3d_1z.RHO * schaefer_turek_3d_1z.UBAR ** 2 * schaefer_turek_3d_1z.DIAMETER * schaefer_turek_3d_1z.H))
    return f[:, 0], f[:, 1]
