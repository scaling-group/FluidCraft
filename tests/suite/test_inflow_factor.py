"""The optional time factor of the inflow in the bounded step (fluidcraft.ref.boundary).

Off by default; with a constant factor of one the step is the step without the option, bit for
bit; with g(t) the inflow faces carry g(t) times the prescribed profile at the end of every step.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import bdim, boundary, ops
from fluidcraft.ref.boundary import Side
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells

NY, NX = 16, 48
H = 1.0 / NY
NU, UM = 0.05, 1.0
DT = 0.2 * H * H / NU


def _parabola(points):
    y = points[1]
    return (4.0 * UM * y * (1.0 - y), np.zeros_like(y))


def _cylinder(points):
    dx, dy = points[0] - 0.8, points[1] - 0.45
    r = np.hypot(dx, dy)
    rs = np.where(r > 0.0, r, 1.0)
    return r - 0.15, (dx / rs, dy / rs)


def _at_rest(points):
    return tuple(np.zeros_like(points[0]) for _ in points)


def _setup():
    grid = Grid.bounded((NX, NY), H)
    bc = ((Side("inflow", _parabola), Side("outflow", speed=2.0 * UM / 3.0)), (Side("wall"), Side("wall")))
    imm = bdim.measure(grid, _cylinder, _at_rest)
    fill = boundary.make_fill(grid, bc)
    y = grid.faces(0)[1]
    u0 = fill((jnp.asarray(4.0 * UM * y * (1.0 - y)), jnp.zeros(grid.shape)))
    return grid, bc, imm, fill, u0


def _march(step, u0, imm, steps, timed):
    def body(k, s):
        args = (s[0], s[1], imm, "mg", k * DT) if timed else (s[0], s[1], imm)
        return step(*args)[:2]
    run = jax.jit(lambda u, phi: jax.lax.fori_loop(0, steps, body, (u, phi)))
    return jax.block_until_ready(run(u0, jnp.zeros(u0[0].shape)))


@pytest.mark.parametrize("closure", [False, True])
def test_factor_one_is_the_step_without_the_option_bit_for_bit(closure):
    """A constant factor of one: the same run as without the option, every bit, over 25 steps."""
    grid, bc, imm, _, u0 = _setup()
    slots = bdim.history_free(grid.h, "c1") if closure else {}
    plain = boundary.make_bounded_immersed_step(grid, NU, DT, bc, **slots)
    constant = boundary.make_bounded_immersed_step(grid, NU, DT, bc, inflow_factor=lambda t: 1.0, **slots)
    u_ref, phi_ref = _march(plain, u0, imm, 25, timed=False)
    u, phi = _march(constant, u0, imm, 25, timed=True)
    for a, b in zip(u, u_ref):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert np.array_equal(np.asarray(phi), np.asarray(phi_ref))
    # one step: every stage field as well
    out_ref = jax.jit(lambda u, phi: plain(u, phi, imm))(u0, jnp.zeros(grid.shape))
    out = jax.jit(lambda u, phi: constant(u, phi, imm, "mg", 0.3))(u0, jnp.zeros(grid.shape))
    for key in ("f1", "mixed1", "u1", "w", "mixed2", "u2"):
        for a, b in zip(out[2][key], out_ref[2][key]):
            assert np.array_equal(np.asarray(a), np.asarray(b)), key
    for key in ("phi1", "phi2", "iterations"):
        assert np.array_equal(np.asarray(out[2][key]), np.asarray(out_ref[2][key])), key


def test_a_factor_that_is_one_only_at_run_time_agrees_to_rounding():
    """g(t) = 1 + 0 t is not folded away: XLA compiles another program, whose fused multiply-adds
    may round the last bit differently, so the runs agree to a few units in the last place, not bit for bit."""
    grid, bc, imm, _, u0 = _setup()
    plain = boundary.make_bounded_immersed_step(grid, NU, DT, bc)
    traced = boundary.make_bounded_immersed_step(grid, NU, DT, bc, inflow_factor=lambda t: 1.0 + 0.0 * t)
    u_ref, phi_ref = _march(plain, u0, imm, 25, timed=False)
    u, phi = _march(traced, u0, imm, 25, timed=True)
    for a, b in zip(u, u_ref):
        assert float(jnp.max(jnp.abs(a - b))) < 1e-13
    assert float(jnp.max(jnp.abs(phi - phi_ref))) < 1e-13


def test_time_dependent_inflow_sets_the_boundary_and_keeps_the_flux_balance():
    grid, bc, imm, _, u0 = _setup()
    period = 400.0 * DT

    def g(t):
        return jnp.sin(jnp.pi * t / period)

    step = boundary.make_bounded_immersed_step(grid, NU, DT, bc, inflow_factor=g)
    steps = 60
    u, _ = _march(step, tuple(jnp.zeros_like(c) for c in u0), imm, steps, timed=True)
    t_end = steps * DT
    profile = np.asarray(_parabola(grid.faces(0))[0])
    b = grid.boundary_index(0, 0)
    rows = grid.interior[1]
    inflow = np.asarray(u[0])[b, rows]
    assert np.allclose(inflow, float(g(t_end)) * profile[b, rows], rtol=0.0, atol=1e-15)
    assert float(g(t_end)) > 0.4
    # the tangential ghost mirrors the (zero) tangential inflow velocity; the flux balance is exact
    assert abs(float(boundary.net_outflux(u, grid))) < 1e-13
    live = jnp.logical_not(dead_cells(boundary.poisson_weights(imm, grid)))
    div = jnp.max(jnp.abs(jnp.where(live, ops.divergence(u, grid.h), 0.0)))
    assert float(div) * grid.h / UM < 1e-10
    # the flow follows the inflow: the mean streamwise velocity ahead of the cylinder is close to g times 2 Um / 3
    mid = np.asarray(u[0])[b + 4, rows].mean()
    assert abs(mid - float(g(t_end)) * 2.0 * UM / 3.0) < 0.02 * UM


def test_fill_with_a_factor_scales_only_the_inflow_side():
    grid, bc, _, fill, _ = _setup()
    rng = np.random.default_rng(0)
    u = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    plain, scaled = fill(u), fill(u, 0.5)
    b = grid.boundary_index(0, 0)
    rows = grid.interior[1]
    assert np.array_equal(np.asarray(scaled[0])[b, rows], 0.5 * np.asarray(plain[0])[b, rows])
    rest = np.ones(grid.shape, dtype=bool)
    rest[b, :] = False
    assert np.array_equal(np.asarray(scaled[0])[rest], np.asarray(plain[0])[rest])
    # v: only the ghost column of the inflow side differs (2 g V - v_inner, with V = 0 here it is equal)
    assert np.array_equal(np.asarray(scaled[1]), np.asarray(plain[1]))
    for a, c in zip(fill(u, 1.0), plain):
        assert np.array_equal(np.asarray(a), np.asarray(c))
