"""The stop, the time-dependent inflow of the bounded coupled step, immersed walls with domain conditions
(tests.checks.bounded_coupled_step_2d)."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.checks import bounded_coupled_step_2d
from fluidcraft.ref.boundary import Side, make_fill
from fluidcraft.ref.free_body import Mount, RigidBody, AngleStop, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid


def _same(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


# --------------------------------------------------------------------------- the exact solution of VE1

@pytest.mark.parametrize("wo", [2.0, 6.0])
def test_womersley_profile_has_the_prescribed_flux_and_solves_the_equation(wo):
    y = (np.arange(4000) + 0.5) / 4000.0
    a, b, omega = bounded_coupled_step_2d.womersley(y, wo)
    assert abs(np.mean(a)) < 1e-6 and abs(np.mean(b) - 1.0) < 1e-6          # flux sin(omega t)
    edge_a, edge_b, _ = bounded_coupled_step_2d.womersley(np.asarray([0.0, 1.0]), wo)
    assert np.max(np.abs(edge_a)) < 1e-12 and np.max(np.abs(edge_b)) < 1e-12
    # u_t - nu u_yy is the same at every height (minus the pressure gradient): cos and sin parts
    h = y[1] - y[0]
    lap = lambda f: (f[2:] - 2.0 * f[1:-1] + f[:-2]) / h ** 2
    part_cos = omega * b[1:-1] - lap(a)
    part_sin = -omega * a[1:-1] - lap(b)
    assert np.ptp(part_cos) < 1e-3 * np.max(np.abs(part_cos)) + 1e-3
    assert np.ptp(part_sin) < 1e-3 * np.max(np.abs(part_sin)) + 1e-3


# --------------------------------------------------------------------------- profiles in the fill

def test_fill_with_profiles_is_the_sum_of_the_scaled_fills():
    grid = Grid.bounded((16, 8), 0.125, align=8)
    one = lambda points: (np.ones_like(points[1]), np.zeros_like(points[1]))
    lin = lambda points: (np.asarray(points[1]) + 0.0, np.zeros_like(points[1]))
    walls = (Side("wall"), Side("wall"))
    both = make_fill(grid, ((Side("inflow", (one, lin)), Side("inflow", (one, lin))), walls))
    f_one = make_fill(grid, ((Side("inflow", one), Side("inflow", one)), walls))
    f_lin = make_fill(grid, ((Side("inflow", lin), Side("inflow", lin)), walls))
    zero = (jnp.zeros(grid.shape), jnp.zeros(grid.shape))
    got = both(zero, jnp.asarray([0.3, -1.7]))
    want = tuple(0.3 * a + (-1.7) * b for a, b in zip(f_one(zero), f_lin(zero)))
    for g, w in zip(got, want):
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), atol=1e-14)
    with pytest.raises(ValueError):
        both(zero)


# --------------------------------------------------------------------------- options that are off

def test_an_inflow_factor_of_one_gives_the_bits_of_no_factor():
    _, _, _, step_a, state = bounded_coupled_step_2d.g_setup(16)
    _, _, _, step_b, _ = bounded_coupled_step_2d.g_setup(16, factor=lambda t: 1.0)
    a = b = state
    for _ in range(2):
        a, b = jax.jit(step_a)(a), jax.jit(step_b)(b)
    assert _same(a[0], b[0]) and _same([a[1]], [b[1]])


def test_a_stop_without_limits_gives_the_bits_of_no_stop():
    grid, dt, make, state = bounded_coupled_step_2d.f1_setup(32)
    a, b = state(False), state(True)
    step_a, step_b = jax.jit(make(-bounded_coupled_step_2d.F1_TORQUE, None)), jax.jit(make(-bounded_coupled_step_2d.F1_TORQUE, AngleStop()))
    for _ in range(3):
        a, b = step_a(a), step_b(b)
    assert _same(a[0], b[0]) and _same([a[1], a[3], a[5]["orientation"]], [b[1], b[3], b[5]["orientation"]])
    assert float(a[3][2]) < 0.0


def test_a_stop_needs_an_oriented_hinged_body():
    grid = Grid((32, 32), 0.1)
    body = RigidBody(lambda points, xc: bounded_coupled_step_2d.g_circle(points, xc), 1.0, (0.0, 0.0, 0.0))
    mount = Mount((0.0, 0.0), (0.0, 0.0), (1.6, 1.6), (False, False, True))
    with pytest.raises(ValueError):
        make_coupled_step(grid, 0.01, 1e-3, body, None, mount=mount, stop=AngleStop(lower=0.0))
    with pytest.raises(ValueError):
        initial_extra(grid, 3, stop=True)


# --------------------------------------------------------------------------- the stop

def test_the_plate_lands_on_the_stop_rests_and_leaves():
    grid, dt, make, state = bounded_coupled_step_2d.f1_setup(32)
    lower = bounded_coupled_step_2d.rotating_bodies_2d.B1_ANGLE0 - 0.01                     # close to the start: reached in a few steps
    stop = AngleStop(lower=lower)
    push, back = jax.jit(make(-bounded_coupled_step_2d.F1_TORQUE, stop)), jax.jit(make(bounded_coupled_step_2d.F1_TORQUE, stop))
    st, sides = state(True), []
    for _ in range(60):
        st = push(st)
        sides.append(int(st[5]["stop_side"]))
        assert float(st[5]["orientation"]) >= lower
        if sides[-1]:
            assert float(st[3][2]) == 0.0 and float(st[5]["orientation"]) == lower
    assert sides[-1] == -1 and sides[-2] == -1
    # at rest on the stop: its torque is minus the external and the fluid torque
    balance = float(st[5]["stop"]) - bounded_coupled_step_2d.F1_TORQUE + float(st[5]["force"][2])
    assert abs(balance) < 1e-12 and float(st[5]["stop"]) > 0.0
    st = back(st)
    assert int(st[5]["stop_side"]) == 0 and float(st[3][2]) > 0.0 and float(st[5]["orientation"]) > lower


# --------------------------------------------------------------------------- the checks

def test_quick_runs_stay_finite():
    for run in (bounded_coupled_step_2d.vp1, bounded_coupled_step_2d.vf1, bounded_coupled_step_2d.vf2, bounded_coupled_step_2d.ve1, bounded_coupled_step_2d.ve1l, bounded_coupled_step_2d.ve2, bounded_coupled_step_2d.vg1):
        rep = run(quick=True)
        assert rep["passed"], (rep["case"], rep["checks"])


def test_walls_with_domain_conditions_keep_the_flux_balance():
    row = bounded_coupled_step_2d.g1_run(16, time=0.004)
    assert row["finite"] and row["rhs_sum_over_inlet_flux_max"] < 1e-10
    assert abs(row["flux_mid_channel"] - 1.0) < 0.05
