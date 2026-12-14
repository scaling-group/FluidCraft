"""The temperature equation of the reference layer: operators, coefficients, steps."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import heat, ops
from fluidcraft.ref.grid import Grid


def _slab(a):
    """A body filling x < a."""
    def sdf(points):
        x = np.asarray(points[0])
        return x - a, tuple(np.ones_like(x) if d == 0 else np.zeros_like(x) for d in range(len(points)))
    return sdf


def _channel_grid(nx=16, ny=8, length=1.0):
    return Grid.bounded((nx, ny), length / nx, periodic=(False, True))


def test_face_formulas_are_those_of_the_momentum_schemes():
    rng = np.random.default_rng(0)
    up, c, dn = (jnp.asarray(rng.normal(size=200)) for _ in range(3))
    pairs = [("quick", "_face_quick"), ("quick_limited", "_face_quick_limited"),
             ("central", "_face_central"), ("upwind1", "_face_upwind1")]
    for name, theirs in pairs:
        if not hasattr(ops, theirs):
            pytest.skip(f"ops.{theirs} is gone")
        assert np.array_equal(np.asarray(heat.FACE[name](up, c, dn)), np.asarray(getattr(ops, theirs)(up, c, dn)))


def test_limiter_bound_follows_the_courant_number():
    assert heat.limiter_bound(None) == 1.0
    assert heat.limiter_bound(0.25) == 3.0 and heat.limiter_bound(0.5) == 1.0 and heat.limiter_bound(0.125) == 7.0
    rng = np.random.default_rng(7)
    up, c, dn = (jnp.asarray(rng.normal(size=100)) for _ in range(3))
    auto = heat.face_scheme("limited", 0.25)(up, c, dn)
    assert np.array_equal(np.asarray(auto), np.asarray(heat.face_scheme("quick_limited:3")(up, c, dn)))
    unknown = heat.face_scheme("limited")(up, c, dn)
    assert np.array_equal(np.asarray(unknown), np.asarray(heat.face_scheme("quick_limited:1")(up, c, dn)))


def test_limited_face_value_stays_between_its_neighbours():
    rng = np.random.default_rng(1)
    up, c, dn = (jnp.asarray(rng.normal(size=2000)) for _ in range(3))
    f = np.asarray(heat.FACE["quick_limited"](up, c, dn))
    lo, hi = np.minimum(c, dn), np.maximum(c, dn)
    assert np.all((f >= lo) & (f <= hi))
    extremum = np.asarray((c - up) * (dn - c) <= 0.0)
    assert np.array_equal(f[extremum], np.asarray(c)[extremum])


def _cellular(grid, amp=1.0):
    """A discretely divergence-free velocity from a stream function at the cell corners."""
    n = grid.shape
    x = np.arange(n[0])[:, None] * grid.h
    y = np.arange(n[1])[None, :] * grid.h
    psi = amp * np.cos(x) * np.cos(y)
    ux = (np.roll(psi, -1, axis=1) - psi) / grid.h
    uy = -(np.roll(psi, -1, axis=0) - psi) / grid.h
    return jnp.asarray(ux), jnp.asarray(uy)


@pytest.mark.parametrize("scheme", ["central", "quick", "quick_limited", "upwind1"])
def test_convection_conserves_and_keeps_a_constant(scheme):
    grid = Grid.periodic_box(16, 2)
    u = _cellular(grid)
    assert float(jnp.max(jnp.abs(ops.divergence(u, grid.h)))) < 1e-12
    th = heat.coefficients(grid, kf=0.1)
    op = heat.make_operators(grid, None, th, scheme)
    t = jnp.asarray(np.random.default_rng(2).normal(size=grid.shape))
    assert abs(float(ops.fixed_sum(op["explicit"](t, u)))) < 1e-11
    assert float(jnp.max(jnp.abs(op["explicit"](jnp.full(grid.shape, 2.5), u)))) < 1e-11
    assert abs(float(ops.fixed_sum(op["conduct"](t)))) < 1e-10


def test_ghost_layers():
    grid = Grid.bounded((8, 8), 0.125, ghost=(2, 1))
    bc = ((heat.Side("dirichlet", 2.0), heat.Side("flux", 0.5)), (heat.Side("outflow"), heat.Side("dirichlet", lambda p: p[0])))
    fill = heat.make_fill(grid, bc, kf=0.25)
    t = np.random.default_rng(3).normal(size=grid.shape)
    f = np.asarray(fill(jnp.asarray(t)))
    assert np.allclose(f[1, 1:-1], 4.0 - t[2, 1:-1]) and np.allclose(f[0, 1:-1], 4.0 - t[3, 1:-1])
    assert np.allclose(f[10, 1:-1], t[9, 1:-1] + 0.5 * 0.125 / 0.25)
    assert np.allclose(f[11, 1:-1], t[8, 1:-1] + 3 * 0.5 * 0.125 / 0.25)
    assert np.allclose(f[2:-2, 0], t[2:-2, 1])
    x = grid.centres()[0][2:-2, 0]
    assert np.allclose(f[2:-2, 9], 2.0 * x - t[2:-2, 8])


def _mixed_problem():
    grid = Grid.bounded((16, 12), 1.0 / 16)
    bc = ((heat.Side("dirichlet", 1.0), heat.Side("flux", 0.3)), (heat.Side("flux", 0.0), heat.Side("dirichlet", -0.5)))

    def disc(points):
        dx, dy = np.asarray(points[0]) - 0.45, np.asarray(points[1]) - 0.4
        r = np.hypot(dx, dy)
        rs = np.where(r > 0, r, 1.0)
        return r - 0.17, (dx / rs, dy / rs)

    return grid, bc, disc


@pytest.mark.parametrize("kind", ["isothermal", "flux"])
def test_linear_parts_reproduce_the_conduction(kind):
    grid, bc, disc = _mixed_problem()
    th = heat.coefficients(grid, bc, kf=0.7, bodies=(heat.Body(kind, disc, 1.5),))
    assert int(np.sum(np.asarray(th.free))) < 16 * 12
    op = heat.make_operators(grid, bc, th)
    mu, link, b0 = heat.linear_parts(grid, th, op["conduct"])
    x = jnp.where(th.free, jnp.asarray(np.random.default_rng(4).normal(size=grid.shape)), 0.0)
    inner = ops.divergence(tuple(m * g for m, g in zip(mu, ops.gradient(x, grid.h))), grid.h)
    want = jnp.where(th.free, inner - link * x + b0, 0.0)
    scale = float(jnp.max(jnp.abs(want)))
    assert float(jnp.max(jnp.abs(op["conduct"](x) - want))) < 1e-11 * scale
    assert float(jnp.min(link)) >= 0.0


@pytest.mark.parametrize("offset", [0.0, 0.13, 0.5, 0.71, 0.999])
def test_isothermal_wall_is_exact_in_one_dimension(offset):
    grid = _channel_grid()
    a = (4 + offset) * grid.h
    bc = ((heat.Side("flux", 0.0), heat.Side("dirichlet", 0.0)), None)
    th = heat.coefficients(grid, bc, kf=0.6, bodies=(heat.Body("isothermal", _slab(a), 1.0),), floor=1e-6)
    t, iters, rel = heat.solve_steady(grid, bc, th, tol=1e-13)
    op = heat.make_operators(grid, bc, th)
    q = float(heat.heat_rate(op["residual"](t, None), th, grid))
    exact = 0.6 / (1.0 - a) * grid.lengths[1]
    assert abs(q / exact - 1.0) < 5e-7       # the floor moves the wall by up to 1e-6 cells
    out = heat.boundary_heat(grid, bc, th, op["conduction_flux"](t))
    assert abs(float(out[(0, 1)]) + exact) < 5e-7 * exact
    # outside the band the profile is the exact one
    x = grid.centres()[0]
    far = np.asarray(th.free) & (x - a > 1.5 * grid.h)
    assert np.max(np.abs(np.asarray(t) - (1.0 - x) / (1.0 - a))[far]) < 5e-7


@pytest.mark.parametrize("offset", [0.0, 0.37, 0.5, 0.82])
def test_flux_wall_is_exact_in_one_dimension(offset):
    grid = _channel_grid()
    a = (4 + offset) * grid.h
    bc = ((heat.Side("flux", 0.0), heat.Side("dirichlet", 0.0)), None)
    q, k = 1.3, 0.6
    th = heat.coefficients(grid, bc, kf=k, bodies=(heat.Body("flux", _slab(a), q),), floor=0.0)
    t, _, _ = heat.solve_steady(grid, bc, th, tol=1e-13)
    x = grid.centres()[0]
    free = np.asarray(th.free)
    # the linear profile runs through every cell with an open face
    assert np.max(np.abs(np.asarray(t) - q * (1.0 - x) / k)[free]) < 1e-8
    wall = heat.sample(grid, t, (np.full(3, a), np.array([0.1, 0.2, 0.3])))
    assert np.max(np.abs(wall - q * (1.0 - a) / k)) < 1e-8
    op = heat.make_operators(grid, bc, th)
    out = heat.boundary_heat(grid, bc, th, op["conduction_flux"](t))
    assert abs(float(out[(0, 1)]) + q * grid.lengths[1]) < 1e-9


def test_flux_wall_reaches_its_steady_state_at_the_pace_of_the_fluid():
    # the cells deep in the band have almost closed faces; with the capacity of their fluid part
    # they follow the fluid, with the full capacity they would lag by the inverse of their weights
    grid = _channel_grid(nx=16)
    a = 4.83 * grid.h                    # the face 0.83 cells below the wall has a weight of a few 1e-3
    bc = ((heat.Side("flux", 0.0), heat.Side("dirichlet", 0.0)), None)
    q, k = 1.3, 0.6
    th = heat.coefficients(grid, bc, kf=k, bodies=(heat.Body("flux", _slab(a), q),))
    steady, _, _ = heat.solve_steady(grid, bc, th, tol=1e-13)
    dt = 0.5 * heat.explicit_limit(grid, th)
    assert dt > 0.4 * grid.h**2 / (4.0 * k)             # no cell is stiffer than the fluid
    step = jax.jit(heat.make_step(grid, bc, th, dt, conduction="explicit"))
    t = jnp.zeros(grid.shape)
    for _ in range(int(8.0 * (1.0 - a) ** 2 / k / dt)):  # eight diffusion times of the gap
        t, _ = step(t, None, None)
    free = np.asarray(th.free)
    assert np.max(np.abs(np.asarray(t - steady))[free]) < 1e-6 * q / k


def test_floor_moves_the_wall_by_less_than_itself():
    grid = _channel_grid(nx=32)
    bc = ((heat.Side("flux", 0.0), heat.Side("dirichlet", 0.0)), None)
    worst = 0.0
    for offset in np.linspace(0.0, 1.0, 21):
        a = (9 + offset) * grid.h
        th = heat.coefficients(grid, bc, kf=1.0, bodies=(heat.Body("isothermal", _slab(a), 1.0),))
        t, _, _ = heat.solve_steady(grid, bc, th, tol=1e-12)
        op = heat.make_operators(grid, bc, th)
        q = float(heat.heat_rate(op["residual"](t, None), th, grid)) / grid.lengths[1]
        worst = max(worst, abs((1.0 - 1.0 / q) - a) / grid.h)       # the wall the heat flux implies
    assert worst < 2.0 * heat.FLOOR


def test_implicit_step_is_heun_without_conduction_terms():
    grid = Grid.periodic_box(16, 2)
    u = _cellular(grid)
    th = heat.coefficients(grid, kf=1e-30)
    dt = 0.02
    t = jnp.asarray(np.random.default_rng(5).normal(size=grid.shape))
    a, _ = heat.make_step(grid, None, th, dt, conduction="implicit", tol=1e-14)(t, u, u)
    b, _ = heat.make_step(grid, None, th, dt, conduction="explicit")(t, u, u)
    assert float(jnp.max(jnp.abs(a - b))) < 1e-12


def test_explicit_step_refuses_a_step_beyond_its_limit():
    grid = Grid.periodic_box(16, 2)
    th = heat.coefficients(grid, kf=1.0)
    limit = heat.explicit_limit(grid, th)
    assert abs(limit - grid.h**2 / 4.0) < 1e-12
    heat.make_step(grid, None, th, limit, conduction="explicit")
    with pytest.raises(ValueError):
        heat.make_step(grid, None, th, 1.01 * limit, conduction="explicit")


@pytest.mark.parametrize("conduction", ["implicit", "explicit"])
def test_decay_of_a_mode_is_second_order_in_time(conduction):
    n = 16
    grid = Grid.periodic_box(n, 2)
    k = 0.05
    th = heat.coefficients(grid, kf=k)
    x, y = grid.centres()
    t0 = jnp.asarray(np.sin(x) * np.cos(2 * y))
    lam = -k * (4.0 / grid.h**2) * (np.sin(np.pi / n) ** 2 + np.sin(2 * np.pi / n) ** 2)
    errors = []
    for steps in (4, 8, 16):
        dt = 2.0 / steps
        step = jax.jit(heat.make_step(grid, None, th, dt, conduction=conduction, tol=1e-13))
        t = t0
        for _ in range(steps):
            t, _ = step(t, None, None)
        errors.append(float(jnp.max(jnp.abs(t - np.exp(2.0 * lam) * t0))))
    assert 3.5 < errors[0] / errors[1] < 4.6 and 3.5 < errors[1] / errors[2] < 4.6


def test_implicit_step_is_stable_far_beyond_the_explicit_limit():
    grid, bc, disc = _mixed_problem()
    th = heat.coefficients(grid, bc, kf=0.7, bodies=(heat.Body("isothermal", disc, 1.5),))
    steady, _, _ = heat.solve_steady(grid, bc, th, tol=1e-12)
    dt = 50.0 * grid.h**2 / 0.7                 # 200 times the explicit limit of the fluid alone
    assert dt > 1e4 * heat.explicit_limit(grid, th)
    step = jax.jit(heat.make_step(grid, bc, th, dt, tol=1e-12))
    # the steady state is a fixed point
    t, iters = step(steady, None, None)
    assert float(jnp.max(jnp.abs(t - steady))) < 1e-8
    # and a start far from it is drawn to it without growth
    t = jnp.where(th.free, 10.0, steady)
    worst = []
    for _ in range(12):
        t, iters = step(t, None, None)
        worst.append(float(jnp.max(jnp.abs(t - steady))))
    assert max(worst) < 1.5 * 10.0
    assert worst[-1] < 0.05 * worst[0]
    assert int(jnp.max(iters)) < 40


def test_energy_balance_closes():
    grid, bc, disc = _mixed_problem()
    th = heat.coefficients(grid, bc, kf=0.7, bodies=(heat.Body("isothermal", disc, 1.5),))
    op = heat.make_operators(grid, bc, th, "quick_limited")
    rng = np.random.default_rng(6)
    t = jnp.asarray(rng.normal(size=grid.shape))
    # a velocity with zero normal component on the boundary faces, not divergence-free:
    # the balance of the discrete fluxes holds for any field
    u = []
    for d in range(2):
        w = rng.normal(size=grid.shape) * grid.face_mask(d)
        u.append(jnp.asarray(w))
    u = tuple(u)
    storage = grid.h**2 * float(ops.fixed_sum(op["explicit"](t, u) + op["conduct"](t)))
    body = float(heat.heat_rate(op["residual"](t, u), th, grid))
    sides = heat.boundary_heat(grid, bc, th, op["conduction_flux"](t), op["convection_flux"](t, u))
    total = body + sum(float(v) for v in sides.values())
    assert abs(storage - total) < 1e-10 * max(1.0, abs(total))


def test_three_dimensions_conduct_between_two_walls():
    grid = Grid.bounded((8, 8, 8), 0.125, periodic=(False, True, True))
    bc = ((heat.Side("dirichlet", 1.0), heat.Side("dirichlet", 0.0)), None, None)
    th = heat.coefficients(grid, bc, kf=2.0)
    t, _, _ = heat.solve_steady(grid, bc, th, tol=1e-12)
    x = grid.centres()[0]
    assert np.max(np.abs(np.asarray(t) - (1.0 - x))[np.asarray(th.free)]) < 1e-9
    sdf = _slab(0.3)
    th = heat.coefficients(grid, ((heat.Side("flux", 0.0), heat.Side("dirichlet", 0.0)), None, None),
                           kf=2.0, bodies=(heat.Body("isothermal", sdf, 1.0),), floor=1e-6)
    bc2 = ((heat.Side("flux", 0.0), heat.Side("dirichlet", 0.0)), None, None)
    t, _, _ = heat.solve_steady(grid, bc2, th, tol=1e-12)
    op = heat.make_operators(grid, bc2, th)
    q = float(heat.heat_rate(op["residual"](t, None), th, grid))
    assert abs(q - 2.0 / 0.7) < 1e-6
