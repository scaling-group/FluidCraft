"""Buoyancy coupling: the additive pieces and the exact properties on small grids."""

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.heat import cavity_natural_convection_2d
from fluidcraft.cases.heat import buoyancy_manufactured_2d
from fluidcraft.ref import bdim, buoyancy, heat, stepper
from fluidcraft.ref.boundary import poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import make_preconditioner


def test_stages_compose_to_the_step_bit_for_bit():
    for walls in ("domain", "immersed"):
        cfg = cavity_natural_convection_2d.configure(1e4, 16, walls)
        parts = cavity_natural_convection_2d.build(cfg)
        grid, th, bc = cfg["grid"], parts["th"], parts["bc_t"]
        rng = np.random.default_rng(2)
        u = parts["fill_u"]((jnp.asarray(0.1 * rng.standard_normal(grid.shape)),
                             jnp.asarray(0.1 * rng.standard_normal(grid.shape))))
        t = parts["start_t"] + jnp.asarray(0.01 * rng.standard_normal(grid.shape))
        for conduction in ("implicit", "explicit"):
            dt = cfg["dt"] if conduction == "implicit" else 0.5 * heat.explicit_limit(grid, th)
            if conduction == "explicit" and walls == "immersed":
                continue
            whole = heat.make_step(grid, bc, th, dt, "limited", conduction=conduction, courant=0.25)
            stages = heat.make_stages(grid, bc, th, dt, "limited", conduction=conduction, courant=0.25)
            ref, it_ref = whole(t, u, u, 0.0)
            y, carry = stages["first"](t, u, 0.0)
            out, it = stages["second"](carry, u)
            assert np.array_equal(np.asarray(ref), np.asarray(out)), (walls, conduction)
            assert np.array_equal(np.asarray(it_ref), np.asarray(it))
            assert np.all(np.isfinite(np.asarray(y)))


def test_face_force_is_the_face_mean():
    grid = Grid.bounded((8, 8), 1.0 / 8, align=1)
    t = jnp.asarray(np.random.default_rng(0).standard_normal(grid.shape))
    a = buoyancy.face_force(grid, (0.0, -2.0), beta=0.5, t_ref=0.1)(t)
    assert np.all(np.asarray(a[0]) == 0.0)
    expect = 0.5 * 2.0 * (0.5 * (np.roll(np.asarray(t), 1, axis=1) + np.asarray(t)) - 0.1)
    assert np.allclose(np.asarray(a[1]), expect, rtol=0, atol=1e-15)


def test_bounded_step_without_force_and_with_zero_force_is_unchanged():
    cfg = cavity_natural_convection_2d.configure(1e4, 16, "domain")
    parts = cavity_natural_convection_2d.build(cfg)
    grid = cfg["grid"]
    rng = np.random.default_rng(1)
    u = parts["fill_u"]((jnp.asarray(1e-2 * rng.standard_normal(grid.shape)),
                         jnp.asarray(1e-2 * rng.standard_normal(grid.shape))))
    phi = jnp.zeros(grid.shape)
    flow, imm = parts["flow"], parts["imm"]
    plain = flow(u, phi, imm)
    zeros = tuple(jnp.zeros(grid.shape) for _ in range(2))
    forced = flow(u, phi, imm, force=(zeros, zeros))
    for x, y in zip(plain[0], forced[0]):
        assert np.array_equal(np.asarray(x), np.asarray(y))


def test_stratified_cavity_stays_at_rest():
    for walls in ("stratified", "stratified_immersed"):
        cfg = cavity_natural_convection_2d.configure(1e6, 32, walls, tol_flow=1e-12)
        parts = cavity_natural_convection_2d.build(cfg)
        grid, imm, step = cfg["grid"], parts["imm"], parts["step"]
        precond = make_preconditioner(poisson_weights(imm, grid), cfg["h"], "mg", grid.periodic)
        u, t = parts["start_u"], parts["start_t"]
        phi = jnp.zeros(grid.shape)
        run = jax.jit(lambda u, phi, t: step(u, phi, t, imm, precond)[:3])
        for _ in range(20):
            u, phi, t = run(u, phi, t)
        assert max(float(jnp.abs(c).max()) for c in u) < 1e-11, walls
        assert float(jnp.where(jnp.asarray(parts["fluid"]), jnp.abs(t - parts["start_t"]), 0.0).max()) < 1e-12


def test_heated_cavity_starts_to_turn():
    cfg = cavity_natural_convection_2d.configure(1e4, 16, "domain")
    parts = cavity_natural_convection_2d.build(cfg)
    out = jax.jit(lambda u, phi, t: parts["segment"](u, phi, t, 50))(parts["start_u"], jnp.zeros(cfg["grid"].shape),
                                                                   parts["start_t"])
    u, t = out[0], out[2]
    m = cavity_natural_convection_2d.measure_state(cfg, parts, u, t)
    assert m["u_max"][0] > 0.0 and m["w_max"][0] > 0.0          # rising at the hot wall, towards the cold wall on top
    assert abs(m["nu0"] - m["nu_cold"]) < 0.5


def test_periodic_step_removes_a_gradient_force():
    grid = Grid.periodic_box(32, 2)
    far = lambda p: (np.full_like(p[0], 1e3), (np.ones_like(p[0]), np.zeros_like(p[0])))  # noqa: E731
    imm = bdim.measure(grid, far, lambda p: (np.zeros_like(p[0]), np.zeros_like(p[0])), 1.0)
    step = stepper.make_immersed_step(grid.h, 0.01, 0.01, tol=1e-12)
    xc, yc = grid.centres()
    psi = jnp.asarray(np.sin(xc) * np.cos(2 * yc))
    g = tuple(-(psi - jnp.roll(psi, 1, axis=d)) / grid.h for d in range(2))
    zero = tuple(jnp.zeros(grid.shape) for _ in range(2))
    u, *_ = step(zero, jnp.zeros(grid.shape), imm, force=(g, g))
    assert max(float(jnp.abs(c).max()) for c in u) < 1e-10


def test_manufactured_solution_converges():
    a = buoyancy_manufactured_2d.run(16, 20)
    b = buoyancy_manufactured_2d.run(32, 40)
    assert a["u"]["l2"] / b["u"]["l2"] > 3.0
    assert a["theta"]["l2"] / b["theta"]["l2"] > 3.0
