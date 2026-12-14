"""Bounded MAC grids: layout, ghost fills, outflow flux balance, and the bounded immersed step."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import bdim, boundary, ops
from fluidcraft.ref.boundary import Side
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells


def test_periodic_grid_layout_is_unchanged():
    grid = Grid((12, 10), 0.3)
    assert grid.periodic == (True, True) and grid.ghost == (0, 0) and grid.cells == (12, 10)
    for d in range(2):
        axes = [(np.arange(n) + (0.0 if e == d else 0.5)) * 0.3 for e, n in enumerate((12, 10))]
        for got, want in zip(grid.faces(d), np.meshgrid(*axes, indexing="ij")):
            assert np.array_equal(got, want)


def test_bounded_grid_layout():
    grid = Grid.bounded((10, 6), 0.1, periodic=(False, True), align=4)
    assert grid.shape == (12, 6) and grid.ghost == (1, 0) and grid.cells == (10, 6)
    x, _ = grid.faces(0)
    assert x[grid.boundary_index(0, 0), 0] == 0.0
    assert abs(x[grid.boundary_index(0, 1), 0] - 1.0) < 1e-15
    assert grid.cell_mask().sum() == 60
    assert grid.face_mask(0).sum() == 9 * 6 and grid.face_mask(1).sum() == 10 * 6
    assert Grid.bounded((334, 62), 0.41 / 62, ghost=(1, 1)).shape == (336, 64)


def _parabola(um, height):
    def velocity(points):
        y = points[1]
        return (4.0 * um * y * (height - y) / height**2, np.zeros_like(y))
    return velocity


def test_fill_sets_boundary_faces_and_ghosts():
    grid = Grid.bounded((16, 8), 0.05, ghost=(2, 2))
    height = grid.lengths[1]
    bc = ((Side("inflow", _parabola(1.0, height)), Side("outflow", speed=1.0)),
          (Side("wall"), Side("slip")))
    rng = np.random.default_rng(0)
    u = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    ux, uy = (np.asarray(a) for a in boundary.make_fill(grid, bc)(u))
    g, (nx, ny) = 2, grid.cells
    j = slice(g, g + ny)
    y = grid.faces(0)[1][g, j]
    np.testing.assert_allclose(ux[g, j], 4.0 * y * (height - y) / height**2, atol=1e-15)   # inflow
    assert np.array_equal(ux[g + nx, j], np.asarray(u[0])[g + nx, j])                    # outflow kept
    np.testing.assert_allclose(uy[g - 1, :] + uy[g, :], 0.0, atol=1e-15)                 # inflow v = 0
    np.testing.assert_allclose(uy[g + nx, :], uy[g + nx - 1, :], atol=0.0)               # zero gradient
    assert np.all(uy[:, g] == 0.0) and np.all(uy[:, g + ny] == 0.0)                      # no penetration
    np.testing.assert_allclose(ux[:, g - 1] + ux[:, g], 0.0, atol=1e-15)                 # no-slip
    np.testing.assert_allclose(ux[:, g + ny], ux[:, g + ny - 1], atol=0.0)               # free-slip
    assert np.all(ux[:g] == 0.0) and np.all(ux[:, : g - 1] == 0.0)                       # deeper ghosts


def test_outflow_correction_balances_the_flux():
    grid = Grid.bounded((20, 10), 0.05)
    bc = ((Side("inflow", _parabola(1.0, grid.lengths[1])), Side("outflow", speed=0.7)),
          (Side("wall"), Side("wall")))
    rng = np.random.default_rng(1)
    u = boundary.make_fill(grid, bc)(tuple(jnp.asarray(rng.standard_normal(grid.shape))
                                           for _ in range(2)))
    _, correct = boundary.make_outflow(grid, bc)
    assert abs(float(boundary.net_outflux(u, grid))) > 1e-3
    assert abs(float(boundary.net_outflux(correct(u), grid))) < 1e-14


def _no_body(points):
    return np.full_like(points[0], 1e3), tuple(np.zeros_like(points[0]) for _ in points)


def _at_rest(points):
    return tuple(np.zeros_like(points[0]) for _ in points)


def _uniform(speed, ndim):
    def velocity(points):
        return tuple(np.full_like(points[0], speed if d == 0 else 0.0) for d in range(ndim))
    return velocity


@pytest.mark.parametrize("cells,periodic", [((24, 12), (False, False)),
                                            ((16, 8, 8), (False, False, True))])
def test_uniform_flow_is_steady_in_a_slip_channel(cells, periodic):
    ndim = len(cells)
    grid = Grid.bounded(cells, 0.1, periodic=periodic)
    sides = [(Side("inflow", _uniform(1.0, ndim)), Side("outflow", speed=1.0))]
    sides += [None if p else (Side("slip"), Side("slip")) for p in periodic[1:]]
    imm = bdim.measure(grid, _no_body, _at_rest)
    step = boundary.make_bounded_immersed_step(grid, 0.01, 0.02, tuple(sides))
    fill = boundary.make_fill(grid, tuple(sides))
    u = fill(tuple(jnp.full(grid.shape, 1.0 if d == 0 else 0.0) for d in range(ndim)))
    run = jax.jit(lambda u, phi: jax.lax.fori_loop(
        0, 10, lambda _, s: step(s[0], s[1], imm)[:2], (u, phi)))
    out, _ = run(u, jnp.zeros(grid.shape))
    mask = [jnp.asarray(grid.face_mask(d)) for d in range(ndim)]
    for d in range(ndim):
        err = jnp.max(jnp.abs(jnp.where(mask[d], out[d] - (1.0 if d == 0 else 0.0), 0.0)))
        assert float(err) < 1e-12, (d, float(err))


def test_poiseuille_channel_stays_divergence_free_and_close_to_the_profile():
    ny = 16
    h = 1.0 / ny
    grid = Grid.bounded((48, ny), h)
    nu, um = 0.05, 1.0
    bc = ((Side("inflow", _parabola(um, 1.0)), Side("outflow", speed=2.0 * um / 3.0)),
          (Side("wall"), Side("wall")))
    imm = bdim.measure(grid, _no_body, _at_rest)
    dt = 0.2 * h * h / nu
    step = boundary.make_bounded_immersed_step(grid, nu, dt, bc)
    fill = boundary.make_fill(grid, bc)
    x, y = grid.faces(0)
    u = fill((jnp.asarray(4.0 * um * y * (1.0 - y)), jnp.zeros(grid.shape)))
    run = jax.jit(lambda u, phi: jax.lax.fori_loop(
        0, 200, lambda _, s: step(s[0], s[1], imm)[:2], (u, phi)))
    out, _ = run(u, jnp.zeros(grid.shape))
    live = jnp.logical_not(dead_cells(boundary.poisson_weights(imm, grid)))
    div = jnp.max(jnp.abs(jnp.where(live, ops.divergence(out, h), 0.0)))
    assert float(div) * h / um < 1e-10
    assert abs(float(boundary.net_outflux(out, grid))) < 1e-13
    mask = jnp.asarray(grid.face_mask(0))
    dev = jnp.max(jnp.abs(jnp.where(mask, out[0] - u[0], 0.0)))
    # the mirror ghost shifts the discrete profile by about um h^2 near the walls
    assert float(dev) < 4.0 * um * h * h, float(dev)
    assert float(jnp.max(jnp.abs(jnp.where(jnp.asarray(grid.face_mask(1)), out[1], 0.0)))) < 4.0 * um * h * h


def test_bounded_step_is_bitwise_deterministic():
    grid = Grid.bounded((32, 16), 1.0 / 16)
    bc = ((Side("inflow", _parabola(1.0, 1.0)), Side("outflow", speed=0.7)),
          (Side("wall"), Side("wall")))

    def disk(points):
        dx, dy = points[0] - 0.5, points[1] - 0.45
        r = np.hypot(dx, dy)
        rs = np.where(r > 0.0, r, 1.0)
        return r - 0.15, (dx / rs, dy / rs)

    imm = bdim.measure(grid, disk, _at_rest)
    step = boundary.make_bounded_immersed_step(grid, 0.02, 2e-3, bc)
    u = boundary.make_fill(grid, bc)((jnp.ones(grid.shape), jnp.zeros(grid.shape)))
    run = jax.jit(lambda u, phi: jax.lax.fori_loop(
        0, 5, lambda _, s: step(s[0], s[1], imm)[:2], (u, phi)))
    first, second = run(u, jnp.zeros(grid.shape)), run(u, jnp.zeros(grid.shape))
    for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(second)):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def _free_slip_taylor_green(n, ndim, nu=0.01, t_end=0.5, cfl=0.25):
    """L2 velocity error of the Taylor-Green vortex in a free-slip box [0, pi]^2 (x [0, pi] in 3D).

    u = sin x cos y e^{-2 nu t}, v = -cos x sin y e^{-2 nu t} has no normal
    velocity and no shear on the walls, so it is an exact solution there.
    """
    h = np.pi / n
    cells = (n,) * 2 + ((4,) if ndim == 3 else ())
    periodic = (False, False) + ((True,) if ndim == 3 else ())
    grid = Grid.bounded(cells, h, periodic=periodic)
    sides = ((Side("slip"), Side("slip")), (Side("slip"), Side("slip"))) + ((None,) if ndim == 3 else ())
    nsteps = int(np.ceil(t_end / (cfl * h)))
    dt = t_end / nsteps
    imm = bdim.measure(grid, _no_body, _at_rest)
    # the central scheme by name: this test measures the formal second order of the central step on a smooth
    # exact solution; QUICK has another convection error
    step = boundary.make_bounded_immersed_step(grid, nu, dt, sides, convection="central")

    def exact(t):
        x, y = grid.faces(0)[:2]
        ux = np.sin(x) * np.cos(y)
        x, y = grid.faces(1)[:2]
        uy = -np.cos(x) * np.sin(y)
        decay = np.exp(-2.0 * nu * t)
        comps = [decay * ux, decay * uy] + ([np.zeros(grid.shape)] if ndim == 3 else [])
        return tuple(jnp.asarray(c) for c in comps)

    u0 = boundary.make_fill(grid, sides)(exact(0.0))
    run = jax.jit(lambda u, phi: jax.lax.fori_loop(
        0, nsteps, lambda _, s: step(s[0], s[1], imm)[:2], (u, phi)))
    u, _ = run(u0, jnp.zeros(grid.shape))
    ref = exact(t_end)
    diffs = [np.asarray(a - b)[grid.face_mask(d)] for d, (a, b) in enumerate(zip(u, ref))]
    diff = np.concatenate(diffs)
    return float(np.sqrt(np.mean(diff * diff)))


@pytest.mark.parametrize("ndim,ns", [(2, (16, 32, 64)), (3, (8, 16, 32))])
def test_free_slip_taylor_green_converges_at_second_order(ndim, ns):
    errors = [_free_slip_taylor_green(n, ndim) for n in ns]
    orders = [np.log2(errors[k] / errors[k + 1]) for k in range(len(errors) - 1)]
    assert 1.85 <= orders[-1] <= 2.2, (errors, orders)


def _taylor_green_pressure_error(n, ndim, nu=0.01):
    """RMS error of the extra pressure solve for the free-slip Taylor-Green field.

    p = (cos 2x + cos 2y) / 4 for u = sin x cos y, v = -cos x sin y; the
    viscous term is divergence-free and the walls carry zero normal rate,
    so the Neumann problem is the homogeneous one.
    """
    h = np.pi / n
    cells = (n,) * 2 + ((4,) if ndim == 3 else ())
    periodic = (False, False) + ((True,) if ndim == 3 else ())
    grid = Grid.bounded(cells, h, periodic=periodic)
    sides = ((Side("slip"), Side("slip")), (Side("slip"), Side("slip"))) + ((None,) if ndim == 3 else ())
    imm = bdim.measure(grid, _no_body, _at_rest)
    x, y = grid.faces(0)[:2]
    ux = np.sin(x) * np.cos(y)
    x, y = grid.faces(1)[:2]
    uy = -np.cos(x) * np.sin(y)
    comps = [ux, uy] + ([np.zeros(grid.shape)] if ndim == 3 else [])
    u = boundary.make_fill(grid, sides)(tuple(jnp.asarray(c) for c in comps))
    # the central scheme by name, as in the velocity test above (a formal-order test on a smooth field)
    p, iters = jax.jit(boundary.make_bounded_pressure(grid, nu, sides, convection="central"))(u, imm)
    assert int(iters) < 30
    xc, yc = grid.centres()[:2]
    exact = 0.25 * (np.cos(2.0 * xc) + np.cos(2.0 * yc))
    inside = grid.cell_mask()
    num = np.asarray(p)[inside]
    diff = (num - num.mean()) - (exact[inside] - exact[inside].mean())
    return float(np.sqrt(np.mean(diff * diff)))


@pytest.mark.parametrize("ndim,ns", [(2, (16, 32, 64)), (3, (8, 16, 32))])
def test_bounded_pressure_converges_at_second_order(ndim, ns):
    errors = [_taylor_green_pressure_error(n, ndim) for n in ns]
    orders = [np.log2(errors[k] / errors[k + 1]) for k in range(len(errors) - 1)]
    assert 1.85 <= orders[-1] <= 2.2, (errors, orders)


def test_history_free_slots_keep_a_bounded_couette_flow_fixed():
    """Plane Couette flow between an immersed wall at rest and a moving lid (a domain wall).

    The gap is 3.37 cells, so the only fluid sources of the history-free band
    are the faces next to the lid, whose normal derivative reads the lid's
    ghost row. The initial field leaves the ghost rows at zero, so the step
    must fill them before it immerses or closes the field: then the exact
    linear profile is a fixed point on the fluid faces, as in the periodic
    case (tests/suite/test_bdim.py), and the band holds the rebuild of the exact
    field. The BDIM mixing moves the fluid faces.
    """
    n = 48
    h = 1.0 / n
    grid = Grid.bounded((8, n), h, periodic=(True, False))
    lid = 1.0
    a = 1.0 - 3.37 * h

    def sdf(points):
        y = points[1]
        return y - a, (np.zeros_like(y), np.ones_like(y))

    def lid_velocity(points):
        return (np.full_like(points[0], lid), np.zeros_like(points[0]))

    bc = (None, (Side("wall"), Side("wall", lid_velocity)))
    fill = boundary.make_fill(grid, bc)
    imm = bdim.measure(grid, sdf, _at_rest)
    eps = grid.h
    nu = 0.1
    dt = 0.2 * h * h / nu
    y = grid.faces(0)[1]
    exact = np.where(y >= a, lid * (y - a) / (1.0 - a), 0.0)
    flux = grid.face_mask(0)
    u0 = (jnp.asarray(np.where(flux, exact, 0.0)), jnp.zeros(grid.shape))
    fluid = (np.asarray(sdf(grid.faces(0))[0]) >= eps) & flux
    rebuilt = np.asarray(bdim.rebuild(fill((jnp.asarray(exact), jnp.zeros(grid.shape))),
                                      imm, h, eps)[0])
    hf = boundary.make_bounded_immersed_step(grid, nu, dt, bc, **bdim.history_free(eps))
    bd = boundary.make_bounded_immersed_step(grid, nu, dt, bc)
    for step, history_free in ((hf, True), (bd, False)):
        run = jax.jit(lambda u, phi: jax.lax.fori_loop(
            0, 2, lambda _, s: step(s[0], s[1], imm)[:2], (u, phi)))
        out, _ = run(u0, jnp.zeros(grid.shape))
        ux = np.asarray(out[0])
        err = np.max(np.abs(ux - exact)[fluid])
        if history_free:
            assert err < 1e-12, err
            np.testing.assert_allclose(ux[flux], rebuilt[flux], rtol=0.0, atol=1e-12)
            assert np.max(np.abs(np.asarray(out[1])[grid.face_mask(1)])) < 1e-12
        else:
            assert err > 1e-4, err
