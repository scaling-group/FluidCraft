"""The mu0-weighted Poisson solver."""

import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import bdim, ops, stepper
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import (dead_cells, solve_periodic, solve_unit, solve_weighted,
                                weighted_operator)


def _random(grid, seed):
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(grid.ndim))


def _disk(points, centre=np.pi, radius=1.3):
    x, y = points[0] - centre, points[1] - centre
    r = np.hypot(x, y)
    r_safe = np.where(r > 0.0, r, 1.0)
    return r - radius, (x / r_safe, y / r_safe)


def _at_rest(points):
    return tuple(np.zeros_like(points[0]) for _ in points)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("precond", ["fft", "mg"])
def test_unit_weights_match_fft(ndim, precond):
    grid = Grid.periodic_box(16, ndim)
    rhs = ops.divergence(_random(grid, 0), grid.h)
    mu = tuple(jnp.ones(grid.shape) for _ in range(ndim))
    phi, iters, _ = solve_weighted(rhs, mu, grid.h, tol=1e-12, precond=precond)
    exact = solve_periodic(rhs, grid.h)
    # the FFT preconditioner is exact for unit weights; multigrid needs a handful of iterations
    assert int(iters) <= (2 if precond == "fft" else 10), int(iters)
    # phi is defined up to the constant null-space mode of the periodic operator
    phi = phi - jnp.mean(phi)
    np.testing.assert_allclose(np.asarray(phi), np.asarray(exact), rtol=0.0,
                               atol=1e-9 * float(jnp.max(jnp.abs(exact))))


def test_operator_is_symmetric_and_negative_semidefinite():
    grid = Grid.periodic_box(24, 2)
    imm = bdim.measure(grid, _disk, _at_rest)
    apply = weighted_operator(imm.mu0, grid.h)
    rng = np.random.default_rng(1)
    x, y = (jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    xay, axy = float(jnp.sum(x * apply(y))), float(jnp.sum(apply(x) * y))
    assert abs(xay - axy) <= 1e-12 * abs(xay)
    assert float(jnp.sum(x * apply(x))) <= 0.0


def test_weighted_projection_is_divergence_free_on_live_cells():
    grid = Grid.periodic_box(32, 2)
    imm = bdim.measure(grid, _disk, _at_rest)
    w = bdim.mix(_random(grid, 2), imm, grid.h)
    u, _, _ = stepper.project_weighted(w, imm, grid.h)
    div = ops.divergence(u, grid.h)
    scale = float(jnp.max(jnp.abs(ops.divergence(w, grid.h))))
    assert float(jnp.max(jnp.abs(div))) < 1e-9 * scale


def test_solve_unit_is_solve_periodic_on_periodic_grids():
    grid = Grid.periodic_box(16, 2)
    rhs = ops.divergence(_random(grid, 3), grid.h)
    assert np.array_equal(np.asarray(solve_unit(rhs, grid.h)), np.asarray(solve_periodic(rhs, grid.h)))


def _bounded_rhs(grid, seed):
    """Random right-hand side on the interior cells with zero sum (compatible with Neumann)."""
    rng = np.random.default_rng(seed)
    mask = grid.cell_mask()
    r = np.where(mask, rng.standard_normal(grid.shape), 0.0)
    r[mask] -= r[mask].mean()
    return jnp.asarray(r), mask


BOUNDED = [((24, 16), (False, True)), ((20, 12), (False, False)),
           ((12, 8, 10), (False, True, False))]


@pytest.mark.parametrize("cells,periodic", BOUNDED)
def test_dct_solve_is_exact_with_neumann_boundaries(cells, periodic):
    grid = Grid.bounded(cells, 0.37, periodic=periodic, ghost=tuple(0 if p else 2 for p in periodic))
    rhs, mask = _bounded_rhs(grid, 4)
    phi = solve_unit(rhs, grid.h, grid.periodic, grid.ghost)
    mu = tuple(jnp.asarray(w) for w in grid.face_weights())
    lap = ops.divergence(tuple(m * g for m, g in zip(mu, ops.gradient(phi, grid.h))), grid.h)
    scale = float(jnp.max(jnp.abs(rhs)))
    assert float(jnp.max(jnp.abs(jnp.where(jnp.asarray(mask), lap - rhs, 0.0)))) < 1e-10 * scale
    assert float(jnp.max(jnp.abs(jnp.where(jnp.asarray(mask), 0.0, phi)))) == 0.0


@pytest.mark.parametrize("cells,periodic", BOUNDED)
def test_weighted_mg_cg_matches_the_dct_solve_for_unit_weights(cells, periodic):
    grid = Grid.bounded(cells, 0.37, periodic=periodic)
    rhs, mask = _bounded_rhs(grid, 5)
    mu = tuple(jnp.asarray(w) for w in grid.face_weights())
    phi, iters, rel = solve_weighted(rhs, mu, grid.h, tol=1e-12, periodic=grid.periodic)
    exact = solve_unit(rhs, grid.h, grid.periodic, grid.ghost)
    phi = jnp.where(jnp.asarray(mask), phi - jnp.sum(jnp.where(jnp.asarray(mask), phi, 0.0)) / mask.sum(),
                    0.0)
    assert int(iters) <= 10 and float(rel) <= 1e-12, (int(iters), float(rel))
    np.testing.assert_allclose(np.asarray(phi), np.asarray(exact), rtol=0.0,
                               atol=1e-9 * float(jnp.max(jnp.abs(exact))))


def test_mg_cg_is_fast_in_a_channel_with_a_cylinder():
    h = 0.41 / 62
    grid = Grid.bounded((334, 62), h)

    def cylinder(points):
        dx, dy = points[0] - 0.2, points[1] - 0.2
        r = np.hypot(dx, dy)
        rs = np.where(r > 0.0, r, 1.0)
        return r - 0.05, (dx / rs, dy / rs)

    imm = bdim.measure(grid, cylinder, _at_rest)
    mu = tuple(m * jnp.asarray(w) for m, w in zip(imm.mu0, grid.face_weights()))
    live = ~np.asarray(dead_cells(mu))
    r = np.where(live, np.random.default_rng(6).standard_normal(grid.shape), 0.0)
    r[live] -= r[live].mean()                    # compatible with the Neumann null space
    _, iters, rel = solve_weighted(jnp.asarray(r), mu, grid.h, tol=1e-10, periodic=grid.periodic)
    assert int(iters) <= 12 and float(rel) <= 1e-10, (int(iters), float(rel))
