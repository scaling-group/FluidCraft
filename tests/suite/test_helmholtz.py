"""The weighted operator with a zeroth-order term and its multigrid-preconditioned solve."""

import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import helmholtz, ops


def _problem(shape, seed=0, hole=True, contrast=1.0):
    rng = np.random.default_rng(seed)
    mu = tuple(jnp.asarray(np.exp(contrast * rng.uniform(-1.0, 1.0, shape))) for _ in shape)
    live = np.ones(shape, dtype=bool)
    if hole:
        live[tuple(slice(s // 4, s // 2) for s in shape)] = False
    shift = jnp.asarray(rng.uniform(0.5, 2.0, shape))
    return mu, shift, jnp.asarray(live)


def _dense(mu, shift, live, h):
    """The matrix of the operator on the live cells, column by column."""
    live = np.asarray(live)
    mu = helmholtz._masked_weights(mu, jnp.asarray(live))
    apply = helmholtz.operator(mu, jnp.where(jnp.asarray(live), shift, 0.0), jnp.asarray(live), h)
    index = np.flatnonzero(live.ravel())
    cols = []
    for k in index:
        e = np.zeros(live.size)
        e[k] = 1.0
        cols.append(np.asarray(apply(jnp.asarray(e.reshape(live.shape)))).ravel()[index])
    return np.array(cols).T, index


@pytest.mark.parametrize("shape", [(16, 16), (8, 8, 8)])
def test_solver_matches_dense_solve(shape):
    h = 0.1
    mu, shift, live = _problem(shape)
    a, index = _dense(mu, shift, live, h)
    assert np.allclose(a, a.T, rtol=0, atol=1e-12 * np.abs(a).max())
    rhs = np.random.default_rng(1).normal(size=shape)
    want = np.zeros(int(np.prod(shape)))
    want[index] = np.linalg.solve(a, rhs.ravel()[index])
    solve = helmholtz.make_solver(mu, shift, live, h, tol=1e-12)
    x, iters, rel = solve(jnp.asarray(rhs))
    assert float(rel) < 1e-12
    assert int(iters) < 25
    assert np.max(np.abs(np.asarray(x).ravel() - want)) < 1e-9 * np.max(np.abs(want))


def test_cells_without_unknown_keep_the_start_value():
    shape, h = (16, 16), 0.1
    mu, shift, live = _problem(shape)
    start = jnp.full(shape, 3.5)
    solve = helmholtz.make_solver(mu, shift, live, h)
    x, _, _ = solve(jnp.ones(shape), start)
    assert np.all(np.asarray(x)[~np.asarray(live)] == 3.5)


def test_vcycle_is_symmetric_and_contracts():
    shape, h = (32, 32), 1.0 / 32
    mu, shift, live = _problem(shape, contrast=3.0)
    shift = 0.01 * shift
    solve = helmholtz.make_solver(mu, shift, live, h, shift_coarsening="galerkin")
    mul = helmholtz._masked_weights(mu, live)
    cycle = helmholtz.make_vcycle(mul, jnp.where(live, shift, 0.0), live, h, shift_coarsening="galerkin")
    rng = np.random.default_rng(2)
    a, b = (jnp.where(live, jnp.asarray(rng.normal(size=shape)), 0.0) for _ in range(2))
    lhs, rhs = float(ops.fixed_sum(a * cycle(b))), float(ops.fixed_sum(b * cycle(a)))
    assert abs(lhs - rhs) < 1e-10 * abs(lhs)
    # one cycle as an iteration reduces the error of a random start
    x = jnp.where(live, jnp.asarray(rng.normal(size=shape)), 0.0)
    e0 = float(jnp.sqrt(ops.fixed_sum(x * solve.apply(x))))
    y = x - cycle(jnp.where(live, solve.apply(x), 0.0))
    e1 = float(jnp.sqrt(ops.fixed_sum(y * solve.apply(y))))
    assert e1 < 0.3 * e0


def test_lumped_shift_gives_the_same_solution_and_a_contracting_cycle():
    # a ring of cells tied to a value by a large diagonal, as around an isothermal body
    n, h = 64, 1.0 / 64
    shape = (n, n)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    r = np.hypot(i - 31.3, j - 30.6)
    live = r > 10.0
    shift = np.where((r > 10.0) & (r < 11.5), 3e3 / h**2, 0.0) + 1.0
    mu = tuple(jnp.ones(shape) for _ in shape)
    rhs = jnp.asarray(np.random.default_rng(5).normal(size=shape))
    out = {}
    for kind in helmholtz.SHIFT_COARSENING:
        solve = helmholtz.make_solver(mu, jnp.asarray(shift), jnp.asarray(live), h, tol=1e-12, maxiter=400,
                                      shift_coarsening=kind)
        x, iters, _ = solve(rhs)
        e = jnp.where(solve.live, jnp.asarray(np.random.default_rng(6).normal(size=shape)), 0.0)
        norms = []
        for _ in range(12):
            e = e - solve.precond(jnp.where(solve.live, solve.apply(e), 0.0))
            norms.append(float(jnp.sqrt(ops.fixed_sum(e * jnp.where(solve.live, solve.apply(e), 0.0)))))
        out[kind] = (np.asarray(x), int(iters), norms[-1] / norms[-2])
    assert np.max(np.abs(out["galerkin"][0] - out["lumped"][0])) < 1e-9 * np.max(np.abs(out["lumped"][0]))
    # a contraction (0.70 measured in an earlier run) and few iterations; the Galerkin variant need not contract
    assert out["lumped"][2] < 0.9 and out["lumped"][1] <= 20


def test_large_links_do_not_hide_the_ordinary_rows():
    # a strip of cells tied to a value by a huge diagonal, as next to a held cell
    shape, h = (32, 32), 1.0 / 32
    mu = tuple(jnp.ones(shape) for _ in shape)
    shift = np.full(shape, 1.0)
    shift[:, 3] = 1e4 / h**2
    live = jnp.ones(shape, dtype=bool)
    rng = np.random.default_rng(3)
    want = rng.normal(size=shape)
    solve = helmholtz.make_solver(mu, jnp.asarray(shift), live, h, tol=1e-11)
    rhs = solve.apply(jnp.asarray(want))
    x, iters, _ = solve(rhs)
    assert np.max(np.abs(np.asarray(x) - want)) < 1e-7
    assert int(iters) < 30
