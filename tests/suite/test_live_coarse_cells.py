"""M-CL: which coarse cells are live.

A coarse cell is live when its Galerkin centre exceeds COARSE_LIVE_TAU times the level's largest centre (section 1.5);
cells with a positive centre below that are dropped, their rows and columns removed symmetrically.
Reference layer only (CPU is enough).
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from tests.checks import poisson3d_lockstep
from fluidcraft.ref import multigrid as mg  # noqa: E402


def _levels(mu, h, periodic=(True, True, True)):
    mu = tuple(jnp.asarray(m) for m in mu)
    coef, shape, out = None, mu[0].shape, []
    while True:
        flags = mg._coarsen_flags(shape)
        if not any(flags):
            break
        coef = mg.galerkin(mg.face_stencil(mu, h) if coef is None else coef, periodic, flags)
        live, dropped = mg.coarse_live(coef)
        out.append((np.asarray(live), np.asarray(dropped), np.asarray(mg._centre(coef))))
        coef = mg.drop_cells(coef, dropped)
        shape = coef.shape[3:]
    return out


def test_the_rule_is_the_threshold_and_scale_invariant():
    mu, h = poisson3d_lockstep.weights((32, 32, 32), "sphere")
    base = _levels(mu, h)
    for live, dropped, centre in base:
        cut = mg.COARSE_LIVE_TAU * centre.max()
        assert np.array_equal(live, centre > cut) and np.array_equal(dropped, (centre > 0.0) & (centre <= cut))
    scaled = _levels([1e-12 * np.asarray(m) for m in mu], h)
    for (la, da, _), (lb, db, _) in zip(base, scaled):
        assert np.array_equal(la, lb) and np.array_equal(da, db)


def test_a_small_block_inside_a_large_operator_is_dropped_and_alone_is_kept():
    """A block of weights 1e-14 inside weights 1: its coarse centres are below 1e-10 of the level's largest and are
    dropped from the coarse levels. The same block alone (every weight 1e-14): nothing is dropped."""
    n = 32
    mu = [np.ones((n, n, n)) for _ in range(3)]
    for m in mu:
        m[8:24, 8:24, 8:24] = 1e-14
    h = 1.0 / n
    assert sum(int(d.sum()) for _, d, _ in _levels(mu, h)) > 0
    alone = [np.full((n, n, n), 1e-14) for _ in range(3)]
    assert sum(int(d.sum()) for _, d, _ in _levels(alone, h)) == 0


def test_drop_cells_removes_rows_and_columns_symmetrically():
    rng = np.random.default_rng(3)
    shape = (8, 8, 8)
    mu = tuple(jnp.asarray(rng.uniform(0.5, 1.5, shape)) for _ in range(3))
    coef = mg.galerkin(mg.face_stencil(mu, 1.0), (True, True, True), (True, True, True))
    dropped = jnp.asarray(rng.uniform(size=coef.shape[3:]) < 0.1)
    out = mg.drop_cells(coef, dropped)
    dense = np.asarray(mg.dense_matrix(out))
    idx = np.where(np.asarray(dropped).ravel())[0]
    assert np.all(dense[idx, :] == 0.0) and np.all(dense[:, idx] == 0.0)
    keep = np.asarray(mg.drop_cells(coef, jnp.zeros_like(dropped)))
    assert np.array_equal(keep, np.asarray(coef))


def test_the_host_fast_path_equals_the_reference_bit_for_bit():
    """poisson3d._drop_coarse (M-CL 4.11, only the dropped cells touched) gives the entries of
    drop_cells(coef, coarse_live(coef)[1]) bit for bit, and coef itself when nothing is dropped."""
    from fluidcraft.cuda.poisson3d import _drop_coarse

    rng = np.random.default_rng(5)
    for shape in ((6, 4, 8), (8, 8, 8), (5, 6, 7)):
        coef = rng.uniform(-1.0, 1.0, (5, 5, 5) + shape)
        coef[2, 2, 2] = rng.uniform(1.0, 2.0, shape)
        for _ in range(3):
            coef[(2, 2, 2) + tuple(int(rng.integers(0, s)) for s in shape)] = 1e-13
        coef[(2, 2, 2) + tuple(int(rng.integers(0, s)) for s in shape)] = 0.0
        c = jnp.asarray(coef)
        assert int(mg.coarse_live(c)[1].sum()) > 0
        ref = np.asarray(mg.drop_cells(c, mg.coarse_live(c)[1]))
        assert np.array_equal(np.asarray(_drop_coarse(c)), ref)
    plain = jnp.asarray(rng.uniform(0.5, 1.5, (5, 5, 5, 4, 4, 4)))
    assert _drop_coarse(plain) is plain
