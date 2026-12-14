"""Galerkin multigrid: transfers, coarse operators, symmetry, and MG-preconditioned CG on BDIM weights."""

import os
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.flows import taylor_couette_2d
from fluidcraft.cases.bodies import cylinder_added_mass_2d
from fluidcraft.ref import bdim, multigrid, ops
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import solve_weighted


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("periodic", [True, False])
def test_prolongation_keeps_constants_and_restriction_is_its_scaled_transpose(ndim, periodic):
    shape = (4,) * ndim
    flags = (periodic,) * ndim
    c = jnp.ones(shape)
    np.testing.assert_allclose(np.asarray(multigrid.prolong(c, flags)), 1.0)
    rng = np.random.default_rng(0)
    xc = jnp.asarray(rng.standard_normal(shape))
    xf = jnp.asarray(rng.standard_normal(tuple(2 * s for s in shape)))
    lhs = float(jnp.sum(multigrid.prolong(xc, flags) * xf))
    rhs = float(jnp.sum(xc * multigrid.restrict(xf, shape, flags))) * 2 ** ndim
    assert abs(lhs - rhs) < 1e-12 * abs(lhs)


def test_bounded_prolongation_does_not_wrap():
    c = np.zeros((4, 4))
    c[0] = 1.0
    bounded = np.asarray(multigrid.prolong(jnp.asarray(c), (False, True)))
    assert np.all(bounded[0] == 1.0) and np.all(bounded[1] == 0.75)   # the end cell copies
    assert np.all(bounded[-2:] == 0.0)                                 # nothing reaches the far end
    periodic = np.asarray(multigrid.prolong(jnp.asarray(c), (True, True)))
    assert np.all(periodic[0] == 0.75) and np.all(periodic[-1] == 0.25)  # periodic wraps


def _weights(shape, periodic, seed):
    """Random face weights with a dead block of cells; no coupling across a bounded direction's wrap."""
    rng = np.random.default_rng(seed)
    n = len(shape)
    mu = [rng.uniform(0.0, 1.0, shape) ** 3 for _ in range(n)]
    for d in range(n):
        block = tuple(slice(2, 5) if e == d else slice(2, 4) for e in range(n))
        mu[d][block] = 0.0                       # every face of the cells [2, 4)^n
        if not periodic[d]:
            wrap = tuple(0 if e == d else slice(None) for e in range(n))
            mu[d][wrap] = 0.0
    return tuple(jnp.asarray(m) for m in mu)


def _dense_prolongation(cshape, periodic, flags):
    size = int(np.prod(cshape))
    eye = jnp.eye(size).reshape((size,) + tuple(cshape))
    cols = jax.vmap(lambda e: multigrid.prolong(e, periodic, flags).ravel())(eye)
    return np.asarray(cols).T                    # (fine cells, coarse cells)


@pytest.mark.parametrize("shape,periodic,flags", [
    ((8, 8), (True, True), (True, True)),
    ((8, 12), (False, True), (True, True)),
    ((8, 6), (False, False), (True, False)),     # semi-coarsening
    ((8, 8, 8), (True, False, True), (True, True, True)),
])
def test_galerkin_stencil_is_r_a_p(shape, periodic, flags):
    h = 0.3
    mu = _weights(shape, periodic, 3)
    fine = multigrid.face_stencil(mu, h)
    coarse = multigrid.galerkin(fine, periodic, flags)
    p = _dense_prolongation(coarse.shape[len(shape):], periodic, flags)
    k = np.asarray(multigrid.dense_matrix(fine))
    rap = p.T @ k @ p / 2 ** sum(flags)
    np.testing.assert_allclose(np.asarray(multigrid.dense_matrix(coarse)), 0.5 * (rap + rap.T),
                               rtol=0.0, atol=1e-12 * np.max(np.abs(rap)))


def test_stencil_application_matches_the_dense_matrix():
    shape = (8, 6)
    mu = _weights(shape, (True, True), 5)
    coarse = multigrid.galerkin(multigrid.face_stencil(mu, 0.7), (True, True), (True, False))
    x = jnp.asarray(np.random.default_rng(6).standard_normal(coarse.shape[2:]))
    dense = np.asarray(multigrid.dense_matrix(coarse))
    np.testing.assert_allclose(np.asarray(multigrid.apply_stencil(coarse, x)).ravel(),
                               dense @ np.asarray(x).ravel(), rtol=0.0, atol=1e-12)


def test_generalized_inverse_of_a_singular_operator():
    # two disconnected chains and a pinned cell
    a = np.zeros((7, 7))
    for i, j in [(0, 1), (1, 2), (4, 5)]:
        a[i, i] += 1.0
        a[j, j] += 1.0
        a[i, j] -= 1.0
        a[j, i] -= 1.0
    a[3, 3] = 2.0
    g = np.asarray(multigrid.generalized_inverse(jnp.asarray(a)))
    np.testing.assert_allclose(g, g.T, atol=1e-14)
    np.testing.assert_allclose(a @ g @ a, a, atol=1e-13)


def test_coarsest_solve_deflates_the_live_constant():
    """Round-off can lift the zero eigenvalue of a Galerkin coarsest operator past the pivot threshold.

    On the B2 channel at D/h = 121 it reached 1.3e-10 of the largest eigenvalue,
    and the plain generalized inverse inverted it. The deflated solve must
    return the generalized inverse on the complement of the constant.
    """
    shape, h = (8, 6), 0.5
    mu = tuple(jnp.ones(shape) for _ in shape)                     # periodic Laplacian: the constant is null
    a = np.asarray(multigrid.dense_matrix(multigrid.face_stencil(mu, h)))
    n = np.ones(a.shape[0]) / np.sqrt(a.shape[0])
    lifted = a + 2e-10 * np.max(np.diag(a)) * np.outer(n, n)       # its pivot now passes the threshold
    g = np.random.default_rng(9).standard_normal(a.shape[0]) + 1.0   # with a sizeable constant part
    plain =np.asarray(multigrid.dense_solve(multigrid.generalized_inverse(jnp.asarray(lifted)), jnp.asarray(g)))
    assert abs(n @ plain) > 1e6 * np.linalg.norm(g)                # the failure mode: a huge constant
    inverse, unit = multigrid.deflated_inverse(jnp.asarray(lifted), jnp.ones(a.shape[0]))
    e = np.asarray(multigrid.dense_solve(inverse, jnp.asarray(g), unit))
    # the generalized inverse on the range, from the eigenvectors (np.linalg.pinv's default cutoff
    # of 1e-15 keeps the null singular value of a, computed at a few 1e-15, and the result is noise)
    w, v = np.linalg.eigh(a)
    keep = w > 1e-10 * w[-1]
    want = v[:, keep] @ ((v[:, keep].T @ (g - n * (n @ g))) / w[keep])
    np.testing.assert_allclose(e, want, rtol=0.0, atol=1e-10 * np.linalg.norm(want))
    assert abs(n @ e) < 1e-12 * np.linalg.norm(e)


def _b14_sdf(points):
    db, nb = cylinder_added_mass_2d.body_sdf(points, cylinder_added_mass_2d.CENTRE)
    dw, nw = cylinder_added_mass_2d.wall_sdf(points)
    body = db < dw
    return jnp.where(body, db, dw), tuple(jnp.where(body, a, b) for a, b in zip(nb, nw))


def _geometry(name, n):
    if name == "b13":
        grid = Grid((n, n), taylor_couette_2d.BOX / n)
        return grid, bdim.measure(grid, taylor_couette_2d.signed_distance, taylor_couette_2d.body_velocity)
    grid = Grid((n, n), cylinder_added_mass_2d.BOX / n)
    return grid, bdim.measure(grid, _b14_sdf, cylinder_added_mass_2d.wall_velocity)


def _bdim_rhs(grid, imm, seed):
    rng = np.random.default_rng(seed)
    f = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    return ops.divergence(bdim.mix(f, imm, grid.h), grid.h)


@pytest.mark.parametrize("geometry", ["b13", "b14"])
def test_vcycle_is_symmetric(geometry):
    grid, imm = _geometry(geometry, 32)
    vcycle = jax.jit(multigrid.make_vcycle(imm.mu0, grid.h))
    rng = np.random.default_rng(1)
    x, y = (jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    a, b = float(jnp.sum(vcycle(x) * y)), float(jnp.sum(x * vcycle(y)))
    assert abs(a - b) < 1e-10 * abs(a)


@pytest.mark.parametrize("n", [32, 64, 128])
@pytest.mark.parametrize("geometry", ["b13", "b14"])
def test_mg_cg_converges_fast_on_bdim_weights(n, geometry):
    grid, imm = _geometry(geometry, n)
    rhs = _bdim_rhs(grid, imm, 2)
    _, iters, rel = jax.jit(lambda r: solve_weighted(r, imm.mu0, grid.h, tol=1e-10))(rhs)
    # Galerkin coarse operators: 5 to 7 iterations from 32 to 512 cells per side in the
    # numpy prototype; the rediscretized coarsening needed 12, 11 and 90 at 32, 64 and 128
    assert float(rel) <= 1e-10 and int(iters) <= 12, (n, int(iters), float(rel))


_REPRODUCE = textwrap.dedent("""
    import hashlib
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as np
    from fluidcraft.cases.flows import schaefer_turek_2d, taylor_couette_2d
    from fluidcraft.ref import bdim, ops
    from fluidcraft.ref.grid import Grid
    from fluidcraft.ref.poisson import solve_weighted

    grid = Grid((64, 64), taylor_couette_2d.BOX / 64)
    imm = bdim.measure(grid, taylor_couette_2d.signed_distance, taylor_couette_2d.body_velocity)
    rng = np.random.default_rng(2)
    f = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    rhs = ops.divergence(bdim.mix(f, imm, grid.h), grid.h)
    phi, _, _ = jax.jit(lambda r: solve_weighted(r, imm.mu0, grid.h, tol=1e-10))(rhs)
    # the bounded step with both immersions: BDIM mixing and the scored history-free band
    sims = [schaefer_turek_2d.simulate(-1, "2D-1", t_end=0.2, scheme=s) for s in ("bdim", "hf_c1")]
    print(hashlib.sha256(np.asarray(phi).tobytes()).hexdigest(),
          hashlib.sha256(b"".join(np.asarray(s["c_d"]).tobytes() + np.asarray(s["delta_p"]).tobytes()
                                  for s in sims)).hexdigest())
""")


@pytest.mark.parametrize("xla_flags", ["", "--xla_gpu_deterministic_ops=true"])
def test_mg_results_are_bitwise_reproducible_across_processes(xla_flags):
    # every process compiles anew, so an order chosen by the compiler or by timing shows up here
    env = dict(os.environ)
    env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + xla_flags).strip()
    runs = [subprocess.run([sys.executable, "-c", _REPRODUCE], capture_output=True, text=True,
                           check=True, env=env).stdout.split()[-2:] for _ in range(2)]
    assert runs[0] == runs[1], runs


@pytest.mark.parametrize("shape,axis", [((1000,), None), ((7, 33), 1), ((5, 6, 9), 0)])
def test_fixed_sum_matches_the_sum(shape, axis):
    x = np.random.default_rng(7).standard_normal(shape)
    got = np.asarray(ops.fixed_sum(jnp.asarray(x), axis=axis))
    np.testing.assert_allclose(got, np.sum(x, axis=axis), rtol=1e-13, atol=1e-13)


def test_shallow_hierarchy_warns_and_aligned_does_not():
    """An odd stored size stops the coarsening above the exact-solve limit: a warning, the same cycle."""
    import warnings

    import jax.numpy as jnp

    from fluidcraft.ref import multigrid

    odd = tuple(jnp.ones((130, 41)) for _ in range(2))        # 130 -> 65 stops: 65 x 41 = 2665 cells
    with pytest.warns(multigrid.ShallowHierarchyWarning, match="align"):
        cycle = multigrid.make_vcycle(odd, 1.0, periodic=(False, False))
    assert cycle.levels == 2
    even = tuple(jnp.ones((128, 32)) for _ in range(2))
    with warnings.catch_warnings():
        warnings.simplefilter("error", multigrid.ShallowHierarchyWarning)
        multigrid.make_vcycle(even, 1.0, periodic=(False, False))
