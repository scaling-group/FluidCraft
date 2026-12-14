"""Structural properties of the reference-layer operators."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import ops, stepper
from fluidcraft.ref.grid import Grid


def _random_velocity(grid, seed):
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(grid.ndim))


def _max_abs(fields):
    return max(float(jnp.max(jnp.abs(f))) for f in fields)


@pytest.mark.parametrize("ndim", [2, 3])
def test_gradient_is_minus_divergence_transpose(ndim):
    grid = Grid.periodic_box(12, ndim)
    u = _random_velocity(grid, 0)
    p = jnp.asarray(np.random.default_rng(1).standard_normal(grid.shape))
    div_dot_p = float(jnp.sum(ops.divergence(u, grid.h) * p))
    u_dot_grad = float(sum(jnp.sum(ud * gd) for ud, gd in zip(u, ops.gradient(p, grid.h))))
    assert abs(div_dot_p + u_dot_grad) <= 1e-12 * abs(div_dot_p)


@pytest.mark.parametrize("ndim", [2, 3])
def test_projection_is_divergence_free_and_idempotent(ndim):
    grid = Grid.periodic_box(16, ndim)
    w = _random_velocity(grid, 2)
    u, _ = stepper.project(w, grid.h)
    scale = float(jnp.max(jnp.abs(ops.divergence(w, grid.h))))
    assert float(jnp.max(jnp.abs(ops.divergence(u, grid.h)))) < 1e-12 * scale
    u_again, _ = stepper.project(u, grid.h)
    assert _max_abs(a - b for a, b in zip(u, u_again)) < 1e-12 * _max_abs(u)


@pytest.mark.parametrize("ndim", [2, 3])
def test_convection_conserves_momentum(ndim):
    grid = Grid.periodic_box(12, ndim)
    for nd in ops.convection_central(_random_velocity(grid, 3), grid.h):
        assert abs(float(jnp.sum(nd))) < 1e-12 * float(jnp.sum(jnp.abs(nd)))


def test_laplacian_eigenvalue():
    grid = Grid.periodic_box(32, 2)
    x, y = grid.faces(0)
    f = jnp.asarray(np.sin(x) * np.cos(y))
    lam = -2.0 * (4.0 / grid.h**2) * np.sin(grid.h / 2.0) ** 2
    np.testing.assert_allclose(np.asarray(ops.laplacian(f, grid.h)), lam * np.asarray(f),
                               rtol=0.0, atol=1e-12)


def test_step_is_bitwise_deterministic():
    grid = Grid.periodic_box(32, 2)
    u0, _ = stepper.project(_random_velocity(grid, 4), grid.h)
    step = stepper.make_step(grid.h, 0.05, 1e-3)
    run = jax.jit(lambda u: stepper.advance(u, step, 5))
    first, second = run(u0), run(u0)
    for a, b in zip(first, second):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_vmap_matches_single_environment():
    grid = Grid.periodic_box(16, 2)
    fields = [stepper.project(_random_velocity(grid, s), grid.h)[0] for s in range(3)]
    step = stepper.make_step(grid.h, 0.05, 1e-3)
    batched = jax.tree.map(lambda *xs: jnp.stack(xs), *fields)
    out = jax.jit(jax.vmap(step))(batched)
    single_step = jax.jit(step)
    for k, field in enumerate(fields):
        for comp_batched, comp_single in zip(out, single_step(field)):
            np.testing.assert_allclose(np.asarray(comp_batched[k]), np.asarray(comp_single),
                                       rtol=0.0, atol=1e-13)


# --- the convection variants of ops.CONVECTION (experiments on the scheme; the steps use the central one)

@pytest.mark.parametrize("ndim", [2, 3])
def test_convection_variants_conserve_momentum_and_central_flux_is_central(ndim):
    grid = Grid.periodic_box(12, ndim)
    u = _random_velocity(grid, 5)
    central = ops.convection_central(u, grid.h)
    for name, conv in ops.CONVECTION.items():
        for nd in conv(u, grid.h):
            assert abs(float(jnp.sum(nd))) < 1e-12 * float(jnp.sum(jnp.abs(nd))), name
    scale = _max_abs(central)
    assert _max_abs(a - b for a, b in zip(ops.CONVECTION["central_flux"](u, grid.h), central)) < 1e-13 * scale


def _smooth_field_and_convection(grid):
    """A smooth periodic velocity on the faces and the exact ``sum_e d_e(u_e u_d)`` there (2D)."""
    f = (lambda x, y: jnp.sin(x) * jnp.cos(y) + 0.5, lambda x, y: -jnp.cos(x) * jnp.sin(2.0 * y) + 0.3 * jnp.sin(2.0 * x))
    u, exact = [], []
    for d in range(2):
        x, y = (jnp.asarray(c) for c in grid.faces(d))
        u.append(f[d](x, y))
        dx = jax.vmap(jax.grad(lambda a, b: f[0](a, b) * f[d](a, b), argnums=0))(x.ravel(), y.ravel())
        dy = jax.vmap(jax.grad(lambda a, b: f[1](a, b) * f[d](a, b), argnums=1))(x.ravel(), y.ravel())
        exact.append((dx + dy).reshape(x.shape))
    return tuple(u), tuple(exact)


@pytest.mark.parametrize("name", ["central", "quick", "quick_limited"])
def test_convection_variants_converge_on_a_smooth_field(name):
    errors = []
    for n in (32, 64):
        grid = Grid.periodic_box(n, 2)
        u, exact = _smooth_field_and_convection(grid)
        errors.append(_max_abs(a - b for a, b in zip(ops.CONVECTION[name](u, grid.h), exact)))
    # second order in the flux differences in the maximum norm; the limiter clips the smooth extrema,
    # where the limited variant is first order
    assert errors[0] / errors[1] > (3.5 if name != "quick_limited" else 1.8), errors
    assert errors[1] < (5e-2 if name != "quick_limited" else 0.15), errors


def test_limited_face_value_stays_between_its_neighbours():
    rng = np.random.default_rng(6)
    up, c, dn = (jnp.asarray(rng.standard_normal(4096)) for _ in range(3))
    v = ops._face_quick_limited(up, c, dn)
    lo, hi = jnp.minimum(c, dn), jnp.maximum(c, dn)
    assert bool(jnp.all((v >= lo) & (v <= hi)))
    # on linear data the limiter is inactive and the value is the midpoint
    lin = ops._face_quick_limited(c - 0.3, c, c + 0.3)
    np.testing.assert_allclose(np.asarray(lin), np.asarray(c + 0.15), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(ops._face_quick(c - 0.3, c, c + 0.3)), np.asarray(c + 0.15), rtol=0.0, atol=1e-14)
