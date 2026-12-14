"""Momentum refluxing on the staggered composite grid and the symmetric-scheme PCG (review R4, opt-in options).

Refluxing (``reflux=True``, :func:`fluidcraft.ref.nested.make_reflux_rhs`): the control volumes of the CFI
faces normal to their component reach to the parent cell centre, the parent's fluxes through the patch
boundary are the fine ones; then the volume-weighted momentum right-hand side telescopes to zero on a
periodic box. With the two-point coarse-fine scheme (``interface="constant"``) the composite gradient
also sums to zero over those volumes, so the whole step conserves momentum to rounding.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import nested, ops
from fluidcraft.ref.grid import Grid


@pytest.fixture(autouse=True)
def _central_scheme():
    """Refluxing is written for the central convection scheme only, so every
    right-hand side and step of this file, refluxed or not, is built with ``central`` as the scheme."""
    with ops.default_convection("central"):
        yield


def _two_level(n, ndim):
    return nested.nest(Grid.periodic_box(n, ndim), [((n // 4,) * ndim, (n // 2,) * ndim)])


def _three_level(n, ndim):
    return nested.nest(Grid.periodic_box(n, ndim), [((n // 4,) * ndim, (n // 2,) * ndim),
                                                    ((n // 4,) * ndim, (n // 2,) * ndim)])


def _random_velocity(nst, seed):
    rng = np.random.default_rng(seed)
    u = [tuple(jnp.asarray(rng.standard_normal(g.shape)) for _ in range(g.ndim)) for g in nst.grids]
    return nested.average_down(nst, u)


def _weighted_sums(nst, field):
    """``(sum V f, sum V |f|)`` per component over the composite control volumes (host, float64)."""
    vol = nested.control_volumes(nst)
    out = []
    for c in range(nst.ndim):
        s = sum(float(np.sum(vol[l][c] * np.asarray(field[l][c]))) for l in range(nst.levels))
        a = sum(float(np.sum(vol[l][c] * np.abs(np.asarray(field[l][c])))) for l in range(nst.levels))
        out.append((s, a))
    return out


@pytest.mark.parametrize("ndim,levels", [(2, 2), (2, 3), (3, 2), (3, 3)])
def test_refluxed_momentum_rhs_is_conservative(ndim, levels):
    """sum V R = 0 to rounding with refluxing; O(1) of sum V |R| without (random fields, periodic box)."""
    nst = _two_level(16, ndim) if levels == 2 else _three_level(16, ndim)
    u = _random_velocity(nst, 7)
    nu = 0.05
    plain, _, _ = nested.make_momentum(nst, nu)
    refl, _, _ = nested.make_momentum(nst, nu, reflux=True)
    for name, rhs, bound in (("reflux", refl, 1e-13), ("plain", plain, None)):
        sums = _weighted_sums(nst, jax.jit(rhs)(u))
        rel = max(abs(s) / a for s, a in sums)
        if bound is not None:
            assert rel < bound, (name, sums)
        else:
            assert rel > 1e-4, (name, sums)       # the plain update is not conservative on these volumes


@pytest.mark.parametrize("ndim", [2, 3])
def test_refluxed_rhs_differs_only_at_the_interface(ndim):
    """Away from the CFI faces normal to their component and the parent faces beside a patch, R is unchanged."""
    nst = _two_level(16, ndim)
    u = _random_velocity(nst, 3)
    plain, _, _ = nested.make_momentum(nst, 0.05)
    refl, _, _ = nested.make_momentum(nst, 0.05, reflux=True)
    a, b = jax.jit(plain)(u), jax.jit(refl)(u)
    # where refluxing may act: patch CFI faces normal to c; parent c-faces J = lo..lo+ext on the rows
    # just outside the patch along each e != c
    fine, par = nst.grids[0], nst.grids[1]
    lo, ext = nst.lowers[0], nst.extents[0]
    for c in range(ndim):
        low, high = nested._cfi_sides(nst, 0, c)
        allowed0 = low | high
        allowed1 = np.zeros(par.shape, dtype=bool)
        for e in range(ndim):
            if e == c:
                continue
            for row in (lo[e] - 1, lo[e] + ext[e]):
                start = [g + l_ for g, l_ in zip(par.ghost, lo)]
                stop = [s + x for s, x in zip(start, ext)]
                start[c], stop[c] = par.ghost[c] + lo[c], par.ghost[c] + lo[c] + ext[c] + 1
                start[e], stop[e] = par.ghost[e] + row, par.ghost[e] + row + 1
                allowed1 |= nested._box(par.shape, start, stop)
        for l, allowed in ((0, allowed0), (1, allowed1)):
            valid = nested.valid_faces(nst, l, c)
            diff = np.abs(np.asarray(a[l][c]) - np.asarray(b[l][c]))
            scale = float(np.max(np.abs(np.asarray(a[l][c]))[valid]))
            assert np.max(diff[valid & ~allowed]) < 1e-12 * scale, (l, c)
            assert np.max(diff[valid & allowed]) > 1e-6 * scale, (l, c)   # it does act there


@pytest.mark.parametrize("ndim", [2, 3])
def test_two_point_gradient_sums_to_zero_over_the_extended_volumes(ndim):
    """sum V G phi = 0 for the constant (two-point) interface; the quadratic one leaves a remainder."""
    nst = _two_level(16, ndim)
    rng = np.random.default_rng(11)
    phi = [jnp.asarray(rng.standard_normal(g.shape)) for g in nst.grids]
    mu = nested.poisson_weights(nst)
    rel = {}
    for name in ("constant", "quadratic"):
        flux = nested.composite_flux(nst, phi, mu, nested.scalar_stencils(nst, name))
        rel[name] = max(abs(s) / a for s, a in _weighted_sums(nst, flux))
    assert rel["constant"] < 1e-13, rel
    assert rel["quadratic"] > 1e-4, rel


def test_reflux_off_keeps_the_step_bit_for_bit():
    """reflux=False is the original code path."""
    from fluidcraft.cases.flows import taylor_green_nested_2d

    nst = taylor_green_nested_2d.composite_grid(16)
    u0 = taylor_green_nested_2d._initial(nst, 0.01)
    a = nested.make_step(nst, 0.01, 0.01)
    b = nested.make_step(nst, 0.01, 0.01, reflux=False)

    def run(step, u, mu):
        return step(u, [jnp.zeros(g.shape) for g in nst.grids], None, nested.CompositeProjection(nst, mu))[0]

    mu = nested.poisson_weights(nst)
    x = jax.jit(lambda u, m: run(a, u, m))(u0, mu)
    y = jax.jit(lambda u, m: run(b, u, m))(u0, mu)
    for l in range(nst.levels):
        for c in range(2):
            assert np.array_equal(np.asarray(x[l][c]), np.asarray(y[l][c]))


def _march(nst, u0, nu, dt, steps, interface, method, reflux):
    step = nested.make_step(nst, nu, dt, reflux=reflux)
    total = nested.make_momentum_sum(nst)

    def run(u, mu):
        comp = nested.CompositeProjection(nst, mu, interface=interface, method=method)
        u = comp.project(u)[0]

        def body(carry, _):
            v, phi = carry
            v, phi, _ = step(v, phi, None, comp)
            return (v, phi), total(v)

        phi = [jnp.zeros(g.shape) for g in nst.grids]
        (v, _), hist = jax.lax.scan(body, (u, phi), None, length=steps)
        return v, total(u), hist

    return jax.jit(run)(u0, nested.poisson_weights(nst))


def test_refluxed_steps_with_the_two_point_interface_conserve_momentum():
    """B1N (n = 16, 20 steps): the composite momentum stays to rounding with reflux and the two-point
    interface; with the quadratic interface only the pressure-gradient remainder is left."""
    from fluidcraft.cases.flows import taylor_green_nested_2d

    nst = taylor_green_nested_2d.composite_grid(16)
    nu, dt, steps = 0.01, 0.02, 20
    u0 = taylor_green_nested_2d._initial(nst, nu)
    drift = {}
    for name, interface, method, reflux in (("sym_reflux", "constant", "pcg", True),
                                            ("quad_reflux", "quadratic", "fgmres", True),
                                            ("quad_plain", "quadratic", "fgmres", False)):
        _, m0, hist = _march(nst, u0, nu, dt, steps, interface, method, reflux)
        m0, hist = np.asarray(m0), np.asarray(hist)
        drift[name] = float(np.max(np.abs(hist - m0[None]) / np.abs(m0)[None]))
    assert drift["sym_reflux"] < 1e-13, drift
    assert drift["quad_reflux"] > 1e-9, drift
    assert drift["quad_plain"] > drift["quad_reflux"], drift


def test_pcg_solves_the_two_point_problem_like_fgmres():
    """The flexible PCG on the symmetric composite operator: same solution as FGMRES to the tolerance."""
    nst = _two_level(32, 2)
    valid = [nested.valid_cells(nst, l) for l in range(nst.levels)]
    rhs = [jnp.where(v, jnp.asarray(-5.0 * np.sin(x[0]) * np.cos(2.0 * x[1]) - np.cos(x[0] + x[1])), 0.0)
           for v, x in zip(valid, (nst.centres(l) for l in range(nst.levels)))]
    mean = nested.composite_mean(nst, rhs)
    rhs = [jnp.where(v, r - mean, 0.0) for v, r in zip(valid, rhs)]

    def run(rhs, mu, method):
        comp = nested.CompositeProjection(nst, mu, tol=1e-11, maxiter=80, method=method, interface="constant")
        return comp.solve(rhs)

    mu = nested.poisson_weights(nst)
    x_cg, k_cg, rel_cg = jax.jit(lambda r, m: run(r, m, "pcg"))(rhs, mu)
    x_gm, k_gm, rel_gm = jax.jit(lambda r, m: run(r, m, "fgmres"))(rhs, mu)
    assert float(rel_cg) < 1e-11 and float(rel_gm) < 1e-11
    assert int(k_cg) <= 12, int(k_cg)
    shift = nested.composite_mean(nst, x_cg) - nested.composite_mean(nst, x_gm)
    for l in range(nst.levels):
        d = np.abs(np.asarray(x_cg[l] - shift - x_gm[l]))[valid[l]]
        assert d.max() < 1e-8, (l, d.max())
    with pytest.raises(ValueError):
        nested.CompositeProjection(nst, mu, method="pcg")             # the quadratic operator is not symmetric


