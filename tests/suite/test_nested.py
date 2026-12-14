"""Static nested grids: data structure, transfers, coarse-fine interpolation, composite Poisson and projection."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import nested, ops, stepper
from fluidcraft.ref.grid import Grid


def _two_level(n, ndim, align=8):
    """A periodic box of ``n`` cells per side with one patch over the parent cells [n/4, 3n/4)."""
    return nested.nest(Grid.periodic_box(n, ndim), [((n // 4,) * ndim, (n // 2,) * ndim)], align=align)


def _three_level(n, ndim):
    """Two nested patches: [n/4, 3n/4) of the box, and the middle half of that patch."""
    return nested.nest(Grid.periodic_box(n, ndim), [((n // 4,) * ndim, (n // 2,) * ndim),
                                                    ((n // 4,) * ndim, (n // 2,) * ndim)])


def _quadratic(x):
    """A polynomial of degree two in every direction (tensor-product quadratic interpolation is exact)."""
    q = 0.7 + 0.3 * x[0] - 0.2 * x[1] + 0.1 * x[0] ** 2 + 0.05 * x[0] * x[1] - 0.07 * x[1] ** 2
    q = q + 0.01 * x[0] ** 2 * x[1] - 0.02 * x[0] * x[1] ** 2
    if len(x) == 3:
        q = q + 0.2 * x[2] - 0.04 * x[2] ** 2 + 0.03 * x[1] * x[2] - 0.015 * x[0] * x[2] ** 2
    return q


def _linear(x):
    return 0.4 + sum((0.3 - 0.1 * d) * x[d] for d in range(len(x)))


@pytest.mark.parametrize("ndim", [2, 3])
def test_levels_are_aligned_and_nested(ndim):
    nst = _three_level(16, ndim)
    assert nst.levels == 3
    for l in range(nst.levels - 1):
        fine, parent = nst.grids[l], nst.grids[l + 1]
        assert fine.h == parent.h / 2
        # the patch corner is a parent cell corner
        for d in range(ndim):
            assert math.isclose(nst.origins[l][d], nst.origins[l + 1][d] + nst.lowers[l][d] * parent.h)
            assert fine.cells[d] == 2 * nst.extents[l][d]
            assert fine.ghost[d] >= nested.MIN_GHOST
    # composite cells: each patch replaces the parent cells it covers by 2^n times as many
    total = nst.grids[-1].size
    for l in range(nst.levels - 1):
        covered = int(np.prod(nst.extents[l]))
        total += covered * (2 ** ndim - 1)
    assert nst.cells() == total
    with pytest.raises(ValueError):
        nested.nest(Grid.periodic_box(16, ndim), [((1,) * ndim, (8,) * ndim)])   # too close to the edge


@pytest.mark.parametrize("ndim", [2, 3])
def test_scalar_ghosts_are_exact_for_quadratics(ndim):
    nst = _three_level(16, ndim)
    phi = [jnp.asarray(_quadratic(nst.centres(l))) for l in range(nst.levels)]
    hollow = [jnp.where(jnp.asarray(g.cell_mask()), p, 0.0) for g, p in zip(nst.grids, phi)]
    filled = nested.fill_scalar(nst, hollow)
    for l, stencil in enumerate(nested.scalar_stencils(nst)):
        mask = stencil["mask"]
        assert mask.sum() == 2 * sum(np.prod([nst.grids[l].cells[e] for e in range(ndim) if e != d])
                                     for d in range(ndim))
        err = np.max(np.abs(np.asarray(filled[l])[mask] - np.asarray(phi[l])[mask]))
        assert err < 1e-12, (l, err)


@pytest.mark.parametrize("ndim", [2, 3])
def test_velocity_ghosts_are_exact_for_quadratics(ndim):
    nst = _three_level(16, ndim)
    u = [tuple(jnp.asarray(_quadratic(nst.faces(l, c)) * (1.0 + 0.5 * c)) for c in range(ndim))
         for l in range(nst.levels)]
    hollow = [tuple(jnp.where(jnp.asarray(nested.carried_faces(nst, l, c)), u[l][c], 0.0)
                    for c in range(ndim)) for l in range(nst.levels)]
    filled = nested.fill_velocity(nst, hollow)
    for l in range(nst.levels - 1):
        for c, stencil in enumerate(nested.velocity_stencils(nst)[l]):
            mask = stencil["mask"]
            assert not np.any(mask & nested.carried_faces(nst, l, c))   # owned faces are never filled
            err = np.max(np.abs(np.asarray(filled[l][c])[mask] - np.asarray(u[l][c])[mask]))
            assert err < 1e-12, (l, c, err)


@pytest.mark.parametrize("ndim", [2, 3])
def test_average_down_is_exact_for_linear_fields(ndim):
    nst = _three_level(16, ndim)
    u = [tuple(jnp.asarray(_linear(nst.faces(l, c))) for c in range(ndim)) for l in range(nst.levels)]
    p = [jnp.asarray(_linear(nst.centres(l))) for l in range(nst.levels)]
    junk_u = [u[0]] + [tuple(jnp.where(jnp.asarray(nested.covered_faces(nst, l, c)), 9.0, a)
                             for c, a in enumerate(u[l])) for l in range(1, nst.levels)]
    junk_p = [p[0]] + [jnp.where(jnp.asarray(nested.covered_cells(nst, l)), 9.0, p[l])
                       for l in range(1, nst.levels)]
    av_u = nested.average_down(nst, junk_u)
    av_p = nested.average_down_cells(nst, junk_p)
    for l in range(1, nst.levels):
        np.testing.assert_allclose(np.asarray(av_p[l]), np.asarray(p[l]), rtol=0.0, atol=1e-13)
        for c in range(ndim):
            np.testing.assert_allclose(np.asarray(av_u[l][c]), np.asarray(u[l][c]), rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("ndim", [2, 3])
def test_composite_laplacian_is_conservative_and_exact_for_quadratics(ndim):
    """The volume-weighted sum of L phi vanishes; on a quadratic L phi is its Laplacian on every composite cell."""
    nst = _two_level(16, ndim)
    mu = nested.poisson_weights(nst)
    apply = nested.make_operator(nst, mu)
    dot = nested.make_dot(nst)
    rng = np.random.default_rng(0)
    phi = [jnp.asarray(rng.standard_normal(g.shape)) for g in nst.grids]
    ones = [jnp.ones(g.shape) for g in nst.grids]
    out = apply(phi)
    assert abs(float(dot(out, ones))) < 1e-11 * math.sqrt(float(dot(out, out)) * float(dot(ones, ones)))
    # a quadratic bump inside the patch region, constant far away, has an exact discrete Laplacian
    # on the patch and its neighbourhood (the 5-point stencil and the coarse-fine interpolation are
    # exact for quadratics); compare where the bump is quadratic
    centre = np.pi
    q = [jnp.asarray(sum((x - centre) ** 2 for x in nst.centres(l))) for l in range(nst.levels)]
    lap = apply(q)
    for l in range(nst.levels):
        x = nst.centres(l)
        inner = np.ones(nst.grids[l].shape, dtype=bool)
        for d in range(ndim):
            inner &= np.abs(x[d] - centre) < 2.0          # away from the periodic wrap of the bump
        mask = inner & nested.valid_cells(nst, l)
        err = np.max(np.abs(np.asarray(lap[l])[mask] - 2.0 * ndim))
        assert err < 1e-9, (l, err)


@pytest.mark.parametrize("ndim", [2, 3])
def test_only_the_constant_interface_gives_a_symmetric_operator(ndim):
    """``"constant"`` is the two-point scheme with D = -G^T (volume-weighted); the quadratic one is not symmetric.

    The symmetric scheme is rejected for its gradient: on the manufactured solution of the next
    test its max gradient error stays at 0.69 on n = 16, 32, 64 and the potential converges at
    first order (1.26, 0.92), against 1.96, 2.00 for the quadratic interpolation.
    """
    nst = _two_level(16, ndim)
    mu = nested.poisson_weights(nst)
    dot = nested.make_dot(nst)
    valid = [nested.valid_cells(nst, l) for l in range(nst.levels)]
    rng = np.random.default_rng(4)
    a = [jnp.where(v, jnp.asarray(rng.standard_normal(g.shape)), 0.0) for v, g in zip(valid, nst.grids)]
    b = [jnp.where(v, jnp.asarray(rng.standard_normal(g.shape)), 0.0) for v, g in zip(valid, nst.grids)]
    asym = {}
    for name in nested.INTERFACES:
        apply = nested.make_operator(nst, mu, stencils=nested.scalar_stencils(nst, name))
        ab, ba = float(dot(a, apply(b))), float(dot(apply(a), b))
        asym[name] = abs(ab - ba) / abs(ab)
    assert asym["constant"] < 1e-12, asym
    assert asym["quadratic"] > 1e-3 and asym["linear"] > 1e-3, asym


def _manufactured(x):
    return np.sin(x[0]) * np.cos(2.0 * x[1]) + 0.5 * np.cos(x[0] + x[1])


def _manufactured_gradient(x):
    return (np.cos(x[0]) * np.cos(2.0 * x[1]) - 0.5 * np.sin(x[0] + x[1]),
            -2.0 * np.sin(x[0]) * np.sin(2.0 * x[1]) - 0.5 * np.sin(x[0] + x[1]))


def _manufactured_laplacian(x):
    return -5.0 * np.sin(x[0]) * np.cos(2.0 * x[1]) - np.cos(x[0] + x[1])


def _solve(nst, rhs, tol, method="fgmres"):
    """The composite solve with the weights traced (built inside jit), and the composite gradient."""
    def run(rhs, mu):
        comp = nested.CompositeProjection(nst, mu, tol=tol, maxiter=60, method=method)
        phi, k, rel = comp.solve(rhs)
        return phi, k, rel, comp.flux(phi)

    return jax.jit(run)(rhs, nested.poisson_weights(nst))


@pytest.mark.parametrize("method", nested.SOLVERS)
def test_composite_poisson_is_second_order_across_the_interface_with_h_independent_iterations(method):
    """Manufactured periodic solution; the patch covers the middle of the box, so the CFI cuts through it.

    Measured on a CPU node (CPU, FGMRES): max errors 4.74e-2, 1.22e-2, 3.06e-3 on
    n = 16, 32, 64 (orders 1.96, 1.99), 6 iterations each.
    """
    errors, grad_errors, iters = [], [], []
    for n in (16, 32, 64):
        nst = _two_level(n, 2)
        valid = [nested.valid_cells(nst, l) for l in range(nst.levels)]
        rhs = [jnp.where(v, jnp.asarray(_manufactured_laplacian(nst.centres(l))), 0.0)
               for l, v in enumerate(valid)]
        mean = nested.composite_mean(nst, rhs)
        rhs = [jnp.where(v, r - mean, 0.0) for v, r in zip(valid, rhs)]
        phi, k, rel, flux = _solve(nst, rhs, 1e-11, method)
        assert float(rel) < 1e-11
        exact = [jnp.asarray(_manufactured(nst.centres(l))) for l in range(nst.levels)]
        shift = nested.composite_mean(nst, phi) - nested.composite_mean(nst, exact)
        worst, grad = 0.0, 0.0
        for l in range(nst.levels):
            e = np.abs(np.asarray(phi[l] - shift - exact[l]))[valid[l]]
            worst = max(worst, float(e.max()))
            for d in range(2):
                mask = nested.valid_faces(nst, l, d)
                g = _manufactured_gradient(nst.faces(l, d))[d]
                grad = max(grad, float(np.max(np.abs(np.asarray(flux[l][d]) - g)[mask])))
        errors.append(worst)
        grad_errors.append(grad)
        iters.append(int(k))
    orders = [math.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
    grad_orders = [math.log2(grad_errors[i] / grad_errors[i + 1]) for i in range(len(errors) - 1)]
    assert all(1.85 < o < 2.3 for o in orders), (errors, orders)
    assert all(1.8 < o < 2.3 for o in grad_orders), (grad_errors, grad_orders)
    assert max(iters) - min(iters) <= 2, iters


def _project(nst, u, tol):
    def run(u, mu):
        comp = nested.CompositeProjection(nst, mu, tol=tol, maxiter=60)
        return comp.project(u)

    return jax.jit(run)(u, nested.poisson_weights(nst))


@pytest.mark.parametrize("levels", [2, 3])
def test_composite_projection_is_divergence_free_and_idempotent(levels):
    nst = _two_level(32, 2) if levels == 2 else _three_level(32, 2)
    rng = np.random.default_rng(1)
    u = [tuple(jnp.asarray(rng.standard_normal(g.shape)) for _ in range(2)) for g in nst.grids]
    before = nested.divergence(nst, nested.average_down(nst, u))
    v, _, k, rel = _project(nst, u, 1e-12)
    after = nested.divergence(nst, v)
    dot = nested.make_dot(nst)
    assert float(rel) < 1e-12
    assert math.sqrt(float(dot(after, after))) < 1e-11 * math.sqrt(float(dot(before, before)))
    w, _, _, _ = _project(nst, v, 1e-12)
    for l in range(nst.levels):
        for c in range(2):
            mask = nested.valid_faces(nst, l, c)
            assert np.max(np.abs(np.asarray(w[l][c] - v[l][c])[mask])) < 1e-9


def test_one_level_step_matches_the_uniform_step():
    """With no patch the composite step is the periodic Heun step of fluidcraft.ref.stepper (to the solver tolerance)."""
    grid = Grid.periodic_box(32, 2)
    nst = nested.nest(grid, [])
    x, y = grid.faces(0)
    u0 = (jnp.asarray(np.sin(x) * np.cos(y)), jnp.asarray(-np.cos(grid.faces(1)[0]) * np.sin(grid.faces(1)[1])))
    u0 = (u0[0] + 0.3 * jnp.asarray(np.cos(2 * y)), u0[1])
    dt, nu = 0.02, 0.05
    ref = stepper.make_step(grid.h, nu, dt)(u0)
    step = nested.make_step(nst, nu, dt, tol=1e-13)

    def run(u, mu):
        out, _, _ = step(u, [jnp.zeros(grid.shape)], None, nested.CompositeProjection(nst, mu, tol=1e-13))
        return out

    out = jax.jit(run)([u0], nested.poisson_weights(nst))
    for c in range(2):
        np.testing.assert_allclose(np.asarray(out[0][c]), np.asarray(ref[c]), rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("ndim", [2, 3])
def test_subcycling_normal_faces_preserve_the_parent_flux_and_linear_fields(ndim):
    nst = _two_level(16, ndim)
    rng = np.random.default_rng(5)
    for c in range(ndim):
        stencil = nested._normal_stencil(nst, 0, c)
        parent = jnp.asarray(rng.standard_normal(nst.grids[1].shape))
        fine = nested._fill(stencil, jnp.zeros(nst.grids[0].shape), parent)
        # the mean of the fine CFI faces on each parent CFI face is the parent value
        means = nested.average_faces(nst, 0, tuple(fine if d == c else jnp.zeros(nst.grids[0].shape)
                                                   for d in range(ndim)),
                                     tuple(jnp.zeros(nst.grids[1].shape) for _ in range(ndim)))[c]
        lo, ext, g = nst.lowers[0], nst.extents[0], nst.grids[1].ghost
        for side in (0, 1):
            index = [slice(gg + a, gg + a + e) for gg, a, e in zip(g, lo, ext)]
            index[c] = g[c] + lo[c] + (0 if side == 0 else ext[c])
            np.testing.assert_allclose(np.asarray(means[tuple(index)]), np.asarray(parent[tuple(index)]),
                                       rtol=0.0, atol=1e-13)
        linear = jnp.asarray(_linear(nst.faces(1, c)))
        fine = nested._fill(stencil, jnp.zeros(nst.grids[0].shape), linear)
        exact = _linear(nst.faces(0, c))
        mask = stencil["mask"]
        assert np.max(np.abs(np.asarray(fine)[mask] - exact[mask])) < 1e-12


def test_subcycled_step_is_divergence_free_and_converges_to_the_same_dt_steps():
    """One subcycled step (2 dt on the coarse grid, two dt steps on the patch) against two same-dt steps.

    The two schemes treat the CFI differently (parent-owned against patch-owned normal faces), so
    after a step they differ at O(h^2) near the interface: 4.3e-3 on n = 16; the
    difference must shrink with h at the same CFL.
    """
    from fluidcraft.cases.flows import taylor_green_nested_2d

    nu, diffs = 0.01, []
    for n in (16, 32):
        nst = taylor_green_nested_2d.composite_grid(n)
        dt = 0.02 * 16 / n
        u0 = taylor_green_nested_2d._initial(nst, nu)
        sub = nested.make_subcycled_step(nst, nu, dt)
        same = nested.make_step(nst, nu, dt)

        def run(u, mu):
            v, _, _ = sub(u)
            comp = nested.CompositeProjection(nst, mu)
            w, phi, _ = same(u, [jnp.zeros(g.shape) for g in nst.grids], None, comp)
            w, _, _ = same(w, phi, None, comp)
            return v, w

        v, w = jax.jit(run)(u0, nested.poisson_weights(nst))
        div = nested.divergence(nst, v)
        assert max(float(np.max(np.abs(np.asarray(d)))) for d in div) < 1e-9
        diffs.append(max(float(np.max(np.abs(np.asarray(a - b))[nested.valid_faces(nst, l, c)]))
                         for l in range(nst.levels) for c, (a, b) in enumerate(zip(v[l], w[l]))))
    assert diffs[1] < diffs[0] / 3.0, diffs


def test_abc_flow_on_a_3d_patch_converges_at_second_order():
    """The same composite step in 3D: ABC flow with a patch over [n/4, 3n/4)^3, to t = 0.08.

    On a CPU: max errors 7.69e-3, 2.07e-3 (order 1.89), L2 8.95e-4, 2.24e-4 (2.00) on
    n = 16, 32. The uniform 16^3 grid has a max error of only 1.0e-4 here: for this Beltrami flow
    its truncation error is almost a discrete gradient that the projection removes; across the
    coarse-fine interface it is not, so the composite error is the ordinary O(h^2) one.
    """
    from fluidcraft.cases.common import exact_solutions

    nu, t_end = 0.05, 0.08
    errors, l2s = [], []
    for n in (16, 32):
        steps = 4 * n // 16
        nst = _two_level(n, 3)

        def exact(l, t):
            return tuple(exact_solutions._abc(*nst.faces(l, d), 1.0, 1.0, 1.0)[d] * math.exp(-nu * t) for d in range(3))

        u0 = nested.average_down(nst, [tuple(jnp.asarray(c) for c in exact(l, 0.0)) for l in range(nst.levels)])
        step = nested.make_step(nst, nu, t_end / steps)

        def run(u, mu):
            comp = nested.CompositeProjection(nst, mu)

            def body(carry, _):
                u, phi = carry
                u, phi, _ = step(u, phi, None, comp)
                return (u, phi), None

            phi = [jnp.zeros(g.shape) for g in nst.grids]
            return jax.lax.scan(body, (u, phi), None, length=steps)[0][0]

        u = jax.jit(run)(u0, nested.poisson_weights(nst))
        worst, sq, vol = 0.0, 0.0, 0.0
        for l in range(nst.levels):
            ex = exact(l, t_end)
            for d in range(3):
                mask = nested.valid_faces(nst, l, d)
                e = (np.asarray(u[l][d]) - ex[d])[mask]
                worst = max(worst, float(np.max(np.abs(e))))
                sq += float(np.sum(e * e)) * nst.grids[l].h ** 3
                vol += float(mask.sum()) * nst.grids[l].h ** 3
        errors.append(worst)
        l2s.append(math.sqrt(sq / vol))
    assert math.log2(errors[0] / errors[1]) > 1.75, errors
    assert math.log2(l2s[0] / l2s[1]) > 1.85, l2s


def test_taylor_green_on_a_patch_converges_at_second_order():
    """The drifting Taylor-Green vortex of B1N on three small composite grids."""
    from fluidcraft.cases.flows import taylor_green_nested_2d

    r = taylor_green_nested_2d.spatial_convergence((16, 32, 64), nu=0.01, t_end=0.5, cfl=0.25, timed=False)
    assert r["convection"] == "quick"                      # the default scheme: the one in use on nested grids
    for key in ("l2_u", "linf_u", "l2_p"):
        assert 1.8 <= r["orders"][key][-1] <= 2.3, (key, r["orders"])
    # the finest-grid velocity error of the default, locked with a margin of about 20 %: an earlier run
    # (score/quick_B1N_default.json, spatial.grids[2].l2_u) has 1.264e-04; the central scheme 3.941e-04
    assert r["grids"][-1]["l2_u"] < 1.5e-04, r["grids"][-1]


def test_taylor_green_on_a_patch_with_the_central_scheme_by_name():
    """The same grids with ``central`` named: second order inside the window written for the central step, and a
    larger error than the default on every grid (the default is the more accurate scheme on this nested flow)."""
    from fluidcraft.cases.flows import taylor_green_nested_2d

    default = taylor_green_nested_2d.spatial_convergence((16, 32), nu=0.01, t_end=0.5, cfl=0.25, timed=False)
    central = taylor_green_nested_2d.spatial_convergence((16, 32), nu=0.01, t_end=0.5, cfl=0.25, timed=False, convection="central")
    assert central["convection"] == "central"
    assert 1.9 <= central["orders"]["l2_u"][-1] <= 2.1, central["orders"]
    rows = taylor_green_nested_2d.central_rows(default, central)
    assert all(row["l2_u"] < 1.0 for row in rows["default_over_central"]), rows["default_over_central"]
