"""A fluid made of several regions that are not connected.

* ``live_regions`` labels the connected regions of the live cells (against a plain flood fill), through periodic
  wraps and not through closed faces between two live cells;
* every region's constant is a null vector of the weighted operator, and ``region_projection`` removes exactly
  those;
* the per-region outflow correction closes the flux of every region, where the single correction only closes the
  total;
* with one region, ``regions`` changes nothing, bit for bit;
* the bounded step on parallel channels (``tests.checks.disconnected_regions``): the right-hand side of every projection sums to zero
  over every region, the solves converge, and every channel carries the flow of the single channel.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.flows import plane_poiseuille
from tests.checks import disconnected_regions
from fluidcraft.ref import boundary as bd
from fluidcraft.ref import ops
from fluidcraft.ref.poisson import (dead_cells, live_regions, make_preconditioner, region_projection, region_sums,
                                solve_weighted, weighted_operator)


def _flood(mu):
    """Labels by a plain flood fill over the open faces (the definition, cell by cell)."""
    mu = [np.asarray(m) for m in mu]
    shape = mu[0].shape
    n = len(shape)
    live = np.zeros(shape, dtype=bool)
    for d, m in enumerate(mu):
        live |= (m != 0.0) | (np.roll(m, -1, axis=d) != 0.0)
    labels = np.zeros(shape, dtype=np.int32)
    count = 0
    for start in np.ndindex(*shape):
        if not live[start] or labels[start]:
            continue
        count += 1
        labels[start] = count
        stack = [start]
        while stack:
            i = stack.pop()
            for d in range(n):
                lo = tuple((i[e] - 1) % shape[e] if e == d else i[e] for e in range(n))
                hi = tuple((i[e] + 1) % shape[e] if e == d else i[e] for e in range(n))
                if mu[d][i] != 0.0 and not labels[lo]:        # the face between i - e_d and i
                    labels[lo] = count
                    stack.append(lo)
                if mu[d][hi] != 0.0 and not labels[hi]:       # the face between i and i + e_d
                    labels[hi] = count
                    stack.append(hi)
    return labels, count


def _random_weights(shape, seed, closed=0.35):
    rng = np.random.default_rng(seed)
    return tuple(np.where(rng.random(shape) < closed, 0.0, rng.random(shape) + 0.1) for _ in shape)


@pytest.mark.parametrize("shape,seed", [((12, 10), 1), ((9, 14), 2), ((6, 7, 5), 3), ((8, 4, 6), 4)])
def test_live_regions_is_the_flood_fill(shape, seed):
    # enough faces closed for many regions: single cells, bent regions, regions joined only through the periodic wrap
    for closed in ((0.5, 0.65) if len(shape) == 2 else (0.75, 0.85)):
        mu = _random_weights(shape, seed, closed)
        labels, count = live_regions(mu)
        ref, ref_count = _flood(mu)
        assert count == ref_count and count > 1
        np.testing.assert_array_equal(labels, ref)       # the same numbering: by the first cell in row-major order
        assert labels.dtype == np.int32
        np.testing.assert_array_equal(labels == 0, np.asarray(dead_cells(tuple(jnp.asarray(m) for m in mu))))


def test_a_closed_face_between_two_live_cells_separates_them():
    # two rows of live cells side by side with every face between them closed (a wall thinner than a cell)
    shape = (8, 6)
    mu0 = np.zeros(shape)
    mu1 = np.zeros(shape)
    mu0[2:7, 2] = 1.0      # faces along axis 0 inside column 2: cells 1..6 of column 2
    mu0[2:7, 3] = 1.0      # and inside column 3; the faces between the columns (mu1[:, 3]) stay closed
    labels, count = live_regions((mu0, mu1))
    assert count == 2
    assert set(np.unique(labels[1:7, 2])) == {1} and set(np.unique(labels[1:7, 3])) == {2}
    mu1[4, 3] = 0.5        # one open face joins them
    assert live_regions((mu0, mu1))[1] == 1


def test_a_long_bent_region_is_one_region():
    # a serpentine: the label has to travel against the row-major order on every second leg
    shape = (24, 24)
    mu0 = np.zeros(shape)
    mu1 = np.zeros(shape)
    path = []
    for row in range(1, 22, 2):
        cols = range(1, 22) if (row // 2) % 2 == 0 else range(21, 0, -1)
        path += [(row, c) for c in cols]
        if row + 2 < 22:
            path.append((row + 1, path[-1][1]))
    for a, b in zip(path[:-1], path[1:]):
        if a[0] == b[0]:
            mu1[a[0], max(a[1], b[1])] = 1.0
        else:
            mu0[max(a[0], b[0]), a[1]] = 1.0
    labels, count = live_regions((mu0, mu1))
    assert count == 1 and int((labels == 1).sum()) == len(path)


def test_region_constants_are_null_vectors_and_the_projection_removes_them():
    cfg = disconnected_regions.configure(3, nx=32)
    grid, imm = cfg["grid"], cfg["imm"]
    mu = bd.poisson_weights(imm, grid)
    labels, count = bd.regions_of(imm, grid)
    assert count == 3
    apply = weighted_operator(mu, grid.h)
    for k in range(1, count + 1):
        assert float(jnp.max(jnp.abs(apply(jnp.asarray(labels == k, dtype=jnp.float64))))) == 0.0
    project = region_projection(labels, count)
    rng = np.random.default_rng(0)
    v = jnp.asarray(rng.standard_normal(grid.shape))
    w = project(v)
    sums = np.asarray(region_sums(w, jnp.asarray(labels), count))
    assert np.max(np.abs(sums)) < 1e-11
    np.testing.assert_array_equal(np.asarray(w)[labels == 0], np.asarray(v)[labels == 0])
    np.testing.assert_allclose(np.asarray(project(w)), np.asarray(w), rtol=0, atol=1e-14)


def _region_flux(u, grid, labels, count):
    """Per region: the net flux out through the domain sides next to its cells."""
    area = grid.h ** (grid.ndim - 1)
    out = np.zeros(count)
    for d, s, mask in bd.boundary_faces(grid):
        inner = labels if s == 0 else np.roll(labels, 1, axis=d)
        for k in range(count):
            out[k] += (1.0 if s else -1.0) * area * float(np.sum(np.asarray(u[d])[mask & (inner == k + 1)]))
    return out


@pytest.mark.parametrize("weighted", [False, True])
def test_region_correction_closes_every_region(weighted):
    cfg = disconnected_regions.configure(4, nx=32)
    grid, imm = cfg["grid"], cfg["imm"]
    regions = bd.regions_of(imm, grid)
    labels, count = regions
    live = jnp.asarray(labels > 0)
    _, correct = bd.make_outflow(grid, cfg["bc"])
    rng = np.random.default_rng(7)
    u = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    weight = imm.mu0 if weighted else None
    one = correct(u, live, weight)                       # the single correction: only the total closes
    flux_one = _region_flux(one, grid, labels, count)
    assert abs(flux_one.sum()) < 1e-12 and np.max(np.abs(flux_one)) > 1e-3
    each = correct(u, live, weight, regions=regions)
    assert np.max(np.abs(_region_flux(each, grid, labels, count))) < 1e-12
    # only outflow faces next to live cells moved
    moved = [np.asarray(a) != np.asarray(b) for a, b in zip(each, u)]
    g, n = grid.ghost[0], grid.cells[0]
    assert not moved[1].any() and not np.delete(moved[0], g + n, axis=0).any()
    assert not moved[0][g + n][labels[g + n - 1] == 0].any()
    if weighted:   # the shift of a face is in proportion to its weight
        k = 1
        faces = labels[g + n - 1] == k
        shift = (np.asarray(u[0]) - np.asarray(each[0]))[g + n][faces]
        w = np.asarray(imm.mu0[0])[g + n][faces]
        np.testing.assert_allclose(shift / w, shift[np.argmax(w)] / w.max(), rtol=1e-12)


def test_region_correction_with_two_outflow_sides_and_a_region_without_one():
    from fluidcraft.ref.grid import Grid

    grid = Grid.bounded((16, 12), 0.1)
    bc = ((bd.Side("inflow", lambda p: (np.ones_like(p[1]), np.zeros_like(p[1]))), bd.Side("outflow", speed=1.0)),
          (bd.Side("wall"), bd.Side("outflow", speed=1.0)))
    labels = np.zeros(grid.shape, dtype=np.int32)
    labels[1:9, 1:13] = 1          # the left half: the inflow side and the upper outflow side
    labels[10:17, 1:13] = 3        # the right half: both outflow sides
    labels[9, 1:3] = 2             # a strip at the lower wall only: no outflow face
    labels[9, 6:9] = 4             # a pocket at no side
    regions = (labels, 4)
    live = jnp.asarray(labels > 0)
    _, correct = bd.make_outflow(grid, bc)
    rng = np.random.default_rng(13)
    u = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    before = _region_flux(u, grid, labels, 4)
    fixed = correct(u, live, None, regions=regions)
    after = _region_flux(fixed, grid, labels, 4)
    assert abs(after[0]) < 1e-12 and abs(after[2]) < 1e-12
    assert after[1] == before[1] != 0.0 and after[3] == before[3] == 0.0
    # region 3 has outflow faces on two sides: every one of them moved by the same amount (no weights)
    du = np.asarray(u[0]) - np.asarray(fixed[0])
    dv = np.asarray(u[1]) - np.asarray(fixed[1])
    shift = du[17, 1:13]
    np.testing.assert_allclose(shift, shift[0], rtol=1e-12)
    np.testing.assert_allclose(dv[10:17, 13], shift[0], rtol=1e-12)
    # nothing else moved: the faces over the strip, the pocket and the dead column are as they were
    assert not du[:17].any() and not dv[9].any() and not dv[:, :13].any()


def test_one_region_is_untouched_by_the_option():
    # MC0's duct: one region. regions=(labels, 1) takes the old arithmetic, bit for bit
    cfg = plane_poiseuille.configure(8)
    imm = plane_poiseuille.immersion(cfg)
    grid = cfg["grid"]
    regions = bd.regions_of(imm, grid)
    assert regions[1] == 1
    mu = bd.poisson_weights(imm, grid)
    live = jnp.logical_not(dead_cells(mu))
    _, correct = bd.make_outflow(grid, cfg["bc"])
    rng = np.random.default_rng(11)
    u = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    for a, b in zip(correct(u, live, imm.mu0), correct(u, live, imm.mu0, regions=regions)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    rhs = jnp.where(live, ops.divergence(correct(u, live, imm.mu0), grid.h), 0.0)
    pre = make_preconditioner(mu, grid.h, "mg", grid.periodic)
    a = solve_weighted(rhs, mu, grid.h, precond=pre, periodic=grid.periodic, compatible=True)
    b = solve_weighted(rhs, mu, grid.h, precond=pre, periodic=grid.periodic, compatible=True, regions=regions)
    np.testing.assert_array_equal(np.asarray(a[0]), np.asarray(b[0]))
    assert int(a[1]) == int(b[1])
    kw = dict(tol=1e-10, maxiter=200, outflow="weighted", prescribed="kept")
    step_a = jax.jit(bd.make_bounded_immersed_step(grid, cfg["nu"], cfg["dt"], cfg["bc"], **kw))
    step_b = jax.jit(bd.make_bounded_immersed_step(grid, cfg["nu"], cfg["dt"], cfg["bc"], regions=regions, **kw))
    u0 = bd.make_fill(grid, cfg["bc"])(tuple(jnp.zeros(grid.shape) for _ in range(2)))
    ua, pa, _ = step_a(u0, jnp.zeros(grid.shape), imm)
    ub, pb, _ = step_b(u0, jnp.zeros(grid.shape), imm)
    for x, y in zip(ua + (pa,), ub + (pb,)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_modes_without_a_region_correction_refuse_several_regions():
    cfg = disconnected_regions.configure(2, nx=32)
    regions = bd.regions_of(cfg["imm"], cfg["grid"])
    for mode in ("all", "balance"):
        with pytest.raises(NotImplementedError):
            bd.make_bounded_immersed_step(cfg["grid"], cfg["nu"], cfg["dt"], cfg["bc"], outflow=mode, regions=regions)


def test_parallel_channels_in_one_solve():
    # MR-1 in miniature: 3 channels of 64 cells, 12 steps at the compute tolerance
    one = disconnected_regions.run(1, nx=64, steps=12, tol=1e-6)
    three = disconnected_regions.run(3, nx=64, steps=12, tol=1e-6)
    assert three["regions"] == 3 and one["regions"] == 1
    assert three["converged"] and one["converged"]
    assert three["region_rhs_max"] < 1e-12                 # every projection compatible region by region
    # every channel against the single channel of the same grid: the pressure drop and the velocity
    diff = disconnected_regions.against_single(three, one)
    assert diff["dp"] < 1e-4 and diff["velocity"] < 1e-4


def test_the_single_correction_leaves_the_regions_unbalanced():
    # the cause: with one correction for all regions the right-hand side's sum over a region is not zero
    r = disconnected_regions.run(3, nx=64, steps=12, tol=1e-6, per_region=False)
    assert r["region_rhs_max"] > 1e-13
