"""The zeroth-order mode of the CUDA solver (``cuda/poisson3d`` with ``shift = 1``).

The CPU tests check the hierarchy built for the device against ``helmholtz.make_vcycle``; the GPU
tests (skipped without ``_fluidcraft_poisson3d`` and a GPU) solve small systems of the temperature equation
against ``helmholtz.make_solver``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.checks import helmholtz3d_lockstep
from fluidcraft.cuda import helmholtz3d, poisson3d  # noqa: E402
from fluidcraft.ref import helmholtz  # noqa: E402
from fluidcraft.ref.grid import Grid  # noqa: E402

gpu = pytest.mark.skipif(not poisson3d.available(), reason="_fluidcraft_poisson3d is not built or there is no GPU")


def test_hierarchy_has_the_reference_levels_and_lumped_term():
    grid, syss = helmholtz3d_lockstep.systems("c3", 32, 667.0)
    _, mu, shift, live, _, _ = syss[1]
    mu, shift, live = helmholtz3d.prepare_system(mu, shift, live, grid.h)
    hier = helmholtz3d.hierarchy3d_helmholtz(mu, shift, live, grid.h)
    ref = helmholtz.make_vcycle(tuple(jnp.asarray(m) for m in mu), jnp.asarray(shift), jnp.asarray(live), grid.h,
                                periodic=grid.periodic)
    assert [tuple(s) for s in hier["shapes"]] == [tuple(s) for s in ref.shapes]
    for lev in hier["coarse"][1:]:
        # the centre carries the lumped term; the diagonal is centre + R s where it is positive
        centre = lev["win"][poisson3d.CENTRE]
        assert np.array_equal(np.where(lev["live"] > 0, centre, 1.0), lev["diag"])
        assert np.all(lev["cell"] >= 0.0)
    assert np.all(hier["null"] == 0.0)


def test_prepared_system_drops_rows_like_make_solver():
    grid, syss = helmholtz3d_lockstep.systems("iso", 32)
    _, mu, shift, live, _, _ = syss[0]
    pmu, pshift, plive = helmholtz3d.prepare_system(mu, shift, live, grid.h)
    solve = helmholtz.make_solver(mu, shift, live, grid.h, periodic=grid.periodic)
    assert np.array_equal(plive, np.asarray(solve.live))
    assert np.array_equal(helmholtz.diagonal(tuple(jnp.asarray(m) for m in pmu), jnp.asarray(pshift),
                                             jnp.asarray(plive), grid.h), solve.diag)


@gpu
@pytest.mark.parametrize("case,ratio", [("c3", 667.0), ("c3", 9.0), ("iso", 1.0), ("plain", 1.0)])
def test_device_solve_against_make_solver(case, ratio):
    grid, syss = helmholtz3d_lockstep.systems(case, 32, ratio)
    for kind, mu, shift, live, rhs, x0 in syss:
        row = helmholtz3d_lockstep.compare(grid, kind, mu, shift, live, rhs, x0)
        assert row["passed"], row


def _bounded_system(periodic, seed=7):
    """Variable weights, a positive zeroth-order term and random data on a 32^3 grid whose bounded
    directions have one dead ghost layer per side (``Config::periodic``)."""
    ghost = tuple(0 if p else 1 for p in periodic)
    grid = Grid.bounded(tuple(32 - 2 * g for g in ghost), 1.0 / 32, periodic=periodic, ghost=ghost)
    rng = np.random.default_rng(seed)
    index = np.indices(grid.shape)
    live = np.ones(grid.shape, dtype=bool)
    for d, g in enumerate(ghost):
        if g:
            live &= (index[d] >= g) & (index[d] < grid.shape[d] - g)
    mu = tuple(1.0 + 9.0 * rng.random(grid.shape) for _ in range(3))
    shift = 20.0 * (0.5 + rng.random(grid.shape))
    rhs = rng.standard_normal(grid.shape)
    return grid, mu, shift, live, rhs, np.zeros(grid.shape)


def test_bounded_direction_needs_dead_end_layers():
    grid, mu, shift, live, _, _ = _bounded_system((True, False, True))
    helmholtz3d.check_bounded(live, grid.periodic)
    with pytest.raises(ValueError):
        helmholtz3d.check_bounded(np.ones(grid.shape, dtype=bool), grid.periodic)


@gpu
@pytest.mark.parametrize("periodic", [(True, False, False), (False, True, True)])
def test_device_solve_with_bounded_directions(periodic):
    """``Config::periodic``: the B = 2 transfers between coarse levels against ``make_solver`` with the same flags."""
    grid, mu, shift, live, rhs, x0 = _bounded_system(periodic)
    row = helmholtz3d_lockstep.compare(grid, "bounded", mu, shift, live, rhs, x0)
    assert row["passed"], row


@gpu
def test_reciprocal_cycle_against_division():
    """``Config::recip``: the float64 V-cycle with stored reciprocals stays within 1e-12 of the division and
    one iteration of it; both paths repeat bit for bit."""
    out = helmholtz3d_lockstep.run_hc0r(log=lambda s: None, quick=True)
    for row in out["rows"]:
        assert row["cycles"]["f64"]["passed"], row
        assert row["cycles"]["f32"]["repeat_bitwise"], row


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_tile_store_gives_every_cell_its_own_numbers(dtype):
    """The blocks marked uniform hold exactly ``uni`` (diag its centre, live 1); the rest are stored in slot order."""
    grid, syss = helmholtz3d_lockstep.systems("c3", 64, 667.0)
    _, mu, shift, live, _, _ = syss[1]
    mu, shift, live = helmholtz3d.prepare_system(mu, shift, live, grid.h)
    hier = helmholtz3d.hierarchy3d_helmholtz(mu, shift, live, grid.h)
    lev = hier["coarse"][1]
    dt = np.dtype(dtype)
    st = helmholtz3d.tile_store(lev["win"], lev["diag"], lev["live"], dt)
    assert st is not None and 0 < st["slots"] < st["tslot"].size
    shape = lev["shape"]
    w = np.asarray(lev["win"]).astype(dt).reshape((poisson3d.STENCIL,) + tuple(shape))
    dg, lv = np.asarray(lev["diag"]).astype(dt), np.asarray(lev["live"]).astype(dt)
    t0, t1, t2 = helmholtz3d.TILE
    nt1, nt2 = shape[1] // t1, shape[2] // t2
    for i0, i1, i2 in [(0, 0, 0), (5, 9, 13), (shape[0] - 1, shape[1] - 1, shape[2] - 1), (13, 17, 3),
                       (shape[0] // 2, shape[1] // 2, shape[2] // 2)]:
        t = ((i0 // t0) * nt1 + i1 // t1) * nt2 + i2 // t2
        s = st["tslot"][t]
        if s < 0:
            got = (st["uni"], st["uni"][poisson3d.STENCIL // 2], dt.type(1))
        else:
            loc = s * helmholtz3d.BLOCK + ((i0 % t0) * t1 + i1 % t1) * t2 + i2 % t2
            got = (st["coef"][:, loc], st["diag"][loc], st["live"][loc])
        assert np.array_equal(got[0], w[:, i0, i1, i2]) and got[1] == dg[i0, i1, i2] and got[2] == lv[i0, i1, i2]
    # every cell of every uniform tile, all at once
    full = np.ones(shape, dtype=bool)
    for o in range(poisson3d.STENCIL):
        full &= w[o] == st["uni"][o]
    full &= (dg == st["uni"][poisson3d.STENCIL // 2]) & (lv == 1)
    tiles = full.reshape(shape[0] // t0, t0, nt1, t1, nt2, t2).all(axis=(1, 3, 5)).ravel()
    assert np.array_equal(tiles, st["tslot"] < 0)
