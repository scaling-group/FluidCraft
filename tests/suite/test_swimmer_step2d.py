"""Track P's fast paths against the originals: same bits where claimed, solver tolerance otherwise."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.flows import schaefer_turek_2d
from fluidcraft.cases.bodies import eel_uniform_2d
from fluidcraft.ref import swimmer_step2d, swimmer2d
from fluidcraft.ref.bdim import band_window, windowed_slots
from fluidcraft.ref.swimmer_step2d import Options
from fluidcraft.ref import bdim, swimmer2d, multigrid, ops
from fluidcraft.ref.free_body import DeformingBody, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import (dead_cells, solve_weighted, solve_weighted_batched,
                                solve_weighted_stack)


def _eel_setup(h=0.04, box=(2.56, 1.28)):
    grid = Grid((int(round(box[0] / h)), int(round(box[1] / h))), h)
    sw = eel_uniform_2d.eel(h, "type10")
    measure = swimmer2d.make_measure(grid, sw, eps=h)
    dbody = DeformingBody(measure, 1.0, (0.0, 0.0, 0.0), sigma=True, weak_link=eel_uniform_2d.WEAK_LINK)
    zeros = jnp.zeros(grid.shape)
    state = ((zeros, zeros), zeros, (jnp.asarray(box[0] - 0.8), jnp.asarray(0.5 * box[1])),
             jnp.zeros(3), jnp.zeros(3), jnp.asarray(0.0), jnp.asarray(0.0))
    return grid, dbody, state


def _march(step, state, n):
    return jax.jit(lambda st: jax.lax.scan(lambda c, _: (step(c)[0], None), st, None, length=n)[0])(state)


def _leaves_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def test_deforming_replica_gives_the_original_bits():
    grid, dbody, state = _eel_setup()
    dt = 0.01
    original = make_coupled_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=True)
    replica = swimmer_step2d.make_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=True)
    a = _march(original, state, 3)
    b = _march(replica, state, 3)
    assert _leaves_equal(a, b)


def test_window_geometry_matches_the_embedded_measure():
    grid, dbody, state = _eel_setup()
    sw = eel_uniform_2d.eel(grid.h, "type10")
    wm = swimmer2d.make_window_measure(grid, sw, eps=grid.h)
    xc, alpha, t = state[2], jnp.asarray(0.3), jnp.asarray(0.7)
    full = jax.jit(dbody.measure)(xc, alpha, t)
    win = jax.jit(wm)(xc, alpha, t)
    for a, b in zip(full.dist, win.dist):
        assert np.array_equal(np.asarray(swimmer2d.take(a, win.start, wm.window)), np.asarray(b))
        back = swimmer2d.embed(grid.shape, b, win.start, swimmer2d.FAR)
        assert np.array_equal(np.asarray(back), np.asarray(a))
    for a, b in zip(full.velocity, win.velocity):
        assert np.array_equal(np.asarray(swimmer2d.embed(grid.shape, b, win.start, 0.0)), np.asarray(a))
    assert np.array_equal(np.asarray(swimmer2d.embed(grid.shape, win.dist_c, win.start, swimmer2d.FAR)),
                          np.asarray(full.dist_c))
    # this window crosses the periodic boundary: the gathers wrap
    assert int(win.start[0]) + wm.window[0] > grid.shape[0]


def test_window_option_stays_at_round_off():
    grid, dbody, state = _eel_setup()
    dt = 0.01
    sw = eel_uniform_2d.eel(grid.h, "type10")
    wm = swimmer2d.make_window_measure(grid, sw, eps=grid.h)
    original = make_coupled_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=True)
    fast = swimmer_step2d.make_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=True,
                               options=Options(window=True), window_measure=wm)
    a = _march(original, state, 3)
    b = _march(fast, state, 3)
    for x, y in zip(a[0], b[0]):
        assert float(jnp.max(jnp.abs(x - y))) <= 1e-11 * float(jnp.max(jnp.abs(x)))
    assert float(jnp.max(jnp.abs(a[3] - b[3]))) <= 1e-11 * float(jnp.max(jnp.abs(a[3])))


def _stage_problem(n=64, seed=3):
    """A periodic BDIM problem with four compatible right-hand sides."""
    grid = Grid((n, n), 2.0 * np.pi / n)

    def disk(points):
        x, y = points[0] - np.pi, points[1] - np.pi
        r = np.hypot(x, y)
        rs = np.where(r > 0.0, r, 1.0)
        return r - 1.1, (x / rs, y / rs)

    imm = bdim.measure(grid, disk, lambda p: tuple(np.zeros_like(p[0]) for _ in p))
    mu = imm.mu0
    live = jnp.logical_not(dead_cells(mu))
    rng = np.random.default_rng(seed)
    cols = []
    for _ in range(4):
        f = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
        r = jnp.where(live, ops.divergence(bdim.mix(f, imm, grid.h), grid.h), 0.0)
        ind = live.astype(r.dtype)
        cols.append(r - ind * ops.fixed_sum(r) / ops.fixed_sum(ind))
    return grid, mu, jnp.stack(cols)


def test_stacked_vcycle_matches_vmapped_vcycle():
    grid, mu, rhs = _stage_problem()
    ref = jax.jit(lambda m, g: jax.vmap(multigrid.make_vcycle(m, grid.h))(g))(mu, rhs)
    got = jax.jit(lambda m, g: multigrid.make_vcycle_stack(m, grid.h)(g))(mu, jnp.moveaxis(rhs, 0, -1))
    got = jnp.moveaxis(got, -1, 0)
    scale = float(jnp.max(jnp.abs(ref)))
    assert float(jnp.max(jnp.abs(got - ref))) <= 1e-13 * scale


def test_stacked_cg_matches_vmapped_cg():
    grid, mu, rhs = _stage_problem()
    x_ref, it_ref, res_ref = jax.jit(lambda r, m: solve_weighted_batched(r, m, grid.h, layout="vmap"))(
        rhs, mu)
    x, it, res = jax.jit(lambda r, m: solve_weighted_stack(r, m, grid.h))(jnp.moveaxis(rhs, 0, -1), mu)
    x = jnp.moveaxis(x, -1, 0)
    assert np.all(np.abs(np.asarray(it) - np.asarray(it_ref)) <= 1)
    assert float(jnp.max(res)) <= 1e-10
    scale = float(jnp.max(jnp.abs(x_ref)))
    assert float(jnp.max(jnp.abs(x - x_ref))) <= 1e-9 * scale


@pytest.mark.parametrize("flexible", [False, True])
def test_single_precision_vcycle_converges_in_double_precision_cg(flexible):
    grid, mu, rhs = _stage_problem()
    pre = lambda m: multigrid.make_vcycle_stack(m, grid.h, dtype=jnp.float32)
    x, it, res = jax.jit(lambda r, m: solve_weighted_stack(r, m, grid.h, precond=pre(m),
                                                           flexible=flexible))(
        jnp.moveaxis(rhs, 0, -1), mu)
    _, it_ref, _ = jax.jit(lambda r, m: solve_weighted_batched(r, m, grid.h, layout="vmap"))(rhs, mu)
    assert float(jnp.max(res)) <= 1e-10
    assert int(jnp.max(it)) <= int(jnp.max(it_ref)) + 3, (np.asarray(it), np.asarray(it_ref))
    single = multigrid.make_vcycle_single(mu, grid.h)
    assert single.flexible
    x1, it1, res1 = jax.jit(lambda r, m: solve_weighted(r, m, grid.h, precond=single))(rhs[0], mu)
    assert float(res1) <= 1e-10


@pytest.mark.parametrize("label", ["stack", "warm", "stack+f32+pr+warm+wp"])
def test_fast_options_stay_within_the_solver_tolerance(label):
    opts = {"stack": Options(solver="stack"), "warm": Options(warm=True),
            "stack+f32+pr+warm+wp": Options(solver="stack", precision="float32", flexible=True,
                                            warm=True, warm_pressure=True)}[label]
    grid, dbody, state = _eel_setup()
    dt = 0.01
    original = make_coupled_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=True)
    fast = swimmer_step2d.make_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=True, options=opts)
    st = tuple(state) + ((fast.initial_extra(),) if (opts.warm or opts.warm_pressure) else ())
    a = _march(original, state, 4)
    b = _march(fast, st, 4)
    for x, y in zip(a[0], b[0]):
        scale = float(jnp.max(jnp.abs(x)))
        assert float(jnp.max(jnp.abs(x - y))) <= 1e-7 * scale
    assert float(jnp.max(jnp.abs(a[3] - b[3]))) <= 1e-7 * float(jnp.max(jnp.abs(a[3])))


@pytest.mark.parametrize("switch", ["c1", "c0"])
def test_windowed_band_gives_the_original_bits(switch):
    """Both slots on a random field: the window changes nothing (the whole step is checked by S2)."""
    grid = schaefer_turek_2d.make_grid(0)
    h = grid.h
    eps = schaefer_turek_2d.EPS_CELLS * h
    imm = bdim.measure(grid, schaefer_turek_2d.cylinder_sdf, schaefer_turek_2d.at_rest, schaefer_turek_2d.EPS_CELLS)
    window = band_window(imm, h, eps, switch)
    assert window is not None
    assert all((s.stop - s.start) < n for s, n in zip(window, grid.shape))
    rng = np.random.default_rng(7)
    f = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    full = bdim.history_free(eps, switch)
    win = windowed_slots(imm, h, eps, switch)
    for key in ("immerse", "closure"):
        a = jax.jit(lambda f, imm, op=full[key]: op(f, imm, h))(f, imm)
        b = jax.jit(lambda f, imm, op=win[key]: op(f, imm, h))(f, imm)
        assert _leaves_equal(a, b), key
        changed = [np.asarray(x) != np.asarray(y) for x, y in zip(a, f)]
        assert any(c.any() for c in changed)          # the band is really rebuilt


@pytest.mark.parametrize("shape,axis", [((1000,), None), ((37, 53), None), ((2048, 768), None),
                                        ((5, 1531, 4), 1), ((1531, 4), 0), ((24, 24, 4), 1)])
def test_grouped_fixed_sum_has_the_same_bits_on_materialized_inputs(shape, axis):
    """Same tree, same bits; a product fused into the sum may contract differently (last bits)."""
    from fluidcraft.ref import grouped_sum

    rng = np.random.default_rng(11)
    a = jnp.asarray(rng.standard_normal(shape))
    b = jnp.asarray(rng.standard_normal(shape))
    for group in (1, 3, 5, 8):
        for x in (a, a * b):
            want = jax.jit(lambda x: ops.fixed_sum(x, axis))(x)
            got = jax.jit(lambda x, g=group: grouped_sum.fixed_sum(x, axis, g))(x)
            assert np.array_equal(np.asarray(got), np.asarray(want)), (shape, axis, group)
        want = jax.jit(lambda a, b: ops.fixed_sum(a * b, axis))(a, b)
        got = jax.jit(lambda a, b, g=group: grouped_sum.fixed_sum(a * b, axis, g))(a, b)
        scale = float(jnp.sum(jnp.abs(a * b)))
        assert float(jnp.max(jnp.abs(got - want))) <= 1e-15 * scale, (shape, axis, group)


def test_windowed_galerkin_levels_match_the_full_build():

    grid, dbody, state = _eel_setup(h=0.02, box=(3.84, 2.56))
    sw = eel_uniform_2d.eel(grid.h, "type10")
    wm = swimmer2d.make_window_measure(grid, sw, eps=grid.h)
    uniform = multigrid.uniform_levels(grid.shape, grid.h)
    for xc in ((jnp.asarray(2.0), jnp.asarray(1.28)), (jnp.asarray(0.3), jnp.asarray(0.2))):
        _check_window_levels(grid, wm, uniform, xc)


def _check_window_levels(grid, wm, uniform, xc):
    win = jax.jit(wm)(xc, jnp.asarray(0.2), jnp.asarray(0.6))
    mu = tuple(swimmer2d.embed(grid.shape, bdim.kern0(d / grid.h), win.start, 1.0) for d in win.dist)

    def full(mu):
        out, coef, shp = [], None, grid.shape
        while True:
            flags = multigrid._coarsen_flags(shp)
            if not any(flags):
                break
            coef = multigrid.galerkin(multigrid.face_stencil(mu, grid.h) if coef is None else coef,
                                      (True, True), flags)
            out.append(coef)
            shp = coef.shape[2:]
        return out

    want = jax.jit(full)(mu)
    got = jax.jit(lambda mu, s: multigrid.galerkin_levels_window(mu, grid.h, s, wm.window, uniform))(
        mu, tuple(win.start))
    assert len(got) == len(want)
    for a, b in zip(got, want):
        scale = float(jnp.max(jnp.abs(b)))
        assert float(jnp.max(jnp.abs(a - b))) <= 1e-13 * scale


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_window_aware_vcycle_matches_the_stored_coefficients(dtype):
    grid, dbody, state = _eel_setup(h=0.02, box=(3.84, 2.56))
    sw = eel_uniform_2d.eel(grid.h, "type10")
    wm = swimmer2d.make_window_measure(grid, sw, eps=grid.h)
    uniform = multigrid.uniform_levels(grid.shape, grid.h)
    win = jax.jit(wm)((jnp.asarray(0.3), jnp.asarray(0.2)), jnp.asarray(0.2), jnp.asarray(0.6))
    mu = tuple(swimmer2d.embed(grid.shape, bdim.kern0(d / grid.h), win.start, 1.0) for d in win.dist)
    rng = np.random.default_rng(5)
    g = jnp.asarray(rng.standard_normal(grid.shape + (4,)))

    def cycle(mu, start, g, aware):
        coefs, windows = multigrid.galerkin_levels_window(mu, grid.h, start, wm.window, uniform,
                                                          with_windows=True)
        vc = multigrid.make_vcycle_stack(mu, grid.h, dtype=dtype, coefs=coefs,
                                         windows=windows if aware else None, uniform=uniform)
        return vc(g)

    start = tuple(win.start)
    a = jax.jit(lambda mu, s, g: cycle(mu, s, g, False))(mu, start, g)
    b = jax.jit(lambda mu, s, g: cycle(mu, s, g, True))(mu, start, g)
    scale = float(jnp.max(jnp.abs(a)))
    tol = 1e-13 if dtype == jnp.float64 else 1e-5
    assert float(jnp.max(jnp.abs(a - b))) <= tol * scale


@pytest.mark.parametrize("flexible", [False, True])
def test_lean_stacked_cg_matches_the_plain_one(flexible):
    grid, mu, rhs = _stage_problem()
    g = jnp.moveaxis(rhs, 0, -1)
    pre = lambda m: multigrid.make_vcycle_stack(m, grid.h, dtype=jnp.float32 if flexible else None)
    tols = jnp.asarray([1e-10, 1e-7, 1e-7, 1e-7])
    a = jax.jit(lambda r, m: solve_weighted_stack(r, m, grid.h, tol=tols, precond=pre(m),
                                                  flexible=flexible))(g, mu)
    b = jax.jit(lambda r, m: solve_weighted_stack(r, m, grid.h, tol=tols, precond=pre(m),
                                                  flexible=flexible, lean=True))(g, mu)
    assert np.all(np.abs(np.asarray(a[1]) - np.asarray(b[1])) <= 1)
    assert np.all(np.asarray(b[2]) <= np.asarray(tols))
    scale = float(jnp.max(jnp.abs(a[0])))
    assert float(jnp.max(jnp.abs(a[0] - b[0]))) <= 1e-6 * scale


def test_batched_solve_layouts_agree():
    """The default (stacked) layout of solve_weighted_batched against jax.vmap of solve_weighted."""
    grid, mu, rhs = _stage_problem()
    x0 = rhs * 0.1
    a = jax.jit(lambda r, m, x: solve_weighted_batched(r, m, grid.h, x0=x, layout="vmap"))(rhs, mu, x0)
    b = jax.jit(lambda r, m, x: solve_weighted_batched(r, m, grid.h, x0=x))(rhs, mu, x0)
    assert np.array_equal(np.asarray(a[1]), np.asarray(b[1]))
    scale = float(jnp.max(jnp.abs(a[0])))
    assert float(jnp.max(jnp.abs(a[0] - b[0]))) <= 1e-12 * scale
    assert float(jnp.max(jnp.abs(a[2] - b[2]))) <= 1e-12
