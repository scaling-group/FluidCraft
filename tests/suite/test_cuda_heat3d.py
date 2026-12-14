"""The temperature module of the 3D core (``cuda/step3d``).

The CPU test applies the fill tables of :func:`fluidcraft.cuda.heat3d.fill_tables` in numpy and
compares with ``heat.make_fill``; the GPU tests (skipped without ``_fluidcraft_step3d`` and a GPU)
compare the device's operators, steps and steady solves with the reference on small grids, check
the module's launches on the driver's points, and that the solve's two layouts give the same bits.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.checks import heat3d_lockstep
from fluidcraft.cuda import heat3d, poisson3d  # noqa: E402
from fluidcraft.ref import heat  # noqa: E402
from fluidcraft.ref.grid import Grid  # noqa: E402

gpu = pytest.mark.skipif(heat3d.extension() is None or not poisson3d.available(),
                         reason="_fluidcraft_step3d is not built or there is no GPU")


def _bounded_case():
    grid = Grid.bounded((10, 6, 12), 0.1, periodic=(False, True, False), ghost=(2, 0, 3))
    bc = ((heat.Side("dirichlet", lambda p: 1.0 + p[1] * p[2], where=lambda p: p[1] < 0.3),
           heat.Side("flux", lambda p: 0.2 + p[2])),
          None,
          (heat.Side("outflow"), heat.Side("dirichlet", 0.25)))
    return grid, bc


def test_fill_tables_reproduce_make_fill():
    grid, bc = _bounded_case()
    kf = 1.3
    tables = heat3d.fill_tables(grid, bc, kf)
    rng = np.random.default_rng(1)
    t = rng.standard_normal(grid.shape)
    want = np.asarray(heat.make_fill(grid, bc, kf)(jnp.asarray(t)))
    got = t.copy()
    for d, (add, sign, shift, layers) in sorted(tables.items()):
        g, n = grid.ghost[d], grid.cells[d]
        for s in range(2):
            for j in range(1, layers + 1):
                layer = g - j if s == 0 else g + n - 1 + j
                mirror = layer + shift[s][j - 1] if s == 0 else layer - shift[s][j - 1]
                src = np.take(got, mirror, axis=d)
                val = add[s, j - 1] + sign[s, j - 1] * src
                idx = [slice(None)] * 3
                idx[d] = layer
                got[tuple(idx)] = val
    assert np.array_equal(got, want)


@gpu
def test_operators_match_the_reference():
    out = heat3d_lockstep.run_hc0b(log=lambda s: None)
    assert out["passed"], out["rows"]


@gpu
def test_implicit_steps_match_make_stages_on_a_periodic_box():
    n = 32
    grid = Grid.periodic_box(n, 3, length=2.0 * np.pi)
    th = heat.coefficients(grid, None, kf=heat3d_lockstep.A_KAPPA, cf=1.0)
    row, _ = heat3d_lockstep.march_compare(grid, None, th, 0.5 * grid.h, 3, "implicit", heat3d_lockstep.a_exact(grid.centres(), 0.0),
                               cycles=("f64", "f32"))
    assert row["passed"], row


@gpu
def test_bounded_steady_and_steps_match_the_reference():
    grid, bc, th, _ = heat3d_lockstep.c0_setup(32, 0.3, 667.0)
    row, _, _ = heat3d_lockstep.steady_compare(grid, bc, th, tol=1e-13)
    assert row["passed"], row
    row, _ = heat3d_lockstep.march_compare(grid, bc, th, 0.25 / 32, 3, "implicit", np.zeros(grid.shape), tol=1e-12, maxiter=300)
    assert row["passed"], row


@gpu
def test_recipe_records_the_h1_step_at_the_scalar_points():
    grid, bc, th, _ = heat3d_lockstep.c0_setup(32, 0.3, 667.0)
    dev = heat3d.Heat3D(grid, bc, th, 0.25 / 32)
    assert dev.s.recipe() == ["scalar 1: temperature/fill_T2", "scalar 1: temperature/stage1",
                              "scalar 1: temperature/cg_solve", "scalar 1: temperature/fill_Y2",
                              "scalar 2: temperature/stage2", "scalar 2: temperature/cg_solve",
                              "post-step: temperature/step_end"]
    ex = heat3d.Heat3D(grid, bc, th, 0.5 * heat.explicit_limit(grid, th), conduction="explicit")
    assert ex.s.recipe() == ["scalar 1: temperature/fill_T2", "scalar 1: temperature/ex1",
                             "scalar 1: temperature/fill_Y2", "scalar 2: temperature/ex2",
                             "post-step: temperature/step_end"]


@gpu
@pytest.mark.parametrize("cycle", [np.float64, np.float32])
def test_solve_layouts_give_the_same_bits(cycle):
    grid, bc, th, _ = heat3d_lockstep.c0_setup(32, 0.3, 667.0)
    out = []
    for on in (False, True):
        dev = heat3d.Heat3D(grid, bc, th, 0.25 / 32, tol=1e-12, maxiter=300, mg_dtype=cycle, tiles=on, phase=on)
        dev.set_state(np.zeros(grid.shape))
        dev.step(4)
        out.append((dev.state(), dev.history()))
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1])
