"""The 3D Poisson solver in CUDA (``cuda/poisson3d``, :mod:`fluidcraft.cuda.poisson3d`) against the reference layer.

The windowed hierarchy is checked on the CPU against the full Galerkin build. The solver
tests need the extension ``_fluidcraft_poisson3d`` and a GPU (skipped otherwise): every variant is
solved twice and must repeat bitwise (a review found a missing barrier in a
fused 2D kernel that matched the reference to 1e-13 but did not repeat); the float64
V-cycle must take the reference's CG iterations and match its solution within 1e-10; the
float32 V-cycle must meet the tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.checks import poisson3d_lockstep
from fluidcraft.cuda import poisson3d as p3

gpu = pytest.mark.skipif(not p3.available(), reason=f"_fluidcraft_poisson3d: {p3.unavailable_reason()}")


@pytest.mark.parametrize("shape", [(32, 32, 32), (32, 16, 16)])
def test_window_hierarchy_matches_the_full_build(shape):
    mu, h = poisson3d_lockstep.weights(shape, "sphere")
    full = p3.hierarchy3d(mu, h, "full")
    win = p3.hierarchy3d(mu, h, "window")
    assert full["shapes"] == win["shapes"]
    for k in range(1, len(full["shapes"])):
        a, b = p3._full(win["coarse"][k]), p3._full(full["coarse"][k])
        scale = float(np.max(np.abs(b)))
        assert float(np.max(np.abs(a - b))) <= 1e-13 * scale, k
    scale = float(np.max(np.abs(full["inverse"])))
    assert float(np.max(np.abs(win["inverse"] - full["inverse"]))) <= 1e-9 * scale


def test_unit_weights_need_no_window():
    mu, h = poisson3d_lockstep.weights((32, 32, 32), "box")
    win = p3.hierarchy3d(mu, h, "window")
    full = p3.hierarchy3d(mu, h, "full")
    for k in range(1, len(win["shapes"])):
        assert win["coarse"][k]["win"].size == 0
        a, b = p3._full(win["coarse"][k]), p3._full(full["coarse"][k])
        assert float(np.max(np.abs(a - b))) <= 1e-13 * float(np.max(np.abs(b)))


@gpu
@pytest.mark.parametrize("geometry,mode", [("sphere", "full"), ("box", "window"), ("sphere", "window")])
def test_float64_cycle_matches_reference_and_repeats(geometry, mode):
    r = poisson3d_lockstep.run_case("t", (32, 32, 32), geometry, "f64", mode, 1e-10, None)
    assert r["repeat_bitwise"]
    assert r["cuda_iterations"] == r["ref_iterations"]
    assert r["rel_max"] < 1e-10


@gpu
def test_float32_cycle_meets_the_tolerance_and_repeats():
    r = poisson3d_lockstep.run_case("t", (32, 32, 32), "sphere", "f32", "window", 1e-6, None)
    assert r["repeat_bitwise"]
    assert r["cuda_relres"] <= 1e-6
    assert r["true_relres"] <= 2e-6


@gpu
def test_semicoarsened_grid():
    r = poisson3d_lockstep.run_case("t", (64, 32, 32), "sphere", "f64", "full", 1e-10, None)
    assert r["passed"], r


@gpu
def test_pre_kernel_matches_reference_and_repeats():
    if p3.fine_level(np.float32) == "generic":
        pytest.skip("the streaming pre kernel needs more shared memory per block than this GPU allows (the solver "
                    "runs its generic fine level; the cycle tests check that)")
    r = poisson3d_lockstep.check_pre((32, 32, 32), "sphere")
    assert r["passed"], r


def _bounded_case(periodic, seed=3):
    """Weights 0.5..1.5 times the domain's face weights (zero on boundary and ghost faces) on a 32^3 store
    whose bounded directions have one ghost layer per side, and a compatible right-hand side."""
    from fluidcraft.ref.grid import Grid

    ghost = tuple(0 if p else 1 for p in periodic)
    grid = Grid.bounded(tuple(32 - 2 * g for g in ghost), 1.0 / 30, periodic=periodic, ghost=ghost)
    rng = np.random.default_rng(seed)
    mu = tuple(w * (0.5 + rng.random(grid.shape)) for w in grid.face_weights())
    return grid, mu, poisson3d_lockstep.right_hand_side(mu, grid.h, seed=seed)


def test_bounded_hierarchy_has_the_reference_levels():
    import jax.numpy as jnp
    from fluidcraft.ref import multigrid as mg

    periodic = (True, False, False)
    grid, mu, _ = _bounded_case(periodic)
    hier = p3.hierarchy3d(mu, grid.h, "window", periodic)
    assert hier["mode"] == "full" and hier["periodic"] == periodic
    ref = mg.make_vcycle(tuple(jnp.asarray(m) for m in mu), grid.h, periodic=periodic)
    assert [tuple(s) for s in hier["shapes"]] == [tuple(s) for s in ref.shapes]
    with pytest.raises(ValueError):
        p3.check_dead_ends(tuple(np.ones(grid.shape) for _ in range(3)), periodic)


@gpu
@pytest.mark.parametrize("periodic", [(False, False, False), (True, False, False), (False, True, True)])
def test_bounded_directions_float64_cycle_matches_reference(periodic):
    """shift = 0 with Config::periodic: the reference's CG iterations and solution (make_vcycle with the same flags)."""
    import jax.numpy as jnp
    from fluidcraft.ref import multigrid as mg
    from fluidcraft.ref.poisson import solve_weighted

    grid, mu, rhs = _bounded_case(periodic)
    solver = p3.Poisson3D(mu, grid.h, mg_dtype=np.float64, tol=1e-10, periodic=periodic)
    x1, k1, rel1 = solver.solve(rhs)
    x2, k2, _ = solver.solve(rhs)
    assert np.array_equal(x1, x2) and k1 == k2
    mu_j = tuple(jnp.asarray(m) for m in mu)
    xr, kr, _ = solve_weighted(jnp.asarray(rhs), mu_j, grid.h, tol=1e-10,
                               precond=mg.make_vcycle(mu_j, grid.h, periodic=periodic))
    xr = np.asarray(xr)
    assert k1 == int(kr)
    assert float(np.max(np.abs(x1 - xr))) <= 1e-10 * float(np.max(np.abs(xr)))
    assert rel1 <= 1e-10


@gpu
def test_bounded_directions_float32_cycle_meets_the_tolerance():
    periodic = (False, True, False)
    grid, mu, rhs = _bounded_case(periodic)
    solver = p3.Poisson3D(mu, grid.h, mg_dtype=np.float32, tol=1e-6, periodic=periodic)
    x, k, rel = solver.solve(rhs)
    assert rel <= 1e-6 and k < 50
    assert poisson3d_lockstep.true_relres(x, rhs, mu, grid.h) <= 2e-6
