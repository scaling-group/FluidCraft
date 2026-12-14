"""The sigma-dependent shift of BDIM's signed distance (measure(..., wall_sigma), wall-shift study)."""

import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.flows import taylor_couette_2d
from fluidcraft.cases.flows import plane_couette_1d
from fluidcraft.ref import bdim
from fluidcraft.ref.grid import Grid


@pytest.mark.parametrize("eps_cells,sigma", [(1.0, 0.2), (1.0, 0.01), (2.0, 0.05), (1.0, 1e-4)])
def test_offset_table_reproduces_the_exact_1d_offset(eps_cells, sigma):
    """Table nodes are the mean offsets of plane_couette_1d.wall_offset (computed on 64 cells; the same on 32)."""
    exact = plane_couette_1d.wall_offset(n=32, eps_cells=eps_cells, sigma=sigma)["mean"]
    assert abs(bdim.wall_offset_cells(sigma, eps_cells) - exact) < 2e-6


@pytest.mark.parametrize("sigma", [0.2, 0.1008, 0.0252, 0.0026])
def test_shift_removes_the_mean_wall_offset_in_1d(sigma):
    """Shifted by the table, the effective wall of the steady plane Couette flow sits on the true wall."""
    plain = plane_couette_1d.wall_offset(n=32, sigma=sigma)
    shifted = plane_couette_1d.wall_offset(n=32, sigma=sigma, shift_cells=bdim.wall_offset_cells(sigma))
    assert abs(plain["mean"]) > 0.04
    assert abs(shifted["mean"]) < 2e-3                 # off the table nodes: interpolation error only
    assert abs(shifted["std"] - plain["std"]) < 5e-3   # the sub-cell scatter is not touched


def test_offset_is_monotone_and_clamped():
    sig = np.geomspace(1e-8, 1.0, 200)
    vals = np.array([bdim.wall_offset_cells(s) for s in sig])
    assert np.all(np.diff(vals) <= 0.0)
    assert vals[0] == bdim.OFFSET_CELLS[1.0][0] and vals[-1] == bdim.OFFSET_CELLS[1.0][-1]
    with pytest.raises(ValueError):
        bdim.wall_offset_cells(0.1, 1.5)


def _disk(points):
    x, y = points[0] - np.pi, points[1] - np.pi
    r = np.hypot(x, y)
    rs = np.where(r > 0.0, r, 1.0)
    return r - 1.2, (x / rs, y / rs)


def _spin(points):
    return (-(points[1] - np.pi), points[0] - np.pi)


def test_measure_without_wall_sigma_is_unchanged_and_with_it_shifts_the_distance():
    grid = Grid.periodic_box(32, 2)
    plain = bdim.measure(grid, _disk, _spin)
    none = bdim.measure(grid, _disk, _spin, 1.0, None)
    shifted = bdim.measure(grid, _disk, _spin, 1.0, 0.2)
    shift = bdim.wall_offset_cells(0.2) * grid.h
    for d in range(2):
        for a, b in ((plain.mu0[d], none.mu0[d]), (plain.dist[d], none.dist[d]),
                     (plain.mu1n[d][0], none.mu1n[d][0]), (plain.body[d], none.body[d])):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        np.testing.assert_allclose(np.asarray(shifted.dist[d]), np.asarray(plain.dist[d]) + shift,
                                   rtol=0.0, atol=1e-15)
        dist = np.asarray(plain.dist[d])
        np.testing.assert_allclose(np.asarray(shifted.mu0[d]), np.asarray(bdim.kern0((dist + shift) / grid.h)),
                                   rtol=0.0, atol=1e-15)
        # the body grows into the fluid: mu0 never increases
        assert np.all(np.asarray(shifted.mu0[d]) <= np.asarray(plain.mu0[d]) + 1e-15)


def test_shifted_bdim_puts_the_taylor_couette_walls_in_place():
    """B13 at sigma = 0.2: BDIM's walls sit about 0.33 h inside the bodies; shifted, within 0.1 h."""
    plain = taylor_couette_2d.run_grid(64)
    shifted = taylor_couette_2d.run_grid(64, wall_shift=True)
    assert plain["wall_in_cells"] < -0.25 and plain["wall_out_cells"] < -0.25
    assert abs(shifted["wall_in_cells"]) < 0.1 and abs(shifted["wall_out_cells"]) < 0.1
    assert shifted["torque_error"] < plain["torque_error"] / 3.0
    assert shifted["l2_u"] < plain["l2_u"] / 3.0
    assert shifted["wall_shift_cells"] == pytest.approx(bdim.wall_offset_cells(shifted["sigma"]))
