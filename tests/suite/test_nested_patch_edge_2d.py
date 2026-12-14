"""XE (an empty patch in a uniform stream): the edge measures, the growth factor, a short run."""

import jax
import numpy as np
import pytest

from tests.checks import nested_patch_edge_2d

gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="nested step: XLA CPU compilation takes minutes; runs in GPU jobs")


def test_grid_matches_level_2_of_the_airfoil_grid():
    nst = nested_patch_edge_2d.make_nested()
    fine, top = nst.grids
    assert abs(fine.h - 2.0 / 45.0) < 1e-15 and abs(top.h - 4.0 / 45.0) < 1e-15
    assert fine.cells == (80, 64)
    dt = 1.0 / nested_patch_edge_2d.PER_UNIT
    assert abs(nested_patch_edge_2d.NU * dt / fine.h ** 2 - 0.001125) < 1e-12 and abs(nested_patch_edge_2d.U * dt / fine.h - 0.05) < 1e-12


def test_edge_measures_on_made_up_fields():
    nst = nested_patch_edge_2d.make_nested()
    fine = nst.grids[0]
    g, n = fine.ghost, fine.cells
    u = np.full(fine.shape, nested_patch_edge_2d.U)
    v = np.zeros(fine.shape)
    flat = nested_patch_edge_2d.edge_measures(fine, u, v)
    assert flat["right"]["half_max"] == 0.0 and flat["interior_rms"] == 0.0 and flat["deviation_max"] == 0.0
    # the top pair of the right edge: +d on one face, -d on the other (the pair mean stays U)
    d = 0.01
    u[g[0] + n[0], g[1] + n[1] - 1] += d
    u[g[0] + n[0], g[1] + n[1] - 2] -= d
    # a pair in the middle of the top edge
    v[g[0] + 40, g[1] + n[1]] = 0.004
    out = nested_patch_edge_2d.edge_measures(fine, u, v)
    assert abs(out["right"]["half_max"] - d) < 1e-15 and out["right"]["at"] > 0.95
    assert abs(out["right"]["mean_min"] - nested_patch_edge_2d.U) < 1e-15 and abs(out["right"]["mean_max"] - nested_patch_edge_2d.U) < 1e-15
    assert abs(out["right_top_corner"] - d) < 1e-15 and out["right_middle"] == 0.0 and out["right_bottom_corner"] == 0.0
    assert abs(out["top"]["half_max"] - 0.002) < 1e-15 and abs(out["top"]["at"] - 20.5 / 40.0) < 1e-12
    assert out["left"]["half_max"] == 0.0 and out["bottom"]["half_max"] == 0.0
    assert abs(out["deviation_max"] - d) < 1e-15


def test_growth_factor_of_known_series():
    t = np.arange(0.0, 8.01, 0.1)
    growing = 1e-7 * 16.0 ** t                      # passes 1e-2 near t = 4.15
    g = nested_patch_edge_2d.growth_factor(t, growing)
    assert abs(g["factor_per_unit"] - 16.0) < 1e-9 and abs(g["ratio_per_unit"] - 16.0) < 1e-9
    assert abs(g["window"][0] - 1.0) < 1e-9 and 4.0 < g["window"][1] < 4.2
    decaying = 1e-6 * 0.5 ** t
    assert abs(nested_patch_edge_2d.growth_factor(t, decaying)["factor_per_unit"] - 0.5) < 1e-9
    # values that stop being finite end the window
    broken = growing.copy()
    broken[30:] = np.nan
    assert nested_patch_edge_2d.growth_factor(t, broken)["window"][1] < 3.0
    assert nested_patch_edge_2d.growth_factor(t[:11], growing[:11])["factor_per_unit"] is None        # fewer than three samples from t = 1


@gpu_only
@pytest.mark.parametrize("variant", sorted(nested_patch_edge_2d.VARIANTS))
def test_short_run(variant):
    convection, reflux = nested_patch_edge_2d.VARIANTS[variant]
    sim = nested_patch_edge_2d.simulate(convection, reflux, t_end=0.2)
    assert sim["stopped"] == "t_end" and sim["steps"] == 90 and len(sim["rows"]) == 3
    assert all(r["finite"] for r in sim["rows"])
    # the noise of 1e-6 U has not grown to anything visible in 0.2 time units
    assert sim["final"]["deviation_max"] < 1e-4
    assert sim["final"]["right"]["mean_min"] > 0.999 and sim["final"]["right"]["mean_max"] < 1.001
