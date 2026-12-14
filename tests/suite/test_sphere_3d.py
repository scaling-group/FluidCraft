"""B22 (fixed sphere): grid family, the momentum-balance force, short runs on a coarse grid."""

import math

import jax
import numpy as np
import pytest

from fluidcraft.cases.flows import sphere_3d
from fluidcraft.ref.multigrid import _coarsen_flags

gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="3D sphere step: XLA CPU compilation takes ~163 s; runs in GPU jobs")


@pytest.mark.parametrize("d, lateral", [(16, 6), (24, 6), (32, 6), (16, 10), (16, 14)])
def test_grid_family_halves_to_a_dense_coarsest_level(d, lateral):
    grid = sphere_3d.make_grid(d, lateral)
    assert grid.shape == (16 * d, lateral * d, lateral * d)
    assert grid.cells == tuple(n - 2 for n in grid.shape)
    shape = grid.shape
    while any(_coarsen_flags(shape)):
        shape = tuple(n // 2 if f else n for n, f in zip(shape, _coarsen_flags(shape)))
    assert math.prod(shape) <= 2048, shape
    c = sphere_3d.centre(grid)
    assert c[0] == sphere_3d.UPSTREAM_D
    for x in c:                                   # on a grid vertex at every resolution
        assert abs(x / grid.h - round(x / grid.h)) < 1e-9


def test_cv_force_of_a_uniform_stream_and_a_linear_pressure():
    grid = sphere_3d.make_grid(4)
    c = sphere_3d.centre(grid)
    box = sphere_3d.cv_box(grid, c)
    u = (np.ones(grid.shape), np.zeros(grid.shape), np.zeros(grid.shape))
    assert np.allclose(sphere_3d.cv_force(u, np.zeros(grid.shape), grid, 0.01, box), 0.0, atol=1e-13)
    x = grid.centres()[0]
    a = 0.3
    f = sphere_3d.cv_force(u, a * x, grid, 0.01, box)
    area = (box[1][1] - box[1][0]) * (box[2][1] - box[2][0]) * grid.h ** 2
    length = (box[0][1] - box[0][0]) * grid.h
    assert abs(f[0] + a * length * area) < 1e-12, f
    assert np.allclose(f[1:], 0.0, atol=1e-13)


@gpu_only
@pytest.mark.parametrize("policy, coef, shift", [("fixed", 0.25, False), ("adaptive", 1.0, True)])
def test_short_sphere_runs(policy, coef, shift):
    sim = sphere_3d.simulate(4, 100, t_end=1.0, policy=policy, coef=coef, wall_shift=shift)
    assert sim["finite"]
    assert sim["max_div"] < 1e-8
    assert abs(sim["net_outflux"]) < 1e-12
    # an impulsively started sphere: the drag is positive and above its steady value early on
    assert 1.0 < sim["c_d"][-1] < 20.0, sim["c_d"][-1]
    assert abs(sim["c_y"][-1]) < 1e-6 and abs(sim["c_z"][-1]) < 1e-6
    if shift:
        assert sim["wall_shift_cells"] < 0.0
    s = sphere_3d.summarize(sim)
    assert s["steady"]["c_d"] == sim["c_d"][-1]


@gpu_only
def test_reproducible_state_with_the_wall_shift():
    a = sphere_3d.simulate(4, 300, t_end=1.0, wall_shift=True)
    b = sphere_3d.simulate(4, 300, t_end=1.0, wall_shift=True)
    assert a["finite"] and a["state_sha256"] == b["state_sha256"]
    assert a["wall_shift_cells"] < 0.0
    assert abs(a["c_y"][-1]) > 1e-6            # the perturbation breaks the symmetry in y


def test_restart_interpolates_a_linear_field_exactly(tmp_path):
    coarse, fine = sphere_3d.make_grid(4), sphere_3d.make_grid(8)
    u = tuple(1.0 + 0.5 * x - 0.25 * y + 0.125 * z + d for d, (x, y, z) in
              enumerate(coarse.faces(d) for d in range(3)))
    path = tmp_path / "state.npz"
    sphere_3d.save_state(path, coarse, u, 1.0)
    v = sphere_3d.interpolate_state(path, fine)
    inner = tuple(slice(2, n - 2) for n in fine.shape)       # inside the coarse grid's face positions
    for d in range(3):
        x, y, z = fine.faces(d)
        exact = 1.0 + 0.5 * x - 0.25 * y + 0.125 * z + d
        assert np.allclose(v[d][inner], exact[inner], atol=1e-12)
