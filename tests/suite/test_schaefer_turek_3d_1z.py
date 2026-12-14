"""XC1 (3D channel cylinder, 3D-1Z): grid family, inflow flux, pressure probes, a short run."""

import math

import jax
import numpy as np
import pytest

from fluidcraft.cases.flows import schaefer_turek_2d, schaefer_turek_3d_1z
from fluidcraft.ref.multigrid import _coarsen_flags

gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="3D channel step: XLA CPU compilation takes minutes; runs in GPU jobs")


@pytest.mark.parametrize("n, stored", [(82, (512, 96, 96)), (124, (768, 128, 128)), (164, (1024, 192, 192)),
                                       (20, (128, 32, 32)), (40, (256, 48, 48))])
def test_grid_family_has_the_walls_on_grid_planes_and_halves(n, stored):
    grid = schaefer_turek_3d_1z.make_grid(n)
    assert grid.shape == stored
    assert abs(grid.lengths[1] - schaefer_turek_3d_1z.H) < 1e-12 and abs(grid.lengths[2] - schaefer_turek_3d_1z.H) < 1e-12
    assert abs(grid.lengths[0] - schaefer_turek_3d_1z.LENGTH) < 0.002
    shape = grid.shape
    while any(_coarsen_flags(shape)):
        shape = tuple(m // 2 if f else m for m, f in zip(shape, _coarsen_flags(shape)))
    assert math.prod(shape) <= 2048, shape


@pytest.mark.parametrize("n", [20, 82])
def test_inflow_face_means_give_the_exact_volume_flux(n):
    grid = schaefer_turek_3d_1z.make_grid(n)
    ux = schaefer_turek_3d_1z.inflow_profile(grid.h)(grid.faces(0))[0]
    plane = ux[grid.ghost[0]][grid.interior[1], grid.interior[2]]
    assert abs(plane.sum() * grid.h ** 2 / (schaefer_turek_3d_1z.UBAR * schaefer_turek_3d_1z.H ** 2) - 1.0) < 1e-12
    assert plane.min() > 0.0


def test_probes_reproduce_quadratic_pressures_along_x():
    """The pressure-only evaluations give Delta P of a quadratic in x; the Neumann fit one with zero wall slope.

    Bilinear samples of x^2 carry an error h^2 s (1 - s) (s the sub-cell offset), hence the tolerance.
    """
    grid = schaefer_turek_3d_1z.make_grid(40)
    x = grid.centres()[0]
    u = tuple(np.zeros(grid.shape) for _ in range(3))
    a, b, c = 0.3, -1.7, 2.9
    p = a + b * x + c * x ** 2
    exact = (b * schaefer_turek_3d_1z.FRONT[0] + c * schaefer_turek_3d_1z.FRONT[0] ** 2) - (b * schaefer_turek_3d_1z.REAR[0] + c * schaefer_turek_3d_1z.REAR[0] ** 2)
    probes = schaefer_turek_3d_1z.probes(grid)
    for name in ("bilinear", "q234", "q456"):
        front, rear = probes[name]
        value = schaefer_turek_2d._evaluate(front, p, u) - schaefer_turek_2d._evaluate(rear, p, u)
        assert abs(value - exact) < 2.0 * abs(c) * grid.h ** 2, (name, value, exact)
    # at rest the Neumann condition is dp/dn = 0: a + c s^2 on each side, s the distance from the wall
    s = np.abs(x - schaefer_turek_3d_1z.CENTRE[0]) - 0.5 * schaefer_turek_3d_1z.DIAMETER
    front, rear = probes["neumann"]
    for functional, level in ((front, 0.3), (rear, 0.3)):
        assert abs(schaefer_turek_2d._evaluate(functional, level + c * s ** 2, u) - level) < 2.0 * abs(c) * grid.h ** 2


def test_force_region_holds_the_cylinder_and_no_ghost_layer():
    grid = schaefer_turek_3d_1z.make_grid(20)
    _, _, block = schaefer_turek_3d_1z.make_force(grid)
    g = grid.ghost
    assert block[2].start >= g[2] and block[2].stop <= g[2] + grid.cells[2] + 1
    lo, hi = (block[0].start - g[0]) * grid.h, (block[0].stop - g[0]) * grid.h
    assert lo <= schaefer_turek_3d_1z.CENTRE[0] - 0.1 + grid.h and hi >= schaefer_turek_3d_1z.CENTRE[0] + 0.1 - grid.h


@gpu_only
@pytest.mark.parametrize("shift", [False, True])
def test_short_channel_run(shift):
    sim = schaefer_turek_3d_1z.simulate(20, shift, t_max=1.0, t_min=0.0)
    assert sim["finite"]
    assert sim["max_div"] < 1e-8
    assert abs(sim["net_outflux"]) < 1e-12
    assert 3.0 < sim["c_d"] < 30.0, sim["c_d"]
    assert abs(sim["c_z"]) < 1e-8
    for name, value in sim["delta_p_variants"].items():
        assert value > 0.0, (name, value)
    if shift:
        assert sim["wall_shift_cells"] < 0.0
