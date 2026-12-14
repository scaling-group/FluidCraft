"""Tests of the pressure read-out outside the immersed band (fluidcraft.ref.pressure_readout)."""

import numpy as np

from fluidcraft.ref import pressure_readout
from fluidcraft.ref.grid import Grid


def _centres(grid):
    return [np.broadcast_to(np.asarray(c, dtype=float), grid.shape) for c in grid.centres()]


def test_interior_mask_and_section_profile_skip_the_band():
    grid = Grid.bounded((16, 20), 0.1, ghost=(2, 2))
    x, y = _centres(grid)
    dist = y - 0.35                                  # a wall at y = 0.35, fluid above
    p = np.where(dist >= 0.3, 2.0 - x, 50.0)         # garbage inside the band and the body
    mask = pressure_readout.interior_mask(dist, grid.h, 3.0)
    mean, count = pressure_readout.section_profile(p, mask, axis=0)
    rows = slice(2, 18)
    assert np.allclose(mean[rows], 2.0 - x[rows, 0])
    assert (count[rows] > 0).all()


def test_extra_distance_excludes_a_domain_wall():
    grid = Grid.bounded((8, 10), 0.1, ghost=(2, 2))
    x, y = _centres(grid)
    dist = np.full(grid.shape, 10.0)
    top = 1.0 - y
    mask = pressure_readout.interior_mask(dist, grid.h, 3.0, extra=(top,))
    assert not mask[y > 1.0 - 0.3 + 1e-12].any()
    assert mask[(y > 0.0) & (y < 0.6)].all()
