"""H11: the micropillar array of TSMC's silicon-integrated micro-cooler.

Reference layer only: the array's numbers, the in-plane distance against the egg's outline and the lattice's
periods, the node distance in the base, between and above the pillars, the grids, and the heat and the water the
configuration puts in.
"""

from __future__ import annotations

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from fluidcraft.cases.common import coldplate_3d
from fluidcraft.cases.heat import chip_micropillars_3d
from fluidcraft.cases.common import micropillars_3d as geo  # noqa: E402


def test_array_numbers():
    assert geo.NOSE + geo.TAIL == geo.PILLAR_L and geo.Y_TOP == geo.BASE + geo.PILLAR_H + geo.GAP


def test_plane_distance_follows_the_egg_and_the_lattice():
    d, x0 = geo.plane_distance(4, 1000.0, 3000.0, 800.0)

    def at(x, z):
        return d[int((x - x0) / geo.RASTER), int(z / geo.RASTER)]

    # inside the first row's pillar at its widest section, and on the flow's side of it
    assert at(1000.5, 0.5) < 0.0 and abs(at(1000.5, 0.5) + 110.0) < 2.0
    assert abs(at(1000.5, 200.5) - 90.0) < 2.0                       # half the clearance across: (400 - 220) / 2
    # the nose is 110 upstream, the tail 230 downstream
    assert abs(at(1000.5 - 110.0 - 20.0, 0.5) - 20.0) < 2.0 and abs(at(1000.5 + 230.0 + 20.0, 0.5) - 20.0) < 2.5
    # the second row is shifted by half a pitch, the third stands behind the first; periodic across
    assert at(1000.5 + geo.PITCH_X, 200.5) < 0.0 and at(1000.5 + geo.PITCH_X, 0.5) > 0.0
    assert at(1000.5 + 2 * geo.PITCH_X, 0.5) < 0.0 and abs(at(1000.5, 799.5) - at(1000.5, 0.5)) < 1.5
    # far upstream of the array the water is open
    assert at(200.5, 300.5) > 400.0


def test_node_distance_in_the_three_layers():
    h, cells, ghost, x_first = chip_micropillars_3d.layout(1, 2)
    d = geo.node_distance(h, cells, ghost, 2, x_first) * 0.5 * h
    half = 0.5 * h
    x = (np.arange(d.shape[0]) - 2 * ghost[0]) * half
    y = (np.arange(d.shape[1]) - 2 * ghost[1]) * half
    z = np.arange(d.shape[2]) * half

    def at(px, py, pz):
        return d[np.searchsorted(x, px), np.searchsorted(y, py), np.searchsorted(z, pz)]

    # upstream of the pillars: the nearest wall is the base (the lid is the domain wall and not part of this)
    assert abs(at(100.0, geo.BASE + 50.0, 300.0) - 50.0) < 1e-9
    # in the base, away from a pillar's foot
    assert abs(at(100.0, 50.0, 300.0) + 50.0) < 1e-9
    # inside the first pillar at mid height, and in the gap right above its top
    assert at(x_first, geo.BASE + 75.0, 0.0) < -70.0
    assert abs(at(x_first, geo.BASE + geo.PILLAR_H + 25.0, 0.0) - 25.0) < 1e-9
    # periodic across: the two ends are the same plane
    assert np.max(np.abs(d[:, :, 0] - d[:, :, -1])) < 1e-9


def test_layout_coarsens_evenly_and_holds_the_rows():
    for n, rows in ((1, 2), (1, 12), (1, 24), (2, 12), (2, 24)):
        h, cells, ghost, x_first = chip_micropillars_3d.layout(n, rows)
        stored = [c + 2 * g for c, g in zip(cells, ghost)]
        assert all(coldplate_3d.coarsens_evenly(s) for s in stored), stored
        assert stored[0] % 64 == 0 and stored[1] % 32 == 0 and stored[2] % 32 == 0, stored
        for v in (geo.BASE, geo.BASE + geo.PILLAR_H, geo.Y_TOP, 2 * geo.PITCH_Z):
            assert abs(v / h - round(v / h)) < 1e-9
        last_tail = x_first + (rows - 1) * geo.PITCH_X + geo.TAIL
        assert cells[0] * h - last_tail >= 5.0 * geo.PILLAR_W - 1e-9


def test_configuration_puts_in_the_heat_and_the_water():
    from scipy import ndimage

    cfg = chip_micropillars_3d.configure(1, 2)
    assert abs(chip_micropillars_3d.injected_heat(cfg)["rel"]) < 1e-12
    grid = cfg["grid"]
    assert ndimage.label(cfg["fluid"])[1] == 1
    i0 = grid.ghost[0]
    ux = np.asarray(cfg["fbc"][0][0].velocity(grid.faces(0))[0])
    q = float(np.sum(np.where(np.asarray(grid.cell_mask())[i0], ux[i0], 0.0))) * grid.h ** 2 * (chip_micropillars_3d.W_UM * 1e-6) ** 2
    assert abs(q * cfg["u_ref"] / cfg["design"]["strip_flow_m3s"] - 1.0) < 1e-12
    d = cfg["design"]
    assert abs(d["compartment_flow_m3s"] - 3.6 / 6e4 / 9) < 1e-18 and 800.0 < d["re_pillar"] < 1500.0
    # the heat enters under the array only: every row's own pitch, nothing under the bare lengths before and after
    lo, hi = chip_micropillars_3d.heated(2, d["x_first_um"])
    assert abs(hi - lo - 2 * geo.PITCH_X) < 1e-9 and lo > 0.0 and hi < d["box_um"][0]
    assert abs(d["strip_power_w"] - chip_micropillars_3d.FLUX * 2 * geo.PITCH_X * 1e-6 * 800e-6) < 1e-15
    src = np.asarray(cfg["th"].source)[grid.ghost[0]:grid.ghost[0] + grid.cells[0], grid.ghost[1], 0]
    hot = cfg["hot"]
    assert hot.sum() == int(hi // d_h(cfg)) - int(np.ceil(lo / d_h(cfg))) and np.allclose(src[hot], src[hot][0], rtol=1e-12, atol=0.0)
    assert src[0] == 0.0 and src[-1] == 0.0 and src[hot][0] > 0.0 and np.count_nonzero(src) <= hot.sum() + 2


def d_h(cfg):
    return cfg["h_um"]
