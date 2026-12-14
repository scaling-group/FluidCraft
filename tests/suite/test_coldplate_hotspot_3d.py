"""H5: the field-valued heat flux and the volumetric source field.

Reference layer: the hot-spot geometry and the heat it puts in, the manufactured steady solution (V2) at second
order. Device (needs ``_fluidcraft_step3d`` and a GPU): the manufactured solution solved on the device, and the
``hotspot`` box (a field-valued bottom flux plus a source in the solid) stepped against the reference.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from fluidcraft.cases.heat import coldplate_hotspot_3d  # noqa: E402
from tests.checks import cube_natural_convection_lockstep  # noqa: E402
from fluidcraft.cuda import step3d as c3  # noqa: E402

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")


def test_layout_puts_every_edge_on_a_face():
    for nc in (8, 16, 32):
        h, cells, ghost = coldplate_hotspot_3d.layout(nc)
        for edge in (coldplate_hotspot_3d.T_BASE, coldplate_hotspot_3d.H_UM, *coldplate_hotspot_3d.HOT_X, *coldplate_hotspot_3d.HOT_Z) + tuple(e for c in coldplate_hotspot_3d.CHANNELS for e in c):
            assert abs(edge / h - round(edge / h)) < 1e-12, (nc, edge)
        stored = [n + 2 * g for n, g in zip(cells, ghost)]
        assert stored[0] % 64 == 0 and stored[1] % 32 == 0 and stored[2] % 32 == 0
        assert coldplate_hotspot_3d.coarsens_evenly(stored[2]), (nc, stored)
        assert min(ghost) >= 2
    assert [coldplate_hotspot_3d.coarsens_evenly(s) for s in (96, 160, 192, 288, 384)] == [True, False, True, False, True]


def test_channel_sdf_marks_four_channels():
    sdf = coldplate_hotspot_3d.channel_sdf(1.0)
    z = np.arange(0.5, coldplate_hotspot_3d.W_UM, 1.0)
    d, _ = sdf((np.zeros_like(z), np.full_like(z, coldplate_hotspot_3d.T_BASE + 300.0), z))
    fluid = np.asarray(d) > 0.0
    assert fluid.sum() == coldplate_hotspot_3d.N_CH * int(coldplate_hotspot_3d.W_CH)
    # below the channels: solid, at the depth of the base
    d, n = sdf((np.zeros(1), np.full(1, coldplate_hotspot_3d.T_BASE - 100.0), np.full(1, 500.0)))
    assert abs(float(d[0]) + 100.0) < 1e-12 and float(n[1][0]) == 1.0


def test_hot_spot_heat_is_exact_on_the_coarse_grid():
    cfg = coldplate_hotspot_3d.configure(8)
    q = coldplate_hotspot_3d.injected_heat(cfg)
    assert abs(q["rel"]) < 1e-12, q
    assert abs(q["exact_w"] - 27.5) < 1e-9


def test_manufactured_solution_is_second_order_on_the_reference():
    out = coldplate_hotspot_3d.manufactured((12, 24, 48))
    assert out["order_ref_max"][-1] >= 1.8, out
    assert all(abs(r["flux_heat_rel"]) <= 1e-12 for r in out["rows"]), out
    assert all(r["ref_residual"] <= 1e-10 for r in out["rows"]), out


@gpu
def test_manufactured_solution_on_the_device_has_the_reference_error():
    out = coldplate_hotspot_3d.manufactured((24, 48), device=True)
    for r in out["rows"]:
        assert abs(r["dev_max"] / r["ref_max"] - 1.0) <= 1e-3, r
    assert out["order_dev_max"][-1] >= 1.8, out


@gpu
def test_hotspot_box_coupled_against_the_reference():
    r = cube_natural_convection_lockstep.lockstep_coupled("hotspot", 2, buoyant=False)
    assert r["passed"], {k: v for k, v in r.items() if k != "rows"}


@gpu
def test_hotspot_box_frozen_against_the_reference():
    r = cube_natural_convection_lockstep.lockstep_frozen("hotspot", 2)
    assert r["passed"], {k: v for k, v in r.items() if k != "rows"}


def test_hotspot_box_puts_the_field_into_the_source():
    grid, _, tbc, th, _, _ = cube_natural_convection_lockstep.box_parts("hotspot")
    src = np.asarray(th.source)
    first = np.asarray(coldplate_hotspot_3d.heat.first_cells(grid, 1, 0))
    x, y, z = grid.centres()
    expect = cube_natural_convection_lockstep._hot_flux((x, y, z)) / grid.h + cube_natural_convection_lockstep._solid_source((x, y, z))
    free = np.asarray(th.free)
    np.testing.assert_allclose(src[first & free], expect[first & free], rtol=1e-14, atol=0)
    inner = free & ~first
    np.testing.assert_allclose(src[inner], cube_natural_convection_lockstep._solid_source((x, y, z))[inner], rtol=1e-14, atol=0)
