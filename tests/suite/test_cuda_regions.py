"""Several regions of live cells on the device (``Flow3D`` with ``regions``),
through :mod:`tests.checks.disconnected_regions`: parallel channels in 3D against the reference step with ``regions``. Needs the
extension ``_fluidcraft_step3d`` and a GPU (skipped otherwise).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.checks import disconnected_regions
from tests.checks.bounded_step3d import state_hash
from fluidcraft.cuda import step3d as c3  # noqa: E402

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")


def _core(cfg, **kw):
    return c3.Flow3D(cfg["grid"], cfg["nu"], cfg["dt"], cfg["bc"], convection="quick", outflow="weighted",
                     imm=cfg["imm"], mg_dtype=np.float64, **kw)


@gpu
@pytest.mark.parametrize("weighted", [True, False])
def test_region_correction_against_the_reference(weighted):
    r = disconnected_regions.check_correct3(3, weighted)
    assert r["passed"], r


@gpu
@pytest.mark.parametrize("n_ch", [2, 3])
def test_step_by_step_against_the_reference_with_regions(n_ch):
    r = disconnected_regions.lockstep3(n_ch, steps=6)
    assert r["passed"], {k: r[k] for k in ("u_rel_max", "phi_rel_max", "iterations_equal", "repeat_bitwise",
                                           "device_regions", "rows")}


@gpu
def test_channels_fed_unlike_step_by_step():
    r = disconnected_regions.lockstep3(3, steps=6, amps=(0.6, 1.0, 1.4))
    assert r["passed"], {k: r[k] for k in ("u_rel_max", "phi_rel_max", "iterations_equal", "repeat_bitwise", "rows")}


@gpu
def test_one_region_is_the_old_step_launch_for_launch():
    cfg = disconnected_regions.configure3(1)
    auto, off = _core(cfg), _core(cfg, regions=None)
    assert auto.regions is None and "outflow_regions" not in auto.cfg
    assert auto.cfg == off.cfg and auto.recipe() == off.recipe()
    hashes = []
    for core in (auto, off):
        core.set_state(tuple(np.asarray(a) for a in cfg["u0"]))
        core.advance(5)
        hashes.append(state_hash(*core.state()))
    assert hashes[0] == hashes[1]


@gpu
def test_a_pocket_inside_the_body_leaves_the_launches_as_they_were():
    # one channel and two live cells deep in the fin: two regions, one of them at no side of the domain
    import dataclasses

    import jax.numpy as jnp

    cfg = disconnected_regions.configure3(1)
    grid, imm = cfg["grid"], cfg["imm"]
    g = grid.ghost
    # a z-face in the floor below the first half fin, between two cells that touch no side of the domain
    at = (g[0] + 20, g[1] + 1, g[2] + 2)
    assert float(imm.mu0[2][at]) == 0.0
    mu0 = list(imm.mu0)
    mu0[2] = mu0[2].at[at].set(1.0)
    pocket = dataclasses.replace(imm, mu0=tuple(jnp.asarray(m) for m in mu0))
    labels, count = disconnected_regions.bd.regions_of(pocket, grid)
    assert count == 2 and int((labels == 2).sum()) == 2      # the channel's first cell comes before the pocket's
    kw = dict(convection="quick", outflow="weighted", imm=pocket, mg_dtype=np.float64)
    auto = c3.Flow3D(grid, cfg["nu"], cfg["dt"], cfg["bc"], **kw)
    off = c3.Flow3D(grid, cfg["nu"], cfg["dt"], cfg["bc"], regions=None, **kw)
    assert auto.regions is None and auto.cfg == off.cfg and auto.recipe() == off.recipe()


@gpu
def test_channels_fed_alike_carry_the_single_channels_flow():
    one = disconnected_regions.device_run(1, nx=48, steps=30)
    three = disconnected_regions.device_run(3, nx=48, steps=30)
    assert one["regions"] is None and three["regions"] == 3
    assert one["stalled"] is None and three["stalled"] is None
    assert disconnected_regions.against_single(three, one)["velocity"] < 1e-4


@gpu
def test_the_option_can_be_given_or_switched_off():
    cfg = disconnected_regions.configure3(2)
    regions = disconnected_regions.bd.regions_of(cfg["imm"], cfg["grid"])
    given = _core(cfg, regions=regions)
    assert given.regions is not None and given.cfg["outflow_regions"] == 2
    off = _core(cfg, regions=None)
    assert off.regions is None and "outflow_regions" not in off.cfg
    with pytest.raises(NotImplementedError):
        _core(cfg, compatible=True)
    with pytest.raises(ValueError):
        _core(cfg, regions="yes")
