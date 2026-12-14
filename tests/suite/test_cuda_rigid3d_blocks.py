"""Moving rigid bodies with the coarse levels stored by blocks (M2a) and the Galerkin rebuilt only near the bodies (M2b),
the same bits as the whole levels. Needs ``_fluidcraft_step3d`` and a GPU.
"""

from __future__ import annotations

import hashlib

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.checks import rigid3d_lockstep
from fluidcraft.cuda import step3d as c3  # noqa: E402

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")

VARIANTS = {"whole": {"coarse": "whole", "gal_region": False},
            "m2a": {"coarse": "blocks", "gal_region": False},
            "m2ab": {}}


def _run(name, steps, mg, **kw):
    from fluidcraft.cuda.rigid3d import Rigid3D

    grid, bc, radius, xc, s, force, g, conv, u0 = rigid3d_lockstep.case_setup(name)
    dev = Rigid3D(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, bc, radius=radius, xc=xc, density_ratio=s, force=force, convection=conv,
                  inflow_factor=g, factor_steps=steps if g else 0, mg_dtype=mg, **kw)
    dev.set_state(tuple(np.asarray(a) for a in u0), xc=xc)
    dev.advance(steps)
    return dev


def _digest(dev, steps):
    h = hashlib.sha256()
    u, phi = dev.state()
    for a in tuple(u) + (phi,):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    h.update(np.asarray(dev.s.body(), dtype=np.float64).tobytes())
    h.update(np.asarray(dev.s.history(steps), dtype=np.float64).tobytes())
    return h.hexdigest()


@gpu
@pytest.mark.parametrize("name,mg", [("box_heavy", np.float64), ("channel", np.float64), ("box_light", np.float32),
                                     ("channel_factor", np.float32)])
def test_blocks_and_region_give_the_bits_of_whole_levels(name, mg):
    steps = 6
    out = {}
    for v, kw in VARIANTS.items():
        dev = _run(name, steps, mg, **kw)
        out[v] = (_digest(dev, steps), dev.block_counts(), dev.region)
    assert out["whole"][2] is None or VARIANTS["whole"].get("gal_region") is False
    assert out["m2ab"][2] is not None  # the region is on by default for spheres
    assert any(c is not None for c in out["m2a"][1])  # some level stored by blocks
    assert out["m2a"][0] == out["whole"][0], name
    assert out["m2ab"][0] == out["whole"][0], name


@gpu
def test_block_capacity_overflow_raises():
    with pytest.raises(RuntimeError, match="capacity"):
        _run("box_heavy", 2, np.float64, block_capacity=0.0, block_margin=0, gal_region=False)


@gpu
def test_region_too_narrow_raises():
    with pytest.raises(RuntimeError, match="region"):
        _run("channel", 4, np.float64, region_shift=-8)


@gpu
@pytest.mark.parametrize("case", ["free", "stop"])
def test_hinged_boxes_blocks_and_region_give_the_bits_of_whole_levels(case):
    from fluidcraft.cuda.rigid3d import Rigid3D

    steps = 6
    out = {}
    for v, kw in VARIANTS.items():
        grid, bc, u0 = rigid3d_lockstep.leaflet_setup(case)
        dev = Rigid3D(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, bc, bodies=rigid3d_lockstep.leaflets(case), convection="quick", **kw, mg_dtype=np.float64)
        dev.set_state(tuple(np.asarray(a) for a in u0), theta=[0.0, 0.0])
        dev.advance(steps)
        out[v] = (_digest(dev, steps), dev.region)
    assert out["m2ab"][1] is not None
    assert out["m2a"][0] == out["whole"][0], case
    assert out["m2ab"][0] == out["whole"][0], case
