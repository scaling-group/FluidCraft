"""Flow and temperature in one recipe on the 3D core (step H1, :mod:`tests.checks.cube_natural_convection_lockstep`): the coupled device step
against :func:`fluidcraft.ref.buoyancy.make_step`, and the temperature-only step with uploaded velocities against
:func:`fluidcraft.ref.heat.make_stages`. Needs the extension ``_fluidcraft_step3d`` and a GPU (skipped otherwise).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.checks import cube_natural_convection_lockstep  # noqa: E402
from fluidcraft.cuda import step3d as c3  # noqa: E402
from fluidcraft.cuda import heat3d  # noqa: E402

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")


def test_face_codes_follow_the_reference_schemes():
    assert heat3d.face_code("central") == (0, 2.0, 1.0)
    assert heat3d.face_code("limited", None) == (2, 2.0, 1.0)
    assert heat3d.face_code("limited", 0.25) == (2, 4.0, 3.0)
    assert heat3d.face_code("quick_limited") == (2, 10.0, 9.0)
    with pytest.raises(ValueError):
        heat3d.face_code("nonsense")


def test_boxes_store_multiples_of_32():
    for name in cube_natural_convection_lockstep.BOXES:
        g = cube_natural_convection_lockstep.box_grid(name)
        assert g.shape[1] % 32 == 0 and g.shape[2] % 32 == 0, (name, g.shape)


@gpu
def test_coupled_cavity_against_the_reference():
    r = cube_natural_convection_lockstep.lockstep_coupled("cavity", 2)
    assert r["passed"], {k: v for k, v in r.items() if k != "rows"}
    assert any("buoyancy1" in line for line in r["recipe"])


@gpu
def test_passive_temperature_leaves_the_flow_alone():
    r = cube_natural_convection_lockstep.lockstep_coupled("channel", 2, buoyant=False)
    assert r["flow_equals_uncoupled"] and r["passed"], {k: v for k, v in r.items() if k != "rows"}


@gpu
def test_frozen_velocity_against_make_stages():
    r = cube_natural_convection_lockstep.lockstep_frozen("channel", 2)
    assert r["passed"], {k: v for k, v in r.items() if k != "rows"}
    assert np.isfinite(r["explicit_rel"])


@gpu
def test_conjugate_slab_against_the_reference():
    r = cube_natural_convection_lockstep.lockstep_coupled("slab400", 2)
    assert r["passed"], {k: v for k, v in r.items() if k != "rows"}
