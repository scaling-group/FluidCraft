"""The ``stack`` box of the cube cases (several solid materials under the fluid): its series faces, and the coupled and
frozen steps on the device against the reference (needs ``_fluidcraft_step3d`` and a GPU)."""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.checks import cube_natural_convection_lockstep
from fluidcraft.cuda import step3d as c3  # noqa: E402
from fluidcraft.ref import conjugate_heat, heat  # noqa: E402
from fluidcraft.ref.grid import Grid  # noqa: E402

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")


def test_stack_box_has_series_faces():
    grid, _, _, th, _, _ = cube_natural_convection_lockstep.box_parts("stack")
    k1 = np.asarray(th.kappa[1])
    g = grid.ghost[1]
    # the face between the die layer (cell 1) and the interface layer (cell 2), inside the die patch
    face = k1[10, g + 2, 10]
    assert abs(face - 2.0 * (200.0 * 60.0) / 260.0 * cube_natural_convection_lockstep.KAPPA) < 1e-15


@gpu
def test_stack_box_coupled_against_the_reference():
    r = cube_natural_convection_lockstep.lockstep_coupled("stack", 2, buoyant=False)
    assert r["passed"], {k: v for k, v in r.items() if k != "rows"}


@gpu
def test_stack_box_frozen_against_the_reference():
    r = cube_natural_convection_lockstep.lockstep_frozen("stack", 2)
    assert r["passed"], {k: v for k, v in r.items() if k != "rows"}
