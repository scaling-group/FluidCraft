"""Moving rigid bodies on the bounded flow of the 3D core (fluidcraft.cuda.rigid3d; valve case V1)."""

import jax
import numpy as np
import pytest

from fluidcraft.cuda import step3d as c3

pytestmark = pytest.mark.skipif(not c3.available() or not hasattr(c3.extension(), "Rigid"),
                                reason="the CUDA extension _fluidcraft_step3d with Rigid is not available")


@pytest.fixture(autouse=True)
def _x64():
    jax.config.update("jax_enable_x64", True)


def test_recipe_has_the_body_module():
    from tests.checks import rigid3d_lockstep

    dev, _, _ = rigid3d_lockstep.device_run("box_heavy", 2)
    lines = dev.recipe()
    assert any("rigid/schur" in ln for ln in lines)
    assert sum("rigid/inf_init" in ln for ln in lines) == 12
    assert sum("rigid/average" in ln for ln in lines) == 1


@pytest.mark.parametrize("name", ["box_heavy", "box_light"])
def test_lockstep_against_the_reference(name):
    from tests.checks import rigid3d_lockstep

    out = rigid3d_lockstep.lockstep(name, 3)
    # the potential on all live cells is not asserted: on weakly linked cells (face weights down to 1e-13) it is set
    # by the last bits of the weights and differs up to 2e-5
    worst = {k: out[k + "_max"] for k in ("u_rel", "xc_rel", "q_rel", "force_rel")}
    print(name, worst, out["phi_rel_max"], [(r["phi_worst_wsum"], r["phi_rel_linked"]) for r in out["rows"]])
    assert all(v <= rigid3d_lockstep.FP64_TOL for v in worst.values()), worst
    # the potential on the cells whose largest face weight is >= 1e-6 (at most 2.3e-9 over 10 steps)
    assert max(r["phi_rel_linked"] for r in out["rows"]) <= 1e-8
    assert out["iterations_equal"]
    assert out["repeat_bitwise"] and out["host_bitwise"]


def test_band_must_clear_the_sides():
    from fluidcraft.cuda.rigid3d import Rigid3D
    from tests.checks import rigid3d_lockstep

    grid, bc, radius, _, s, force, _, conv, _ = rigid3d_lockstep.case_setup("box_heavy")
    with pytest.raises(ValueError):
        Rigid3D(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, bc, radius=radius, xc=(0.21, 0.5, 0.5), density_ratio=s, force=force, mg_dtype=np.float64)
    assert np.isfinite(rigid3d_lockstep.DT)


def test_two_hinged_leaflets_against_the_reference():
    from tests.checks import rigid3d_lockstep

    out = rigid3d_lockstep.lockstep_leaflets("free", 3)
    worst = {k: out[k + "_max"] for k in ("u_rel", "theta_rel", "q_rel", "torque_rel")}
    print("leaflets", worst, out["phi_rel_max"], out["phi_rel_linked_max"])
    assert all(v <= rigid3d_lockstep.FP64_TOL for v in worst.values()), worst
    assert out["phi_rel_linked_max"] <= 1e-8
    assert out["iterations_equal"] and out["repeat_bitwise"] and out["host_bitwise"]


def test_valve_root_and_curved_leaflets_against_the_reference():
    from tests.checks import rigid3d_lockstep

    out = rigid3d_lockstep.lockstep_leaflets("valve", 3)
    worst = {k: out[k + "_max"] for k in ("u_rel", "theta_rel", "q_rel", "torque_rel")}
    print("valve", worst, out["phi_rel_max"], out["phi_rel_linked_max"])
    assert all(v <= rigid3d_lockstep.FP64_TOL for v in worst.values()), worst
    assert out["phi_rel_linked_max"] <= 1e-8
    assert out["iterations_equal"] and out["repeat_bitwise"] and out["host_bitwise"]


def test_outlet_backflow_option_against_the_reference():
    from tests.checks import rigid3d_lockstep

    out = rigid3d_lockstep.lockstep_leaflets("valve_stop_bf", 3)
    worst = {k: out[k + "_max"] for k in ("u_rel", "theta_rel", "q_rel", "torque_rel")}
    print("valve_stop_bf", worst, out["phi_rel_max"])
    assert all(v <= rigid3d_lockstep.FP64_TOL for v in worst.values()), worst
    assert out["iterations_equal"] and out["repeat_bitwise"] and out["host_bitwise"]
