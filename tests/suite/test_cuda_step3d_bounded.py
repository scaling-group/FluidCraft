"""The bounded flow of the 3D core (``cuda/step3d``) against
:mod:`fluidcraft.ref.boundary`, through the checks of :mod:`tests.checks.bounded_step3d`: the components
(``check_fill``, ``check_correct``, ``check_rhs``) and the step, step by step (``lockstep``). Needs the extension
``_fluidcraft_step3d`` and a GPU (skipped otherwise).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.checks import bounded_step3d
from fluidcraft.cuda import step3d as c3  # noqa: E402

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")


def test_ethier_steinman_face_means_balance_the_flux():
    grid = bounded_step3d.es_grid(16)
    bc = bounded_step3d.es_bc(grid)
    u = bounded_step3d.bd.make_fill(grid, bc)(tuple(np.zeros(grid.shape) for _ in range(3)), 1.0)
    flux = float(bounded_step3d.bd.net_outflux(u, grid))
    assert abs(flux) <= 1e-13


@gpu
@pytest.mark.parametrize("box,factor", [("channel", None), ("channel", "scalar"), ("channel", "profiles"),
                                        ("periodic0", None), ("two_outflows", "scalar")])
def test_fill_is_make_fill_bit_for_bit(box, factor):
    r = bounded_step3d.check_fill(box, factor)
    assert r["passed"], r


@gpu
@pytest.mark.parametrize("box,mode", [("channel", "all"), ("two_outflows", "all"), ("periodic0", "live"),
                                      ("two_outflows", "live")])
def test_outflow_correction_against_make_outflow(box, mode):
    r = bounded_step3d.check_correct(box, mode)
    assert r["passed"], r


@gpu
@pytest.mark.parametrize("box", ["channel", "periodic0"])
@pytest.mark.parametrize("convection", ["central", "quick", "quick_limited"])
def test_momentum_rhs_against_reference(box, convection):
    r = bounded_step3d.check_rhs(box, convection)
    assert r["passed"], r


@gpu
@pytest.mark.parametrize("box,convection,factor", [("channel", "central", None), ("periodic0", "quick", None),
                                                   ("two_outflows", "central", "scalar"),
                                                   ("channel", "quick", "profiles")])
def test_step_by_step_against_the_reference(box, convection, factor):
    r = bounded_step3d.lockstep(box, convection, factor, steps=6)
    assert r["passed"], {k: r[k] for k in ("u_rel_max", "phi_rel_max", "iterations_equal", "repeat_bitwise")}


# ---------------------------------------------------------------------------- fixed bodies (C3, D3-4c)

@gpu
@pytest.mark.parametrize("box,convection,factor,outflow,body", [
    ("channel", "central", None, "all", "sphere"),
    ("channel", "quick", None, "weighted", "cylinder"),
    ("channel", "central", None, "weighted", "outlet"),
    ("channel", "quick", "scalar", "weighted", "inlet")])
def test_fixed_body_step_by_step(box, convection, factor, outflow, body):
    r = bounded_step3d.lockstep(box, convection, factor, steps=5, outflow=outflow, body=body)
    assert r["passed"], {k: r[k] for k in ("u_rel_max", "phi_rel_max", "iterations_equal", "repeat_bitwise")}
