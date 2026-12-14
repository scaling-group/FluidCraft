"""XC3 (3D-3Z, time-dependent inflow) and XC1-2D (the two grid families of the 2D channel cylinder)."""

import math

import jax
import numpy as np
import pytest

from fluidcraft.cases.flows import schaefer_turek_3d_1z, schaefer_turek_3d_3z
from fluidcraft.ref.multigrid import _coarsen_flags

gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="the steps compile for minutes on the CPU; these run in GPU jobs")


def test_3z_time_step_extremes_and_reference_comparison(tmp_path):
    grid = schaefer_turek_3d_1z.make_grid(82)
    dt, per_unit = schaefer_turek_3d_3z.fixed_dt(grid.h)
    assert per_unit == 1800 and abs(dt * per_unit - 1.0) < 1e-15
    assert abs(float(schaefer_turek_3d_3z.inflow_factor(4.0)) - 1.0) < 1e-15 and abs(float(schaefer_turek_3d_3z.inflow_factor(8.0))) < 1e-15
    t = (np.arange(8000) + 0.5) * 1e-3
    cd = 3.3 * np.sin(np.pi * t / 8.0) ** 2
    cl = -0.011 * np.sin(np.pi * t / 8.0) ** 4 + 0.001
    top = schaefer_turek_3d_3z.extreme(t, cd, "max")
    assert abs(top["value"] - 3.3) < 1e-8 and abs(top["t"] - 4.0) < 1e-3
    low = schaefer_turek_3d_3z.extreme(t, cl, "min")
    assert abs(low["value"] + 0.010) < 1e-8
    # a reference on another time axis, 1 % higher in drag
    tr = np.linspace(0.0, 8.0, 801)
    ref = np.column_stack([tr, 1.01 * 3.3 * np.sin(np.pi * tr / 8.0) ** 2,
                           -0.011 * np.sin(np.pi * tr / 8.0) ** 4 + 0.001, np.zeros_like(tr)])
    path = tmp_path / "BenchValues.txt"
    np.savetxt(path, ref)
    out = schaefer_turek_3d_3z.compare(t, cd, cl, path)
    assert abs(out["c_d"]["l2_relative"] - 0.01 / 1.01) < 1e-4
    assert out["c_l"]["l2_relative"] < 1e-4


@gpu_only
def test_short_3z_run():
    sim = schaefer_turek_3d_3z.simulate(20, True, t_end=1.0)
    assert sim["finite"] and sim["complete"]
    assert sim["max_div"] < 1e-8
    assert abs(sim["net_outflux"]) < 1e-12
    # the flow starts from rest and the inflow grows like sin(pi t / 8): a small positive drag at t = 1
    assert 0.0 < sim["c_d_max"]["value"] < 2.0
    assert sim["c_z_max_abs"] < 1e-8


