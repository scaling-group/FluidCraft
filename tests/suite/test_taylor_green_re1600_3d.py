"""B21 (3D Taylor-Green, Re 1600): reference metrics, exact discrete diagnostics, short runs."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.flows import taylor_green_re1600_3d
from fluidcraft.ref.grid import Grid


def test_reference_metrics_reproduce_the_survey_values():
    ref = taylor_green_re1600_3d.load_reference()
    assert len(ref["t"]) == 2000 and ref["t"][0] == 0.0
    m = taylor_green_re1600_3d.metrics(ref["t"], ref["ek"], ref["enstrophy"], ref=ref)
    assert abs(m["eps_peak"] - 0.01286) < 5e-5, m
    assert abs(m["t_peak"] - 8.97) < 0.02, m
    assert abs(m["ek_10"] - 0.0745) < 1e-4, m
    # eps from the energy samples and 2 nu Z both match the file's eps column
    assert m["eps_l2_error"] < 2e-3, m
    assert m["visc_l2_error"] < 2e-3, m


def test_initial_diagnostics_are_the_discrete_values():
    grid = Grid.periodic_box(16, 3)
    u = taylor_green_re1600_3d.initial_velocity(grid)
    ek, z, umax, div = (float(v) for v in taylor_green_re1600_3d.diagnostics(u, grid.h))
    assert abs(ek - 0.125) < 1e-14
    # one derivative of a wavenumber-1 mode: the difference quotient scales it by sin(h/2) / (h/2)
    factor = (math.sin(grid.h / 2) / (grid.h / 2)) ** 2
    assert abs(z - 0.375 * factor) < 1e-13, (z, 0.375 * factor)
    assert div < 1e-13
    assert abs(umax - 1.0) < 0.05


def test_short_runs_are_finite_reproducible_and_agree_between_projections():
    a = taylor_green_re1600_3d.simulate(16, t_end=0.2, out_every=0.1)
    b = taylor_green_re1600_3d.simulate(16, t_end=0.2, out_every=0.1)
    assert a["finite"] and a["state_sha256"] == b["state_sha256"]
    assert all(e1 <= e0 for e0, e1 in zip(a["ek"], a["ek"][1:]))
    mg = taylor_green_re1600_3d.simulate(16, t_end=0.2, out_every=0.1, projection="mg")
    assert mg["steps"] == a["steps"]
    assert abs(mg["ek"][-1] - a["ek"][-1]) < 1e-10
    assert mg["cg_iterations_per_step"] is not None and mg["cg_iterations_per_step"] < 20


def test_adaptive_step_follows_waterlilys_rule():
    grid = Grid.periodic_box(16, 3)
    u = taylor_green_re1600_3d.initial_velocity(grid)
    dt = float(taylor_green_re1600_3d.time_step("adaptive", 1.0, grid.h, taylor_green_re1600_3d.NU)(u))
    flux = float(taylor_green_re1600_3d.outflow_max(u))
    assert abs(dt - 1.0 / (flux / grid.h + 5.0 * taylor_green_re1600_3d.NU / grid.h**2)) < 1e-15
    sim = taylor_green_re1600_3d.simulate(16, t_end=0.2, out_every=0.1, policy="adaptive", coef=1.0)
    assert sim["finite"]
    assert 0.5 < sim["cfl_mean"] < 1.5, sim["cfl_mean"]   # dt U / h = 1 / (F + 5 nu / h), F near 1
