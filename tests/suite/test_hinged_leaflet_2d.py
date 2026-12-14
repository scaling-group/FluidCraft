"""The geometry and the pulse of V3 (fluidcraft.cases.bodies.hinged_leaflet_2d)."""

import math

import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.bodies import hinged_leaflet_2d


def _wall(x, y):
    pts = (jnp.asarray([x - hinged_leaflet_2d.X_IN]), jnp.asarray([y + hinged_leaflet_2d.MARGIN]))
    d, (nx, ny) = hinged_leaflet_2d.wall_sdf(pts)
    return float(d[0]), float(nx[0]), float(ny[0])


def test_wall_distance_of_channel_cavity_and_fillet():
    assert abs(_wall(-2.0, 0.3)[0] - 0.3) < 1e-12 and _wall(-2.0, 0.3)[2] == 1.0          # lower wall
    assert abs(_wall(-2.0, 0.9)[0] - 0.1) < 1e-12 and _wall(-2.0, 0.9)[2] == -1.0         # upper wall
    assert abs(_wall(-2.0, 1.05)[0] + 0.05) < 1e-12                                       # inside the upper wall
    d, nx, ny = _wall(1.0, 1.9)                                                           # top of the cavity
    assert abs(d - 0.1) < 1e-12 and abs(ny + 1.0) < 1e-12
    assert abs(_wall(1.0, 2.05)[0] + 0.05) < 1e-12
    assert _wall(1.0, 1.0)[0] > 0.9                                                       # the cavity is open to the channel
    assert _wall(2.1, 1.02)[0] > 0.0                                                      # the wedge of the fillet is fluid
    assert _wall(2.2, 1.1)[0] < 0.0 and _wall(3.0, 1.05)[0] < 0.0                         # inside the fillet, behind it
    for x in (1.95, 2.0, 2.1, 2.2):                                                       # the lower wall is closed below the fillet
        assert abs(_wall(x, -0.05)[0] + 0.05) < 1e-12 and abs(_wall(x, 0.05)[0] - 0.05) < 1e-12
    c, r = hinged_leaflet_2d.FILLET
    d, nx, ny = _wall(c[0] - 0.3 * math.cos(1.0), c[1] - 0.3 * math.sin(1.0))             # 0.05 off the fillet's circle
    assert abs(d - 0.05) < 1e-12 and abs(nx + math.cos(1.0)) < 1e-12 and abs(ny + math.sin(1.0)) < 1e-12


def test_leaflet_hangs_from_its_upper_downstream_corner():
    sdf = hinged_leaflet_2d.make_leaflet_sdf()
    xc = (jnp.asarray(4.0), jnp.asarray(1.1))

    def at(x, y, angle):
        d, n = sdf((jnp.asarray([4.0 + x]), jnp.asarray([1.1 + y])), xc, angle)
        return float(d[0]), float(n[0][0]), float(n[1][0])

    assert abs(at(0.0, 0.0, 0.0)[0]) < 1e-12                                # the hinge is a corner
    assert abs(at(-0.025, -0.5, 0.0)[0] + 0.025) < 1e-12                    # vertical: the body is upstream of the hinge
    d, nx, ny = at(0.1, -0.5, 0.0)
    assert abs(d - 0.1) < 1e-12 and abs(nx - 1.0) < 1e-12
    assert abs(at(-0.025, -1.07 - 0.2, 0.0)[0] - 0.2) < 1e-12               # below the tip
    a = math.radians(90.0)                                                  # fully open: it lies under the wall line, downstream
    assert abs(at(0.5, -0.025, a)[0] + 0.025) < 1e-12
    assert abs(at(1.07 + 0.3, -0.025, a)[0] - 0.3) < 1e-12
    tip_gap = 1.0 - hinged_leaflet_2d.LENGTH * math.cos(math.radians(hinged_leaflet_2d.STOP_DEG))
    assert 0.007 < tip_gap < 0.009


def test_pulse_from_the_digitised_figures():
    for case in (1, 2, 3, 4):
        p = hinged_leaflet_2d.pulse(case)
        assert 0.6 < p["t0"] < 0.85 and 0.05 < p["beta"] < 0.2
        assert abs(p["beta"] * (1.0 - p["t0"]) / p["t0"] - p["ratio"]) < 1e-12
    cfg = hinged_leaflet_2d.configure({"n": 40, "case": 3})
    assert cfg["nx"] == 650 and cfg["ny"] == 88 and cfg["per"] % hinged_leaflet_2d.RECORDS == 0
    assert cfg["dt"] <= 0.25 * cfg["h"] / cfg["u_max_estimate"] + 1e-15
    assert cfg["pulse_shape"] == "measured" and abs(cfg["beta"] - 0.083459) < 1e-6
    sines = hinged_leaflet_2d.configure({"n": 40, "case": 3, "pulse": "sines"})
    assert sines["name"] == "v3_c3_n40_sines" and abs(sines["beta"] - hinged_leaflet_2d.pulse(3)["beta"]) < 1e-15
    assert abs(hinged_leaflet_2d.configure({"n": 40, "case": 3, "back": 1.2})["beta"] - 1.2 * 0.083459) < 1e-6


def test_quick_run_stays_finite():
    rep = hinged_leaflet_2d.run(quick=True)
    assert rep["passed"], rep["checks"]
    assert rep["rhs_sum_over_peak_flux_max"] < 1e-9


def test_a_parabola_at_the_outlet_carries_the_plug_s_flux():
    """The outlet parabola is scaled to the plug's mixed flux; a short run stays finite and its solves converge."""
    cfg = hinged_leaflet_2d.configure({"n": 40, "case": 3, "outlet": "parabola", "periods": 0.02})
    rep = hinged_leaflet_2d.report(hinged_leaflet_2d.simulate(cfg, log=lambda *_: None))
    assert rep["finite"] and rep["cg_max"] < cfg["maxiter"]
    assert rep["rhs_sum_over_peak_flux_max"] < 1e-9
    assert 0.9 < rep["outlet_scale"] < 1.1
