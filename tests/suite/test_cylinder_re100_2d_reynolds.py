"""B18's held cylinder over Re: steady-wake means, the pressure / viscous split, the base pressure, and the
comparison with Henderson 1995 and Braza et al. 1986."""

import json
import math

import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import cylinder_re100_2d
from fluidcraft.harness import knobs


# --------------------------------------------------------------------------- the references

@pytest.mark.parametrize("re, branch, cdf, cdp, cd, minus_cpb", [
    (40.0, "steady", 0.5293, 1.0152, 1.5445, 0.5309),
    (100.0, "periodic", 0.3452, 1.0048, 1.3500, 0.7390),
    (200.0, "periodic", 0.2550, 1.0861, 1.3412, 1.0061),
    (1000.0, "periodic", 0.1262, 1.3829, 1.5091, 1.6963),
])
def test_henderson_fits_give_the_values_of_table_i(re, branch, cdf, cdp, cd, minus_cpb):
    """Table I evaluated by hand (four digits)."""
    fit = cylinder_re100_2d.henderson_fit(re, branch)
    assert abs(fit["cd_viscous"] - cdf) < 1e-4 and abs(fit["cd_pressure"] - cdp) < 1e-4
    assert abs(fit["cd_mean"] - cd) < 2e-4 and abs(fit["cpb"] + minus_cpb) < 1e-4
    assert fit["cd_mean"] == fit["cd_viscous"] + fit["cd_pressure"]


def test_re_knob_reaches_1000_and_says_what_2d_means_there():
    knob = next(k for k in cylinder_re100_2d.KNOBS["run"] if k.name == "re")
    assert knob.limits == (10.0, 1000.0) and "3D" in knob.doc and "2D model" in knob.doc
    assert knobs.values(cylinder_re100_2d.KNOBS["run"], {"re": 1000.0}, False)["re"] == 1000.0
    with pytest.raises(ValueError, match="outside"):
        knobs.values(cylinder_re100_2d.KNOBS["run"], {"re": 1500.0}, False)


# --------------------------------------------------------------------------- the means of a held phase

def _diag(n, fx_p=0.5, fy_p=0.0, p_rear=0.2, p_front=0.9, p_inflow=0.4):
    return np.tile(np.asarray([fx_p, fy_p, p_rear, p_front, p_inflow]), (n, 1))


def test_steady_wake_has_a_mean_drag_its_split_and_base_pressure():
    dt, n = 0.01, 4000
    t = dt * (np.arange(1, n + 1) - 0.5)
    cd = 1.5 + 1e-5 * np.exp(-t)                        # settled to well inside STEADY_TOL
    cl = np.zeros(n)
    stats = cylinder_re100_2d.analyse_window(t, cd, cl, window=20.0)
    assert stats["periodic"] is False and "cd_mean" not in stats      # the shedding statistics as before
    m = cylinder_re100_2d.window_means(t, cd, cl, _diag(n), window=20.0, periodic=stats["periodic"])
    assert m["wake"] == "steady" and m["averaged_over"] == "window"
    assert abs(m["cd_mean"] - 1.5) < 1e-6 and abs(m["cd_pressure_mean"] - 1.0) < 1e-12
    assert m["cd_pressure_mean"] + m["cd_viscous_mean"] == pytest.approx(m["cd_mean"], abs=1e-15)
    assert abs(m["cpb_mean"] - 2.0 * (0.2 - 0.4)) < 1e-12 and abs(m["cp_front_mean"] - 1.0) < 1e-12
    # an oscillation that has not settled (too few cycles, too large) is not called steady
    grow = cylinder_re100_2d.window_means(t, cd + 0.01 * np.sin(0.2 * t), cl, _diag(n), window=20.0, periodic=False)
    assert grow["wake"] == "unsettled" and grow["cd_range"] > cylinder_re100_2d.STEADY_TOL


def test_periodic_wake_means_are_over_the_whole_cycles_of_the_shedding_statistics():
    dt, f, n = 0.0125, 0.166, 9000
    t = dt * (np.arange(1, n + 1) - 0.5)
    cl = 0.33 * np.sin(2.0 * math.pi * f * t)
    cd = 1.35 + 0.009 * np.cos(4.0 * math.pi * f * t)
    diag = _diag(n)
    diag[:, 0] = 0.5 + 0.004 * np.cos(4.0 * math.pi * f * t)     # pressure part of F_x
    stats = cylinder_re100_2d.analyse_window(t, cd, cl, window=60.0)
    m = cylinder_re100_2d.window_means(t, cd, cl, diag, window=60.0, periodic=stats["periodic"])
    assert m["wake"] == "periodic" and m["averaged_over"] == "whole cycles" and m["cycles"] >= 8
    assert m["cd_mean"] == stats["cd_mean"]                           # the same cycles, to the bit
    assert abs(m["cd_pressure_mean"] - 1.0) < 1e-5 and abs(m["cd_viscous_mean"] - 0.35) < 1e-5
    assert m["cd_pressure_mean"] + m["cd_viscous_mean"] == pytest.approx(m["cd_mean"], abs=1e-15)


def test_comparison_with_henderson_and_braza_reports_deviations_only():
    fixed = {"periodic": True, "st": 0.165,
             "means": {"wake": "periodic", "cd_mean": 1.33, "cd_pressure_mean": 1.0, "cd_viscous_mean": 0.33,
                       "cpb_mean": -0.72}}
    out = cylinder_re100_2d.re_references(100.0, fixed)
    hend = out["henderson_1995"]
    assert hend["branch"] == "periodic" and hend["inside_fit_range"] and not out["two_d_model_of_3d_flow"]
    assert set(hend["values"]) == {"cd_mean", "cd_pressure", "cd_viscous", "cpb"}
    assert abs(hend["values"]["cpb"]["difference"] - (-0.72 + 0.7390)) < 1e-4
    braza = out["braza_1986"]["values"]
    assert braza["st"]["reference"] == 0.16 and braza["cd_mean"]["reference"] == 1.28
    assert braza["cd_pressure"]["reference"] == 1.02
    # a steady wake at Re 40: the steady fit, no Braza row; Re 300 is flagged as a 2D model of a 3D flow
    steady = cylinder_re100_2d.re_references(40.0, {"periodic": False, "means": dict(fixed["means"], wake="steady")})
    assert steady["henderson_1995"]["branch"] == "steady" and "braza_1986" not in steady
    assert cylinder_re100_2d.re_references(300.0, fixed)["two_d_model_of_3d_flow"]
    assert "passed" not in json.dumps(out) and "within" not in json.dumps(out)


# --------------------------------------------------------------------------- the probes, on synthetic fields

def _state(setup, p, ux):
    """A state with the potential ``phi = dt p`` and the velocity ``(ux, 0)`` (the probes read only these)."""
    grid = setup["grid"]
    return ((jnp.asarray(ux), jnp.zeros(grid.shape)), jnp.asarray(setup["dt"] * p))


def test_base_pressure_probe_arithmetic_on_a_synthetic_field():
    """p = P0 + B (y - yc) + c (x - x_c)^2 with the normal velocity that the wall condition dp/dn = nu
    d^2 u_n / dn^2 asks for: the wall pressure at the rear and front points is P0 + c / 4, the inflow
    side's mean P0 + c (lu - h / 2)^2, so C_pb = 2 (p_wall - p_inflow) (U = 1)."""
    setup = cylinder_re100_2d.configure("fixed", 32, lu=4.0, ld=8.0, height=8.0, re=40.0)
    grid = setup["grid"]
    cx, cy = setup["centre"]
    p0, slope_y, c = 0.3, 0.05, 0.02
    a = c / (2.0 * setup["nu"])                     # u_n = a s^2 gives dp/dn = 2 nu a = c at the wall
    x, y = grid.centres()
    p = p0 + slope_y * (y - cy) + c * (x - cx) ** 2
    xf = grid.faces(0)[0]
    gap = np.maximum(np.abs(xf - cx) - 0.5, 0.0)
    ux = a * np.sign(xf - cx) * gap ** 2
    row = np.asarray(cylinder_re100_2d.make_diagnostics(setup)(_state(setup, p, ux)))
    col = dict(zip(cylinder_re100_2d.DIAG_COLUMNS, row))
    wall = p0 + 0.25 * c
    inflow = p0 + c * (cx - 0.5 * grid.h) ** 2
    # the bilinear samples of the quadratics: an O(h^2) error, -4.8e-5 at D/h 16 and -1.9e-5 at 32
    assert abs(col["p_rear"] - wall) < 5e-5 and abs(col["p_front"] - wall) < 5e-5
    assert abs(col["p_inflow"] - inflow) < 1e-12
    assert abs(2.0 * (col["p_rear"] - col["p_inflow"]) - 2.0 * (wall - inflow)) < 1e-4


def test_pressure_part_of_the_force_of_a_uniform_gradient_is_minus_gradient_times_area():
    """p = G x: the pressure force on the body is -G A in x (A = pi / 4) and nothing in y; a uniform
    pressure gives no force."""
    setup = cylinder_re100_2d.configure("fixed", 32, lu=4.0, ld=8.0, height=8.0, re=100.0)
    grid = setup["grid"]
    diag = cylinder_re100_2d.make_diagnostics(setup)
    x, _ = grid.centres()
    zero = np.zeros(grid.shape)
    gradient = 0.7
    row = np.asarray(diag(_state(setup, gradient * x, zero)))
    assert abs(row[0] / (-gradient * math.pi / 4.0) - 1.0) < 1e-2 and abs(row[1]) < 1e-12
    flat = np.asarray(diag(_state(setup, np.full(grid.shape, 2.5), zero)))
    assert abs(flat[0]) < 1e-12 and abs(flat[1]) < 1e-12


# --------------------------------------------------------------------------- a quick run, end to end

def test_quick_run_writes_the_new_fields(tmp_path):
    """``python -m fluidcraft.cases.bodies.cylinder_re100_2d`` on the held cylinder at D/h 4: the means, the split and the
    references in the report, the diagnostics in the history file."""
    spec = "case=fixed,d=4,lu=4,ld=8,height=8,re=40,tfixed=1,window=0.5,conv=central"
    assert cylinder_re100_2d.main([spec, "--out-dir", str(tmp_path), "--chunk", "8"]) == 0
    (path,) = sorted(tmp_path.glob("b18_fixed_d4_*.json"))
    rep = json.loads(path.read_text(encoding="utf-8"))
    m = rep["analysis"]["fixed"]["means"]
    assert m["wake"] in ("steady", "unsettled", "periodic")
    for key in ("cd_mean", "cd_pressure_mean", "cd_viscous_mean", "cpb_mean", "cp_front_mean"):
        assert isinstance(m[key], float) and math.isfinite(m[key]), key
    assert m["cd_pressure_mean"] + m["cd_viscous_mean"] == pytest.approx(m["cd_mean"], abs=1e-14)
    refs = rep["compare"]["re_references"]
    assert refs["re"] == 40.0 and set(refs["henderson_1995"]["values"]) == {"cd_mean", "cd_pressure",
                                                                             "cd_viscous", "cpb"}
    hist = np.load(path.with_name(path.stem + "_history.npz"))
    assert hist["diagnostics"].shape == (hist["history"].shape[0], len(cylinder_re100_2d.DIAG_COLUMNS))
    assert list(hist["diagnostic_columns"]) == list(cylinder_re100_2d.DIAG_COLUMNS)
    assert np.all(np.isfinite(hist["diagnostics"]))
    if m["wake"] != "periodic":       # the window mean of the report is the mean of the history's force column
        t = hist["dt"] * (np.arange(1, hist["history"].shape[0] + 1) - 0.5)
        sel = t >= t[-1] - 0.5
        cd = 2.0 * hist["history"][:, cylinder_re100_2d.COLUMNS.index("fx")]
        assert m["cd_mean"] == pytest.approx(float(cylinder_re100_2d._trapezoid(cd[sel], t[sel]) / (t[sel][-1] - t[sel][0])),
                                             rel=1e-12)
