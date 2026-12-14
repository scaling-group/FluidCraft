"""B10 (Turek & Hron CFD1-3): the body's signed distance, the grid family, a short coarse run and the periodic analysis."""

import numpy as np
import pytest

from fluidcraft.cases.flows import turek_hron_cfd_2d


def _sdf(x, y):
    d, n = turek_hron_cfd_2d.body_sdf((np.array([x]), np.array([y])))
    return float(d[0]), (float(n[0][0]), float(n[1][0]))


@pytest.mark.parametrize("point, distance, normal", [
    ((0.2, 0.2), -0.05, None),                                   # centre of the disc
    ((0.1, 0.2), 0.05, (-1.0, 0.0)),                             # in front of the cylinder
    ((0.4, 0.25), 0.04, (0.0, 1.0)),                             # above the flag
    ((0.4, 0.15), 0.04, (0.0, -1.0)),                            # below the flag
    ((0.7, 0.2), 0.1, (1.0, 0.0)),                               # behind the tail
    ((0.61, 0.22), float(np.hypot(0.01, 0.01)), (2**-0.5, 2**-0.5)),   # off the tail's upper corner
    ((0.5, 0.205), -0.005, (0.0, 1.0)),                          # inside the flag, nearer its upper side
    ((0.26, 0.23), float(np.hypot(0.06, 0.03) - 0.05), None),     # by the joint: the cylinder is nearer
])
def test_body_signed_distance(point, distance, normal):
    d, n = _sdf(*point)
    assert abs(d - distance) < 1e-12, (point, d)
    if normal is not None:
        assert abs(n[0] - normal[0]) < 1e-12 and abs(n[1] - normal[1]) < 1e-12, (point, n)


def test_grid_family_halves_and_has_about_the_paper_length():
    grid = turek_hron_cfd_2d.make_grid(0)
    assert grid.shape == (384, 64)
    assert abs(grid.lengths[0] - 2.5) < 0.03
    assert abs(turek_hron_cfd_2d.DIAMETER / grid.h - 15.12) < 0.01


@pytest.mark.parametrize("scheme", turek_hron_cfd_2d.SCHEMES)
def test_flag_channel_smoke(scheme):
    sim = turek_hron_cfd_2d.simulate(-1, "CFD1", t_end=0.3, scheme=scheme)
    assert sim["finite"]
    assert abs(sim["net_outflux"]) < 1e-12
    assert sim["max_div"] < 1e-8
    # early in the impulsive start the drag is above its steady value (14.29 N/m)
    assert 5.0 < sim["drag"][-1] < 200.0, sim["drag"][-1]
    assert abs(sim["lift"][-1]) < 50.0, sim["lift"][-1]
    assert np.max(sim["cg_iterations"]) <= 15


def _fake_simulate(level, case, t_end=None, scheme=turek_hron_cfd_2d.SCHEME, nx_base=turek_hron_cfd_2d.NX_BASE):
    """Histories that equal the reference values, on a real grid but without stepping."""
    grid = turek_hron_cfd_2d.make_grid(level)
    dt = 1e-3
    t = dt * (np.arange(4000) + 0.5)
    ref = turek_hron_cfd_2d.REFERENCE[case]
    if case in turek_hron_cfd_2d.STEADY_CASES:
        drag, lift = np.full_like(t, ref["drag"]), np.full_like(t, ref["lift"])
    else:
        lift = ref["lift_mean"] + ref["lift_amplitude"] * np.sin(2.0 * np.pi * ref["frequency"] * t)
        drag = ref["drag_mean"] + ref["drag_amplitude"] * np.sin(4.0 * np.pi * ref["frequency"] * t)
    return {"case": case, "scheme": scheme, "grid": grid, "dt": dt, "steps": len(t), "t": t,
            "drag": drag, "lift": lift, "cg_iterations": np.full((len(t), 2), 5),
            "u_final": tuple(np.zeros(grid.shape) for _ in range(grid.ndim)), "p_final": np.zeros(grid.shape),
            "seconds": 1.0, "compile_seconds": 1.0, "max_div": 0.0, "net_outflux": 0.0, "finite": True}


def test_report_passes_on_reference_histories(monkeypatch):
    """The report's assembly and checks, without the solver."""
    import json

    monkeypatch.delenv("FLUIDCRAFT_FIELDS_DIR", raising=False)
    monkeypatch.setattr(turek_hron_cfd_2d, "simulate", _fake_simulate)
    rep = turek_hron_cfd_2d.run(quick=True)
    assert rep["passed"], rep["checks"]
    assert set(rep["results"]) == {"CFD1", "CFD2", "CFD3"}
    text = json.dumps(rep)
    assert "CFD3_lift_amplitude_within_0.02" in text


def test_periodic_analysis_on_a_synthetic_signal():
    dt, f = 2e-4, 4.4
    t = dt * (np.arange(50000) + 0.5)
    lift = -12.0 + 438.0 * np.sin(2.0 * np.pi * f * t)
    drag = 439.0 + 5.6 * np.sin(4.0 * np.pi * f * t)
    out = turek_hron_cfd_2d.analyse_periodic({"t": t, "dt": dt, "drag": drag, "lift": lift})
    assert out["periodic"] and out["periods_in_window"] >= 7
    assert abs(out["frequency"] - f) < 1e-3 * f
    assert abs(out["lift_mean"] + 12.0) < 0.05 and abs(out["lift_amplitude"] - 438.0) < 0.05
    assert abs(out["drag_mean"] - 439.0) < 1e-3 and abs(out["drag_amplitude"] - 5.6) < 1e-3
