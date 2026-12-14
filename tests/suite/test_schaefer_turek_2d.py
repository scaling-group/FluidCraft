"""B2 on a coarse grid for a short time: the channel runs, conserves mass and feels a drag."""

import numpy as np
import pytest

from fluidcraft.cases.flows import schaefer_turek_2d


@pytest.mark.parametrize("scheme", schaefer_turek_2d.SCHEMES)
def test_channel_cylinder_smoke(scheme):
    sim = schaefer_turek_2d.simulate(-1, "2D-1", t_end=0.5, scheme=scheme)
    assert sim["finite"]
    assert abs(sim["net_outflux"]) < 1e-12
    assert sim["max_div"] < 1e-8
    # early in the impulsive start the drag is above its steady value (5.58)
    assert 3.0 < sim["c_d"][-1] < 20.0, sim["c_d"][-1]
    assert abs(sim["c_l"][-1]) < 1.0
    assert np.max(sim["cg_iterations"]) <= 15
    assert np.max(sim["cg_iterations_extra"]) <= 15
    # the front point is the stagnation point: every evaluation of Delta P is positive
    for name, series in sim["delta_p_series"].items():
        assert series["v"][-1] > 0.0, (name, series["v"][-1])


def test_wall_extrapolation_is_exact_for_quadratics_along_the_normal():
    """Bilinear samples are exact for 1, x, y, xy; the extrapolation is exact for quadratics in x.

    All samples of one point share their sub-cell position, so the bilinear
    error of x^2, h^2 a (1 - a) with a the sub-cell offset, is the same in
    each and passes through the extrapolation unchanged (its weights sum to 1).
    """
    grid = schaefer_turek_2d.make_grid(0)
    xc, yc = grid.centres()
    p = 1.0 + 3.0 * xc - 2.0 * yc + 5.0 * xc**2 - 7.0 * xc * yc
    for point, normal in ((schaefer_turek_2d.FRONT, schaefer_turek_2d.FRONT_NORMAL), (schaefer_turek_2d.REAR, schaefer_turek_2d.REAR_NORMAL)):
        terms = schaefer_turek_2d._extrapolation(grid, point, normal)
        assert abs(sum(w for _, w in terms) - 1.0) < 1e-12
        x, y = point
        exact = 1.0 + 3.0 * x - 2.0 * y + 5.0 * x**2 - 7.0 * x * y
        a = (x / grid.h + grid.ghost[0] - 0.5) % 1.0
        value = sum(w * p[i] for i, w in terms)
        assert abs(value - exact - 5.0 * a * (1.0 - a) * grid.h**2) < 1e-12, (value, exact)


def test_neumann_wall_pressure_uses_the_normal_momentum_balance():
    """p = p0 + 2 nu a s and u_n = a s^2 along the normal: the anchored fit returns p0.

    Without the normal velocity the cubic fit cannot represent the linear term
    and misses p0 by about 2 nu a times the mean sample distance.
    """
    grid = schaefer_turek_2d.make_grid(1)
    nu, a, p0 = 0.1, 2.0, 0.3
    xc, _ = grid.centres()
    xf, _ = grid.faces(0)
    p = p0 + 2.0 * nu * a * (schaefer_turek_2d.FRONT[0] - xc)            # linear in x: bilinear samples are exact
    u = (-a * (schaefer_turek_2d.FRONT[0] - xf) ** 2, np.zeros(grid.shape))   # u_n = n . u = -u_x = a s^2
    f = schaefer_turek_2d._neumann(grid, schaefer_turek_2d.FRONT, schaefer_turek_2d.FRONT_NORMAL, nu=nu)
    assert abs(sum(w for _, w in f["p"]) - 1.0) < 1e-12
    # the face interpolation of a s^2 is off by at most a h^2 / 4, about 1 % of a at these samples
    assert abs(schaefer_turek_2d._evaluate(f, p, u) - p0) < 2e-4
    assert abs(schaefer_turek_2d._evaluate({"p": f["p"], "u": []}, p, u) - p0) > 1e-3   # 2.1e-3 on H200


def test_periodic_analysis_on_a_synthetic_signal():
    dt, f = 1e-3, 3.0
    t = dt * np.arange(1, 10001)
    sim = {"t": t, "dt": dt, "steps": len(t),
           "c_l": 0.9 * np.sin(2.0 * np.pi * f * t) + 0.01,
           "c_d": 3.2 + 0.05 * np.sin(4.0 * np.pi * f * t),
           "delta_p": 2.5 + 0.1 * np.sin(2.0 * np.pi * f * t)}
    out = schaefer_turek_2d.analyse_periodic(sim)
    ubar = 2.0 * schaefer_turek_2d.CASES_UM["2D-2"] / 3.0
    assert out["periodic"] and out["periods_in_window"] >= 4
    assert abs(out["st"] - schaefer_turek_2d.DIAMETER * f / ubar) < 1e-6
    assert abs(out["c_l_max"] - 0.91) < 1e-4 and abs(out["c_d_max"] - 3.25) < 1e-4
    # half a period after the lift maximum the phase is 3 pi / 2
    assert abs(out["delta_p"] - 2.4) < 1e-4, out["delta_p"]


def test_periodic_analysis_reads_each_pressure_on_its_own_time_axis():
    """A Delta P history labelled half a step later than the lift gives the same value at t0 + T / 2."""
    dt, f = 1e-3, 3.0
    t = dt * (np.arange(10000) + 0.5)
    t_state = dt * np.arange(1, 10001)
    sim = {"t": t, "dt": dt, "steps": len(t),
           "c_l": 0.9 * np.sin(2.0 * np.pi * f * t) + 0.01,
           "c_d": 3.2 + 0.05 * np.sin(4.0 * np.pi * f * t),
           "delta_p_series": {schaefer_turek_2d.SCORED_DELTA_P: {"t": t, "v": 2.5 + 0.1 * np.sin(2.0 * np.pi * f * t)},
                              "extra_q234": {"t": t_state[-3000:],
                                             "v": 2.5 + 0.1 * np.sin(2.0 * np.pi * f * t_state[-3000:])}}}
    out = schaefer_turek_2d.analyse_periodic(sim)
    for name in (schaefer_turek_2d.SCORED_DELTA_P, "extra_q234"):
        assert abs(out["delta_p_variants"][name] - 2.4) < 1e-4, (name, out["delta_p_variants"])
    assert out["delta_p"] == out["delta_p_variants"][schaefer_turek_2d.SCORED_DELTA_P]
