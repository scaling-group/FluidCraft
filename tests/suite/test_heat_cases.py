"""Smoke runs of the heat-transfer benchmarks on small grids (the benchmarks themselves run as jobs)."""

import numpy as np

from fluidcraft.cases.heat import thermal_entry_2d, heated_cylinder_2d
from fluidcraft.cases.heat import conduction_concentric_cylinders_2d, heat_manufactured
from tests.checks import heat_extrema_2d


def test_ha_limited_scheme_keeps_the_step_bounded():
    limited = heat_extrema_2d.run_one(32, 0.25, "quick_limited", "step")
    plain = heat_extrema_2d.run_one(32, 0.25, "quick", "step")
    assert max(limited["overshoot"], limited["undershoot"]) < 0.02
    assert max(plain["overshoot"], plain["undershoot"]) > 10 * max(limited["overshoot"], limited["undershoot"], 1e-6)
    assert abs(limited["mean_drift"]) < 1e-12


def test_hm_converges_in_the_box_and_between_walls():
    for conduction in ("explicit", "implicit"):
        coarse, _ = heat_manufactured.run_box(16, "quick", conduction)
        fine, _ = heat_manufactured.run_box(32, "quick", conduction)
        assert coarse["l2"] / fine["l2"] > 3.0
    assert heat_manufactured.run_walls(8)["linf"] / heat_manufactured.run_walls(16)["linf"] > 3.3


def test_hm_three_dimensions_runs():
    coarse, _ = heat_manufactured.run_box(8, "quick", "implicit", ndim=3)
    fine, _ = heat_manufactured.run_box(16, "quick", "implicit", ndim=3)
    assert coarse["l2"] / fine["l2"] > 2.5


def test_h2_conduction_and_flux_on_a_coarse_grid():
    row = conduction_concentric_cylinders_2d.run_conduction(32)
    assert abs(row["q_inner_error"]) < 0.03 and abs(row["q_outer_error"]) < 0.03
    assert abs(row["balance"]) < 1e-8
    flux = conduction_concentric_cylinders_2d.run_flux(32)
    assert abs(flux["tw_mean_error"]) < 0.03
    assert abs(flux["surface_ratio"] - 1.0) < 0.01
    # the outer wall takes up exactly the heat the discrete surface gives off
    assert abs(flux["q_outer_error"] - (flux["surface_ratio"] - 1.0)) < 1e-8


def test_h2_rotation_leaves_the_conduction_field_nearly_alone():
    row = conduction_concentric_cylinders_2d.run_rotation(32, 0.7, True, decay_times=0.2)
    assert row["finite"] and row["change_by_flow_linf"] < 0.05


def test_h1_exact_values():
    # the classical value without axial conduction is 7.5407 (a loose check of the shooting solution)
    limit = thermal_entry_2d.isothermal_limit(1e7)["nusselt"]
    assert abs(limit - 7.5407) < 1e-3
    assert thermal_entry_2d.isothermal_limit(70.0)["nusselt"] > limit
    # 140 / 17 from the profile of the docstring, by quadrature
    eta = np.linspace(0.0, 1.0, 20001)
    theta = 0.75 * eta**2 - eta**4 / 8.0
    w = 1.5 * (1.0 - eta**2)
    bulk = np.sum(0.5 * (w[1:] * theta[1:] + w[:-1] * theta[:-1])) * (eta[1] - eta[0])
    assert abs(4.0 / (theta[-1] - bulk) - 140.0 / 17.0) < 1e-6


def test_h1_exact_entry_solution_is_consistent():
    # the Nusselt number of the formula against wall gradient and bulk mean of the field itself
    eta = np.linspace(0.0, 1.0, 4001)
    w = 1.5 * (1.0 - eta**2)
    for wall in ("isothermal", "flux"):
        for peclet in (70.0, 700.0):
            ex = thermal_entry_2d.exact_solution(peclet, wall)
            for x in (0.0, 0.3, 2.0):
                t = ex["field"](x, eta)
                bulk = np.sum(0.5 * (w[1:] * t[1:] + w[:-1] * t[:-1])) * (eta[1] - eta[0])
                slope = (3.0 * t[-1] - 4.0 * t[-2] + t[-3]) / (2.0 * (eta[1] - eta[0]))     # dT/d eta at the wall
                assert abs(4.0 * slope / (t[-1] - bulk) / ex["nusselt"](x) - 1.0) < 2e-5
            assert abs(ex["nusselt"](1e3) / ex["limit"] - 1.0) < 1e-9
    # and it satisfies the equation: u T_x = alpha (T_xx + T_yy) at a few interior points
    ex = thermal_entry_2d.exact_solution(70.0, "isothermal")
    alpha, d = 2.0 / 70.0, 1e-3
    for x, e in ((0.4, 0.3), (1.0, 0.6)):
        f = lambda xx, ee: float(ex["field"](xx, np.array(ee)))
        lap = (f(x + d, e) + f(x - d, e) - 2.0 * f(x, e)) / d**2 + (f(x, e + 2 * d) + f(x, e - 2 * d) - 2.0 * f(x, e)) / d**2
        adv = 1.5 * (1.0 - e * e) * (f(x + d, e) - f(x - d, e)) / (2.0 * d)
        assert abs(adv - alpha * lap) < 2e-3 * abs(adv)


def test_h1_runs_on_a_coarse_grid():
    row = thermal_entry_2d.simulate(8, 0.7, "flux", "domain", t_max_flush=3.0)
    assert row["finite"] and max(abs(e) for e in row["error"][2:]) < 0.1
    row = thermal_entry_2d.simulate(8, 0.7, "isothermal", "immersed", t_max_flush=3.0)
    assert row["finite"] and max(abs(e) for e in row["error"][2:]) < 0.1


def test_h1_bdim_profile_is_a_channel_flow():
    h = 1.0 / (16 - thermal_entry_2d.GAP_OFFSET)
    flow = thermal_entry_2d.bdim_profile(16, h, thermal_entry_2d.WALL_OFFSET * h, 0.2 * h * h / thermal_entry_2d.NU, True, decay_times=6.0)
    assert flow["max_divergence"] < 1e-12 and flow["max_uy"] == 0.0
    assert abs(flow["bulk"] - 1.0) < 0.05
    assert flow["profile"].max() > 1.3 and flow["profile"].min() > -1e-3


def test_h3_gci_recovers_a_second_order_sequence():
    sizes = (16.0, 24.0, 32.0)
    values = [2.5 + 3.0 / n**2 for n in sizes]
    out = heated_cylinder_2d.gci(values, sizes)
    assert abs(out["order"] - 2.0) < 1e-8 and abs(out["extrapolated"] - 2.5) < 1e-10


def test_h3_runs_on_a_small_domain():
    cfg = heated_cylinder_2d.configure(8.0, lu=2.0, ld=4.0, height=4.0)
    row = heated_cylinder_2d.simulate(cfg, t_min=0.0, t_max=1.0, chunk_time=0.5)
    assert row["finite"] and row["nusselt"] > 0.0 and row["c_d"] > 0.0
    cfg = heated_cylinder_2d.configure(8.0, wall="flux", lu=2.0, ld=4.0, height=4.0)
    row = heated_cylinder_2d.simulate(cfg, t_min=0.0, t_max=0.5, chunk_time=0.5)
    assert row["finite"] and row["nusselt"] > 0.0


def test_hm_balanced_state_stays():
    out = heat_manufactured.steady(n=16, steps=3)
    assert out["verdict"]["passed"]
    assert max(r["fourier"] for r in out["rows"]) > 1.0
