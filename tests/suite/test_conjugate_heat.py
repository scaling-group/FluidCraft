"""The conjugate coefficients (fluidcraft.ref.conjugate_heat) and smoke runs of their exact-solution cases."""

import math

import jax
import numpy as np
import pytest

from fluidcraft.cases.heat import conduction_slab_2d, conduction_annulus_2d, conduction_inclusion_2d, conduction_oblique_strip_2d
from tests.checks import conduction_iterations_2d
from fluidcraft.ref import conjugate_heat, heat
from fluidcraft.ref.grid import Grid

jax.config.update("jax_enable_x64", True)


def slab(y0):
    """Solid below ``y = y0``, fluid above."""
    def sdf(points):
        y = np.asarray(points[1])
        return y - y0, (np.zeros_like(y), np.ones_like(y))
    return sdf


def test_aperture_of_a_square_face_matches_a_count_of_points():
    rng = np.random.default_rng(0)
    m = 400
    u = (np.arange(m) + 0.5) / m - 0.5
    yy, zz = np.meshgrid(u, u, indexing="ij")
    for _ in range(20):
        n1, n2 = rng.uniform(-1.0, 1.0, 2)
        dist = rng.uniform(-0.8, 0.8)
        counted = np.mean(dist + n1 * yy + n2 * zz > 0.0)
        assert abs(float(conjugate_heat.aperture(dist, [n1, n2], 1.0)) - counted) < 5e-3
    # one transverse component left: the segment of the 2D formula
    assert abs(float(conjugate_heat.aperture(0.1, [0.0, 0.5], 1.0)) - float(conjugate_heat.aperture(0.1, [0.5], 1.0))) < 1e-9
    assert float(conjugate_heat.aperture(0.3, [0.0, 0.0], 1.0)) == 1.0 and float(conjugate_heat.aperture(-0.3, [0.0], 1.0)) == 0.0


@pytest.mark.parametrize("form", conjugate_heat.FORMS)
def test_equal_conductivities_give_a_uniform_coefficient(form):
    grid = Grid((16, 16), 1.0 / 16)
    kappa, info = conjugate_heat.conductance(grid, slab(0.43), 2.0, 2.0, form)
    for k in kappa:
        assert np.allclose(k, 2.0, rtol=0.0, atol=1e-13)
    assert sum(info["moved"]) == 0.0 and sum(info["dropped"]) == 0.0


@pytest.mark.parametrize("ratio", [667.0, 9.0, 0.1])
def test_carried_form_keeps_both_cross_sections_of_an_aligned_interface(ratio):
    n = 16
    grid = Grid((n, n), 1.0 / n)
    for offset in (0.0, 0.13, 0.5, 0.71, 0.99):
        y0 = (6.0 + offset) / n
        kappa, _ = conjugate_heat.conductance(grid, slab(y0), 1.0, ratio, "carried")
        # along the interface: the x-faces of one column add up to k_f L_f + k_s L_s (rows 2 to 13: away from the wrap)
        column = kappa[0][5, 2:14].sum() / n
        assert column == pytest.approx(1.0 * (14.0 / n - y0) + ratio * (y0 - 2.0 / n), rel=1e-12)
        # across it: the y-links of one row are in series, L_f / k_f + L_s / k_s between the centres of rows 2 and 13
        resistance = (1.0 / kappa[1][5, 3:14]).sum() / n
        assert resistance == pytest.approx((13.5 / n - y0) / 1.0 + (y0 - 2.5 / n) / ratio, rel=1e-12)
        assert min(k.min() for k in kappa) >= min(1.0, ratio) * (1.0 - 1e-12)
        assert max(k.max() for k in kappa) <= 3.0 * max(1.0, ratio)


@pytest.mark.parametrize("form", conjugate_heat.FORMS)
def test_two_layer_slab_between_dirichlet_sides_is_exact(form):
    n, ratio = 32, 667.0
    grid = Grid.bounded((8, n), 1.0 / n, periodic=(True, False))
    bc = (None, (heat.Side("dirichlet", 0.0), heat.Side("dirichlet", 1.0)))
    for offset in (0.0, 0.3, 0.8):
        y0 = (12.0 + offset) / n
        th = conjugate_heat.coefficients(grid, bc, slab(y0), kf=1.0, ks=ratio, form=form)
        t, _, _ = heat.solve_steady(grid, bc, th, tol=1e-13)
        op = heat.make_operators(grid, bc, th)
        into = heat.boundary_heat(grid, bc, th, op["conduction_flux"](t))
        flux = 1.0 / ((1.0 - y0) / 1.0 + y0 / ratio)          # per unit width, from the upper side to the lower
        assert float(into[(1, 1)]) / grid.lengths[0] == pytest.approx(flux, rel=1e-9)
        assert float(into[(1, 0)]) / grid.lengths[0] == pytest.approx(-flux, rel=1e-9)


def test_strip_along_the_grid_is_exact_for_the_carried_form():
    row = conduction_oblique_strip_2d.run_one(32, "0", 0.43, 667.0, "carried")
    assert row["tangent_error"] < 1e-10 and row["normal_error"] < 1e-10
    assert abs(row["lost_cells"]) < 1e-8
    assert abs(row["gradient_error"]) < 1e-9


def test_oblique_strip_orders_the_three_forms():
    lost = {form: conduction_oblique_strip_2d.run_one(32, "atan(1/2)", 0.43, 667.0, form)["lost_cells"] for form in conjugate_heat.FORMS}
    assert abs(lost["carried"]) < 0.02 < lost["sharp"] < lost["kernel"]
    sharp = conduction_oblique_strip_2d.run_one(32, "45", 0.21, 9.0, "sharp")
    assert abs(sharp["gradient_error"]) < 1e-9          # the series of a cut link is exact across a plane


def test_inclusion_runs_and_the_carried_form_finds_the_inside_gradient():
    row = conduction_inclusion_2d.run_one(32, (0.37, 0.19), 667.0, "carried")
    assert row["finite"] and abs(row["inside_error"]) < 0.02 and row["l2_out"] < 5e-3
    assert math.isfinite(row["inside_std"])


def test_two_layer_slab_case_and_its_series():
    row = conduction_slab_2d.run_steady(32, 0.3, 667.0, "carried")
    assert abs(row["flux_error"]) < 1e-10 and row["linf_out"] < 1e-10
    # the series: nothing has arrived in the middle of the solid shortly after the jump, the steady field in the end
    y = np.array([0.1, 0.5, 0.9])
    a = 0.384
    early = conduction_slab_2d.step_response(y, 1e-3, a, 9.0, conduction_slab_2d.CS)
    late = conduction_slab_2d.step_response(y, 50.0, a, 9.0, conduction_slab_2d.CS)
    assert abs(early[0]) < 1e-9 and abs(early[1]) < 1e-9
    assert np.allclose(late, conduction_slab_2d.steady_profile(y, a, 9.0)[0], atol=1e-12)
    grid, a, fields, _ = conduction_slab_2d.march(16, 9.0, "carried", 64.0)
    truth = conduction_slab_2d.step_response(grid.centres()[1], conduction_slab_2d.TIMES[-1], a, 9.0, conduction_slab_2d.CS)
    assert np.max(np.abs(fields[-1] - truth)[grid.cell_mask()]) < 0.02


def test_two_layer_annulus_and_the_solver_count_run():
    row = conduction_annulus_2d.run_one(64, 667.0, "carried")
    assert row["finite"] and abs(row["heat_error"]) < 0.02 and abs(row["balance"]) < 1e-8
    count = conduction_iterations_2d.run_one(32, 667.0, "carried")
    assert count["converged"] and count["cg_max"] < 60


def test_channel_with_conducting_walls_has_real_decaying_modes():
    from fluidcraft.cases.heat import thermal_entry_conjugate_2d
    for peclet, ratio in ((70.0, 9.0), (70.0, 667.0)):
        first, second = thermal_entry_conjugate_2d.modes(peclet, ratio, 2)
        assert 0.0 < first["mu"] < second["mu"]
        assert first["interface_mismatch"] < 1e-10 and second["interface_mismatch"] < 1e-10
    # a very good conductor gives the modes of isothermal walls
    limit = thermal_entry_conjugate_2d.modes(70.0, 1e9, 1)[0]
    assert abs(limit["mu"] - thermal_entry_conjugate_2d.thermal_entry_2d.modes(70.0, "isothermal", 1)[0]["mu"]) < 1e-6
    exact = thermal_entry_conjugate_2d.exact_solution(70.0, 9.0)
    assert float(exact["bulk"](2.0)) < float(exact["interface"](2.0)) < 1.0


def test_carried_form_in_three_dimensions_keeps_both_cross_sections():
    n, ratio = 16, 667.0
    grid = Grid((8, 8, n), 1.0 / n)

    def plate(z0):
        def sdf(points):
            z = np.asarray(points[2])
            return z - z0, (np.zeros_like(z), np.zeros_like(z), np.ones_like(z))
        return sdf

    for offset in (0.0, 0.31, 0.5, 0.86):
        z0 = (6.0 + offset) / n
        kappa, _ = conjugate_heat.conductance(grid, plate(z0), 1.0, ratio, "carried")
        for d in (0, 1):                     # along the plate, both directions
            column = kappa[d][3, 4, 2:14].sum() / n
            assert column == pytest.approx(1.0 * (14.0 / n - z0) + ratio * (z0 - 2.0 / n), rel=1e-12)
        resistance = (1.0 / kappa[2][3, 4, 3:14]).sum() / n
        assert resistance == pytest.approx((13.5 / n - z0) / 1.0 + (z0 - 2.5 / n) / ratio, rel=1e-12)


def test_sphere_in_three_dimensions_runs():
    from fluidcraft.cases.heat import conduction_inclusion_3d
    row = conduction_inclusion_3d.run_one(16, 667.0, "carried")
    assert row["finite"] and row["converged"] and abs(row["inside_error"]) < 0.1


def test_dirichlet_on_a_part_of_a_side_leaves_the_rest_adiabatic():
    n = 16
    grid = Grid.bounded((n, n), 1.0 / n)
    whole = heat.Side("dirichlet", 1.0)
    upper = heat.Side("dirichlet", 1.0, where=lambda p: np.asarray(p[1]) > 0.5)
    everywhere = heat.Side("dirichlet", 1.0, where=lambda p: np.asarray(p[1]) > -1.0)
    cold, wall = heat.Side("dirichlet", 0.0), heat.Side("flux", 0.0)
    fields = {}
    for name, left in (("whole", whole), ("everywhere", everywhere), ("upper", upper)):
        bc = ((left, cold), (wall, wall))
        th = heat.coefficients(grid, bc, kf=1.0)
        t, _, _ = heat.solve_steady(grid, bc, th, tol=1e-13)
        op = heat.make_operators(grid, bc, th)
        fields[name] = (np.asarray(t), heat.boundary_heat(grid, bc, th, op["conduction_flux"](t)), th)
    # a condition on the whole side written with `where` is the same problem, bit for bit in the coefficients
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(fields["whole"][2].kappa, fields["everywhere"][2].kappa))
    assert np.allclose(fields["whole"][0], fields["everywhere"][0], atol=1e-12)
    assert float(fields["whole"][1][(0, 0)]) == pytest.approx(1.0, rel=1e-9)        # k dT / L times the height
    # half an inlet: less heat than the whole side, what enters leaves, and the lower half of the side carries none
    t, sides, th = fields["upper"]
    entering, leaving = float(sides[(0, 0)]), -float(sides[(0, 1)])
    assert 0.5 < entering < 1.0 and entering == pytest.approx(leaving, rel=1e-9)
    kx = np.asarray(th.kappa[0])
    gx, gy = grid.ghost
    assert np.all(kx[gx, gy:gy + n // 2] == 0.0) and np.all(kx[gx, gy + n // 2:gy + n] == 1.0)
    with pytest.raises(ValueError):
        heat.Side("flux", 0.0, where=lambda p: np.asarray(p[1]) > 0.5)


def test_step_case_runs_both_stages_on_a_coarse_grid(tmp_path):
    from fluidcraft.cases.heat import backward_step_conjugate_2d
    flow = backward_step_conjugate_2d.run_flow(8, 100.0, t_max=1.0, t_min=0.0, chunk_time=0.5, out_dir=tmp_path)
    assert flow["finite"] and abs(flow["flux_mid_channel"] - 0.5) < 1e-5
    for ratio in (10.0, None):
        row = backward_step_conjugate_2d.run_heat(8, ratio, 100.0, t_max=1.0, t_min=0.0, chunk_time=0.5, out_dir=tmp_path, state_dir=tmp_path)
        assert row["finite"] and math.isfinite(row["nusselt_mean"]) and 0.0 <= row["temperature_min"] <= row["temperature_max"] <= 1.0 + 1e-9
