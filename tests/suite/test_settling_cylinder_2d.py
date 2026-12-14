"""B11a (Pianet & Arquis 2008, cylinder settling between two walls) and the wall-shift flag of B11b."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import settling_sphere_ten_cate_3d, settling_cylinder_2d
from fluidcraft.ref import bdim


# --------------------------------------------------------------------------- the printed numbers

def test_sources_list_every_source_and_the_spread():
    out = settling_cylinder_2d.sources(4, 0.1)
    dev = out["deviation"]
    assert set(dev) == set(settling_cylinder_2d.source_speeds(4))
    assert abs(dev["Faxen 4th order (eq. 4)"]["source"] - 0.1000) < 5e-5
    liu = dev["Liu et al. 1998 (Table 2)"]
    assert liu["source_if_drag_higher"] < liu["source_if_drag_lower"]
    assert out["spread"]["min"] <= 0.0996 <= out["spread"]["max"]
    assert settling_cylinder_2d.sources(6, 0.07)["deviation"]["Zisis & Mitsoulis 2002 (Table 2)"] is None   # the dash
    assert "verdict" not in out and "passed" not in out


# --------------------------------------------------------------------------- the configuration

def test_walls_lie_on_faces_and_the_grid_coarsens():
    for k_inv in settling_cylinder_2d.K_INVERSE:
        for n in (5, 10, 20):                                            # cells per diameter
            st = settling_cylinder_2d.configure(k_inv, n)
            assert st["box_cells"] == (n * k_inv, settling_cylinder_2d.HEIGHT_DIAMETERS * n)
            assert abs(st["box"][0] - 2.0 * settling_cylinder_2d.HALF_WIDTH) < 1e-12
            assert abs(st["box"][1] - 40.0 * 2.0 * st["radius"]) < 1e-12
            assert all(abs(o / st["h"] - round(o / st["h"])) < 1e-9 for o in st["origin"])
            assert min(st["pad_cells"]) >= settling_cylinder_2d.PAD_CELLS
            sides = [settling_cylinder_2d._coarsest(s) for s in st["shape"]]
            assert max(sides) <= settling_cylinder_2d.COARSEST_SIDE and sides[0] * sides[1] <= settling_cylinder_2d.DENSE_MAX
            assert abs(st["sigma"] - st["nu"] * st["dt"] / st["h"] ** 2) < 1e-12
            assert abs(st["centre"][0] - st["origin"][0] - settling_cylinder_2d.HALF_WIDTH) < 1e-12


def test_box_and_cylinder_distances():
    st = settling_cylinder_2d.configure(4, 5)
    box = settling_cylinder_2d.make_box_sdf(st["origin"], st["box"])
    x0, y0 = st["origin"]
    pts = (jnp.asarray([x0 + 0.01, x0 + st["box"][0] - 0.02, x0 + 0.1]),
           jnp.asarray([y0 + 1.0, y0 + 1.0, y0 + 0.003]))
    d, n = box(pts)
    np.testing.assert_allclose(np.asarray(d), [0.01, 0.02, 0.003], atol=1e-12)
    np.testing.assert_allclose(np.asarray(n[0]), [1.0, -1.0, 0.0])
    np.testing.assert_allclose(np.asarray(n[1]), [0.0, 0.0, 1.0])
    d, _ = settling_cylinder_2d.make_cylinder_sdf(st["radius"])(pts, st["centre"])
    assert float(d[2]) > 0.0
    grown = settling_sphere_ten_cate_3d.shifted(settling_cylinder_2d.make_cylinder_sdf(st["radius"]), -0.25 * st["h"])
    np.testing.assert_allclose(np.asarray(grown(pts, st["centre"])[0]), np.asarray(d) - 0.25 * st["h"])


# --------------------------------------------------------------------------- the wall-shift flag

def test_wall_shift_is_off_by_default_and_named():
    # central is the scheme of the recorded runs and has no suffix; any other scheme, the default too, is named last
    assert settling_sphere_ten_cate_3d.run_name("E4", 8, settling_sphere_ten_cate_3d.SIGMA, 1e-10, "exact", conv="central") == "b11_E4_d8"
    assert settling_sphere_ten_cate_3d.run_name("E4", 8, settling_sphere_ten_cate_3d.SIGMA, 1e-10, "exact", None, True, "central") == "b11_E4_d8_ws"
    assert settling_sphere_ten_cate_3d.run_name("E4", 8, settling_sphere_ten_cate_3d.SIGMA, 1e-10, "exact", None, True) == "b11_E4_d8_ws_quick"
    assert settling_cylinder_2d.run_name(4, 10, conv="central") == "b11a_k4_n10"
    assert settling_cylinder_2d.run_name(4, 10, wall_shift=True, conv="central") == "b11a_k4_n10_ws"
    assert settling_cylinder_2d.run_name(4, 10, wall_shift=True) == "b11a_k4_n10_ws_quick"
    assert bdim.wall_offset_cells(settling_sphere_ten_cate_3d.SIGMA, settling_sphere_ten_cate_3d.EPS_CELLS) < 0.0       # the solids grow


# --------------------------------------------------------------------------- short runs (2D, CPU or GPU)

@pytest.fixture(scope="module")
def short_runs():
    steps = 12
    dt = settling_cylinder_2d.configure(4, 5)["dt"]
    plain = settling_cylinder_2d.simulate(4, 5, t_end=steps * dt, repeat_steps=steps, chunk=16)
    shift = settling_cylinder_2d.simulate(4, 5, t_end=steps * dt, wall_shift=True, chunk=16)
    return plain, shift


def test_short_run_falls_straight_and_repeats_bitwise(short_runs):
    plain, _ = short_runs
    hist = plain["history"]
    assert plain["done"] and plain["finite"] and hist.shape == (12, len(settling_cylinder_2d.COLUMNS))
    assert plain["repeat"]["bitwise_equal"]
    assert plain["setup"]["wall_shift_cells"] is None and plain["name"].startswith("b11a_k4_n5_t")
    assert np.all(hist[:, 3] < 0.0) and np.all(np.diff(hist[:, 3]) < 0.0)          # accelerating downward
    assert np.max(np.abs(hist[:, 2])) < 1e-9 * np.max(np.abs(hist[:, 3]))
    assert np.max(np.abs(hist[:, 4])) < 1e-9 * np.max(np.abs(hist[:, 3])) / plain["setup"]["radius"]
    # impulsive start: (s - 1) g / (s + m_a / (rho_f A)); the added mass of a cylinder is rho_f A
    # unbounded and larger between walls (k = 1/4), BDIM at 5 cells smears it
    s = plain["setup"]["density_ratio"]
    a = -hist[0, 3] / plain["setup"]["dt"]
    assert 0.6 * (s - 1.0) * settling_cylinder_2d.G / (s + 1.0) < a < 1.1 * (s - 1.0) * settling_cylinder_2d.G / (s + 1.0), a
    rep = settling_cylinder_2d.report(plain)
    assert rep["case"] == "B11A" and rep["analysis"]["u_terminal"] > 0.0
    assert rep["sources"]["deviation"]["Faxen 8th order (Table 2)"]["source"] > 0.09


def test_wall_shift_slows_the_cylinder(short_runs):
    plain, shift = short_runs
    assert shift["name"].endswith("_ws_" + shift["setup"]["convection"])      # the default scheme, named after the flag
    assert shift["setup"]["wall_shift_cells"] == bdim.wall_offset_cells(settling_cylinder_2d.SIGMA, settling_cylinder_2d.EPS_CELLS)
    assert shift["history_sha256"] != plain["history_sha256"]
    # the grown cylinder and the narrowed channel: more drag and added mass, the same weight
    assert abs(shift["history"][-1, 3]) < abs(plain["history"][-1, 3])


def test_checkpointed_run_equals_the_uninterrupted_one(short_runs, tmp_path):
    """A run cut by the budget after every chunk and resumed from its checkpoint: the same bits."""
    steps = 12
    dt = settling_cylinder_2d.configure(4, 5)["dt"]
    plain = settling_cylinder_2d.simulate(4, 5, t_end=steps * dt, chunk=4)
    assert plain["history_sha256"] == short_runs[0]["history_sha256"]      # the chunk size does not matter
    path = tmp_path / "ck.npz"
    seen = []
    for _ in range(3):
        part = settling_cylinder_2d.simulate(4, 5, t_end=steps * dt, chunk=4, budget=0.0, checkpoint=path)
        seen.append(part["history"].shape[0])
        if part["done"]:
            break
    assert seen == [4, 8, 12] and part["done"] and part["resumed"] and not path.exists()
    assert [(s["start"], s["end"]) for s in part["segments"]] == [(0, 4), (4, 8), (8, 12)]
    assert part["history_sha256"] == plain["history_sha256"]
    assert part["state_sha256"] == plain["state_sha256"]
    assert "segments" not in plain and "resumed" not in settling_cylinder_2d.report(plain)


def test_b11_padding_check_allows_whole_cells_within_rounding():
    """D/h = 6: the box is 40 x 40 x 64 cells with 2 cells outside every wall, computed as
    1.999999999999999; the levels of the earlier jobs keep their grids."""
    st = settling_sphere_ten_cate_3d.configure("E1", 6)
    assert min(st["pad_cells"]) > 2.0 - 1e-9
    assert abs(st["h"] - 0.0025) < 1e-15
    assert settling_sphere_ten_cate_3d.configure("E4", 8)["shape"] == (60, 60, 96)
    assert settling_sphere_ten_cate_3d.configure("E4", 12)["shape"] == (88, 88, 144)
    assert settling_sphere_ten_cate_3d.configure("E4", 16)["shape"] == (112, 112, 176)


def test_analyse_recovers_a_known_terminal_speed():
    """An exponential approach to U with a small ripple at the cell-crossing period."""
    setup = settling_cylinder_2d.configure(4, 10)
    dt, h, u_end, tau = setup["dt"], setup["h"], 0.1, 0.03
    n = int(0.5 / dt)
    t = dt * np.arange(1, n + 1)
    speed = u_end * (1.0 - np.exp(-t / tau))
    y = setup["centre"][1] - np.cumsum(speed) * dt
    speed = speed * (1.0 + 2e-3 * np.sin(2.0 * np.pi * (setup["centre"][1] - y) / h))
    hist = np.stack([np.full(n, setup["centre"][0]), y, np.zeros(n), -speed, np.zeros(n)], axis=1)
    a = settling_cylinder_2d.analyse(setup, hist)
    assert abs(a["u_terminal"] / u_end - 1.0) < 2e-4
    assert 3e-3 < a["ripple_in_window"] < 5e-3
    assert a["window_full_cell"]
    assert abs(a["t_95"] - math.log(20.0) * tau) < 0.1 * tau
    assert abs(a["wall_factor"] - settling_cylinder_2d.factor_from_speed(0.25, a["u_terminal"])) < 1e-15
