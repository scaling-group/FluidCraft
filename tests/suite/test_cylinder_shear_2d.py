"""V1: the torque-free cylinder in simple shear (fluidcraft.cases.bodies.cylinder_shear_2d)."""

import jax
import numpy as np
import pytest

from fluidcraft.cases.bodies import cylinder_shear_2d

gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="thousands of 2D steps: run in the GPU jobs")


# --------------------------------------------------------------------------- the case definition

@pytest.mark.parametrize("n", [16, 32, 64])
def test_grid_levels(n):
    st = cylinder_shear_2d.configure(cylinder_shear_2d.DA_RE, n)
    grid = st["grid"]
    assert grid.cells == (32 * n, 4 * n) and grid.periodic == (True, False) and grid.ghost[0] == 0
    assert st["height"] == 4.0 and st["length"] == 32.0 and st["wall_speed"] == 2.0
    assert cylinder_shear_2d._coarsest(grid.shape[0]) * cylinder_shear_2d._coarsest(grid.shape[1]) <= cylinder_shear_2d.DENSE_MAX
    # the centre is a grid node
    for c in st["centre"]:
        assert abs(c * n - round(c * n)) < 1e-12
    # diffusion sets the step on these levels: the same sigma on each
    assert abs(st["sigma"] - 0.125) < 1e-12
    assert st["dt"] <= cylinder_shear_2d.CFL * grid.h / st["wall_speed"] + 1e-15
    assert st["window_steps"] == int(np.ceil(0.1 * 16.0 / (0.125 * grid.h ** 2) - 1e-9))


def test_confinement_and_length():
    st = cylinder_shear_2d.configure(0.04675, 8, kappa=0.25)
    assert st["grid"].cells == (512, 64) and st["height"] == 8.0 and st["wall_speed"] == 4.0
    st = cylinder_shear_2d.configure(1.0, 16, lh=4.0)
    assert st["grid"].cells == (256, 64) and st["centre"] == (8.0, 2.0)
    with pytest.raises(ValueError):
        cylinder_shear_2d.configure(1.0, 5, kappa=0.3)          # H / h = 33.33


def test_levels_at_one_sigma():
    """At Re_G = 25 the coarsest level is limited by the wall speed; ``sigma`` puts the others on its value."""
    coarse = cylinder_shear_2d.configure(25.0, 16)
    assert abs(coarse["sigma"] - 0.08) < 1e-12 and coarse["sigma_fixed"] is None
    for n in (32, 64):
        st = cylinder_shear_2d.configure(25.0, n, sigma=0.08)
        assert abs(st["sigma"] - 0.08) < 1e-12 and st["sigma_fixed"] == 0.08
        assert abs(st["dt"] - 0.08 * st["h"] ** 2 * 25.0) < 1e-15
    with pytest.raises(ValueError):
        cylinder_shear_2d.configure(25.0, 32, sigma=0.2)


def test_run_names_and_specs():
    o = cylinder_shear_2d.parse("re=9.792,n=32")
    assert o["re"] == 9.792 and o["n"] == 32 and o["options"] == {} and o["max_windows"] == cylinder_shear_2d.MAX_WINDOWS
    assert cylinder_shear_2d.run_name(o["re"], o["n"], o["options"]) == "v1_k0.5_re9.792_n32_quick"
    assert cylinder_shear_2d.run_name(9.792, 32, {"conv": "central"}) == "v1_k0.5_re9.792_n32"
    o = cylinder_shear_2d.parse("re=0.04675,n=16,kappa=0.25,lh=4,sigma=0.1,tol=1e-10,omega0=0,conv=central,maxw=5")
    assert o["max_windows"] == 5
    assert cylinder_shear_2d.run_name(o["re"], o["n"], o["options"]) == "v1_k0.25_re0.04675_n16_lh4_s0.1_tol1e-10_w0"
    with pytest.raises(ValueError):
        cylinder_shear_2d.parse("re=1,n=8,bogus=1")


def test_steady_criterion_and_remaining_change():
    rows = [(100.0, -0.40, 1e-2, 1e-2), (200.0, -0.41, 1e-4, 3e-7), (300.0, -0.41, 5e-7, 2e-7)]
    assert cylinder_shear_2d.is_steady(rows) and not cylinder_shear_2d.is_steady(rows[:2])
    assert not cylinder_shear_2d.is_steady(rows, min_windows=4)
    assert not cylinder_shear_2d.is_steady(rows[:2] + [(300.0, -0.41, 5e-7, 2e-6)])      # the field still changes
    rem = cylinder_shear_2d.remaining_change(rows)
    assert abs(rem["ratio"] - 5e-3) < 1e-15 and abs(rem["remaining"] - 5e-7 * 5e-3 / (1.0 - 5e-3)) < 1e-20
    assert cylinder_shear_2d.remaining_change(rows[:1]) == {"ratio": None, "remaining": None}
    growing = [(1.0, -0.4, 1e-6, 0.0), (2.0, -0.4, 2e-6, 0.0)]
    assert cylinder_shear_2d.remaining_change(growing)["remaining"] is None


def test_sources_at_their_points():
    low = cylinder_shear_2d.compare(cylinder_shear_2d.configure(0.048, 16), 0.4192)
    assert abs(low["D&A low Reynolds number"]["relative"]) < 1e-12
    assert low["Pan et al. plateau"]["reference"] == 0.420
    five = cylinder_shear_2d.compare(cylinder_shear_2d.configure(cylinder_shear_2d.DA_RE, 16), 0.38)
    assert len(five) == 5 and {round(v["reference"], 4) for v in five.values()} == {0.3816, 0.3829, 0.3796, 0.379}
    assert cylinder_shear_2d.compare(cylinder_shear_2d.configure(16.0, 16), 0.3) == {}
    quarter = cylinder_shear_2d.compare(cylinder_shear_2d.configure(0.04675, 8, kappa=0.25), 0.482)
    assert abs(quarter["D&A low Reynolds number"]["relative"]) < 1e-12


# --------------------------------------------------------------------------- the step

def test_translation_is_held_and_rotation_is_free():
    """Five steps: the centre and the translational velocities stay exactly where they were, the rotation answers."""
    setup = cylinder_shear_2d.configure(1.0, 4, lh=2.0, omega0=0.0)
    init, runner, change = cylinder_shear_2d.build(setup, 5)
    state = cylinder_shear_2d.with_extra(init, setup["grid"], 0, setup["dt"])
    state, rows, k = runner(state, 5)
    assert int(k) == 5 and np.all(np.isfinite(np.asarray(rows)))
    assert [float(c) for c in state[2]] == list(setup["centre"])
    q = np.asarray(state[3])
    assert q[0] == 0.0 and q[1] == 0.0 and q[2] < 0.0          # clockwise, with the shear
    assert float(change(state[0], init[0])) > 0.0
    # the walls: the tangential velocity at the two boundaries is the wall speed (ghost = 2 V - inner)
    ux, g, ny = np.asarray(state[0][0]), setup["ghost"][1], setup["cells"][1]
    assert np.allclose(0.5 * (ux[:, g - 1] + ux[:, g]), -setup["wall_speed"], rtol=0.0, atol=1e-13)
    assert np.allclose(0.5 * (ux[:, g + ny - 1] + ux[:, g + ny]), setup["wall_speed"], rtol=0.0, atol=1e-13)


def test_quick_smoke_run():
    rep = cylinder_shear_2d.run(quick=True)
    assert rep["passed"], rep["checks"]
    assert rep["ended"] == "window limit" and rep["result"]["windows"] == 2
    assert rep["steps"] == 2 * rep["setup"]["window_steps"]


@gpu_only
def test_smoke_run():
    rep = cylinder_shear_2d.run()
    assert rep["passed"], rep["checks"]
    assert rep["result"]["windows"] == 3 and rep["cg"]["residual_max"] < 1e-7
