"""B1 on small grids: second order in space (2D and 3D) and in time.

B1 measures the formal second order of the central step on smooth exact solutions and names the central
scheme (``taylor_green.CONVECTION``): QUICK's convection error has another order and a larger constant on coarse
grids. The default scheme has a test of its own below, which locks its error instead of an order window.
"""

from fluidcraft.cases.flows import taylor_green_abc
from fluidcraft.ref import ops


def test_taylor_green_spatial_order():
    r = taylor_green_abc.spatial_convergence(2, (16, 32, 64), nu=0.01, t_end=0.5, cfl=0.25)
    for key in ("l2_u", "linf_u", "l2_p"):
        assert 1.9 <= r["orders"][key][-1] <= 2.1, (key, r["orders"])


def test_taylor_green_temporal_order():
    r = taylor_green_abc.temporal_convergence(2, 32, nu=0.1, t_end=0.5, steps=(20, 40, 80), steps_ref=640)
    for key in ("l2_u", "l2_p"):
        assert 1.8 <= r["orders"][key][-1] <= 2.2, (key, r["orders"])


def test_abc_3d_spatial_order():
    r = taylor_green_abc.spatial_convergence(3, (8, 16, 32), nu=0.05, t_end=0.25, cfl=0.25)
    for key in ("l2_u", "l2_p"):
        assert 1.85 <= r["orders"][key][-1] <= 2.15, (key, r["orders"])


def test_the_case_names_the_central_scheme():
    assert taylor_green_abc.CONVECTION == "central"
    assert taylor_green_abc.spatial_convergence(2, (16, 32), nu=0.01, t_end=0.1, cfl=0.25)["convection"] == "central"


def test_default_scheme_error_on_the_finest_grids():
    """The default scheme (QUICK) on the same flows: no order window, a bound on the velocity error of the finest
    grid of each test. The bounds are the values of an earlier run (``score/quick_B1_default.json``,
    ``spatial_2d.grids[2].l2_u`` = 8.482e-06 and ``spatial_3d.grids[2].l2_u`` = 5.704e-05) with a margin of about
    20 %; the central scheme has 3.975e-06 and 3.961e-05 there. The pressure error is below the central one."""
    assert ops.DEFAULT_CONVECTION == "quick"
    r2 = taylor_green_abc.spatial_convergence(2, (16, 32, 64), nu=0.01, t_end=0.5, cfl=0.25, convection=None)
    assert r2["convection"] == "quick"
    assert r2["grids"][-1]["l2_u"] < 1.0e-05, r2["grids"][-1]
    assert r2["grids"][-1]["l2_p"] < 5.86e-04, r2["grids"][-1]          # central: 5.861e-04
    r3 = taylor_green_abc.spatial_convergence(3, (8, 16, 32), nu=0.05, t_end=0.25, cfl=0.25, convection=None)
    assert r3["grids"][-1]["l2_u"] < 7.0e-05, r3["grids"][-1]
    assert r3["grids"][-1]["l2_p"] < 8.05e-03, r3["grids"][-1]          # central: 8.048e-03
    # the errors fall with the grid
    for r in (r2, r3):
        errors = [g["l2_u"] for g in r["grids"]]
        assert errors[0] > errors[1] > errors[2]
