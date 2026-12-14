"""FDA benchmark nozzle (fluidcraft.cases.flows.fda_nozzle_3d): geometry, grid family, inflow flux, the reference table, a quick run."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.flows import fda_nozzle_3d
from fluidcraft.ref.bdim import measure
from fluidcraft.ref.multigrid import DENSE_MAX


def test_geometry_constants_are_the_fda_nozzle():
    assert fda_nozzle_3d.R_PIPE * fda_nozzle_3d.D_M == pytest.approx(0.006) and fda_nozzle_3d.R_THROAT * fda_nozzle_3d.D_M == pytest.approx(0.002)
    assert fda_nozzle_3d.Z_THROAT * fda_nozzle_3d.D_M == pytest.approx(-0.040)
    assert fda_nozzle_3d.Z_CONE * fda_nozzle_3d.D_M == pytest.approx(-0.062685)
    half_angle = math.degrees(math.atan((fda_nozzle_3d.R_PIPE - fda_nozzle_3d.R_THROAT) / fda_nozzle_3d.L_CONE))
    assert half_angle == pytest.approx(10.0, abs=1e-3)           # 20 degrees included
    assert fda_nozzle_3d.STATIONS == pytest.approx((-22, -16, -12, -5, -2, 0, 2, 4, 6, 8, 15, 20))
    # Re_t 500: the mean throat velocity and the flow rate of Stewart et al. (2012), table 1
    ut = fda_nozzle_3d.u_throat_m_s(500)
    assert ut == pytest.approx(0.4143, abs=1e-4)
    assert ut * math.pi * (0.5 * fda_nozzle_3d.D_M) ** 2 == pytest.approx(fda_nozzle_3d.FLOW_RATES[500], rel=1e-3)


@pytest.mark.parametrize("z, r", [(-25.0, 1.5), (fda_nozzle_3d.Z_CONE - 1e-9, 1.5), (fda_nozzle_3d.Z_CONE, 1.5),
                                  (0.5 * (fda_nozzle_3d.Z_CONE + fda_nozzle_3d.Z_THROAT), 1.0), (fda_nozzle_3d.Z_THROAT, 0.5), (-5.0, 0.5),
                                  (-1e-9, 0.5), (0.0, 1.5), (20.0, 1.5)])
def test_wall_radius(z, r):
    assert float(fda_nozzle_3d.wall_radius(z)) == pytest.approx(r, abs=1e-8)


def _sdf_at(z, r, phi=0.3):
    sdf = fda_nozzle_3d.nozzle_sdf(-26.0, (2.0, 2.0), 78.0)
    pts = (np.array([z + 26.0]), np.array([2.0 + r * math.cos(phi)]), np.array([2.0 + r * math.sin(phi)]))
    d, n = sdf(pts)
    return float(d[0]), [float(c[0]) for c in n]


def test_signed_distance_is_exact_in_the_meridian_plane():
    assert _sdf_at(-5.0, 0.0)[0] == pytest.approx(0.5)            # throat axis
    assert _sdf_at(-5.0, 0.7)[0] == pytest.approx(-0.2)           # in the solid around the throat
    assert _sdf_at(-20.0, 1.2)[0] == pytest.approx(0.3)           # inlet pipe
    assert _sdf_at(0.3, 1.0)[0] == pytest.approx(0.3)             # nearest the expansion's face
    assert _sdf_at(-0.2, 1.0)[0] == pytest.approx(-0.2)           # inside the step, nearest its face
    assert _sdf_at(0.3, 0.2)[0] == pytest.approx(math.hypot(0.3, 0.3))   # nearest the expansion's edge
    # in the cone: the perpendicular distance (R(z) - r) cos(half angle), the normal across the cone wall
    zc = 0.5 * (fda_nozzle_3d.Z_CONE + fda_nozzle_3d.Z_THROAT)
    ang = math.atan((fda_nozzle_3d.R_PIPE - fda_nozzle_3d.R_THROAT) / fda_nozzle_3d.L_CONE)
    d, n = _sdf_at(zc, 0.8)
    assert d == pytest.approx((1.0 - 0.8) * math.cos(ang), rel=1e-12)
    nr = n[1] * math.cos(0.3) + n[2] * math.sin(0.3)
    assert n[0] == pytest.approx(-math.sin(ang)) and nr == pytest.approx(-math.cos(ang))
    # gradient of the distance: unit length away from the axis
    for z, r in ((-20.0, 1.0), (zc, 1.3), (5.0, 2.0), (-12.0, 0.1)):
        assert math.hypot(*_sdf_at(z, r)[1]) == pytest.approx(1.0)


def test_area_and_volume_of_the_immersed_nozzle():
    """The fluid volume (cells inside the wall) and the BDIM area sum_faces mu0 h^2 of axial face planes against the
    nozzle's exact volume and cross-section areas."""
    n = 16
    grid = fda_nozzle_3d.make_grid(n)
    yc, zc = fda_nozzle_3d.axis_centre(grid)
    sdf = fda_nozzle_3d.nozzle_sdf(fda_nozzle_3d.Z_IN, (yc, zc), grid.lengths[0])
    d, _ = sdf(tuple(jnp.asarray(p) for p in grid.centres()))
    inside = np.asarray(d) > 0.0
    vol = float(np.sum(inside & grid.cell_mask())) * grid.h ** 3
    # cell centres counted in a circle of 24 cells radius: the lattice-count error of a disc stays in every slice
    assert vol == pytest.approx(fda_nozzle_3d.nozzle_volume(fda_nozzle_3d.Z_IN, fda_nozzle_3d.Z_OUT), rel=5e-3)
    imm = measure(grid, sdf, fda_nozzle_3d.at_rest, fda_nozzle_3d.EPS_CELLS)
    mu0 = np.asarray(imm.mu0[0])
    g = grid.ghost
    for z in (-22.0, -13.0, -12.0, -5.0, 10.0):
        i = g[0] + int(round((z - fda_nozzle_3d.Z_IN) * n))
        area = float(np.sum(mu0[i][grid.interior[1], grid.interior[2]])) * grid.h ** 2
        exact = math.pi * float(fda_nozzle_3d.wall_radius(z)) ** 2
        assert area == pytest.approx(exact, rel=0.03), z


@pytest.mark.parametrize("n", [8, 16, 24, 32, 40])
def test_grid_family_pads_and_halves(n):
    grid = fda_nozzle_3d.make_grid(n)
    assert grid.lengths[0] == pytest.approx(fda_nozzle_3d.Z_OUT - fda_nozzle_3d.Z_IN)
    assert grid.cells[1] == grid.cells[2] and grid.cells[1] % 2 == 0
    pad = 0.5 * (grid.cells[1] - 2 * fda_nozzle_3d.R_PIPE * n)
    assert pad >= fda_nozzle_3d.PAD_CELLS
    assert grid.shape[1] % fda_nozzle_3d.CROSS_ALIGN == 0 and grid.shape[0] % 16 == 0
    assert fda_nozzle_3d.coarsest(grid.shape) <= DENSE_MAX


@pytest.mark.parametrize("n, re", [(8, 500.0), (16, 500.0), (16, 2000.0)])
def test_inflow_flux_matches_the_throat_reynolds_number(n, re):
    """The discrete volume flux through the inflow plane is pi / 4 (U_t d^2), so the mean throat velocity is 1 and
    Re_t = 1 / nu; zero outside the pipe."""
    grid = fda_nozzle_3d.make_grid(n)
    ux = fda_nozzle_3d.inflow_profile(grid)(grid.faces(0))[0]
    plane = ux[grid.ghost[0]][grid.interior[1], grid.interior[2]]
    flux = float(plane.sum()) * grid.h ** 2
    assert flux == pytest.approx(math.pi / 4.0, rel=1e-12)
    yc, zc = fda_nozzle_3d.axis_centre(grid)
    _, y, z = grid.faces(0)
    r = np.hypot(y - yc, z - zc)[grid.ghost[0]][grid.interior[1], grid.interior[2]]
    assert np.all(plane[r >= fda_nozzle_3d.R_PIPE] == 0.0) and plane.min() >= 0.0
    assert abs(fda_nozzle_3d.inflow_scale(grid) - 1.0) < 0.01
    # in SI: Q = U_t pi d^2 / 4 with U_t = Re mu / (rho d)
    q_si = flux * fda_nozzle_3d.u_throat_m_s(re) * fda_nozzle_3d.D_M ** 2
    assert re == pytest.approx(fda_nozzle_3d.RHO * q_si / (math.pi / 4.0 * fda_nozzle_3d.D_M ** 2) * fda_nozzle_3d.D_M / fda_nozzle_3d.MU)
    dt, per_unit = fda_nozzle_3d.fixed_dt(grid, 1.0 / re)
    assert per_unit == 8 * n and dt * per_unit == pytest.approx(1.0)


def test_reference_table_is_consistent():
    ref = fda_nozzle_3d.reference_nd(500)
    zs = [c[0] for c in ref["centreline"]]
    assert zs == sorted(zs) and set(fda_nozzle_3d.STATIONS) <= set(zs)
    # the upstream centreline is close to the Poiseuille value 2 (1/9) of the pipe
    assert ref["centreline"][0][1] == pytest.approx(2.0 / 9.0, rel=0.06)
    # the throat values exceed the pipe's, below the fully developed 2
    assert max(c[1] for c in ref["centreline"]) < 2.0
    for z, pts in ref["profiles"].items():
        rw = float(fda_nozzle_3d.wall_radius(z if z != 0.0 else -1e-12))
        assert all(0.0 <= r <= max(rw, fda_nozzle_3d.R_PIPE) + 1e-9 for r, _ in pts), z
    cp = ref["cp"]
    assert cp["laminar_cfd_upstream"][0] < cp["experiment_upstream"]
    assert set(fda_nozzle_3d.PROFILE_STATIONS) == set(ref["profiles"])


def test_spec_parsing():
    opts = fda_nozzle_3d.parse_spec("d=24,re=500,tmax=80,shift=0,budget=30,init=a.npz")
    assert opts == {"d": 24, "re": 500.0, "t_max": 80.0, "wall_shift": False, "budget": 1800.0,
                    "init_from": "a.npz"}
    assert fda_nozzle_3d.run_name(opts) == "fda_re500_d24_bdim"
    assert fda_nozzle_3d.run_name(fda_nozzle_3d.parse_spec("d=16,re=500")) == "fda_re500_d16"
    assert fda_nozzle_3d.run_name(fda_nozzle_3d.parse_spec("d=16,conv=central")) == "fda_re500_d16_central"
    quick = fda_nozzle_3d.parse_spec("quick=1")
    assert quick["d"] == fda_nozzle_3d.QUICK["d"] and quick["t_max"] == fda_nozzle_3d.QUICK["tmax"]
    with pytest.raises(SystemExit):
        fda_nozzle_3d.parse_spec("re=500")


def test_quick_run_is_finite_and_conserves_mass(tmp_path):
    rep = fda_nozzle_3d.run(quick=True)
    res = rep["result"]
    assert rep["passed"], rep["checks"]
    assert res["steps"] == 4 and res["finite"]
    # every cross-section carries the inflow's volume flux (the projection's tolerance), the boundary balances
    assert res["flux_error_max"] < 1e-8
    assert abs(res["net_outflux"]) < 1e-10
    assert res["max_div"] < 1e-8
    # the throat speeds the flow up: centreline velocity above the pipe's Poiseuille peak 2/9
    st = res["stations"]
    u = dict(zip(st["z"], st["u_c"]))
    assert u[-5.0] > 1.0 and u[-16.0] < 0.5
    assert res["comparison"] is not None and res["comparison"]["centreline"]


def test_state_interpolation_follows_the_nozzle_frame(tmp_path):
    """A state saved on one grid and read on a grid of another spacing, box width and inflow plane keeps the field
    in the nozzle's frame: a field linear in (z, y - y_axis, z - z_axis) comes back exactly."""
    a = fda_nozzle_3d.make_grid(4, -18.0, 6.0)
    b = fda_nozzle_3d.make_grid(8, -16.0, 4.0)
    assert a.lengths[1] != b.lengths[1]

    def linear(grid, z_in):
        yc, zc = fda_nozzle_3d.axis_centre(grid)
        x, y, z = grid.faces(0)
        return 1.0 + 0.1 * (x + z_in) + 0.2 * (y - yc) + 0.3 * (z - zc)

    u = (jnp.asarray(linear(a, -18.0)), jnp.zeros(a.shape), jnp.zeros(a.shape))
    path = tmp_path / "s.npz"
    fda_nozzle_3d.save_state(path, a, u, jnp.zeros(a.shape), 1.0, 10, -18.0)
    ub, _, t, steps, interpolated = fda_nozzle_3d.load_state(path, b, -16.0)
    assert interpolated and t == 0.0 and steps == 0
    sel = b.face_mask(0)
    assert np.max(np.abs(np.asarray(ub[0])[sel] - linear(b, -16.0)[sel])) < 1e-12
    ua, _, t, steps, interpolated = fda_nozzle_3d.load_state(path, a, -18.0)
    assert not interpolated and t == 1.0 and steps == 10
    assert np.array_equal(np.asarray(ua[0]), np.asarray(u[0]))
