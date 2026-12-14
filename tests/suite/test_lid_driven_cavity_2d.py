"""LDC: the 2D lid-driven square cavity (fluidcraft.cases.flows.lid_driven_cavity_2d)."""

import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.flows import lid_driven_cavity_2d


def _discrete_field(cfg, psi_fn):
    """MAC velocities from a stream function sampled on the nodes: u = dpsi/dy, v = -dpsi/dx (discretely)."""
    grid, h = cfg["grid"], cfg["h"]
    g0, g1 = grid.ghost
    xu, yu = grid.faces(0)
    xv, yv = grid.faces(1)
    u = (psi_fn(xu, yu + 0.5 * h) - psi_fn(xu, yu - 0.5 * h)) / h
    v = -(psi_fn(xv + 0.5 * h, yv) - psi_fn(xv - 0.5 * h, yv)) / h
    return u, v


def _bowl(x, y):
    return (np.sin(np.pi * x) * np.sin(np.pi * y)) ** 2


# --------------------------------------------------------------------------- boundary values


def test_lid_boundary_values():
    cfg = lid_driven_cavity_2d.configure(100.0, 16)
    grid = cfg["grid"]
    parts = lid_driven_cavity_2d.build(cfg)
    rng = np.random.default_rng(0)
    u = parts["fill"]((jnp.asarray(rng.normal(size=grid.shape)), jnp.asarray(rng.normal(size=grid.shape))))
    un, vn = np.asarray(u[0]), np.asarray(u[1])
    g0, g1 = grid.ghost
    n = cfg["n"]
    cols = slice(g0 + 1, g0 + n)                 # interior x-faces along the lid
    # the lid: the mean of the top cell and the first ghost above is U = 1; no flux through it
    assert np.allclose(0.5 * (un[cols, g1 + n - 1] + un[cols, g1 + n]), 1.0, atol=1e-14)
    assert np.allclose(vn[g0:g0 + n, g1 + n], 0.0, atol=1e-14)
    # the bottom wall at rest
    assert np.allclose(0.5 * (un[cols, g1] + un[cols, g1 - 1]), 0.0, atol=1e-14)
    assert np.allclose(vn[g0:g0 + n, g1], 0.0, atol=1e-14)
    # the side walls at rest: no normal flow, tangential v meets zero
    rows = slice(g1 + 1, g1 + n)
    for i_wall, i_ghost, i_in in ((g0, g0 - 1, g0), (g0 + n, g0 + n, g0 + n - 1)):
        assert np.allclose(un[i_wall, g1:g1 + n], 0.0, atol=1e-14)
        assert np.allclose(0.5 * (vn[i_ghost, rows] + vn[i_in, rows]), 0.0, atol=1e-14)
    # the centreline helper carries the wall values
    lines = lid_driven_cavity_2d.centrelines(cfg, u)
    assert lines["u"][0] == 0.0 and lines["u"][-1] == 1.0 and lines["v"][0] == 0.0 and lines["v"][-1] == 0.0


def test_lid_vorticity_second_order():
    """du/dy on the lid from (8 U - 9 u_1 + u_2) / (3 h) is exact for a quadratic profile in y."""
    cfg = lid_driven_cavity_2d.configure(100.0, 16)
    grid = cfg["grid"]
    xu, yu = grid.faces(0)
    a, b = 2.5, -1.5                               # u = 1 + a (y - 1) + b (y - 1)^2, du/dy(1) = a
    u0 = 1.0 + a * (yu - 1.0) + b * (yu - 1.0) ** 2
    x, w = lid_driven_cavity_2d.lid_vorticity(cfg, (jnp.asarray(u0), jnp.zeros(grid.shape)))
    assert np.allclose(w, a, rtol=0, atol=1e-11) and len(x) == cfg["n"] - 1


# --------------------------------------------------------------------------- stream function and vorticity


def test_stream_function_of_a_known_field():
    cfg = lid_driven_cavity_2d.configure(100.0, 32)
    u, v = _discrete_field(cfg, _bowl)
    field = (jnp.asarray(u), jnp.asarray(v))
    nodes = lid_driven_cavity_2d.fields_on_nodes(cfg, field)
    n, h = cfg["n"], cfg["h"]
    xn, yn = np.meshgrid(np.arange(n + 1) * h, np.arange(n + 1) * h, indexing="ij")
    assert np.max(np.abs(nodes["psi"] - _bowl(xn, yn))) < 1e-12
    # the field is discretely divergence-free
    assert lid_driven_cavity_2d.max_divergence(cfg, field) < 1e-10
    # omega = du/dy - dv/dx = lap psi (Ghia's sign) at the interior nodes, to second order
    lap = 2.0 * np.pi**2 * (np.cos(2 * np.pi * xn) * np.sin(np.pi * yn) ** 2
                            + np.cos(2 * np.pi * yn) * np.sin(np.pi * xn) ** 2)
    err = np.max(np.abs(nodes["omega"][1:n, 1:n] - lap[1:n, 1:n]))
    assert err < 0.05 * np.max(np.abs(lap))


def test_primary_vortex_refinement():
    """A quadratic bowl whose minimum is off the nodes: the fit finds the minimum and its value."""
    cfg = lid_driven_cavity_2d.configure(100.0, 32)
    n, h = cfg["n"], cfg["h"]
    xn, yn = np.meshgrid(np.arange(n + 1) * h, np.arange(n + 1) * h, indexing="ij")
    xc, yc = 0.6123, 0.7351
    psi = -0.1 + 0.3 * (xn - xc) ** 2 + 0.5 * (yn - yc) ** 2 + 0.1 * (xn - xc) * (yn - yc)
    omega = 2.0 + xn - yn
    pv = lid_driven_cavity_2d.primary_vortex(cfg, {"psi": psi, "omega": omega})
    assert abs(pv["psi"] + 0.1) < 1e-12
    assert np.allclose(pv["centre"], (xc, yc), atol=1e-10)
    assert abs(pv["omega"] - (2.0 + xc - yc)) < 1e-10


def test_interpolation_and_extremum():
    xs = np.linspace(0.0, 1.0, 11)
    f = lambda x: 1.0 - 3.0 * x + 2.0 * x**2 - 0.5 * x**3
    q = np.array([0.03, 0.47, 0.5, 0.99])
    assert np.allclose(lid_driven_cavity_2d.lagrange(xs, f(xs), q), f(q), atol=1e-13)
    val, pos = lid_driven_cavity_2d.extremum(xs, -(xs - 0.4321) ** 2 + 0.3, "max")
    assert abs(pos - 0.4321) < 1e-4 and abs(val - 0.3) < 1e-8


# --------------------------------------------------------------------------- sources


def test_botella_mirroring():
    b = lid_driven_cavity_2d.botella_in_our_frame(1000)
    ghia_x = lid_driven_cavity_2d.ghia_y(lid_driven_cavity_2d.GHIA_V_POINTS)
    x, v = b["v_horizontal"]
    # the mirrored positions are Ghia's 129-grid points (printed to four decimals)
    assert np.max(np.abs(x - ghia_x)) < 1e-4
    # and the mirrored values are within 0.02 of Ghia's
    ghia_v = np.asarray(lid_driven_cavity_2d.GHIA_V[1000])
    inner = (x > 0.0) & (x < 1.0)
    assert np.max(np.abs(v[inner] - ghia_v[inner])) < 0.02
    y, u = b["u_vertical"]
    assert u[0] == 1.0 and u[-1] == 0.0                       # the lid in +x after the mirror
    assert np.max(np.abs(u - np.asarray(lid_driven_cavity_2d.GHIA_U[1000]))) < 0.01
    # lid vorticity: their x = 0.9375 is our 0.0625
    xl, wl = b["lid"]
    k = int(np.argmin(np.abs(xl - 0.0625)))
    assert wl[k] == 72.63795 and abs(wl[k] - lid_driven_cavity_2d.GHIA_LID[1000][0]) < 0.05 * wl[k]
    psi, omega, centre = b["primary"]
    assert psi == -0.1189366 and omega == 2.067753
    assert np.allclose(centre, (0.5308, 0.5652), atol=1e-12)
    assert b["u_min"] == (-0.3885698, 0.1717)
    assert np.allclose(b["v_max"], (0.3769447, 0.1578)) and np.allclose(b["v_min"], (-0.5270771, 0.9092))
    b100 = lid_driven_cavity_2d.botella_in_our_frame(100)
    assert np.allclose(b100["v_max"], (0.1795728, 0.2370)) and np.allclose(b100["v_min"], (-0.2538030, 0.8104))
    assert "u_vertical" not in b100 and lid_driven_cavity_2d.botella_in_our_frame(400) == {}


def test_tables_consistent():
    for re in lid_driven_cavity_2d.GHIA_RE:
        assert len(lid_driven_cavity_2d.GHIA_U[re]) == len(lid_driven_cavity_2d.GHIA_U_POINTS) and len(lid_driven_cavity_2d.GHIA_V[re]) == len(lid_driven_cavity_2d.GHIA_V_POINTS)
        assert len(lid_driven_cavity_2d.GHIA_LID[re]) == 15
        assert lid_driven_cavity_2d.GHIA_U[re][0] == 1.0 and lid_driven_cavity_2d.GHIA_U[re][-1] == 0.0
    for re in lid_driven_cavity_2d.ERTURK_U:
        assert len(lid_driven_cavity_2d.ERTURK_U[re]) == len(lid_driven_cavity_2d.ERTURK_U_Y) and len(lid_driven_cavity_2d.ERTURK_V[re]) == len(lid_driven_cavity_2d.ERTURK_V_X)
        assert lid_driven_cavity_2d.ERTURK_PRIMARY[re][1] < 0.0           # their vorticity sign


def test_parse():
    o = lid_driven_cavity_2d.parse("n=128,re=1000,t=50,conv=central")
    assert o == {"re": 1000.0, "n": 128, "quick": False, "t_max": 50.0, "conv": "central"}
    o = lid_driven_cavity_2d.parse("quick=1")
    assert o["n"] == lid_driven_cavity_2d.QUICK["n"] and o["re"] == 100.0 and o["quick"]
    with pytest.raises(ValueError):
        lid_driven_cavity_2d.parse("n=64,re=100,bogus=1")
    with pytest.raises(ValueError):
        lid_driven_cavity_2d.configure(100.0, 33)


# --------------------------------------------------------------------------- the quick run


def test_quick_run_finite_and_divergence_free(tmp_path):
    rep = lid_driven_cavity_2d.run_one(100.0, 16, out_dir=tmp_path, t_max=0.5, quick=True)
    assert rep["finite"] and rep["mode"] == "fixed" and not rep["report_only"]
    m = rep["measured"]
    assert m["max_divergence"] < 1e-7
    assert m["psi_lid_max"] < 1e-10                         # no net flux through a vertical line
    assert m["primary"]["psi"] < 0.0 and m["primary"]["omega"] > 0.0
    assert set(rep["compare"]) == {"ghia", "botella"}
    assert rep["compare"]["ghia"]["u_vertical"]["scored_points"] == 15
    assert (tmp_path / f"{rep['name']}.json").exists() and (tmp_path / "fields" / f"{rep['name']}.npz").exists()
    # the same configuration averaged over the last 0.3 time units (the compiled runner is reused)
    avg = lid_driven_cavity_2d.run_one(100.0, 16, t_max=0.5, mode="average", average=0.3)
    assert avg["finite"] and avg["mode"] == "average" and avg["measured"]["max_divergence"] < 1e-7
    steps, kept, dt = avg["run"]["steps"], avg["run"]["averaged_steps"], avg["config"]["dt"]
    assert 0 < kept < steps and abs(kept * dt - 0.3) <= dt + 1e-12
    # a kept field interpolated onto a finer grid (no marching)
    cfg = lid_driven_cavity_2d.configure(100.0, 32)
    u, t = lid_driven_cavity_2d.load_start(rep["field"], cfg, lid_driven_cavity_2d.build(cfg))
    assert t > 0.0 and all(np.all(np.isfinite(np.asarray(a))) for a in u)
    z = np.load(rep["field"])
    coarse = lid_driven_cavity_2d.centrelines(lid_driven_cavity_2d.configure(100.0, 16), (jnp.asarray(z["u0"]), jnp.asarray(z["u1"])))
    fine = lid_driven_cavity_2d.centrelines(cfg, u)
    assert np.max(np.abs(fine["u"] - np.interp(fine["y"], coarse["y"], coarse["u"]))) < 0.05


def test_report_only_from_7500():
    assert lid_driven_cavity_2d.default_mode(7500.0) == "average" and lid_driven_cavity_2d.default_mode(10000.0) == "average"
    assert lid_driven_cavity_2d.default_mode(5000.0) == "steady" and lid_driven_cavity_2d.default_mode(7500.0, quick=True) == "fixed"
    cfg = lid_driven_cavity_2d.configure(7500.0, 32)
    u, v = _discrete_field(cfg, lambda x, y: -0.5 * _bowl(x, y))
    m = lid_driven_cavity_2d.measure_state(cfg, (jnp.asarray(u), jnp.asarray(v)))
    cmp = lid_driven_cavity_2d.compare(7500.0, m)
    assert set(cmp) == {"ghia", "erturk"}
    # Erturk's vorticity is compared with its sign flipped
    assert cmp["erturk"]["primary"]["omega"]["reference"] == -lid_driven_cavity_2d.ERTURK_PRIMARY[7500][1] > 0.0
    assert set(lid_driven_cavity_2d.compare(2500.0, m)) == {"erturk"} and lid_driven_cavity_2d.compare(200.0, m) == {}
