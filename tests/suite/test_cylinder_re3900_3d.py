"""CYL3D (cylinder with a periodic span): grid layout, the readouts on synthetic fields, and one short run on the
reference layer (a spanwise-uniform start stays uniform; finite forces)."""

import math

import numpy as np
import pytest

from fluidcraft.cases.flows import cylinder_re3900_3d
from fluidcraft.ref.multigrid import _coarsen_flags


def _coarsest(shape):
    while any(_coarsen_flags(shape)):
        shape = tuple(n // 2 if f else n for n, f in zip(shape, _coarsen_flags(shape)))
    return shape


@pytest.mark.parametrize("re, span, nz, yside", [(3900, math.pi, 96, "periodic"), (3900, math.pi, 160, "periodic"),
                                                 (190, 3.96, 96, "slip"), (260, 0.822, 32, "slip")])
def test_plan_grids_fit_the_cuda_layout(re, span, nz, yside):
    cfg = cylinder_re3900_3d.configure(re, span=span, nz=nz, path="ref")
    grid = cfg["grid"]
    assert cfg["yside"] == yside
    cylinder_re3900_3d.check_cuda_layout(grid)
    assert grid.shape[0] % 32 == 0
    assert grid.periodic == (False, yside == "periodic", True)
    assert abs(grid.lengths[2] - span) < 1e-12                      # the span is exact
    assert abs(cfg["d_over_h"] - nz / span) < 1e-9
    box = cylinder_re3900_3d.BOXES[cylinder_re3900_3d.defaults(re)["box"]]
    assert grid.lengths[0] >= box["up"] + box["down"] and grid.lengths[1] >= box["lat"] - 1e-9
    assert cylinder_re3900_3d.centre(grid, cfg["up"])[0] == box["up"]
    assert math.prod(_coarsest(grid.shape)) <= 4096
    assert cfg["per_unit"] * cfg["dt"] == pytest.approx(1.0)
    assert cfg["dt"] <= 0.25 * grid.h + 1e-15


def test_span_cells_and_the_twod_precursor():
    assert cylinder_re3900_3d.span_cells(math.pi, 32, None, 32) == 96
    assert cylinder_re3900_3d.span_cells(math.pi, 48, None, 32) == 160
    with pytest.raises(ValueError):
        cylinder_re3900_3d.span_cells(1.0, None, 40, 32)
    full = cylinder_re3900_3d.configure(190, span=3.96, nz=96, path="ref")
    pre = cylinder_re3900_3d.configure(190, span=3.96, nz=96, twod=True, path="ref")
    assert pre["nz"] == 32 and pre["h"] == full["h"] and pre["p3"] == 0.0
    assert pre["grid"].shape[:2] == full["grid"].shape[:2]
    with pytest.raises(ValueError):
        cylinder_re3900_3d.check_cuda_layout(cylinder_re3900_3d.configure(**dict(cylinder_re3900_3d.QUICK))["grid"])


def test_spanwise_energy_of_uniform_and_single_mode_fields():
    nx, ny, nz, h = 6, 5, 16, 0.1
    rng = np.random.default_rng(0)
    base = rng.normal(size=(nx, ny, 1))
    uniform = [np.broadcast_to(base + c, (nx, ny, nz)) for c in (1.0, 0.0)] + [np.zeros((nx, ny, nz))]
    e = cylinder_re3900_3d.spanwise_energy(uniform, h)
    assert e["e3"] < 1e-28 and np.all(e["ek"] < 1e-28) and e["ew"] < 1e-28
    z = (np.arange(nz) + 0.5) * h
    a, k = 0.3, 2
    mode = a * np.cos(2.0 * math.pi * k * z / (nz * h) + 0.4)
    comps = [uniform[0] + mode, uniform[1], uniform[2] + 0.5 * mode]
    e = cylinder_re3900_3d.spanwise_energy(comps, h)
    exact = (1.0 + 0.25) * 0.5 * a * a * nx * ny * nz * h ** 3
    assert e["e3"] == pytest.approx(exact, rel=1e-12)
    assert e["ek"][k - 1] == pytest.approx(exact, rel=1e-12)
    assert np.sum(np.delete(e["ek"], k - 1)) < 1e-12 * exact
    assert e["ew"] == pytest.approx(0.25 * 0.5 * a * a * nx * ny * nz * h ** 3, rel=1e-12)
    # the Nyquist mode is counted once
    nyq = [uniform[0] + a * np.cos(math.pi * np.arange(nz)), uniform[1], uniform[2]]
    e = cylinder_re3900_3d.spanwise_energy(nyq, h, modes=nz // 2)
    assert e["ek"][nz // 2 - 1] == pytest.approx(e["e3"], rel=1e-12)


@pytest.mark.parametrize("sigma", [0.012, -0.012, 0.0])
def test_growth_rate_of_a_modulated_exponential(sigma):
    t = np.arange(0.0, 400.0, 0.5)
    e = 1e-6 * np.exp(2.0 * sigma * t) * (1.0 + 0.5 * np.sin(2.0 * math.pi * 0.19 * t))
    g = cylinder_re3900_3d.growth_rate(t, e, 200.0)
    assert g["sigma_e"] == pytest.approx(2.0 * sigma, abs=5e-4)
    assert g["sigma_a"] == pytest.approx(0.5 * g["sigma_e"])
    state = cylinder_re3900_3d.classify(g["sigma_e"], 1e-2)
    assert state == {1: "growing", -1: "decaying", 0: "saturated 3D"}[int(np.sign(sigma))]
    blocks = cylinder_re3900_3d.growth_blocks(t, e, 50.0)
    assert len(blocks) == 8 and all(abs(b["sigma_e"] - 2.0 * sigma) < 2e-3 for b in blocks)
    assert cylinder_re3900_3d.classify(0.0, 1e-9) == "2D"


def test_recirculation_length_of_a_synthetic_centreline():
    xb, lr = 5.5, 1.37
    x = np.arange(0.0, 20.0, 0.02) + 0.01
    u = np.where(x <= xb, 0.0, 0.8 * (x - xb) * (x - xb - lr) / (1.0 + (x - xb) ** 2))
    got, umin = cylinder_re3900_3d.recirculation_length(x, u, xb)
    assert got == pytest.approx(lr, abs=1e-4)
    assert umin < 0.0
    assert cylinder_re3900_3d.recirculation_length(x, np.abs(u), xb) == (None, 0.0)


def test_strouhal_of_a_sine_lift():
    t = np.arange(0.0, 300.0, 0.01)
    cl = 0.4 * np.sin(2.0 * math.pi * 0.21 * t + 0.3) + 0.05
    s = cylinder_re3900_3d.strouhal(t, cl)
    assert s["st"] == pytest.approx(0.21, rel=1e-3)
    assert s["st_spectrum"] == pytest.approx(0.21, rel=5e-3)


def test_expectations_from_henderson():
    assert cylinder_re3900_3d.expectation(180, 3.96)["expected"] == "decays"
    assert cylinder_re3900_3d.expectation(190, 3.96)["expected"] == "grows"
    assert cylinder_re3900_3d.expectation(230, 3.96)["expected"] == "grows"
    assert cylinder_re3900_3d.expectation(255, 0.822)["expected"] == "decays"
    assert cylinder_re3900_3d.expectation(260, 0.822)["expected"] == "grows"
    assert cylinder_re3900_3d.expectation(230, 0.822)["expected"] == "decays"
    assert cylinder_re3900_3d.expectation(280, 0.822)["expected"] == "grows"
    assert "Table 2" in cylinder_re3900_3d.expectation(190, 3.96)["basis"]


def test_pressure_and_centreline_readouts_on_linear_fields():
    cfg = cylinder_re3900_3d.configure(**dict(cylinder_re3900_3d.QUICK))
    grid = cfg["grid"]
    c = cylinder_re3900_3d.centre(grid, cfg["up"])
    x, y, _ = grid.centres()
    a = 0.7
    out = cylinder_re3900_3d.pressure_readouts(grid, c, a * x + 0.0 * y)
    assert out["p_base"] == pytest.approx(a * (c[0] + 0.5), abs=1e-12)  # quadratic extrapolation: exact on a line
    assert out["p_in"] == pytest.approx(a * 0.5 * grid.h, abs=1e-12)
    assert out["p_side"] == pytest.approx(a * c[0], abs=1e-12)
    xf = grid.faces(0)[0]
    u = (np.sin(xf), np.zeros(grid.shape), np.zeros(grid.shape))
    xs, line = cylinder_re3900_3d.centreline_u(grid, c, u)
    assert xs.size == grid.cells[0]
    h = grid.h
    assert np.allclose(line, 0.5 * (np.sin(xs - 0.5 * h) + np.sin(xs + 0.5 * h)), atol=1e-14)


def test_broadcast_restart_from_a_uniform_state(tmp_path):
    cfg = cylinder_re3900_3d.configure(**dict(cylinder_re3900_3d.QUICK))
    grid = cfg["grid"]
    c = cylinder_re3900_3d.centre(grid, cfg["up"])
    u = cylinder_re3900_3d.initial_velocity(grid, c, 0.3, 0.0, 1)
    rec = cylinder_re3900_3d._empty_record(grid.cells[0])
    path = tmp_path / "state.npz"
    cylinder_re3900_3d.save_state(path, cfg, grid, u, np.zeros(grid.shape), 3.0, 48, rec)
    wide = cylinder_re3900_3d.make_grid(grid.h, cfg["up"], cfg["down"], cfg["lat"], cfg["yside"], 2 * grid.cells[2], cfg["align"])
    u2, phi2, t, step, saved, mode, spread = cylinder_re3900_3d.load_state(path, wide)
    assert mode == "broadcast" and saved is None and (t, step) == (3.0, 48) and spread == 0.0
    assert u2[1].shape == wide.shape and np.array_equal(u2[1][..., 0], np.asarray(u[1])[..., 0])
    _, _, _, _, saved3, mode3, _ = cylinder_re3900_3d.load_state(path, grid)
    assert mode3 == "exact" and set(saved3) == set(rec)
    seeded = cylinder_re3900_3d.initial_velocity(grid, c, 0.3, 1e-2, 2)
    cylinder_re3900_3d.save_state(path, cfg, grid, seeded, np.zeros(grid.shape), 3.0, 48, rec)
    with pytest.raises(ValueError, match="not uniform in z"):
        cylinder_re3900_3d.load_state(path, wide)


@pytest.fixture(scope="module")
def quick():
    return cylinder_re3900_3d.quick_run(0.0)


def test_quick_run_keeps_a_uniform_span_uniform(quick):
    sim = quick["sim"]
    u = sim["final_u"]
    assert sim["finite"] and sim["steps"] == 16
    # uniform to the pressure solver's level (the multigrid smoother is not symmetric in z): about 2e-13 here
    assert cylinder_re3900_3d.z_spread(u) < cylinder_re3900_3d.UNIFORM_TOL
    assert np.max(np.abs(np.asarray(u[2]))) < cylinder_re3900_3d.UNIFORM_TOL
    rec = sim["record"]
    assert np.max(np.abs(rec["cz"])) < 1e-10
    assert np.all(rec["e3"] < 1e-20) and np.all(rec["e3"] / rec["ewake"] < 1e-20)


def test_quick_run_forces_are_finite(quick):
    sim = quick["sim"]
    rec = sim["record"]
    assert rec["cd"].size == 16 and np.all(np.isfinite(rec["cd"])) and np.all(np.isfinite(rec["cy"]))
    # an impulsively started cylinder: positive drag, well above its periodic value early on
    assert 0.5 < rec["cd"][-1] < 50.0, rec["cd"][-1]
    assert sim["max_div"] < 1e-8
    assert abs(sim["net_outflux"]) < 1e-12
    report = cylinder_re3900_3d.summarize(sim, quick["cfg"])
    assert np.isfinite(report["analysis"]["c_d_mean"]) and np.isfinite(report["analysis"]["minus_c_pb"])
