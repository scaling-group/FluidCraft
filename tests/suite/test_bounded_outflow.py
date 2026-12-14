"""The cold plate line: the outflow option of the bounded step and MC0.

* ``correct(u, live)`` with every cell live is the old correction up to rounding;
* on MC0's plates, which run out through the outflow side, ``outflow="live"`` keeps the projection's
  right-hand side compatible (its sum over the live cells vanishes to rounding) and the solves converge,
  while the old correction leaves a sum of the order of the outflow faces over dead cells;
* the default leaves the step as it was (checked bit for bit on two commits).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.flows import plane_poiseuille
from fluidcraft.ref import boundary
from fluidcraft.ref.boundary import make_bounded_immersed_step, make_outflow, poisson_weights
from fluidcraft.ref.poisson import dead_cells, make_preconditioner


def _from_rest(cfg):
    """Zero velocity with the inflow set: the first projection has the whole inflow to balance."""
    grid = cfg["grid"]
    return boundary.make_fill(grid, cfg["bc"])(tuple(jnp.zeros(grid.shape) for _ in range(grid.ndim)))


def _setup(n=8, depth=0, mode="live"):
    cfg = plane_poiseuille.configure(n, depth=depth)
    imm = plane_poiseuille.immersion(cfg)
    mu = poisson_weights(imm, cfg["grid"])
    live = jnp.logical_not(dead_cells(mu))
    precond = make_preconditioner(mu, cfg["h"], "mg", cfg["grid"].periodic)
    step = make_bounded_immersed_step(cfg["grid"], cfg["nu"], cfg["dt"], cfg["bc"], tol=1e-10,
                                      maxiter=200, outflow=mode)
    return cfg, imm, live, precond, step


def test_correct_with_every_cell_live_is_the_old_correction():
    cfg = plane_poiseuille.configure(8)
    grid = cfg["grid"]
    _, correct = make_outflow(grid, cfg["bc"])
    rng = np.random.default_rng(3)
    u = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    old = correct(u)
    new = correct(u, jnp.ones(grid.shape, dtype=bool))
    for a, b in zip(old, new):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=0, atol=1e-13)


def test_live_correction_closes_the_flux_of_the_live_region():
    cfg, imm, live, _, _ = _setup()
    grid = cfg["grid"]
    _, correct = make_outflow(grid, cfg["bc"])
    rng = np.random.default_rng(5)
    u = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    fixed = correct(u, live)
    assert abs(float(boundary.net_outflux(fixed, grid, live))) < 1e-12
    # faces over dead cells are left as they were
    g, n = grid.ghost[0], grid.cells[0]
    dead_out = ~np.asarray(live)[g + n - 1]
    np.testing.assert_array_equal(np.asarray(fixed[0])[g + n][dead_out], np.asarray(u[0])[g + n][dead_out])


@pytest.mark.parametrize("depth", [0, 4])
def test_live_mode_keeps_the_projection_compatible(depth):
    cfg, imm, live, precond, step = _setup(depth=depth)
    u, phi = _from_rest(cfg), jnp.zeros(cfg["grid"].shape)
    go = jax.jit(lambda u, phi: step(u, phi, imm, precond))
    for _ in range(5):
        u, phi, st = go(u, phi)
        for key in ("mixed1", "mixed2"):
            assert float(plane_poiseuille.compatibility(st[key], imm, live, cfg["h"])) <= 1e-12
        assert int(st["iterations"].max()) < 200
    assert bool(jnp.all(jnp.isfinite(u[0])))


def test_old_correction_is_incompatible_on_the_plates():
    cfg, imm, live, precond, step = _setup(mode="all")
    u, phi = _from_rest(cfg), jnp.zeros(cfg["grid"].shape)
    _, _, st = jax.jit(lambda u, phi: step(u, phi, imm, precond))(u, phi)
    assert float(plane_poiseuille.compatibility(st["mixed1"], imm, live, cfg["h"])) > 1e-6


def test_unknown_outflow_mode_is_refused():
    cfg = plane_poiseuille.configure(8)
    with pytest.raises(ValueError):
        make_bounded_immersed_step(cfg["grid"], cfg["nu"], cfg["dt"], cfg["bc"], outflow="some")
    with pytest.raises(ValueError):
        boundary.make_bounded_pressure(cfg["grid"], cfg["nu"], cfg["bc"], outflow="some")


def test_mc0_short_run_reports():
    cfg = plane_poiseuille.configure(8)
    out = plane_poiseuille.simulate(cfg, "live", t_max=2.0, t_min=1.0, log=lambda s: None)
    assert out["finite"] and out["compat"] <= 1e-12
    for key in ("slope", "error", "momentum_balance", "leak", "bounded_pressure", "predicted_error"):
        assert key in out
    # n = 8: the 3-cell read-out is defined, the 4-cell one has no core cell and is reported as nan
    assert np.isfinite(out["slope_readout"]) and out["slope_readout_cells"] > 0
    assert np.isnan(out["slope_readout4"]) and out["slope_readout4_cells"] == 0


def test_pressure_slope_reads_a_linear_potential_and_flags_an_empty_core():
    for n, defined4 in ((8, False), (12, True)):
        cfg = plane_poiseuille.configure(n)
        x = np.broadcast_to(cfg["grid"].centres()[0], cfg["grid"].shape)
        out = plane_poiseuille.pressure_slope(cfg, -0.37 * x + 2.0)
        for key in ("slope", "slope_all_fluid", "slope_readout") + (("slope_readout4",) if defined4 else ()):
            assert abs(out[key] / -0.37 - 1.0) < 1e-12 and out[f"{key}_cells"] > 0
        if not defined4:
            assert np.isnan(out["slope_readout4"]) and out["slope_readout4_cells"] == 0


# ----------------------------------------------------------------------------- MC2: the duct series

def test_duct_series_solves_the_equation_and_meets_the_walls():
    from fluidcraft.cases.flows import duct_poiseuille_3d
    a, b = 0.5, 1.5
    d = 1e-3
    y = np.linspace(-0.4, 0.4, 9)[:, None]
    z = np.linspace(-1.3, 1.3, 9)[None, :]
    u = lambda yy, zz: duct_poiseuille_3d.series(yy, zz, a, b)
    lap = (u(y + d, z) + u(y - d, z) + u(y, z + d) + u(y, z - d) - 4.0 * u(y, z)) / d ** 2
    np.testing.assert_allclose(lap, -1.0, rtol=0, atol=1e-5)
    walls = np.concatenate([u(np.full(7, a), np.linspace(-b, b, 7)), u(np.full(7, -a), np.linspace(-b, b, 7)),
                            u(np.linspace(-a, a, 7), np.full(7, b)), u(np.linspace(-a, a, 7), np.full(7, -b))])
    assert np.abs(walls).max() < 1e-10


def test_duct_flow_rate_and_face_means_integrate_the_series():
    from fluidcraft.cases.flows import duct_poiseuille_3d
    a, b = 0.5, 1.5
    ny, nz = 201, 601
    y = np.linspace(-a, a, ny)
    z = np.linspace(-b, b, nz)
    u = duct_poiseuille_3d.series(y[:, None], z[None, :], a, b)
    wy = np.full(ny, 2.0); wy[1:-1:2] = 4.0; wy[0] = wy[-1] = 1.0
    wz = np.full(nz, 2.0); wz[1:-1:2] = 4.0; wz[0] = wz[-1] = 1.0
    q = (y[1] - y[0]) / 3 * (z[1] - z[0]) / 3 * (wy[:, None] * wz[None, :] * u).sum()
    assert abs(q / duct_poiseuille_3d.flow_rate(a, b) - 1.0) < 1e-7
    # one face straddling a wall: the exact mean over the part inside the duct, divided by the whole face
    y0, y1, z0, z1 = 0.45, 0.55, 1.0, 1.1
    yy = np.linspace(y0, a, 201)
    zz = np.linspace(z0, z1, 201)
    inner = np.trapezoid(np.trapezoid(duct_poiseuille_3d.series(yy[:, None], zz[None, :], a, b), zz, axis=1), yy)
    assert abs(duct_poiseuille_3d.face_mean(y0, y1, z0, z1, a, b) - inner / ((y1 - y0) * (z1 - z0))) < 1e-6


def test_wide_duct_tends_to_parallel_plates():
    from fluidcraft.cases.flows import duct_poiseuille_3d
    a, b = 0.5, 500.0
    q = duct_poiseuille_3d.flow_rate(a, b)
    dh = 4.0 * (2 * a) * (2 * b) / (2.0 * (2 * a + 2 * b))
    u = q / (4.0 * a * b)
    f_re = 2.0 * 1.0 * dh * dh / u
    assert abs(f_re / 96.0 - 1.0) < 2e-3


def test_mc2_configuration_carries_the_exact_flux():
    from fluidcraft.cases.flows import duct_poiseuille_3d
    cfg = duct_poiseuille_3d.configure(4)
    grid = cfg["grid"]
    ux = np.broadcast_to(cfg["bc"][0][0].velocity(grid.faces(0))[0], grid.shape)
    g = grid.ghost
    plane = ux[g[0], g[1]:g[1] + grid.cells[1], g[2]:g[2] + grid.cells[2]]
    assert abs(plane.sum() * cfg["h"] ** 2 / (duct_poiseuille_3d.W * duct_poiseuille_3d.ASPECT * duct_poiseuille_3d.W) - 1.0) < 1e-9


def test_hoisted_compile_gives_the_same_run():
    cfg = plane_poiseuille.configure(8)
    a = plane_poiseuille.simulate(cfg, "live", t_max=2.0, t_min=1.0, log=lambda s: None, hoist=True)
    b = plane_poiseuille.simulate(cfg, "live", t_max=2.0, t_min=1.0, log=lambda s: None, hoist=False)
    # the same jaxpr; XLA may round differently once the arrays are arguments (1e-14)
    for key in ("slope", "bulk_mid"):
        assert abs(a[key] / b[key] - 1.0) < 1e-12
    assert a["cg_max"] == b["cg_max"]


# ----------------------------------------------------------------------------- prescribed-face and outflow options

def test_weighted_correction_closes_the_flux_and_spares_dead_faces():
    cfg, imm, live, _, _ = _setup()
    grid = cfg["grid"]
    _, correct = make_outflow(grid, cfg["bc"])
    rng = np.random.default_rng(7)
    u = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    fixed = correct(u, live, imm.mu0)
    assert abs(float(boundary.net_outflux(fixed, grid, live))) < 1e-12
    g, n = grid.ghost[0], grid.cells[0]
    zero = np.asarray(imm.mu0[0])[g + n] == 0.0
    np.testing.assert_array_equal(np.asarray(fixed[0])[g + n][zero], np.asarray(u[0])[g + n][zero])


def test_kept_prescribed_faces_hold_the_inflow():
    cfg = plane_poiseuille.configure(8)
    grid = cfg["grid"]
    imm = plane_poiseuille.immersion(cfg)
    mu = poisson_weights(imm, grid)
    precond = make_preconditioner(mu, cfg["h"], "mg", grid.periodic)
    fill = boundary.make_fill(grid, cfg["bc"])
    u = _from_rest(cfg)
    g = grid.ghost[0]
    for mode in ("mixed", "kept"):
        step = make_bounded_immersed_step(grid, cfg["nu"], cfg["dt"], cfg["bc"], outflow="live", prescribed=mode)
        _, _, st = step(u, jnp.zeros(grid.shape), imm, precond)
        inflow = np.asarray(fill(st["mixed1"])[0])[g]
        if mode == "kept":
            np.testing.assert_array_equal(np.asarray(st["mixed1"][0])[g], inflow)
    with pytest.raises(ValueError):
        make_bounded_immersed_step(grid, cfg["nu"], cfg["dt"], cfg["bc"], prescribed="some")


def test_default_choices_are_the_old_step():
    cfg, imm, live, precond, _ = _setup()
    grid = cfg["grid"]
    u, phi = _from_rest(cfg), jnp.zeros(grid.shape)
    a = make_bounded_immersed_step(grid, cfg["nu"], cfg["dt"], cfg["bc"], outflow="live")(u, phi, imm, precond)
    b = make_bounded_immersed_step(grid, cfg["nu"], cfg["dt"], cfg["bc"], outflow="live",
                                   prescribed="mixed")(u, phi, imm, precond)
    for x, y in zip(a[0], b[0]):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


# ----------------------------------------------------------------------------- compatible CG (option C)

def test_compatible_cg_matches_the_plain_cg_up_to_a_constant():
    from fluidcraft.ref.poisson import solve_weighted
    cfg, imm, live, precond, _ = _setup()
    grid, h = cfg["grid"], cfg["h"]
    mu = poisson_weights(imm, grid)
    rng = np.random.default_rng(11)
    r = jnp.where(live, jnp.asarray(rng.standard_normal(grid.shape)), 0.0)
    r = jnp.where(live, r - jnp.sum(r) / jnp.sum(live), 0.0)
    a, ka, _ = solve_weighted(r, mu, h, precond=precond, periodic=grid.periodic)
    b, kb, rel = solve_weighted(r, mu, h, precond=precond, periodic=grid.periodic, compatible=True)
    assert float(rel) <= 1e-10
    d = np.asarray(jnp.where(live, a - b, 0.0))[np.asarray(live)]
    assert np.ptp(d) <= 1e-8 * float(jnp.max(jnp.abs(a)))


def test_compatible_cg_converges_on_the_corner_case():
    """MC2, W/h = 16, sub-cell position 0.8, wall shift, aligned: the stage-2 solve of step 1 diverged."""
    from fluidcraft.cases.flows import duct_poiseuille_3d
    cfg = duct_poiseuille_3d.configure(16, offset=0.8, shift=True, align=16)
    grid = cfg["grid"]
    imm = plane_poiseuille.immersion(cfg)
    mu = poisson_weights(imm, grid)
    precond = make_preconditioner(mu, cfg["h"], "mg", grid.periodic)
    step = make_bounded_immersed_step(grid, cfg["nu"], cfg["dt"], cfg["bc"], tol=1e-10, maxiter=500,
                                      outflow="live", compatible=True)
    _, _, st = jax.jit(lambda u, p: step(u, p, imm, precond))(plane_poiseuille.initial(cfg), jnp.zeros(grid.shape))
    assert int(st["iterations"].max()) < 50
    assert float(jnp.max(jnp.abs(st["phi2"]))) < 1.0
