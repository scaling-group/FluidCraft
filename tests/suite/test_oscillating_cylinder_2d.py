"""B3 (Dütsch et al. 1998) and the prescribed-motion step: bookkeeping checks and a short coarse run."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.bodies import oscillating_cylinder_2d
from fluidcraft.ref import bdim
from fluidcraft.ref.boundary import Side, make_bounded_immersed_step, make_fill
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.prescribed_rigid import PrescribedBody, hydrodynamic_force, make_prescribed_step

WALLS = ((Side("wall"), Side("wall")), (Side("wall"), Side("wall")))


def _disc(radius):
    def sdf(points, xc):
        dx, dy = points[0] - xc[0], points[1] - xc[1]
        r = jnp.hypot(dx, dy)
        rs = jnp.where(r > 0.0, r, 1.0)
        return r - radius, (dx / rs, dy / rs)
    return sdf


def test_body_at_rest_is_the_bounded_step():
    """Position constant, velocity zero: the fields are those of ``make_bounded_immersed_step``.

    The geometry measured outside a compiled function is ``bdim.measure`` bit for bit. Inside the
    compiled step XLA fuses the distance and kernel arithmetic with the step and rounds it
    differently (5.6e-16 in ``mu0`` on a CPU), so the
    fields agree to rounding and not bit for bit.
    """
    grid = Grid.bounded((40, 24), 0.05, align=8)
    nu, dt, xc = 0.02, 0.01, (0.8, 0.6)
    bc = ((Side("inflow", lambda p: (np.ones_like(p[1]), np.zeros_like(p[1]))), Side("outflow", speed=1.0)),
          (Side("slip"), Side("slip")))
    sdf = _disc(0.2)
    body = PrescribedBody(sdf, position=lambda t: (jnp.asarray(xc[0]), jnp.asarray(xc[1])),
                          velocity=lambda t: jnp.zeros(3) * t)
    moving = make_prescribed_step(grid, nu, dt, bc, body)
    fixed = make_bounded_immersed_step(grid, nu, dt, bc)
    imm = bdim.measure(grid, lambda p: sdf(p, xc), lambda p: (jnp.zeros_like(p[0]), jnp.zeros_like(p[0])))
    eager = moving.geometry(jnp.asarray(0.0))[0]
    for name in ("mu0", "mu1n", "body"):
        for a, b in zip(jax.tree_util.tree_leaves(getattr(eager, name)),
                        jax.tree_util.tree_leaves(getattr(imm, name))):
            assert np.array_equal(np.asarray(a), np.asarray(b)), name
    fill = make_fill(grid, bc)
    u0 = fill((jnp.ones(grid.shape), jnp.zeros(grid.shape)))
    zero = jnp.zeros(grid.shape)

    @jax.jit
    def run_moving(u, phi):
        for k in range(3):
            u, phi, _ = moving(u, phi, jnp.asarray(k * dt))
        return u, phi

    @jax.jit
    def run_fixed(u, phi):
        for _ in range(3):
            u, phi, _ = fixed(u, phi, imm)
        return u, phi

    ua, pa = run_moving(u0, zero)
    ub, pb = run_fixed(u0, zero)
    for a, b in zip(ua + (pa,), ub + (pb,)):
        assert float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) < 1e-13


def test_body_moving_with_a_uniform_stream_feels_no_force():
    """Periodic box, fluid and body at the same constant velocity: nothing changes, no impulse."""
    grid = Grid.bounded((32, 32), 1.0 / 16, periodic=(True, True))
    v = (0.3, -0.2)
    body = PrescribedBody(_disc(0.3), position=lambda t: (1.0 + v[0] * t, 1.0 + v[1] * t),
                          velocity=lambda t: jnp.asarray([v[0], v[1], 0.0]) + 0.0 * t)
    step = jax.jit(make_prescribed_step(grid, 0.01, 0.02, (None, None), body))
    u = (jnp.full(grid.shape, v[0]), jnp.full(grid.shape, v[1]))
    phi = jnp.zeros(grid.shape)
    for k in range(4):
        u, phi, out = step(u, phi, jnp.asarray(k * 0.02))
        assert float(jnp.max(jnp.abs(out["impulse"]))) < 1e-13
    assert float(jnp.max(jnp.abs(u[0] - v[0]))) < 1e-13 and float(jnp.max(jnp.abs(u[1] - v[1]))) < 1e-13
    # the discrete inertia of the field inside the body is the disc's area to a few per cent on this grid
    assert abs(float(out["mass"][0, 0]) - math.pi * 0.09) < 0.03 * math.pi * 0.09


def test_accelerating_cylinder_feels_its_added_mass():
    """Constant acceleration from rest at low viscosity: F = -m_a a, m_a = pi R^2 (1 + blockage).

    The first step gives the potential-flow value. Over the next steps the BDIM band, mixed again
    every step, lets the force drift by O(h) (the drift B14 documents for the free body); on this
    grid of D/h = 12 it reaches 1.18 pi R^2 a at the fourth step.
    """
    radius, accel, nu, dt = 0.5, 1.0, 1e-4, 0.005
    grid = Grid.bounded((120, 120), 1.0 / 12, align=8)          # 10 D square, D/h = 12
    centre = 0.5 * grid.lengths[0]
    body = PrescribedBody(_disc(radius), position=lambda t: (centre + 0.5 * accel * t * t, jnp.asarray(centre)),
                          velocity=lambda t: jnp.stack([accel * t, 0.0 * t, 0.0 * t]))
    step = jax.jit(make_prescribed_step(grid, nu, dt, WALLS, body))
    u = (jnp.zeros(grid.shape), jnp.zeros(grid.shape))
    phi = jnp.zeros(grid.shape)
    area = math.pi * radius**2
    forces = []
    for k in range(4):
        u, phi, out = step(u, phi, jnp.asarray(k * dt))
        q0, q1 = jnp.asarray([accel * k * dt, 0.0, 0.0]), jnp.asarray([accel * (k + 1) * dt, 0.0, 0.0])
        f = hydrodynamic_force(out["impulse"], q0, q1, jnp.diag(jnp.asarray([area, area, 0.0])), dt)
        forces.append(float(f[0]))
        assert abs(float(f[1])) < 1e-10
    # potential flow in a concentric circle of the box's area gives 1.6% more than pi R^2
    assert -1.04 * area * accel < forces[0] < -1.00 * area * accel, forces
    for f in forces[1:]:
        assert -1.25 * area * accel < f < forces[0], forces


def test_coefficients_recover_a_morison_force():
    kc, spp = 5.0, 480
    dt = kc / spp
    t = (np.arange(2 * spp) + 0.5) * dt
    c_d, c_i = oscillating_cylinder_2d.coefficients(t, oscillating_cylinder_2d.morison(t, 2.09, 1.45, kc), kc)
    assert abs(c_d - 2.09) < 1e-6 and abs(c_i - 1.45) < 1e-12
    # leaving the inertia of the enclosed field out raises c_i by exactly 1
    accel = oscillating_cylinder_2d.U_MAX * oscillating_cylinder_2d.omega(kc) * np.sin(oscillating_cylinder_2d.omega(kc) * t)
    _, raw = oscillating_cylinder_2d.coefficients(t, oscillating_cylinder_2d.morison(t, 2.09, 1.45, kc) - oscillating_cylinder_2d.AREA * accel, kc)
    assert abs(raw - 2.45) < 1e-12


def test_grid_family_and_time_steps():
    for d, stored in ((32, 512), (64, 1024), (128, 2048)):
        grid = oscillating_cylinder_2d.make_grid(d)
        assert grid.shape == (stored, stored) and grid.cells == (int(15.5 * d),) * 2
    assert oscillating_cylinder_2d.make_grid(32, 15.5, "periodic").shape == (496, 496)
    assert oscillating_cylinder_2d.make_grid(32, 7.75).shape == (256, 256) and oscillating_cylinder_2d.make_grid(32, 31.0).shape == (1024, 1024)
    assert [oscillating_cylinder_2d.steps_per_period("re100kc5", d) for d in (32, 64, 128)] == [1644, 3288, 6576]
    assert [oscillating_cylinder_2d.steps_per_period("re35kc1", d) for d in (32, 64, 128)] == [948, 1896, 3792]
    for case, (re, kc) in oscillating_cylinder_2d.PARAMETERS.items():
        sigma = (1.0 / re) * (kc / oscillating_cylinder_2d.steps_per_period(case, 128)) * 128**2
        assert 0.12 < sigma < 0.126


def test_names_are_distinct():
    base = oscillating_cylinder_2d.run_name("re100kc5", 32)
    assert base == "b3_re100kc5_d32_quick"                       # the default scheme is named
    assert oscillating_cylinder_2d.run_name("re100kc5", 32, conv="central") == "b3_re100kc5_d32"      # the names of the recorded runs
    assert oscillating_cylinder_2d.run_name("re100kc5", 32, spp=1644, periods=10) == base
    names = {base, oscillating_cylinder_2d.run_name("re100kc5", 32, domain=31.0), oscillating_cylinder_2d.run_name("re100kc5", 32, bc="periodic"),
             oscillating_cylinder_2d.run_name("re100kc5", 32, spp=3288), oscillating_cylinder_2d.run_name("re100kc5", 32, wall_shift=True),
             oscillating_cylinder_2d.run_name("re100kc5", 32, tol=1e-8), oscillating_cylinder_2d.run_name("re100kc5", 32, scheme="hf_c1")}
    assert len(names) == 7


def test_short_coarse_run():
    """One period on D/h = 8 in a 7.75 D box: finite, divergence-free, coefficients of the right size."""
    sim = oscillating_cylinder_2d.simulate("re100kc5", 8, domain=7.75, periods=1, spp=240)
    rep = oscillating_cylinder_2d.report(sim)
    a = rep["analysis"]
    assert sim["done"] and sim["finite"] and a["full_periods"] == 1
    assert rep["max_div"] < 1e-8
    assert 1.5 < a["c_d"] < 3.5 and 1.0 < a["c_i"] < 2.0, (a["c_d"], a["c_i"])
    # the inertia term uses the velocity difference of the step, whose projection on sin(w t) at
    # the step middles is the exact one times sin(w dt / 2) / (w dt / 2)
    half = math.pi / 240
    assert abs(a["c_i_raw"] - a["c_i"] - math.sin(half) / half) < 1e-9
    assert a["last_period"]["fy_max_abs"] < 1e-8
    assert set(rep["profile_digest"]) == {"180", "210", "330"}
    prof = sim["profiles"]["180"]["-0.6"]
    assert len(prof["y_u1"]) == 32 and len(prof["y_u2"]) == 33
    assert rep["profile_digest"]["180"]["-0.6"]["u1_asymmetry_max"] < 1e-8
    assert set(rep["deviation"]) == set(oscillating_cylinder_2d.REFERENCE["re100kc5"])


def test_checkpoint_resumes_the_same_run(tmp_path):
    whole = oscillating_cylinder_2d.simulate("re100kc5", 8, domain=7.75, periods=1, spp=120)
    ck = tmp_path / "ck.npz"
    part = oscillating_cylinder_2d.simulate("re100kc5", 8, domain=7.75, periods=1, spp=120, budget=0.0, checkpoint=ck)
    assert not part["done"] and part["blocks_done"] == 1 and ck.exists()
    rest = oscillating_cylinder_2d.simulate("re100kc5", 8, domain=7.75, periods=1, spp=120, checkpoint=ck)
    assert rest["done"] and rest["resumed"]
    assert np.array_equal(rest["history"]["impulse"], whole["history"]["impulse"])
    assert rest["profiles"]["180"] == whole["profiles"]["180"]
