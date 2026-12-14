"""B18 (vortex-induced vibration) and the mount and bounded-grid options of the rigid coupling."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import cylinder_added_mass_2d
from fluidcraft.cases.bodies import cylinder_re100_2d
from fluidcraft.ref import ops
from fluidcraft.ref.bdim import measure
from fluidcraft.ref.boundary import Side, make_bounded_immersed_step, make_fill, poisson_weights
from fluidcraft.ref.free_body import Mount, RigidBody, Walls, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid

gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="a long 2D run: minutes on a CPU, run in the GPU jobs")


# --------------------------------------------------------------------------- the case definition

def test_conversions_between_the_two_papers():
    pm = cylinder_re100_2d.case_parameters("pm")
    assert abs(pm["f_n"] - 0.166) < 1e-12 and abs(pm["u_star"] - 100.0 / 16.6) < 1e-12
    assert abs(pm["m_slr"] - 15.708) < 1e-3
    # X_mean = 2 C_D / (pi m* (2 pi F_N)^2) = 0.111 for C_D = 1.90 (P&M table 1: 0.1115)
    assert abs(0.5 * 1.90 / pm["stiffness"] - 0.1112) < 2e-4
    assert pm["dof"] == "xy" and cylinder_re100_2d.case_parameters("pm_y")["dof"] == "y"
    slr = cylinder_re100_2d.case_parameters("slr", mslr=5.0, kstar=4.74)
    assert abs(slr["density_ratio"] - 10.0 / math.pi) < 1e-12
    assert abs(1.0 / (2.0 * math.pi * slr["f_n"]) - 1.03) < 0.005   # U_R of SLR table 2
    zero = cylinder_re100_2d.case_parameters("zero")
    assert zero["density_ratio"] == 0.0 and zero["stiffness"] == 0.0 and zero["damping"] == 0.0
    assert cylinder_re100_2d.case_parameters("fixed")["dof"] == "none"


@pytest.mark.parametrize("d, shape", [(16, (576, 336)), (24, (864, 496)), (32, (1152, 672))])
def test_grid_levels(d, shape):
    st = cylinder_re100_2d.configure("pm", d)
    grid = st["grid"]
    assert grid.shape == shape
    assert grid.cells == (int(35.5 * d), 20 * d)
    assert cylinder_re100_2d._coarsest(shape[0]) * cylinder_re100_2d._coarsest(shape[1]) <= cylinder_re100_2d.DENSE_MAX
    assert abs(st["blockage"] - 0.05) < 1e-15
    # the rest position is a grid node
    for c in st["centre"]:
        assert abs(c * d - round(c * d)) < 1e-12
    assert st["dt"] <= cylinder_re100_2d.CFL * grid.h + 1e-15 and abs(st["sigma"] - st["nu"] * st["dt"] / grid.h ** 2) < 1e-15


def test_ghost_padding_follows_the_coarsest_side():
    grid = cylinder_re100_2d.make_grid(48, coarsest_side=8)
    assert grid.cells == (1704, 960) and grid.shape == (1792, 1024)
    assert cylinder_re100_2d._coarsest(1792) == 7 and cylinder_re100_2d._coarsest(1024) == 4
    # the padding changes neither the spacing nor the interior
    assert cylinder_re100_2d.make_grid(48).cells == grid.cells and cylinder_re100_2d.make_grid(48).h == grid.h
    assert cylinder_re100_2d.run_name("zero", 48, {"coarse": 8, "conv": "central"}) == "b18_zero_d48_c8"


def test_levels_at_one_sigma_share_the_wall_offset():
    """dt = sigma h^2 / nu: the same sigma on every level; the coarsest level's CFL step is that sigma."""
    assert abs(cylinder_re100_2d.configure("zero", 16)["sigma"] - 0.04) < 1e-15
    for d in (24, 32):
        st = cylinder_re100_2d.configure("zero", d, sigma=0.04)
        assert abs(st["sigma"] - 0.04) < 1e-15 and st["sigma_fixed"] == 0.04
        assert abs(st["dt"] - 0.04 * st["h"] ** 2 * 100.0) < 1e-15 and st["dt"] < cylinder_re100_2d.CFL * st["h"]
    assert cylinder_re100_2d.configure("zero", 24)["sigma_fixed"] is None
    with pytest.raises(ValueError):
        cylinder_re100_2d.configure("zero", 32, sigma=0.1)
    o = cylinder_re100_2d.parse("case=zero,d=24,sigma=0.04,coarse=16,conv=central")
    assert cylinder_re100_2d.run_name(o["case"], o["d"], o["options"]) == "b18_zero_d24_s0.04_c16"


def test_run_names_and_specs():
    o = cylinder_re100_2d.parse("case=pm,d=16,cfl=0.125,tfree=40")
    assert o["t_free"] == 40.0 and o["options"] == {"cfl": 0.125}
    # a spec without conv takes the default scheme, which the name carries; central has the names of the recorded runs
    assert cylinder_re100_2d.run_name(o["case"], o["d"], o["options"]) == "b18_pm_d16_cfl0.125_quick"
    assert cylinder_re100_2d.run_name(o["case"], o["d"], {**o["options"], "conv": "central"}) == "b18_pm_d16_cfl0.125"
    assert cylinder_re100_2d.run_name("zero", 24, {"conv": "central"}) == "b18_zero_d24"
    assert cylinder_re100_2d.run_name("slr", 16, {"mslr": 5.0, "kstar": 4.74, "conv": "central"}) == "b18_slr_d16_ms5_k4.74"
    with pytest.raises(ValueError):
        cylinder_re100_2d.parse("case=pm,d=16,bogus=1")


# --------------------------------------------------------------------------- the analysis

def test_analysis_recovers_a_known_response():
    dt, f, a, c, phi = 0.01, 0.156, 0.47, 0.3, math.radians(35.0)
    n = 12000
    steps = np.arange(1, n + 1)
    t_state, t_force = dt * steps, dt * (steps - 0.5)
    omega = 2.0 * math.pi * f
    y = 0.8 + 0.002 * t_state + a * np.sin(omega * t_state)        # a drifting mean, as for k* = 0
    vy = 0.002 + a * omega * np.cos(omega * t_state)
    cl = c * np.sin(omega * t_force + phi)
    cd = 1.7 + 0.1 * np.sin(2.0 * omega * t_force)
    out = cylinder_re100_2d.analyse_window(t_force, cd, cl, t_state, np.zeros(n), y, vy, dt, window=60.0)
    assert out["periodic"] and out["cycles"] >= 8
    assert abs(out["frequency"] - f) < 2e-5
    assert abs(out["a"] - a) < 2e-3                                # the drift over one cycle
    assert abs(out["cd_mean"] - 1.7) < 1e-4 and abs(out["cd_rms"] - 0.1 / math.sqrt(2.0)) < 1e-4
    assert abs(out["cl_amplitude"] - c) < 1e-4 and abs(out["cl_fundamental"] - c) < 1e-3
    assert abs(out["phase_cl_y_deg"] - 35.0) < 0.5
    # SLR eq. (8): c_yw = c_y + (pi / 2) y''
    wake = c * np.exp(1j * phi) - 0.5 * math.pi * a * omega ** 2
    assert abs(out["cl_wake_fundamental"] - abs(wake)) < 2e-3


def test_analysis_of_a_fixed_cylinder_signal():
    dt, f = 0.0125, 0.166
    n = 9000
    t = dt * (np.arange(1, n + 1) - 0.5)
    cl = 0.33 * np.sin(2.0 * math.pi * f * t)
    cd = 1.35 + 0.009 * np.cos(4.0 * math.pi * f * t)
    out = cylinder_re100_2d.analyse_window(t, cd, cl, window=60.0)
    assert abs(out["st"] - f) < 2e-5 and abs(out["cl_amplitude"] - 0.33) < 1e-4
    assert abs(out["cl_rms"] - 0.33 / math.sqrt(2.0)) < 1e-4 and abs(out["cd_mean"] - 1.35) < 1e-5
    assert "a" not in out


def test_comparison_tables_report_every_source():
    setup = {"case": "zero", "k_star": 0.0, "m_slr": 0.0, "stiffness": 0.0}
    analysis = {"fixed": {"periodic": True, "st": 0.165, "cd_mean": 1.34, "cl_amplitude": 0.32,
                          "cl_rms": 0.23},
                "free": {"periodic": True, "a": 0.48, "frequency": 0.157, "cl_amplitude": 1e-12,
                         "cl_wake_amplitude": 0.72, "cd_mean": 1.75}}
    out = cylinder_re100_2d.compare(setup, analysis)
    assert set(out["fixed"]["st"]["sources"]) == set(cylinder_re100_2d.FIXED_SOURCES)
    assert abs(out["fixed"]["cd_mean"]["spread_of_sources"]["range"] - 0.28) < 1e-12
    assert abs(out["slr"]["values"]["a"]["slr"]["difference"] - 0.01) < 1e-12
    assert abs(out["slr"]["values"]["cl_wake"]["slr"]["difference"] - 0.01) < 1e-12
    assert len(out["zero_amplitude"]["sources"]) == 3
    assert "passed" not in out and "within" not in json_keys(out)


def json_keys(obj):
    keys = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k)
            keys |= json_keys(v)
    return keys


# --------------------------------------------------------------------------- the mount (periodic grid, B14's annulus)

def _annulus(n, s, dt, steps, mount=None, force=(0.0, 0.0, 0.0), start=None, tol=1e-10):
    """B14's cylinder inside its concentric outer wall; returns the states' histories."""
    grid = Grid((n, n), cylinder_added_mass_2d.BOX / n)
    body = RigidBody(cylinder_added_mass_2d.body_sdf, s, force)
    step = make_coupled_step(grid, cylinder_added_mass_2d.NU, dt, body, Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity), tol=tol,
                             mount=mount)
    zeros = jnp.zeros(grid.shape)
    start = cylinder_added_mass_2d.CENTRE if start is None else start
    state = ((zeros, zeros), zeros, (jnp.asarray(start[0]), jnp.asarray(start[1])), jnp.zeros(3),
             jnp.zeros(3))
    if mount is not None:
        free = (True,) * 3 if mount.free is None else mount.free
        state = state + (initial_extra(grid, 3, solved=sum(free)),)

    def body_fn(carry, _):
        carry = step(carry)
        out = {"x": jnp.stack(carry[2]), "q": carry[3]}
        if mount is not None:
            out["force"] = carry[5]["force"]
        return carry, out

    final, hist = jax.jit(lambda st: jax.lax.scan(body_fn, st, None, length=steps))(state)
    return final, {k: np.asarray(v) for k, v in hist.items()}


def test_a_mount_without_spring_or_damper_is_the_plain_step():
    """All degrees of freedom free, zero stiffness and damping: the default path to round-off."""
    _, plain = _annulus(32, 0.5, 0.01, 4, force=(1.0, 0.0, 0.0))
    _, mounted = _annulus(32, 0.5, 0.01, 4, force=(1.0, 0.0, 0.0),
                          mount=Mount((0.0, 0.0), (0.0, 0.0), cylinder_added_mass_2d.CENTRE))
    np.testing.assert_allclose(mounted["q"], plain["q"], rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(mounted["x"], plain["x"], rtol=1e-13, atol=1e-13)


def test_locked_degrees_of_freedom_do_not_move():
    mount = Mount((0.0, 0.0), (0.0, 0.0), cylinder_added_mass_2d.CENTRE, free=(True, False, False))
    _, hist = _annulus(32, 0.5, 0.01, 4, force=(1.0, 0.7, 0.3), mount=mount)
    assert np.all(hist["q"][:, 1:] == 0.0) and np.all(hist["x"][:, 1] == cylinder_added_mass_2d.CENTRE[1])
    assert hist["q"][-1, 0] > 0.0
    # the force on the locked transverse direction is still reported (the wall is symmetric: none)
    assert np.all(np.isfinite(hist["force"])) and np.max(np.abs(hist["force"][:, 1])) < 1e-6


def test_spring_period_carries_the_body_mass_and_the_added_mass():
    """A displaced cylinder on a spring in B14's annulus rings; massless or not, with no growth.

    The spring is tuned for a period of 100 steps with the potential-flow added mass. BDIM mixes
    the band again every step, the slip inside it dies out and the cylinder is effectively larger
    (the drift of B14's later steps), so the period is longer: on
    9.6 cells per diameter 1.144 (s = 0) and 1.078 (s = 1). What the mount must get
    right is the body's own mass: the effective masses of the two runs differ by exactly s m.
    """
    n, dt, x0 = 48, 0.01, 0.02
    area = math.pi * cylinder_added_mass_2d.R ** 2
    effective = {}
    for s in (0.0, 1.0):
        stiffness = (2.0 * math.pi) ** 2 * (s * area + cylinder_added_mass_2d.added_mass())
        mount = Mount((stiffness, stiffness), (0.0, 0.0), cylinder_added_mass_2d.CENTRE, free=(True, False, False))
        start = (cylinder_added_mass_2d.CENTRE[0] + x0, cylinder_added_mass_2d.CENTRE[1])
        _, hist = _annulus(n, s, dt, 160, mount=mount, start=start)
        x = hist["x"][:, 0] - cylinder_added_mass_2d.CENTRE[0]
        t = dt * np.arange(1, x.size + 1)
        down = cylinder_re100_2d.upward_crossings(t, -x)
        assert down.size >= 2
        period = float(down[1] - down[0])
        assert 1.0 < period < 1.2, (s, period)
        effective[s] = stiffness * (period / (2.0 * math.pi)) ** 2
        assert np.max(np.abs(x)) <= 1.001 * x0                      # no growth
        assert np.max(np.abs(x[100:])) > 0.5 * x0                   # and it keeps ringing
        if s == 0.0:
            # a massless body: the fluid force equals the spring force at the middle of the step
            xm = 0.5 * (x[1:] + x[:-1])
            np.testing.assert_allclose(hist["force"][1:, 0], stiffness * xm, rtol=0.0, atol=1e-9)
    assert abs(effective[1.0] - effective[0.0] - area) < 0.03 * area, effective


def test_damper_takes_the_energy_out():
    n, dt, x0 = 32, 0.01, 0.02
    m_total = cylinder_added_mass_2d.added_mass()
    stiffness = (2.0 * math.pi) ** 2 * m_total
    critical = 2.0 * math.sqrt(stiffness * m_total)
    free = (True, False, False)
    start = (cylinder_added_mass_2d.CENTRE[0] + x0, cylinder_added_mass_2d.CENTRE[1])
    _, ringing = _annulus(n, 0.0, dt, 120, start=start,
                          mount=Mount((stiffness, stiffness), (0.0, 0.0), cylinder_added_mass_2d.CENTRE, free))
    _, damped = _annulus(n, 0.0, dt, 120, start=start,
                         mount=Mount((stiffness, stiffness), (critical, critical), cylinder_added_mass_2d.CENTRE, free))
    xr, xd = ringing["x"][:, 0] - cylinder_added_mass_2d.CENTRE[0], damped["x"][:, 0] - cylinder_added_mass_2d.CENTRE[0]
    assert np.min(xr) < -0.5 * x0                                   # the undamped one swings through
    assert np.min(xd) > -0.05 * x0 and abs(xd[-1]) < 0.1 * x0       # critical damping: it creeps back


def test_mount_needs_the_schur_mode_and_a_rigid_body():
    grid = Grid((16, 16), cylinder_added_mass_2d.BOX / 16)
    body = RigidBody(cylinder_added_mass_2d.body_sdf, 1.0, (0.0, 0.0, 0.0))
    walls = Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity)
    mount = Mount((1.0, 1.0), (0.0, 0.0), cylinder_added_mass_2d.CENTRE)
    with pytest.raises(ValueError):
        make_coupled_step(grid, 1e-3, 0.01, body, walls, mode="explicit", mount=mount)
    with pytest.raises(ValueError):
        make_coupled_step(grid, 1e-3, 0.01, body, walls, mount=Mount((1.0,), (0.0,), (0.0,)))
    with pytest.raises(ValueError):
        make_coupled_step(grid, 1e-3, 0.01, body, None)


# --------------------------------------------------------------------------- the bounded grid

def _channel(cells=(64, 32), d_cells=6.0):
    h = 1.0 / d_cells
    grid = Grid.bounded(cells, h, align=8)
    centre = (cells[0] * h / 3.0, 0.5 * cells[1] * h)
    return grid, centre, cylinder_re100_2d.boundary_conditions()


def test_bounded_step_with_everything_locked_is_the_bounded_immersed_step():
    """The same fields and the same force as the fixed-geometry step of B2, to round-off."""
    grid, centre, bc = _channel()
    h, nu, dt, steps = grid.h, 0.01, 0.02, 6
    fill = make_fill(grid, bc)
    u0 = fill(cylinder_re100_2d.initial_velocity(grid, centre))

    def fixed_sdf(points):
        d, nrm = cylinder_re100_2d.cylinder_sdf(tuple(jnp.asarray(p) for p in points), centre)
        return np.asarray(d), tuple(np.asarray(c) for c in nrm)

    def at_rest(points):
        return tuple(np.zeros_like(points[0]) for _ in points)

    imm = measure(grid, fixed_sdf, at_rest, 1.0)
    reference = make_bounded_immersed_step(grid, nu, dt, bc)
    mu = poisson_weights(imm, grid)
    own_f = [jnp.asarray(fixed_sdf(grid.faces(d))[0] < 0.5) * 1.0 for d in range(2)]
    own_c = jnp.asarray(fixed_sdf(grid.centres())[0] < 0.5) * 1.0
    vol = h * h

    def impulse(f, mixed, phi):
        out = []
        for j in range(2):
            flux = tuple(mu[d] if d == j else jnp.zeros_like(mu[d]) for d in range(2))
            out.append(vol * ops.fixed_sum(own_f[j] * (mixed[j] - f[j]))
                       + vol * ops.fixed_sum(own_c * phi * ops.divergence(flux, h)))
        return jnp.stack(out)

    @jax.jit
    def run_reference(u):
        def body_fn(carry, _):
            u, phi, st = reference(carry[0], carry[1], imm)
            q = 0.5 * impulse(st["f1"], st["mixed1"], st["phi1"]) + impulse(st["w"], st["mixed2"], st["phi2"])
            return (u, phi), -q / dt

        (u, _), forces = jax.lax.scan(body_fn, (u, jnp.zeros(grid.shape)), None, length=steps)
        return u, forces

    body = RigidBody(cylinder_re100_2d.cylinder_sdf, 1.0, (0.0, 0.0, 0.0))
    mount = Mount((0.0, 0.0), (0.0, 0.0), centre, free=(False, False, False))
    coupled = make_coupled_step(grid, nu, dt, body, None, mount=mount, bc=bc)

    @jax.jit
    def run_coupled(u):
        state = (u, jnp.zeros(grid.shape), tuple(jnp.asarray(c) for c in centre), jnp.zeros(3),
                 jnp.zeros(3), initial_extra(grid, 3, solved=0))

        def body_fn(carry, _):
            carry = coupled(carry)
            return carry, carry[5]["force"]

        state, forces = jax.lax.scan(body_fn, state, None, length=steps)
        return state[0], forces

    u_ref, f_ref = run_reference(u0)
    u_new, f_new = run_coupled(u0)
    for a, b in zip(u_ref, u_new):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(np.asarray(f_new)[:, :2], np.asarray(f_ref), rtol=1e-9, atol=1e-9)
    assert float(np.asarray(f_ref)[-1, 0]) > 0.1                    # there is a drag to compare


@pytest.mark.parametrize("dofs", [(True, False, False), (True, True, False), (True, True, True)])
def test_neutrally_buoyant_cylinder_drifts_with_a_uniform_stream(dofs):
    """An exact solution of the bounded coupled step: the cylinder takes the stream's velocity in the
    first step, the field stays uniform and the fluid force vanishes."""
    grid, centre, bc = _channel()
    nu, dt, steps = 0.01, 0.02, 5
    fill = make_fill(grid, bc)
    u0 = fill((jnp.ones(grid.shape), jnp.zeros(grid.shape)))
    body = RigidBody(cylinder_re100_2d.cylinder_sdf, 1.0, (0.0, 0.0, 0.0))
    mount = Mount((0.0, 0.0), (0.0, 0.0), centre, free=dofs)
    step = jax.jit(make_coupled_step(grid, nu, dt, body, None, mount=mount, bc=bc))
    state = (u0, jnp.zeros(grid.shape), tuple(jnp.asarray(c) for c in centre), jnp.zeros(3),
             jnp.zeros(3), initial_extra(grid, 3, solved=sum(dofs)))
    inside = [np.asarray(m) for m in (grid.face_mask(0), grid.face_mask(1))]
    for k in range(steps):
        state = step(state)
        q = np.asarray(state[3])
        assert abs(q[0] - 1.0) < 1e-7 and abs(q[1]) < 1e-7 and abs(q[2]) < 1e-7, (k, q)
        assert float(np.max(np.abs(np.asarray(state[0][0])[inside[0]] - 1.0))) < 1e-7
        assert float(np.max(np.abs(np.asarray(state[0][1])[inside[1]]))) < 1e-7
        if k > 0:
            assert float(np.max(np.abs(np.asarray(state[5]["force"])))) < 1e-5
    assert abs(float(state[2][0]) - centre[0] - (steps - 0.5) * dt) < 1e-7


def test_bounded_grid_needs_its_own_arguments():
    grid, centre, bc = _channel((32, 16), 4.0)
    body = RigidBody(cylinder_re100_2d.cylinder_sdf, 1.0, (0.0, 0.0, 0.0))
    # immersed walls together with domain conditions are accepted since the leaflet stage
    # (tests/suite/test_bounded_coupled_step_2d.py); the explicit mode still is not
    make_coupled_step(grid, 0.01, 0.02, body, Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity), bc=bc)
    with pytest.raises(ValueError):
        make_coupled_step(grid, 0.01, 0.02, body, None, bc=bc, mode="explicit")
    with pytest.raises(ValueError):
        make_coupled_step(grid, 0.01, 0.02, body, Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity), inflow_factor=lambda t: 1.0)


# --------------------------------------------------------------------------- the case, end to end

def test_smoke_run_of_the_case():
    rep = cylinder_re100_2d.run(quick=True)
    assert rep["checks"]["finite"], rep["checks"]
    assert rep["checks"]["transverse_force_vanishes"], rep["checks"]
    assert rep["checks"]["repeat_bitwise"], rep["checks"]
    assert rep["checks"]["massless_cylinder_moves"], rep["checks"]
    assert rep["steps"]["fixed"] > 0 and rep["steps"]["free"] > 0
    assert rep["max_div_interior"] < 1e-6


def test_a_run_resumes_from_its_saved_state(tmp_path):
    """Held 6 steps and free 6, then extended to 12 free steps: the bits of one run of 6 + 12."""
    setup = cylinder_re100_2d.configure("zero", 4, lu=4.0, ld=8.0, height=8.0)
    dt = setup["dt"]
    built = cylinder_re100_2d.build(setup, 4)
    whole = cylinder_re100_2d.simulate(setup, 6 * dt, 12 * dt, chunk=4, snapshot=False, built=built)
    path = tmp_path / "state.npz"
    first = cylinder_re100_2d.simulate(setup, 6 * dt, 6 * dt, chunk=4, snapshot=False, built=built, state_file=path)
    assert first["steps_free"] == 6 and path.exists()
    second = cylinder_re100_2d.simulate(setup, 6 * dt, 12 * dt, chunk=4, snapshot=False, built=built, state_file=path)
    assert second["resumed"] and second["steps_free"] == 12 and second["complete"]
    assert second["history"].shape == whole["history"].shape
    assert second["state_sha256"] == whole["state_sha256"]
    np.testing.assert_array_equal(second["history"][:, :8], whole["history"][:, :8])
    # the held phase's diagnostics travel with the saved state; the free phase records none
    np.testing.assert_array_equal(second["diagnostics"], whole["diagnostics"])
    assert np.all(np.isfinite(whole["diagnostics"][:6])) and np.all(np.isnan(whole["diagnostics"][6:]))


def test_command_line_writes_report_history_state_and_snapshot(tmp_path, monkeypatch):
    """``python -m fluidcraft.cases.bodies.cylinder_re100_2d`` end to end on the smallest grid."""
    import json

    monkeypatch.setenv("FLUIDCRAFT_FIELDS_DIR", str(tmp_path / "fields"))
    spec = "case=pm,d=4,lu=4,ld=8,height=8,tfixed=0.5,tfree=0.5"
    status = cylinder_re100_2d.main([spec, "--out-dir", str(tmp_path), "--state-dir", str(tmp_path / "states"),
                       "--chunk", "8"])
    assert status == 0
    reports = sorted(tmp_path.glob("b18_pm_d4_H8_lu4_ld8_quick_t*.json"))      # no conv in the spec: the default scheme
    assert len(reports) == 1
    rep = json.loads(reports[0].read_text(encoding="utf-8"))
    assert rep["complete"] and rep["finite"] and rep["spec"] == spec
    assert rep["steps"]["fixed"] == 8 and rep["steps"]["free"] == 8
    assert rep["setup"]["dof"] == "xy" and abs(rep["setup"]["blockage"] - 0.125) < 1e-15
    history = np.load(reports[0].with_name(reports[0].stem + "_history.npz"))
    assert history["history"].shape == (16, len(cylinder_re100_2d.COLUMNS))
    assert (tmp_path / "states" / "b18_pm_d4_H8_lu4_ld8_quick_tf0.5_state.npz").exists()
    assert len(list((tmp_path / "fields").glob("B18-*.npz"))) == 1


@gpu_only
def test_zero_mass_cylinder_settles_into_a_large_oscillation():
    """D/h = 8 in a small domain: the response is of the size and frequency SLR report (a sanity
    range, not a comparison: this grid and domain are far too coarse and too small)."""
    setup = cylinder_re100_2d.configure("zero", 8, lu=6.0, ld=14.0, height=12.0)
    sim = cylinder_re100_2d.simulate(setup, t_fixed=80.0, t_free=80.0, snapshot=False)
    rep = cylinder_re100_2d.report(sim, "gpu-sanity", window=40.0)
    free = rep["analysis"]["free"]
    assert sim["finite"] and free["periodic"]
    # a = 0.296, f = 0.115 on this grid
    assert 0.15 < free["a"] < 0.8 and 0.08 < free["frequency"] < 0.2
    assert free["cl_abs_max_all"] < 1e-8
