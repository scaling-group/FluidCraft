"""FOIL (pitching and heaving 2D foil): shapes in the body frame, rigid kinematics, a body at rest, the quick run."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.bodies import foil_pitch_heave_2d
from fluidcraft.cases.flows import naca0012_2d
from fluidcraft.ref import bdim
from fluidcraft.ref.boundary import make_bounded_immersed_step, make_fill
from fluidcraft.ref.prescribed_rigid import make_prescribed_step


def _rot(angle, x, y):
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


def test_ellipse_distance_and_normal_turned_and_heaved():
    """Points at known normal offsets from the ellipse, carried to the lab by the pose of the Dong motion."""
    p = foil_pitch_heave_2d.parameters({"case": "dong", "st": 0.6})
    body, kin = foil_pitch_heave_2d.make_body(p, (2.0, 1.5))
    a, b = 0.5, 0.06
    phi = np.linspace(0.0, 2.0 * math.pi, 37, endpoint=False)
    for t in (0.0, 0.37, 1.21):
        xc = [float(v) for v in body.position(jnp.asarray(t))]
        angle = float(body.orientation(jnp.asarray(t)))
        # the pose: pivot heaved by y(t), nose up by theta(t) = 30 deg cos(w t)
        assert abs(xc[1] - 1.5 - 0.5 * math.sin(kin.omega * t)) < 1e-14
        assert abs(angle + math.radians(30.0) * math.cos(kin.omega * t)) < 1e-14
        for offset in (0.0, 0.02, 0.3, -0.003):
            fx, fy = 0.5 + a * np.cos(phi), b * np.sin(phi)               # foot on the outline (body frame)
            nx, ny = np.cos(phi) / a, np.sin(phi) / b
            nn = np.hypot(nx, ny)
            nx, ny = nx / nn, ny / nn
            bx, by = fx + offset * nx, fy + offset * ny
            lx, ly = _rot(angle, bx - p["pivot"], by)
            pts = (jnp.asarray(xc[0] + lx), jnp.asarray(xc[1] + ly))
            d, n = body.sdf(pts, xc, angle)
            assert float(np.max(np.abs(np.asarray(d) - offset))) < 1e-11, (t, offset)
            ex, ey = _rot(angle, nx, ny)
            assert float(np.max(np.abs(np.asarray(n[0]) - ex))) < 1e-9, (t, offset)
            assert float(np.max(np.abs(np.asarray(n[1]) - ey))) < 1e-9, (t, offset)
    # the centre and a point on the axis inside the focal segment: the nearest point leaves the axis
    d, _, _ = foil_pitch_heave_2d.ellipse_sdf(jnp.asarray([0.5, 0.7]), jnp.asarray([0.0, 0.0]), 0.12)
    assert abs(float(d[0]) + b) < 1e-14
    x0 = a * a * 0.2 / (a * a - b * b)
    exact = -math.hypot(0.2 - x0, b * math.sqrt(1.0 - (x0 / a) ** 2))
    assert abs(float(d[1]) - exact) < 1e-14


def test_rigid_velocity_of_material_points():
    """``velocity`` is the time derivative of the pose: V + Omega x r matches material points moved by it."""
    p = foil_pitch_heave_2d.parameters({"case": "dong", "st": 0.8})
    body, _ = foil_pitch_heave_2d.make_body(p, (2.0, 1.5))
    marks = [(0.0, 0.0), (1.0, 0.0), (0.3, 0.05), (0.9, -0.04)]       # body-frame points

    def lab(t, mark):
        xc = [float(v) for v in body.position(jnp.asarray(t))]
        rx, ry = _rot(float(body.orientation(jnp.asarray(t))), mark[0] - p["pivot"], mark[1])
        return np.array([xc[0] + rx, xc[1] + ry])

    eps = 1e-6
    for t in (0.1, 0.55, 0.9):
        q = np.asarray(body.velocity(jnp.asarray(t)))
        xc = np.array([float(v) for v in body.position(jnp.asarray(t))])
        dpos = (np.array([float(v) for v in body.position(jnp.asarray(t + eps))])
                - np.array([float(v) for v in body.position(jnp.asarray(t - eps))])) / (2 * eps)
        dang = (float(body.orientation(jnp.asarray(t + eps))) - float(body.orientation(jnp.asarray(t - eps)))) / (2 * eps)
        assert np.max(np.abs(dpos - q[:2])) < 1e-7
        assert abs(dang - q[2]) < 1e-7
        for mark in marks:
            r = lab(t, mark) - xc
            rigid = q[:2] + q[2] * np.array([-r[1], r[0]])
            fd = (lab(t + eps, mark) - lab(t - eps, mark)) / (2 * eps)
            assert np.max(np.abs(rigid - fd)) < 1e-7, (t, mark)


def test_naca_distance_matches_the_polyline_of_xa():
    """The traced NACA 0012 distance against XA's host distance to a 1200-segment outline."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-0.04, 1.04, 600)
    y = rng.uniform(-0.1, 0.1, 600)
    x = np.concatenate([x, [0.0, 0.5, 1.0, 1.02, -0.02]])
    y = np.concatenate([y, [0.0, 0.0, 0.0, 0.0, 0.0]])
    for te in ("sharp", "blunt"):
        d, nx, ny = (np.asarray(v) for v in foil_pitch_heave_2d.naca_sdf(jnp.asarray(x), jnp.asarray(y), 0.12, te))
        # XA's section frame has the nose at the origin and the chord along x, as ours
        ref, (rx, ry) = naca0012_2d.sdf(naca0012_2d.to_lab(x, y), te)
        a = math.radians(naca0012_2d.ALPHA_DEG)
        rnx = rx * math.cos(a) - ry * math.sin(a)                     # its lab normal back to the section frame
        rny = rx * math.sin(a) + ry * math.cos(a)
        assert np.max(np.abs(d - ref)) < 2e-5, te
        away = np.abs(ref) > 2e-3
        outside = ref > 2e-3
        # the polyline's normals turn by whole segments (about pi / 600 near the nose)
        assert np.max(np.abs(nx - rnx)[outside]) < 5e-3, te
        assert np.max(np.abs(ny - rny)[outside]) < 5e-3, te
        assert np.all(np.sign(d[away]) == np.sign(ref[away])), te


def test_shape_window_changes_nothing_the_step_reads():
    """Evaluating the shape only in the block the motion can reach: equal inside it; outside, the true distance
    is beyond the ownership bound (and the BDIM band) at every pose of a cycle."""
    for case, extra in (("dong", {"st": 1.2}), ("senturk", {"st": 0.6})):
        p = foil_pitch_heave_2d.parameters({"case": case, **extra})
        grid = foil_pitch_heave_2d.make_grid(32, 3.0, 4.0, 2.5)
        rest = (3.0, 2.5)
        full, kin = foil_pitch_heave_2d.make_body(p, rest)
        win, _ = foil_pitch_heave_2d.make_body(p, rest, grid)
        (i0, i1), (j0, j1) = foil_pitch_heave_2d.window(grid, p, rest)[0]
        outside = np.ones(grid.shape, dtype=bool)
        outside[i0:i1, j0:j1] = False
        assert outside.mean() > 0.3, case
        bound = foil_pitch_heave_2d.own_margin(grid.h) + grid.h
        for t in np.linspace(0.0, kin.period, 13):
            xc, angle = full.position(jnp.asarray(t)), full.orientation(jnp.asarray(t))
            for pts in (grid.faces(0), grid.faces(1), grid.centres()):
                pts = tuple(jnp.asarray(c) for c in pts)
                d0, n0 = full.sdf(pts, xc, angle)
                d1, n1 = win.sdf(pts, xc, angle)
                d0, d1 = np.asarray(d0), np.asarray(d1)
                assert np.array_equal(d0[~outside], d1[~outside]), case
                assert np.array_equal(np.asarray(n0[1])[~outside], np.asarray(n1[1])[~outside]), case
                assert d0[outside].min() > bound and d1[outside].min() > bound, case


def test_zero_amplitude_is_the_body_at_rest():
    """A pure-heave run with zero amplitude (and the turned path at a fixed 10 deg) is the bounded step of a body
    at rest: the fields agree to rounding."""
    jax.config.update("jax_enable_x64", True)
    d_cells, box = 16, (1.5, 2.5, 1.5)
    grid = foil_pitch_heave_2d.make_grid(d_cells, *box)
    bc = foil_pitch_heave_2d.boundary_conditions()
    nu, dt = 1.0 / 200.0, 0.004
    for bias in (0.0, 10.0):
        p = foil_pitch_heave_2d.parameters({"case": "lewin", "shape": "ellipse", "heave": 0.0, "bias": bias, "pivot": 0.5})
        body, _ = foil_pitch_heave_2d.make_body(p, box[:1] + box[2:])
        moving = make_prescribed_step(grid, nu, dt, bc, body)
        angle = -math.radians(bias)
        xc = (box[0], box[2])
        imm = bdim.measure(grid, lambda q: body.sdf(q, xc, angle), lambda q: (jnp.zeros_like(q[0]),) * 2)
        fixed = make_bounded_immersed_step(grid, nu, dt, bc)
        u0 = make_fill(grid, bc)((jnp.ones(grid.shape), jnp.zeros(grid.shape)))
        zero = jnp.zeros(grid.shape)

        step_moving, step_fixed = jax.jit(moving), jax.jit(fixed)
        ua, pa, ub, pb = u0, zero, u0, zero
        for k in range(2):
            ua, pa, _ = step_moving(ua, pa, jnp.asarray(k * dt))
            ub, pb, _ = step_fixed(ub, pb, imm)
        for a_, b_ in zip(ua + (pa,), ub + (pb,)):
            assert float(np.max(np.abs(np.asarray(a_) - np.asarray(b_)))) < 1e-12, bias


def test_moment_of_a_rotation_starting_from_rest_is_the_added_inertia():
    """An ellipse (thickness 0.6) starting to turn about its centre at constant angular acceleration in fluid at rest:
    the impulsive response is the potential-flow moment -m66 alpha, m66 = pi rho (a^2 - b^2)^2 / 8, from the turned
    shape's impulse about the pivot plus the inertia of the field inside (nu 1e-5)."""
    jax.config.update("jax_enable_x64", True)
    from fluidcraft.ref.boundary import Side
    from fluidcraft.ref.prescribed_rigid import PrescribedBody

    alpha, a, b = 2.0, 0.5, 0.3
    grid = foil_pitch_heave_2d.make_grid(32, 2.0, 2.0, 2.0)
    walls = ((Side("slip"), Side("slip")), (Side("slip"), Side("slip")))
    sdf = foil_pitch_heave_2d.oriented_sdf(lambda x, y: foil_pitch_heave_2d.ellipse_sdf(x, y, 2 * b), 0.5)
    body = PrescribedBody(sdf, position=lambda t: (jnp.asarray(2.0) + 0.0 * t, jnp.asarray(2.0) + 0.0 * t),
                          velocity=lambda t: jnp.stack([0.0 * t, 0.0 * t, alpha * t]),
                          orientation=lambda t: 0.5 * alpha * t * t)
    dt = 0.002
    step = jax.jit(make_prescribed_step(grid, 1e-5, dt, walls, body))
    u, phi = (jnp.zeros(grid.shape), jnp.zeros(grid.shape)), jnp.zeros(grid.shape)
    moments, i_prev = [], None
    for k in range(12):
        u, phi, out = step(u, phi, jnp.asarray(k * dt))
        i_now = float(out["mass"][2, 2])
        p0 = 0.0 if i_prev is None else i_prev * alpha * k * dt
        moments.append(-float(out["impulse"][2]) / dt + (i_now * alpha * (k + 1) * dt - p0) / dt)
        i_prev = i_now
    m66 = math.pi * (a * a - b * b) ** 2 / 8.0
    inertia = -np.asarray(moments) / alpha
    assert abs(i_now - math.pi * a * b * (a * a + b * b) / 4.0) < 0.03 * i_now     # the inertia inside the body
    # The first step is the impulsive (potential) response: 1.3 % low at c/h 32 (0.03 % at c/h 64). After it the
    # moment grows like sqrt(t) whatever nu (1e-3 or 1e-5): the slip layer of the BDIM band, whose excess halves
    # from c/h 32 to 64 (first order), not a viscous moment.
    assert abs(inertia[0] - m66) < 0.03 * m66, (inertia[0], m66)
    assert np.all(np.diff(inertia) > 0.0) and inertia[-1] < 1.6 * m66, inertia


def test_stationary_foil_has_drag_and_no_lift():
    """The ellipse at rest at zero angle in the stream: positive drag, mean lift zero to rounding (symmetry)."""
    jax.config.update("jax_enable_x64", True)
    p = foil_pitch_heave_2d.parameters({"case": "lewin", "shape": "ellipse", "heave": 0.0, "pivot": 0.5, "re": 200.0})
    sim = foil_pitch_heave_2d.simulate(p, 16, up=1.5, down=2.5, half=1.5, cycles=1)
    assert sim["finite"] and sim["done"]
    a = foil_pitch_heave_2d.analyse(sim["setup"], sim["kin"], sim["history"], 1)
    w = a["window"]
    assert w["c_t"] < -0.05                                       # thrust negative: drag
    assert abs(w["c_l"]) < 1e-9 and w["c_l_rms"] < 1e-9
    assert abs(w["c_p"]) < 1e-12                                  # a body at rest takes no power


def test_senturk_fit_values():
    """The fitted laws at Re 1000, St 0.4 (f* from the trailing-edge amplitude 0.75 c sin 8 deg)."""
    p = foil_pitch_heave_2d.parameters({"case": "senturk", "st": 0.4, "re": 1000.0})
    f = foil_pitch_heave_2d.frequency(p)
    assert abs(f - 0.4 / (1.5 * math.sin(math.radians(8.0)))) < 1e-6
    ref = foil_pitch_heave_2d.senturk_fit(1000.0, 0.4, f)
    assert abs(ref["c_d"] - 0.164) < 1e-3 and abs(ref["c_t"] - 0.179) < 1e-3 and abs(ref["c_p"] - 1.94) < 1e-2


def test_knobs_resolve_and_one_resolution_knob():
    from fluidcraft.harness import knobs

    declared = foil_pitch_heave_2d.KNOBS["run"]
    assert sum(k.role == "resolution" for k in declared) == 1
    for quick in (False, True):
        assert knobs.resolve(declared, None, quick, {}).problems == []


def test_quick_run_is_finite():
    jax.config.update("jax_enable_x64", True)
    out = foil_pitch_heave_2d.run(quick=True)
    assert out["passed"], out["checks"]
    w = out["results"][0]["analysis"]["window"]
    assert all(np.isfinite(v) for v in w.values())
    assert w["c_p"] > 0.0                                         # the flapping foil does work on the fluid
