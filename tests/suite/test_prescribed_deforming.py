"""Deforming bodies and the balance correction on the reference layer (fluidcraft.ref.prescribed_deforming; heart stage L1)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import boundary as bd
from fluidcraft.ref import prescribed_deforming as dfm
from fluidcraft.ref.grid import Grid


@pytest.fixture(autouse=True)
def _x64():
    jax.config.update("jax_enable_x64", True)


def _balloon(grid, centre, r0, growth, tube_r):
    """Fluid inside a sphere of radius r0 (1 + growth t) about ``centre`` (material velocity: uniform expansion)
    joined to a tube of radius ``tube_r`` along axis 0 up to the top side."""
    def sphere(points, t):
        r = r0 * (1.0 + growth * t)
        rate = growth / (1.0 + growth * t)
        dx = [points[e] - centre[e] for e in range(3)]
        q = jnp.sqrt(dx[0] ** 2 + dx[1] ** 2 + dx[2] ** 2)
        qs = jnp.where(q > 0.0, q, 1.0)
        return r - q, tuple(-c / qs for c in dx), tuple(rate * c for c in dx)

    def tube(points, t):
        y, x = points[1] - centre[1], points[2] - centre[2]
        rho = jnp.sqrt(y * y + x * x)
        rs = jnp.where(rho > 0.0, rho, 1.0)
        zero = jnp.zeros_like(rho)
        radial = (tube_r - rho, (zero, -y / rs, -x / rs), (zero, zero, zero))
        axial = (points[0] - centre[0], (zero + 1.0, zero, zero), (zero, zero, zero))
        return dfm.intersect(lambda p, tt: radial, lambda p, tt: axial)(points, t)

    return dfm.union(sphere, tube)


def _balloon_case():
    h = 1.0 / 16.0
    grid = Grid.bounded((24, 16, 16), h)
    wall = bd.Side("wall")
    bc = ((wall, bd.Side("outflow", speed=1.0, backflow=True)), (wall, wall), (wall, wall))
    body = _balloon(grid, (0.55, 0.5, 0.5), 0.3, 0.5, 0.12)
    return grid, bc, body


@pytest.mark.parametrize("outflow", ["balance", "weighted"])
def test_growing_balloon_balance(outflow):
    grid, bc, body = _balloon_case()
    dt = 0.01
    step = dfm.make_deforming_step(grid, 0.01, dt, bc, body, convection="central", outflow=outflow, maxiter=200)
    u = tuple(jnp.zeros(grid.shape) for _ in range(3))
    phi = jnp.zeros(grid.shape)
    t = 0.0
    for n in range(2):
        u, phi, out = step(u, phi, t)
        t += dt
        # weighted: only the first stage's field comes before any solve of the incompatible problem (its CG fails,
        # and what follows is not finite)
        names = ("mixed1", "mixed2") if outflow == "balance" else (("mixed1",) if n == 0 else ())
        for name in names:
            c = dfm.compatibility(out[name], out["imm"], grid)
            scale = abs(float(c["body"]))
            assert scale > 1e-3                     # the balloon grows: its wall pushes volume in
            # the two sums of the same balance agree to round-off
            assert abs(float(c["wall"] - c["body"])) <= 1e-12 * scale
            if outflow == "balance":
                assert abs(float(c["excess"])) <= 1e-12 * scale
                assert abs(float(c["side"] + c["wall"])) <= 1e-12 * scale
            else:
                # the boundary flux is zeroed, so the body's volume is left over: incompatible
                assert abs(float(c["side"])) <= 1e-12 * scale
                assert abs(float(c["excess"])) >= 0.5 * scale


def test_balance_equals_weighted_for_a_fixed_body():
    from tests.checks import idealized_left_ventricle_outflow

    out = idealized_left_ventricle_outflow.run_fixed_sphere(2)
    assert out["u_rel_max"] <= 1e-12, out
    assert out["phi_rel_max"] <= 1e-10, out
    assert out["iterations_equal"]


def test_closed_plug_takes_no_share():
    from fluidcraft.cases.bodies import idealized_left_ventricle_3d
    from fluidcraft.ref.bdim import kern0

    geo = idealized_left_ventricle_3d.geometry("G1")                         # the plug's margin is 1.7 cells here (0.8 on "dev")
    grid = geo["grid"]
    body = idealized_left_ventricle_3d.lv_body(geo)
    t = 0.3 * idealized_left_ventricle_3d.T                                  # mitral open, aortic closed
    mitral, aortic = (float(v) for v in idealized_left_ventricle_3d.opening(t))
    assert mitral == 1.0 and aortic == 0.0
    k = grid.boundary_index(0, 1)
    p = tuple(np.asarray(c)[k] for c in grid.faces(0))
    d, _, b = body(tuple(jnp.asarray(c) for c in p), t)
    plane = np.asarray(kern0(d / (idealized_left_ventricle_3d.EPS_CELLS * grid.h)))
    r_m = np.hypot(p[1] - geo["c1"] - idealized_left_ventricle_3d.MITRAL["offset"], p[2] - geo["c2"])
    r_a = np.hypot(p[1] - geo["c1"] - idealized_left_ventricle_3d.AORTIC["offset"], p[2] - geo["c2"])
    assert np.all(plane[r_a < idealized_left_ventricle_3d.AORTIC["radius"] + idealized_left_ventricle_3d.PLUG_MARGIN - grid.h] == 0.0)
    assert np.all(plane[r_m < idealized_left_ventricle_3d.MITRAL["radius"] - 1.5 * grid.h] == 1.0)
    assert np.all(np.isfinite(np.asarray(b[0])))


def test_volume_curve_is_periodic_and_consistent():
    from fluidcraft.cases.bodies import idealized_left_ventricle_3d

    assert abs(float(idealized_left_ventricle_3d.volume(0.0)) - idealized_left_ventricle_3d.ESV) < 1e-12
    assert abs(float(idealized_left_ventricle_3d.volume(idealized_left_ventricle_3d.T * (1.0 - 1e-12))) - idealized_left_ventricle_3d.ESV) < 1e-9
    assert abs(float(idealized_left_ventricle_3d.volume(idealized_left_ventricle_3d.T * 0.66)) - idealized_left_ventricle_3d.end_diastolic_volume()) < 1e-9
    ts = np.linspace(0.0, idealized_left_ventricle_3d.T, 2001)
    q = np.array([float(idealized_left_ventricle_3d.flow_rate(t)) for t in ts])
    v = np.array([float(idealized_left_ventricle_3d.volume(t)) for t in ts])
    assert abs(float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(ts)))) < 1e-4
    assert np.max(np.abs(np.gradient(v, ts) - q)) < 1e-3
    assert abs(np.max(q) - idealized_left_ventricle_3d.Q_E) < 1e-6 and abs(np.min(q) + idealized_left_ventricle_3d.Q_S) < 1e-6
    # always one valve at least half open (both schedules)
    for valve in idealized_left_ventricle_3d.SCHEDULES:
        for t in ts:
            m, a = (float(x) for x in idealized_left_ventricle_3d.opening(t, valve))
            assert max(m, a) >= 0.5, (valve, t / idealized_left_ventricle_3d.T, m, a)


def test_revision_2_curve_and_first_hole():
    from fluidcraft.cases.bodies import idealized_left_ventricle_3d

    idealized_left_ventricle_3d.use_revision(2)
    try:
        ts = np.linspace(0.0, idealized_left_ventricle_3d.T, 4001)
        q = np.array([float(idealized_left_ventricle_3d.flow_rate(t)) for t in ts])
        assert abs(float(idealized_left_ventricle_3d.volume(0.0)) - idealized_left_ventricle_3d.ESV) < 1e-12
        assert abs(float(idealized_left_ventricle_3d.volume(idealized_left_ventricle_3d.T * (1.0 - 1e-9))) - idealized_left_ventricle_3d.ESV) < 1e-6          # periodic: filling = ejection
        edv_ml = idealized_left_ventricle_3d.end_diastolic_volume() * 2.4 ** 3
        assert abs(edv_ml - 145.8) < 0.5                                            # Zheng: 146-147 ml
        assert abs(np.max(q) * idealized_left_ventricle_3d.ML_PER_S - 415.0) < 1.0 and abs(np.min(q) * idealized_left_ventricle_3d.ML_PER_S + 454.0) < 1.0
        assert abs(ts[np.argmin(q)] / idealized_left_ventricle_3d.T - 0.80) < 1e-3
        assert abs(idealized_left_ventricle_3d.peak_mitral_velocity() / idealized_left_ventricle_3d.NU - idealized_left_ventricle_3d.RE) < 1e-9 * idealized_left_ventricle_3d.RE
        for t in ts:
            m, a = (float(x) for x in idealized_left_ventricle_3d.opening(t))
            assert max(m, a) >= 0.5
        # an iris that has started to open has a hole of at least FIRST_HOLE at once
        geo = idealized_left_ventricle_3d.geometry("G1")
        part = idealized_left_ventricle_3d._iris(geo, 0, idealized_left_ventricle_3d.MITRAL)
        c = (geo["top"] - 0.05, geo["c1"] + idealized_left_ventricle_3d.MITRAL["offset"], geo["c2"])
        pts = tuple(jnp.asarray([v]) for v in c)
        t_open = 1.0005 * idealized_left_ventricle_3d.T                                                      # just after the mitral ramp starts
        assert float(idealized_left_ventricle_3d.opening(t_open)[0]) > 0.0
        d, _, _ = part(pts, t_open)
        assert float(d[0]) <= -idealized_left_ventricle_3d.FIRST_HOLE + 1e-12                                # the axis is in the hole, not the iris
    finally:
        idealized_left_ventricle_3d.use_revision(1)
