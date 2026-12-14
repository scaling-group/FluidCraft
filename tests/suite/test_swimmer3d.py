"""3D swept-section swimmer of B9: profile, surface area, arc-length midline, recoil, exact SDF, deformation velocity."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import eel_reference_3d
from fluidcraft.ref import swimmer3d
from fluidcraft.ref.bdim import FAR
from fluidcraft.ref.grid import Grid

PROFILE = swimmer3d.KernProfile()
CHUNK = 4096           # one compilation of the distance for every test


@pytest.fixture(scope="module")
def swimmers():
    return eel_reference_3d.gaits()


def test_profile_follows_kern_eqs_6_1_and_6_2():
    p = PROFILE
    s = np.array([0.0, 0.04, 0.51, 0.95, 1.0])
    w, h = p.width(s, np), p.height(s, np)
    assert w[0] == 0.0 and h[0] == 0.0                                     # the head is a point
    np.testing.assert_allclose(p.width(0.04 - 1e-12, np), w[1], atol=1e-9)  # head meets the body at s_b
    np.testing.assert_allclose(w[1], 0.04, atol=1e-15)
    np.testing.assert_allclose(p.width(0.95 - 1e-12, np), w[3], atol=1e-12)
    np.testing.assert_allclose(w[3], 0.01, atol=1e-15)
    np.testing.assert_allclose(h[2], 0.08, atol=1e-15)
    assert w[4] == 0.0
    # h does not vanish at the tail: the body ends in a vertical segment of height 2 h(L)
    np.testing.assert_allclose(h[4], 0.08 * np.sqrt(1.0 - (0.49 / 0.51) ** 2), rtol=1e-15)
    assert p.width(-0.1, np) == 0.0 and p.height(1.1, np) == 0.0


def test_perimeter_by_the_arithmetic_geometric_mean():
    a = np.array([1.0, 1.0, 0.3, 2.0, 0.04, 0.0])
    b = np.array([1.0, 0.5, 0.7, 0.0, 0.08, 0.0])
    per = swimmer3d.ellipse_perimeter(a, b)
    np.testing.assert_allclose(per[0], 2.0 * np.pi, rtol=1e-15)
    np.testing.assert_allclose(per[3], 8.0, rtol=1e-15)                      # a segment: 4 a
    assert per[5] == 0.0
    special = pytest.importorskip("scipy.special")
    for aa, bb, pp in zip(a[:5], b[:5], per[:5]):
        big, small = max(aa, bb), min(aa, bb)
        np.testing.assert_allclose(pp, 4.0 * big * special.ellipe(1.0 - (small / big) ** 2), rtol=1e-14)


def test_surface_area_is_kern_0_304_as_the_sum_of_the_slice_rims():
    coarse = swimmer3d.straight_body_integrals(PROFILE, nodes=100, phi_points=2048)
    fine = swimmer3d.straight_body_integrals(PROFILE, nodes=200, phi_points=4096)
    assert abs(fine["area_perimeter"] - coarse["area_perimeter"]) < 1e-10
    assert round(fine["area_perimeter"], 3) == 0.304
    assert abs(fine["area_perimeter"] - 0.304) < 2e-4
    # the lateral area that also counts the slopes w', h' is 0.306: not Kern's number
    assert fine["area_exact"] - 0.304 > 1.5e-3
    assert abs(fine["area_exact"] - coarse["area_exact"]) < 1e-6


def test_kern_slices_agree_with_quadrature():
    quad = swimmer3d.straight_body_integrals(PROFILE, nodes=200)
    slices = swimmer3d.kern_slices(PROFILE, 0.001)
    for key in ("volume", "yaw_axis", "yaw_own", "area_perimeter"):
        assert abs(slices[key] / quad[key] - 1.0) < 1e-5, key
    assert abs(slices["centre"] - quad["centre"]) < 1e-6


def _ellipse_reference(u, v, a, b, n=20001):
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    j = np.argmin((a * np.cos(t) - u) ** 2 + (b * np.sin(t) - v) ** 2)

    def f(tt):
        return (a * np.cos(tt) - u) ** 2 + (b * np.sin(tt) - v) ** 2

    lo, hi = t[j] - 2.0 * np.pi / n, t[j] + 2.0 * np.pi / n
    g = 0.5 * (np.sqrt(5.0) - 1.0)
    for _ in range(90):
        c, d = hi - g * (hi - lo), lo + g * (hi - lo)
        lo, hi = (lo, d) if f(c) < f(d) else (c, hi)
    return np.sqrt(f(0.5 * (lo + hi)))


def test_point_ellipse_distance_is_exact():
    rng = np.random.default_rng(3)
    for a, b in ((0.04, 0.03), (0.03, 0.08), (0.05, 0.05), (0.01, 0.0222), (1e-4, 0.022)):
        m = max(a, b)
        pts = np.concatenate([rng.uniform(-3.0, 3.0, (60, 2)) * m,
                              [[0.0, 0.0], [0.3 * a, 0.0], [0.0, 0.2 * b], [2 * a, 0.0], [0.0, 3 * b],
                               [a, 0.0], [0.0, b], [-0.5 * a, 1e-30]]])
        d, (qu, qv) = swimmer3d.ellipse_distance(jnp.asarray(pts[:, 0]), jnp.asarray(pts[:, 1]), a, b)
        ref = np.array([_ellipse_reference(u, v, a, b) for u, v in pts])
        np.testing.assert_allclose(np.asarray(d), ref, rtol=0.0, atol=1e-12 * m)
        np.testing.assert_allclose((np.asarray(qu) / a) ** 2 + (np.asarray(qv) / b) ** 2, 1.0, atol=1e-11)
    # the degenerate sections: the tail's vertical segment and the head's point
    d, _ = swimmer3d.ellipse_distance(jnp.asarray([0.3, 0.0, 0.1]), jnp.asarray([0.05, 0.01, -0.03]), 0.0, 0.02)
    np.testing.assert_allclose(np.asarray(d), [np.hypot(0.3, 0.03), 0.0, np.hypot(0.1, 0.01)], atol=1e-15)
    d, _ = swimmer3d.ellipse_distance(jnp.asarray([0.3]), jnp.asarray([0.4]), 0.0, 0.0)
    np.testing.assert_allclose(np.asarray(d), [0.5], atol=1e-15)


@pytest.mark.parametrize("name", ["carling-curvature", "carling-angle", "kern_fast"])
def test_midline_keeps_arc_length_and_recoil_leaves_no_momentum(swimmers, name):
    sw = swimmers[name]
    both = jax.jit(lambda t: (swimmer3d.frame_momentum(sw, t), swimmer3d.kinematics(sw, t)[0]))
    for t in np.linspace(0.0, 2.5, 11):                 # through the start-up ramp and after it
        m, frame = both(jnp.asarray(t))
        assert float(jnp.max(jnp.abs(m["momentum"]))) <= 1e-13 * float(m["scale_p"])
        assert float(jnp.abs(m["angular"])) <= 1e-13 * float(m["scale_h"])
        assert float(jnp.max(jnp.abs(m["centre"]))) <= 1e-15
        r, th = np.asarray(frame.midline), np.asarray(frame.angle)
        chord = np.hypot(np.diff(r[0]), np.diff(r[1]))
        np.testing.assert_allclose(chord, sw.ds * np.sinc(np.diff(th) / (2.0 * np.pi)), rtol=0.0, atol=1e-14)
    # without the rotation the deformation carries angular momentum: the correction does something
    trans = swimmer3d.Swimmer3D(sw.profile, sw.angle, sw.nodes, sw.period, sw.ramp_end, "translation")
    m = swimmer3d.frame_momentum(trans, jnp.asarray(1.3))
    assert float(jnp.abs(m["angular"])) > 1e-3 * float(m["scale_h"])


def test_heading_rate_is_the_yaw_rate(swimmers):
    sw = swimmers["kern_fast"]
    psi = jax.jit(sw.heading)
    rate = jax.jit(lambda t: swimmer3d.yaw_rate(sw, t))
    eps = 1e-6
    for t in (0.3, 0.77, 1.41, 2.6):
        fd = (float(psi(jnp.asarray(t + eps))) - float(psi(jnp.asarray(t - eps)))) / (2.0 * eps)
        assert abs(fd - float(rate(jnp.asarray(t)))) < 1e-8 * max(1.0, abs(float(rate(jnp.asarray(t)))))
    # against an independent composite Simpson rule of the rate from rest
    ts = np.linspace(0.0, 1.5, 3001)
    vals = np.asarray(jax.vmap(rate)(jnp.asarray(ts)))
    simpson = (ts[1] - ts[0]) / 3.0 * (vals[0] + vals[-1] + 4.0 * vals[1:-1:2].sum() + 2.0 * vals[2:-1:2].sum())
    assert abs(float(psi(jnp.asarray(1.5))) - simpson) < 1e-10
    # the gait is mirror-symmetric over half a period: no net turning per period after the ramp
    assert abs(float(psi(jnp.asarray(2.0))) - float(psi(jnp.asarray(1.0)))) < 1e-13


def test_signed_distance_matches_brute_force(swimmers):
    pytest.importorskip("scipy.spatial")
    sw = swimmers["carling-curvature"]
    lab = swimmer3d.placed(sw, (0.5003, 0.4007, 0.3011), 0.3, jnp.asarray(1.3))
    res = 48
    band = 4.0 / res
    pts = eel_reference_3d.band_points(lab, res, band)
    sd = eel_reference_3d.evaluate_distance(pts, lab, sw.nodes, chunk=CHUNK)
    sel = np.flatnonzero(np.abs(sd.dist) < band)
    sel = sel[::max(1, sel.size // 1500)]                # a deterministic subsample of the band
    p = pts[sel]
    ref = eel_reference_3d.brute_force_distance(p, lab, sw.ds)
    err = np.abs(np.abs(sd.dist[sel]) - ref)
    assert err.max() < 1e-6
    assert np.array_equal(sd.dist[sel] < 0.0, eel_reference_3d.inside_reference(p, lab, sw.ds))
    # the in-plane distance at the foot alone misses the slopes of the head and the tail
    assert np.max(np.abs(np.abs(sd.foot_dist[sel]) - ref)) > 1e-4


def test_signed_distance_at_the_ends_and_on_top(swimmers):
    sw = swimmers["carling-curvature"]
    lab = swimmer3d.placed(sw, (0.0, 0.0, 0.0), 0.0, jnp.asarray(0.0))     # straight, at rest
    head, tail = float(lab.midline[0][0]), float(lab.midline[0][-1])
    pts = np.array([[head - 0.05, 0.0, 0.0],        # ahead of the tip, on the axis
                    [tail + 0.03, 0.0, 0.01],       # behind the tail, level with the end segment
                    [tail + 0.03, 0.0, 0.05],       # behind it and above the end segment
                    [head + 0.51, 0.0, 0.1],        # above the tallest section
                    [head + 0.51, 0.0, 0.0]])       # on the midline there: inside, half width away
    sd = eel_reference_3d.evaluate_distance(pts, lab, sw.nodes, chunk=CHUNK)
    hl = float(PROFILE.height(1.0, np))
    # from the midline the nearest points are the ends of the minor (lateral) axes of nearby sections
    s = np.linspace(0.45, 0.57, 1200001)
    inner = np.sqrt((s - 0.51) ** 2 + PROFILE.width(s, np) ** 2).min()
    assert inner < float(PROFILE.width(0.51, np)) - 1e-5          # the taper w' < 0 brings the surface closer
    np.testing.assert_allclose(sd.dist, [0.05, 0.03, np.hypot(0.03, 0.05 - hl), 0.02, -inner], atol=1e-12)
    np.testing.assert_allclose(np.stack(sd.normal)[:, 0], [-1.0, 0.0, 0.0], atol=1e-12)


def test_deformation_velocity_is_the_material_velocity(swimmers):
    rep = eel_reference_3d.velocity_report(names=("kern_fast",), points=200, swimmers=swimmers)["kern_fast"]
    assert rep["foot_minus_material_s_max"] < 1e-10
    assert rep["velocity_error_max"] < 1e-7 * rep["speed_max"]
    # bending a section model compresses the inner side: div u_def = -eta kappa_t / (1 - eta kappa)
    assert rep["divergence_model_max"] > 0.1
    assert rep["divergence_error_max"] < 1e-6 * rep["divergence_model_max"]


def test_measure_on_a_3d_grid(swimmers):
    sw = swimmers["carling-curvature"]
    grid = Grid((64, 32, 16), 1.0 / 16.0)
    measure = swimmer3d.make_measure(grid, sw, eps=grid.h, margin_cells=2, times=np.linspace(0.0, 2.0, 9))
    xc = (jnp.asarray(2.0), jnp.asarray(1.0), jnp.asarray(0.5))
    fm = jax.jit(measure)
    smp = fm(xc, jnp.asarray(0.2), jnp.asarray(1.3))
    again = fm(xc, jnp.asarray(0.2), jnp.asarray(1.3))
    assert all(d.shape == grid.shape for d in smp.dist)
    assert float(smp.extent) < measure.reach
    dc = np.asarray(smp.dist_c)
    assert dc.min() < 0.0 and dc.max() == FAR
    assert float(jnp.max(jnp.abs(smp.velocity[2]))) == 0.0
    assert float(jnp.max(jnp.abs(smp.velocity[1]))) > 0.0
    for a, b in zip(jax.tree_util.tree_leaves(smp), jax.tree_util.tree_leaves(again)):
        assert np.array_equal(np.asarray(a), np.asarray(b))


gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="3D deforming coupled step: XLA CPU compilation takes > 3 min; runs in GPU jobs")


def test_3d_deforming_body_validation():
    from fluidcraft.ref.free_body import DeformingBody, make_coupled_step
    grid = Grid((16, 16, 16), 1.0 / 16.0)
    with pytest.raises(ValueError, match="4 .* or 6"):
        make_coupled_step(grid, 1e-3, 0.01, DeformingBody(lambda *a: None, 1.0, (0.0, 0.0, 0.0)), None)
    dbody4 = DeformingBody(lambda *a: None, 1.0, (0.0,) * 4)
    dbody6 = DeformingBody(lambda *a: None, 1.0, (0.0,) * 6)
    assert float(dbody4.advance(0.2, jnp.asarray([0.5]), 0.1)) == pytest.approx(0.25)
    assert float(dbody6.advance(0.2, jnp.asarray([0.1, 0.2, 0.5]), 0.1)) == pytest.approx(0.25)


@gpu_only
def test_3d_deforming_coupled_step_conserves_momentum_and_repeats():
    sim = eel_reference_3d.swimming("carling", res=16, t_end=3.0 * (1.0 / 128.0), box=(2.0, 1.0, 0.5),
                      influence="reuse", tol=1e-8, repeats=2)
    rep = eel_reference_3d.swimming_summary(sim)
    assert rep["finite"]
    assert rep["bitwise_identical"]
    assert rep["vertical_speed_max_abs"] < 1e-11
    assert rep["fluid_momentum_max_abs"] < 1e-12
