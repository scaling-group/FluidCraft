"""The data side of heart case stage 2, step S1 (fluidcraft.cases.bodies.left_heart_3d): meshes, exact signed distance, Fourier series in
time and the moving wall built from frames. Synthetic frames only; the
volunteer's data are not needed."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import left_heart_3d


@pytest.fixture(autouse=True)
def _x64():
    jax.config.update("jax_enable_x64", True)


def _cube(half=1.0):
    v = np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)], dtype=float)
    # outward-oriented triangles of the six faces (vertex index = 4 ix + 2 iy + iz)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    f = []
    for a, b, c, d in quads:
        f += [(a, b, c), (a, c, d)]
    return v, np.asarray(f)


def _icosphere(level=3):
    t = (1.0 + 5 ** 0.5) / 2.0
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
         [8, 6, 7], [9, 8, 1]]
    v = [np.asarray(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(level):
        cache, nf = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                p = v[a] + v[b]
                v.append(p / np.linalg.norm(p))
                cache[k] = len(v) - 1
            return cache[k]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    return np.asarray(v), np.asarray(f)


def test_stl_roundtrip_and_checks(tmp_path):
    v, f = _cube()
    p = tmp_path / "cube.stl"
    left_heart_3d.write_stl(str(p), v, f)
    vv, ff = left_heart_3d.weld(left_heart_3d.read_stl(str(p)))
    chk = left_heart_3d.mesh_checks(vv, ff)
    assert chk["ok"] and chk["triangles"] == 12 and chk["vertices"] == 8
    assert abs(chk["volume"] - 8.0) < 1e-6
    flipped = left_heart_3d.mesh_checks(vv, ff[:, ::-1])
    assert not flipped["ok"] and flipped["volume"] < 0.0
    opened = left_heart_3d.mesh_checks(vv, ff[:-1])
    assert not opened["ok"] and opened["boundary_edges"] == 3


def test_mesh_sdf_of_a_cube_is_exact():
    v, f = _cube(0.5)
    rng = np.random.default_rng(1)
    pts = rng.uniform(-1.2, 1.2, size=(3000, 3))
    got = np.asarray(left_heart_3d.mesh_sdf(v, f, pts, chunk=256))
    q = np.abs(pts) - 0.5
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    exact = -(outside + inside)                  # positive inside
    assert np.max(np.abs(got - exact)) < 1e-12


def test_fourier_roundtrip():
    rng = np.random.default_rng(2)
    vals = rng.normal(size=(9, 4))
    c = left_heart_3d.fourier_coefficients(vals, 4)
    back = np.stack([left_heart_3d.basis(j / 9, 4, np) @ c for j in range(9)])
    assert np.max(np.abs(back - vals)) < 1e-12
    x = 0.37
    eps = 1e-6
    num = (left_heart_3d.basis(x + eps, 4, np) - left_heart_3d.basis(x - eps, 4, np)) / (2 * eps)
    assert np.max(np.abs(num - left_heart_3d.dbasis(x, 4, np))) < 1e-6


def test_renormalised_distance_is_continuous():
    """No jump at |phi| = near (the earlier switch jumped by about 0.1 h), phi / |grad phi| inside
    near, phi beyond 3 near, a bounded slope everywhere and monotone in phi."""
    near = 0.03
    phi = np.linspace(-5 * near, 5 * near, 50001)
    for g in (0.6, 0.94, 1.0, 1.3):
        d = np.asarray(left_heart_3d.renormalised_distance(jnp.asarray(phi), jnp.asarray(g), near))
        step = np.max(np.abs(np.diff(d)))
        dphi = phi[1] - phi[0]
        assert step <= 2.5 * dphi / min(g, 1.0)                     # Lipschitz: no jump anywhere
        assert np.all(np.diff(d) > 0.0)                              # monotone in phi
        for x in (near, -near, 3 * near, -3 * near):                 # both sides of the blend's ends agree
            a, b = (float(left_heart_3d.renormalised_distance(jnp.asarray(x + s), jnp.asarray(g), near)) for s in (-1e-9, 1e-9))
            assert abs(a - b) < 1e-8
        inner = np.abs(phi) < near
        assert np.allclose(d[inner], phi[inner] / g, rtol=0, atol=1e-15)
        outer = np.abs(phi) >= 3 * near
        assert np.array_equal(d[outer], phi[outer])


def test_schedule_keeps_a_valve_open():
    case = {"T": 5.0, "schedule": left_heart_3d.schedule(0.97, 0.33)}
    for x in np.linspace(0.0, 1.0, 2001):
        m, a = (float(o) for o in left_heart_3d.opening(case, x * case["T"]))
        assert max(m, a) >= 0.5 - 1e-12
    m, a = left_heart_3d.opening(case, 0.6 * case["T"])
    assert float(m) == 1.0 and float(a) == 0.0          # diastole
    m, a = left_heart_3d.opening(case, 0.15 * case["T"])
    assert float(m) == 0.0 and float(a) == 1.0          # systole


def test_pulsating_sphere_wall_velocity():
    """Frames of a sphere of radius r(x) = 0.5 (1 + 0.1 sin 2 pi x): the interpolated distance and the wall's normal
    velocity on the surface against r(t) and r'(t)."""
    v0, f = _icosphere(3)
    n, modes, period = 9, 4, 2.0
    r = lambda x: 0.5 * (1.0 + 0.1 * np.sin(2 * np.pi * x))
    frames = [(v0 * r(j / n), f) for j in range(n)]
    hb = 0.02
    lo = np.full(3, -0.7)
    bn = (71, 71, 71)
    case = {"frames": frames, "modes": modes, "T": period, "sha": "test"}
    lay = {"level": "test", "bg_lo": lo, "bg_h": hb, "bg_n": bn, "origin": np.zeros(3)}
    tab = left_heart_3d.build_tables(case, lay, None, log=lambda *a: None)
    vols = [left_heart_3d.signed_volume(*fr) for fr in frames]
    rel = max(abs(a - b) / b for a, b in zip(tab["sdf_volume"], vols))
    assert rel < 0.01
    part = left_heart_3d.lv_part(case, lay, {"coef": tab["coef"]})
    rng = np.random.default_rng(3)
    dirs = rng.normal(size=(200, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for x in (0.1, 0.55, 0.8):
        t = x * period
        rr = r(x)
        pts = dirs * rr
        d, nrm, b = part(tuple(jnp.asarray(pts[:, e]) for e in range(3)), jnp.asarray(t))
        d = np.asarray(d)
        # the icosphere (level 3) lies inside the sphere by up to about 0.3 % of r
        assert np.max(np.abs(d)) < 0.01 * rr
        bn_ = sum(np.asarray(b[e]) * dirs[:, e] for e in range(3))       # outward wall speed
        rdot = 0.5 * 0.1 * 2 * np.pi * math.cos(2 * np.pi * x) / period
        assert np.max(np.abs(bn_ - rdot)) < 0.05 * 0.5 * 0.1 * 2 * np.pi / period
        nin = np.stack([np.asarray(c) for c in nrm], axis=1)
        assert np.min(np.sum(nin * -dirs, axis=1)) > 0.99                # normal into the fluid (inwards)


def _open_tube(n_theta=24, n_z=6, r=0.3, length=1.0):
    """An open cylinder (two boundary loops) with outward-facing triangles."""
    v = [[r * math.cos(2 * math.pi * k / n_theta), r * math.sin(2 * math.pi * k / n_theta), length * j / (n_z - 1)]
         for j in range(n_z) for k in range(n_theta)]
    f = []
    for j in range(n_z - 1):
        for k in range(n_theta):
            a, b = j * n_theta + k, j * n_theta + (k + 1) % n_theta
            c, d = a + n_theta, b + n_theta
            f += [(a, b, d), (a, d, c)]
    return np.asarray(v, float), np.asarray(f)


def test_cap_openings_closes_an_open_tube():
    """S2: capping the two ends of an open tube gives a closed, oriented mesh of the right volume and
    two openings whose normals point out of the tube."""
    v, f = _open_tube()
    vc, fc, ops = left_heart_3d.cap_openings(v, f)
    chk = left_heart_3d.mesh_checks(vc, fc)
    assert chk["ok"] and chk["boundary_edges"] == 0
    poly = 0.5 * 24 * 0.3 ** 2 * math.sin(2 * math.pi / 24)            # the 24-gon's area
    assert abs(chk["volume"] - poly * 1.0) < 1e-12
    assert len(ops) == 2
    for o in ops:
        assert abs(o["r"] - 0.3) < 1e-12
        z = o["c"][2]
        assert (o["n"][2] > 0.999) if z > 0.5 else (o["n"][2] < -0.999)


def test_volume_shift_matches_the_volume_curve():
    """S2-G2 on synthetic frames: a sphere whose radius follows r(x); after the shift delta(t) the smoothed-step volume
    of the interpolated distance equals the Fourier series of the frames' mesh volumes to 1e-3 of the stroke volume,
    also between the samples, and the part's wall velocity carries -delta'(t)."""
    v0, f = _icosphere(3)
    n, modes, period = 9, 4, 2.0
    r = lambda x: 0.5 * (1.0 + 0.1 * np.sin(2 * np.pi * x))
    frames = [(v0 * r(j / n), f) for j in range(n)]
    hb = 0.02
    lay = {"level": "test", "bg_lo": np.full(3, -0.7), "bg_h": hb, "bg_n": (71, 71, 71), "origin": np.zeros(3)}
    vols = np.asarray([left_heart_3d.signed_volume(*fr) for fr in frames])
    case = {"frames": frames, "modes": modes, "T": period, "sha": "test", "volumes": vols,
            "vol_coef": left_heart_3d.fourier_coefficients(vols, modes)}
    tab = left_heart_3d._lv_tables(case, lay, None, log=lambda *a: None)
    sh = left_heart_3d.volume_shift(case, tab["coef"], hb, samples=18, iters=6)
    assert sh["after_max"] <= 1e-3
    assert sh["after_max"] < sh["before_max"]
    plain = left_heart_3d.lv_part(case, lay, {"coef": tab["coef"]})
    shifted = left_heart_3d.lv_part(case, lay, {"coef": tab["coef"], "dcoef": jnp.asarray(sh["dcoef"])})
    pts = (jnp.asarray([0.1, 0.0]), jnp.asarray([0.0, 0.1]), jnp.asarray([0.05, -0.05]))   # two points near the centre
    t = 0.3 * period
    d0, n0, b0 = plain(pts, jnp.asarray(t))
    d1, n1, b1 = shifted(pts, jnp.asarray(t))
    x = t / period
    sm = (len(sh["dcoef"]) - 1) // 2                    # delta's series has its own modes
    assert sm == sh["shift_modes"] == min(left_heart_3d.SHIFT_MODES, (18 - 1) // 2)
    dl = float(left_heart_3d.basis(x, sm, np) @ sh["dcoef"])
    dlt = float(left_heart_3d.dbasis(x, sm, np) @ sh["dcoef"]) / period
    # both points are about 0.4 inside the surface, |phi| > 3 near: the distance is phi itself, shifted by delta
    assert np.allclose(np.asarray(d1), np.asarray(d0) - dl, atol=1e-12)
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(n0, n1))
    vn0 = sum(np.asarray(b) * np.asarray(nn) for b, nn in zip(b0, n0))
    vn1 = sum(np.asarray(b) * np.asarray(nn) for b, nn in zip(b1, n1))
    # vn = -phi_t / |grad phi| and |grad phi| is 1 to a few per cent for an interpolated distance
    assert np.allclose(vn1 - vn0, dlt, rtol=0.05, atol=1e-12)
    assert abs(dl) > 0.0


def test_time_weights():
    """Truncate keeps modes <= K with weight 1; the smoothing spline's weights fall with the mode."""
    old = left_heart_3d.TIME_FILTER
    try:
        left_heart_3d.TIME_FILTER = ("truncate", 10.0)
        w = left_heart_3d.time_weights(12)
        assert w.shape == (25,) and w[0] == 1.0
        assert np.array_equal(w[1:13], np.r_[np.ones(10), np.zeros(2)]) and np.array_equal(w[13:], w[1:13])
        left_heart_3d.TIME_FILTER = ("spline", 1e-5)
        w = left_heart_3d.time_weights(12)
        assert w[0] == 1.0 and np.all(np.diff(w[1:13]) < 0.0) and np.array_equal(w[13:], w[1:13])
        assert abs(w[1] - 1.0 / (1.0 + 1e-5 * (2 * np.pi) ** 4)) < 1e-15
        left_heart_3d.TIME_FILTER = ("spline", 0.0)
        assert np.array_equal(left_heart_3d.time_weights(12), np.ones(25))
    finally:
        left_heart_3d.TIME_FILTER = old


def test_skirt_and_flange():
    """A loop extruded along the axis and capped adds the prism's volume and stays a closed oriented
    mesh; a flange widens an open surface by its margin along the surface."""
    v, f = _open_tube()
    loops = left_heart_3d.directed_loops(f)
    low = int(np.argmin([v[lp][:, 2].mean() for lp in loops]))
    v2, f2 = left_heart_3d.extrude_loop(v, f, loops[low], np.array([0.0, 0.0, -0.25]))
    vc, fc, ops = left_heart_3d.cap_openings(v2, f2)
    chk = left_heart_3d.mesh_checks(vc, fc)
    poly = 0.5 * 24 * 0.3 ** 2 * math.sin(2 * math.pi / 24)
    assert chk["ok"] and abs(chk["volume"] - poly * 1.25) < 1e-12
    assert min(o["c"][2] for o in ops) == pytest.approx(-0.25)
    # a flat disk (a fan) of radius 0.3: the flange moves its rim outward, in the disk's plane
    n = 24
    dv = np.asarray([[0.0, 0.0, 0.0]] + [[0.3 * math.cos(2 * math.pi * k / n), 0.3 * math.sin(2 * math.pi * k / n), 0.0]
                                         for k in range(n)])
    df = np.asarray([(0, 1 + k, 1 + (k + 1) % n) for k in range(n)])
    lp = left_heart_3d.directed_loops(df)[0]
    fv, ff = left_heart_3d.flange(dv, df, lp, 0.05)
    new = fv[len(dv):]
    assert np.allclose(np.linalg.norm(new, axis=1), 0.35, atol=1e-12) and np.allclose(new[:, 2], 0.0)
    assert len(ff) == len(df) + 2 * n and len(left_heart_3d.directed_loops(ff)) == 1


def test_keep_apart_gives_the_minimum_wall():
    """Two half-spaces 0.02 apart get a wall of 0.06, each side moved back by 0.02; two that are 0.1
    apart are not changed."""
    x = np.linspace(-0.2, 0.2, 801)
    for gap, moved in ((0.02, 0.02), (0.1, 0.0)):
        da, db = -x - 0.5 * gap, x - 0.5 * gap               # A: x < -gap/2, B: x > gap/2
        a, b = (np.asarray(c) for c in left_heart_3d.keep_apart(jnp.asarray(da), jnp.asarray(db), 0.06))
        edge_a, edge_b = x[a > 0.0].max(), x[b > 0.0].min()
        assert abs(edge_a - (-0.5 * gap - moved)) < 1e-3 and abs(edge_b - (0.5 * gap + moved)) < 1e-3
        assert np.all(a <= da + 1e-15) and np.all(b <= db + 1e-15)
        if moved == 0.0:
            assert np.array_equal(a[da > -0.02], da[da > -0.02])


def test_valve_wall_is_put_up_by_its_thickness():
    """The unsigned distance to a square, and the wall about it: absent (deeper than the kernel) at
    half = -eps, a slab of the full half thickness when closed."""
    sq = np.asarray([[0.0, -0.5, -0.5], [0.0, 0.5, -0.5], [0.0, 0.5, 0.5], [0.0, -0.5, 0.5]])
    fq = np.asarray([(0, 1, 2), (0, 2, 3)])
    pts = np.asarray([[0.2, 0.0, 0.0], [-0.1, 0.3, 0.3], [0.0, 0.8, 0.0], [0.3, 0.9, 0.5]])
    d = np.asarray(left_heart_3d.mesh_udf(sq, fq, pts, chunk=4))
    assert np.allclose(d, [0.2, 0.1, 0.3, 0.5], atol=1e-14)
    hb = 0.02
    box = {"lo": np.array([-0.3, -0.8, -0.8]), "n": (31, 81, 81), "margin": 0.3}
    tab = left_heart_3d.shell_table(sq, fq, box["lo"], hb, box["n"], chunk=4096)
    assert tab.shape == (4, 31, 81, 81)
    eps, full = 0.04, 0.1
    state = {"c": 0.0}
    wall = left_heart_3d._shell(np.zeros(3), tab, box, hb, lambda t: state["c"] * (full + eps) - eps)
    x = np.array([0.0, 0.05, 0.13, 0.2])
    p = (jnp.asarray(x), jnp.zeros(4), jnp.zeros(4))
    d0, _, b0 = wall(p, 0.0)
    assert np.all(np.asarray(d0) <= -eps + 1e-12)                 # open: nothing within the kernel
    state["c"] = 1.0
    d1, n1, _ = wall(p, 0.0)
    # trilinear |x| is exact at the nodes; 0.05 and 0.13 lie between nodes on one side of the kink
    assert np.allclose(np.asarray(d1), full - x, atol=1e-12)
    assert np.allclose(np.asarray(n1[0])[1:], -1.0, atol=1e-9)    # out of the solid: away from the surface
    assert all(float(np.max(np.abs(np.asarray(c)))) == 0.0 for c in b0)
    far, _, _ = wall((jnp.asarray([5.0]), jnp.zeros(1), jnp.zeros(1)), 0.0)
    assert float(far[0]) == pytest.approx(full - box["margin"])


def test_measure_fn_matches_measure():
    """The geometry function that takes the grid's points as arguments gives the same immersion as
    fluidcraft.ref.prescribed_deforming.measure (which compiles them in as constants)."""
    from fluidcraft.ref import prescribed_deforming as dfm
    from fluidcraft.ref.grid import Grid

    grid = Grid.bounded((12, 10, 8), 0.1, ghost=left_heart_3d.GHOST)
    origin = np.array([0.6, 0.5, 0.4])

    def make_body(tables):
        return dfm.intersect(left_heart_3d._sphere(origin, np.array([0.05, 0.0, -0.02]), tables["r"]),
                             dfm.solid(left_heart_3d._beyond(origin, np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.9)))

    tables = {"r": jnp.asarray(0.33)}
    ref = dfm.measure(grid, make_body(tables), 0.3, left_heart_3d.EPS_CELLS)
    fn, faces, centres = left_heart_3d.measure_fn(grid, make_body)
    imm = fn(jnp.asarray(0.3), tables, faces, centres)
    for a, b in zip(ref.mu0, imm.mu0):
        assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-14)
    assert np.allclose(np.asarray(ref.sigma), np.asarray(imm.sigma), atol=1e-14)
    assert float(np.asarray(imm.mu0[0]).min()) < 0.5 < float(np.asarray(imm.mu0[0]).max())     # solid and fluid both


def test_outlet_lid_shuts_the_open_side():
    """The lid is a slab about the open side within the pipe's radius; shut, the distance on the side is
    its half thickness (mu0 = 0 there when that is at least eps), open it leaves no trace."""
    eps, full = 0.02, 0.05
    state = {"c": 1.0}
    lid = left_heart_3d._lid(np.zeros(3), np.array([0.3, -0.2, 0.0]), 0.25, 1.0, lambda t: state["c"] * (full + eps) - eps)
    pts = (jnp.asarray([0.3, 0.3, 0.3, 0.6]), jnp.asarray([-0.2, -0.2, -0.2, -0.2]), jnp.asarray([1.0, 0.97, 0.9, 1.0]))
    d, n, b = lid(pts, 0.0)
    assert np.allclose(np.asarray(d), [0.05, 0.02, -0.05, -0.05], atol=1e-14)      # the last is outside the radius
    assert abs(float(left_heart_3d.heaviside(-d[0], eps))) < 1e-15                           # sealed on the side
    assert all(float(np.max(np.abs(np.asarray(c)))) == 0.0 for c in b)
    state["c"] = 0.0
    d, _, _ = lid(pts, 0.0)
    assert np.all(np.asarray(d) <= -eps + 1e-14)


def test_s2_conditions_open_both_axis2_sides():
    old = left_heart_3d.STEP
    try:
        left_heart_3d.STEP = 2
        (a_lo, a_hi), (b_lo, b_hi), (c_lo, c_hi) = left_heart_3d.conditions()
        assert a_lo.kind == a_hi.kind == b_lo.kind == b_hi.kind == "wall"
        assert c_lo.kind == c_hi.kind == "outflow" and c_lo.backflow and c_hi.backflow
    finally:
        left_heart_3d.STEP = old
