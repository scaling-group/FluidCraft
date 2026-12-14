"""BDIM kernels and mixing, and the probe operators of the history-free band."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import bdim, stepper
from fluidcraft.ref.grid import Grid


def _kernel(s):
    return 0.5 * (1.0 + np.cos(np.pi * s))


def test_kernel_limits():
    assert bdim.kern0(-1.0) == 0.0 and bdim.kern0(1.0) == 1.0
    assert abs(bdim.kern1(-1.0)) < 1e-15 and abs(bdim.kern1(1.0)) < 1e-15
    assert abs(bdim.kern1(0.0) - (0.25 - 1.0 / np.pi**2)) < 1e-15


def test_kernels_are_the_kernel_moments():
    for x in (-0.7, -0.2, 0.0, 0.35, 0.9):
        s = np.linspace(-1.0, x, 200001)  # integrate exactly up to x
        k = _kernel(s)
        assert abs(bdim.kern0(x) - np.trapezoid(k, s)) < 1e-9
        assert abs(bdim.kern1(x) + np.trapezoid(s * k, s)) < 1e-9


def test_mix_keeps_fluid_and_body_values():
    grid = Grid.periodic_box(32, 2)

    def disk(points):
        x, y = points[0] - np.pi, points[1] - np.pi
        r = np.hypot(x, y)
        r_safe = np.where(r > 0.0, r, 1.0)
        return r - 1.2, (x / r_safe, y / r_safe)

    def spin(points):
        return (-(points[1] - np.pi), points[0] - np.pi)

    imm = bdim.measure(grid, disk, spin)
    rng = np.random.default_rng(0)
    f = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    u = bdim.mix(f, imm, grid.h)
    for d in range(2):
        dist, _ = disk(grid.faces(d))
        far = dist > 2.0 * grid.h   # mu0 = 1 and mu1 = 0 with a one-cell margin for the stencil
        deep = dist < -2.0 * grid.h
        np.testing.assert_array_equal(np.asarray(u[d])[far], np.asarray(f[d])[far])
        np.testing.assert_allclose(np.asarray(u[d])[deep], np.asarray(imm.body[d])[deep],
                                   rtol=0.0, atol=1e-15)


def _gap(a, c, length):
    """Planar walls at x = a and x = c (periodic in x): signed distance and normal into the gap."""

    def sdf(points):
        x = points[0]

        def pdist(p, q):
            r = np.abs(p - q) % length
            return np.minimum(r, length - r)

        da, dc = pdist(x, a), pdist(x, c)
        inside = (x > a) & (x < c)
        left = da < dc
        d = np.where(inside, 1.0, -1.0) * np.minimum(da, dc)
        normal = [np.where(left, 1.0, -1.0)] + [np.zeros_like(x) for _ in points[1:]]
        return d, tuple(normal)

    return sdf


def _plane_couette(grid, a, c, speed):
    """Exact plane Couette flow u_1(x) in the gap; the wall at c moves at ``speed``."""
    length = grid.shape[0] * grid.h
    sdf = _gap(a, c, length)

    def body(points):
        d, normal = sdf(points)
        right = normal[0] < 0.0
        return (np.zeros_like(points[0]), np.where(right, speed, 0.0)) + tuple(
            np.zeros_like(points[0]) for _ in points[2:])

    imm = bdim.measure(grid, sdf, body)
    x = grid.faces(1)[0]
    u = [jnp.zeros(grid.shape) for _ in range(grid.ndim)]
    u[1] = jnp.asarray(np.clip(speed * (x - a) / (c - a), 0.0, speed))
    return imm, tuple(u), sdf


@pytest.mark.parametrize("shape", [(32, 8), (32, 8, 8)])
def test_ghost_and_extension_are_exact_for_a_linear_profile(shape):
    grid = Grid(shape, 1.0 / 32)
    a, c = 0.3 + 0.37 / 32, 0.7 + 0.81 / 32
    imm, u, sdf = _plane_couette(grid, a, c, 1.0)
    x = grid.faces(1)[0]
    linear = (x - a) / (c - a)          # the gap profile continued through both walls
    dist = np.asarray(sdf(grid.faces(1))[0])
    layer = (dist >= 0.0) & (dist < grid.h)
    g = np.asarray(bdim.ghost(u, imm, grid.h, grid.h)[1])
    np.testing.assert_allclose(g[layer], linear[layer], rtol=0.0, atol=1e-13)
    ext = np.asarray(bdim.extend(u, imm, grid.h, grid.h)[1])
    band = (dist > -2.0 * grid.h) & (dist < grid.h) & (np.abs(x - 0.5) < 0.4)
    near_left = band & (x < 0.5)
    np.testing.assert_allclose(ext[near_left], linear[near_left], rtol=0.0, atol=1e-13)


def test_rebuild_is_idempotent_and_affine_in_the_body_velocity():
    grid = Grid((32, 8), 1.0 / 32)
    imm, _, _ = _plane_couette(grid, 0.3 + 0.37 / 32, 0.7 + 0.81 / 32, 1.0)
    rng = np.random.default_rng(2)
    f = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    e = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    once = bdim.rebuild(f, imm, grid.h, grid.h)
    twice = bdim.rebuild(once, imm, grid.h, grid.h)
    for d in range(2):
        np.testing.assert_allclose(np.asarray(twice[d]), np.asarray(once[d]), rtol=0.0, atol=1e-14)
    zero = tuple(jnp.zeros(grid.shape) for _ in range(2))
    moved = bdim.with_body(imm, tuple(b + c for b, c in zip(imm.body, e)))
    response = bdim.rebuild(zero, bdim.with_body(imm, e), grid.h, grid.h)
    shifted = bdim.rebuild(f, moved, grid.h, grid.h)
    for d in range(2):
        np.testing.assert_allclose(np.asarray(shifted[d] - once[d]), np.asarray(response[d]),
                                   rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("eps_cells,switch", [(1.0, "c0"), (2.0, "c0"), (1.0, "c1"), (2.0, "c1")])
def test_exact_plane_couette_is_a_fixed_point_of_the_history_free_step(eps_cells, switch):
    """The wall-consistent closure reads a linear no-slip profile exactly, so nothing leaks.

    With the BDIM mixing the same exact field moves near the walls in one
    step (the band is curved on the kernel scale and receives the explicit
    momentum increment); here the fluid faces stay exact to round-off.
    """
    grid = Grid((48, 8), 1.0 / 48)
    a, c = 0.3 + 0.37 / 48, 0.7 + 0.81 / 48
    imm, u, sdf = _plane_couette(grid, a, c, 1.0)
    eps = eps_cells * grid.h
    nu = 0.1
    dt = 0.2 * grid.h**2 / nu
    hf = stepper.make_immersed_step(grid.h, nu, dt, **bdim.history_free(eps, switch))
    bd = stepper.make_immersed_step(grid.h, nu, dt)
    imm = bdim.immersion(imm.dist, imm.normal, imm.body, eps, imm.sigma)
    phi = jnp.zeros(grid.shape)
    fluid = np.asarray(sdf(grid.faces(1))[0]) >= eps
    v, p = u, phi
    for _ in range(2):
        v, p, _, _ = jax.jit(hf)(v, p, imm)
    w, q = u, phi
    for _ in range(2):
        w, q, _, _ = jax.jit(bd)(w, q, imm)
    exact = np.asarray(u[1])
    assert np.max(np.abs(np.asarray(v[1]) - exact)[fluid]) < 1e-12
    assert np.max(np.abs(np.asarray(v[0]))) < 1e-12
    # the BDIM mixing moves the same exact field by a visible fraction of h * du/dx
    assert np.max(np.abs(np.asarray(w[1]) - exact)[fluid]) > 1e-4


# --------------------------------------------------------------------------- C1 switch


def test_ramp_is_exact_at_its_ends_and_smooth():
    x = np.linspace(-0.5, 1.5, 2001)
    r = np.asarray(bdim.ramp(x))
    assert np.all(r[x <= 0.0] == 0.0) and np.all(r[x >= 1.0] == 1.0)
    assert np.all(np.diff(r) >= 0.0)
    dx = x[1] - x[0]
    slope = np.diff(r) / dx
    assert np.max(np.abs(np.diff(slope))) < 10.0 * dx   # the derivative is continuous (C2 step)


def _oblique_wall(grid, offset, theta=0.3):
    """Planar wall through (0.5, 0.5) + offset n, normal n = (cos theta, sin theta) into the fluid."""
    n = (np.cos(theta), np.sin(theta))

    def sdf(points):
        d = (points[0] - 0.5) * n[0] + (points[1] - 0.5) * n[1] - offset
        return d, (np.full_like(d, n[0]), np.full_like(d, n[1]))

    return sdf, n


def _immersion(grid, sdf, eps):
    dist, normal, body = [], [], []
    for d in range(grid.ndim):
        dd, nn = sdf(grid.faces(d))
        dist.append(jnp.asarray(dd))
        normal.append(tuple(jnp.asarray(c) for c in nn))
        body.append(jnp.zeros(grid.shape))
    return bdim.immersion(dist, normal, body, eps, jnp.zeros(grid.shape))


def test_c1_switch_is_continuous_as_a_wall_moves():
    """A curved profile near an oblique wall that moves by one cell in 200 steps.

    The C0 prototype jumps by O(h^2 u'') when a face crosses d = eps or a
    source crosses d = eps + h; the smooth switch changes by O(delta) per
    step, and its second differences are O(delta^2) (C1 in the geometry).
    """
    n = 48
    grid = Grid((n, n), 1.0 / n)
    h = grid.h
    slope, curv = 1.0, 20.0
    steps = 200
    delta = h / steps
    window = []
    for d in range(2):
        x, y = grid.faces(d)
        t = -(x - 0.5) * np.sin(0.3) + (y - 0.5) * np.cos(0.3)
        window.append(np.abs(t) < 0.2)
    ops = {}
    for switch in ("c0", "c1"):
        slots = bdim.history_free(h, switch)
        ops[switch] = (jax.jit(lambda u, m, f=slots["closure"]: f(u, m, h)),
                       jax.jit(lambda u, m, f=slots["immerse"]: f(u, m, h)))
    outputs = {"c0": [], "c1": []}
    mid, _ = _oblique_wall(grid, 0.87 * h)        # the same faces are compared at every position
    near = [w & (np.abs(mid(grid.faces(d))[0]) < 5.0 * h) for d, w in enumerate(window)]
    for k in range(steps + 1):
        sdf, _ = _oblique_wall(grid, 0.37 * h + k * delta)
        imm = _immersion(grid, sdf, h)
        dist = [np.asarray(m) for m in imm.dist]
        u = tuple(jnp.asarray(slope * dd + curv * dd * dd) for dd in dist)
        for switch, (closure, immerse) in ops.items():
            g, r = closure(u, imm), immerse(u, imm)
            outputs[switch].append(np.concatenate([np.asarray(a)[m] for a, m in zip(g + r, near + near)]))
    first = {k: np.max(np.abs(np.diff(np.stack(v), axis=0))) for k, v in outputs.items()}
    second = {k: np.max(np.abs(np.diff(np.stack(v), n=2, axis=0))) for k, v in outputs.items()}
    jump = curv * h * h
    assert first["c0"] > 0.3 * jump, first                 # the prototype jumps
    assert first["c1"] < 20.0 * (slope + curv * h) * delta, first
    assert second["c1"] < 1e-2 * jump, second              # no kinks either
    assert second["c0"] > 0.3 * jump, second


def test_c1_rebuild_starts_as_bdim_is_affine_and_ignores_the_band():
    grid = Grid.periodic_box(32, 2)

    def disk(points):
        x, y = points[0] - np.pi, points[1] - np.pi
        r = np.hypot(x, y)
        r_safe = np.where(r > 0.0, r, 1.0)
        return r - 1.2, (x / r_safe, y / r_safe)

    def spin(points):
        return (-(points[1] - np.pi), points[0] - np.pi)

    imm = bdim.measure(grid, disk, spin)
    h = grid.h
    rng = np.random.default_rng(3)
    f = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    e = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    zero = tuple(jnp.zeros(grid.shape) for _ in range(2))
    for a, b in zip(bdim.rebuild_c1(zero, imm, h, h), bdim.mix(zero, imm, h)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0.0, atol=1e-13)
    base = bdim.rebuild_c1(f, imm, h, h)
    moved = bdim.rebuild_c1(f, bdim.with_body(imm, tuple(b + c for b, c in zip(imm.body, e))), h, h)
    response = bdim.rebuild_c1(zero, bdim.with_body(imm, e), h, h)
    for a, b, c in zip(moved, base, response):
        np.testing.assert_allclose(np.asarray(a - b), np.asarray(c), rtol=0.0, atol=1e-12)
    # the band (d < eps) is rebuilt from the fluid alone: changing it changes nothing
    band = [np.asarray(m) < h for m in imm.dist]
    noisy = tuple(jnp.where(jnp.asarray(m), a + 1.0, a) for m, a in zip(band, f))
    for a, b in zip(bdim.rebuild_c1(noisy, imm, h, h), base):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0.0, atol=1e-12)
    # the closure too, on every face the momentum stencils can read (deep inside the
    # disk the sweep stops at its centre, where the normals oppose, and the closure
    # falls back to the state by design)
    for a, b, m in zip(bdim.ghost_c1(noisy, imm, h, h), bdim.ghost_c1(f, imm, h, h), imm.dist):
        near = np.asarray(m) > -2.0 * h
        np.testing.assert_allclose(np.asarray(a)[near], np.asarray(b)[near], rtol=0.0, atol=1e-12)


def test_c1_falls_back_to_bdim_in_a_gap_without_sources():
    """A gap 3 cells wide has no face at eps + h from both walls: closure = state, rebuild = mix."""
    grid = Grid((48, 8), 1.0 / 48)
    h = grid.h
    a = 0.4 + 0.29 * h
    imm, u, _ = _plane_couette(grid, a, a + 3.0 * h, 1.0)
    rng = np.random.default_rng(4)
    f = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
    for x, y in zip(bdim.ghost_c1(f, imm, h, h), f):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    for x, y in zip(bdim.rebuild_c1(f, imm, h, h), bdim.mix(f, imm, h)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=0.0, atol=1e-13)


def test_c1_rebuild_reads_its_own_side_of_a_thin_plate():
    """A plate 3 cells thick (thinner than 2 (eps + h)) with different shear on its two sides.

    The band of each side must hold the mix of that side's own linear
    profile, slope (mu0 d + mu1), with nothing read across the mid-plane;
    the C0 prototype differences extended values across it.
    """
    n = 64
    grid = Grid((n, 8), 1.0 / n)
    h = grid.h
    centre, half = 0.5 + 0.23 * h, 1.5 * h
    slopes = (0.7, -2.3)                       # left side, right side (relative velocity per distance)

    def sdf(points):
        x = points[0]
        d = np.abs(x - centre) - half
        side = np.where(x < centre, -1.0, 1.0)
        return d, (side, np.zeros_like(x))

    imm = _immersion(grid, sdf, h)
    x = grid.faces(1)[0]
    dist = np.asarray(imm.dist[1])
    left = x < centre
    profile = np.where(left, slopes[0], slopes[1]) * dist
    u = (jnp.zeros(grid.shape), jnp.asarray(profile))
    mu0 = np.asarray(bdim.kern0(dist / h))
    mu1 = h * np.asarray(bdim.kern1(dist / h))
    expected = np.where(left, slopes[0], slopes[1]) * (mu0 * dist + mu1)
    near = (np.abs(dist) < h) & (np.abs(x - centre) < 0.25)
    got = np.asarray(bdim.rebuild_c1(u, imm, h, h)[1])
    np.testing.assert_allclose(got[near], expected[near], rtol=0.0, atol=1e-12)
    old = np.asarray(bdim.rebuild(u, imm, h, h)[1])
    assert np.max(np.abs(old[near] - expected[near])) > 1e-4
