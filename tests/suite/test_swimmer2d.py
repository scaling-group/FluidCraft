"""Swimmer geometry: midline integration, exact polygon SDF, section velocities, momentum-free deformation."""

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import ops, swimmer2d
from fluidcraft.ref.bdim import divergence_source, kern0
from fluidcraft.ref.free_body import momentum_free, rigid_modes
from fluidcraft.ref.grid import Grid


def test_prefix_sum_matches_cumsum():
    rng = np.random.default_rng(1)
    for n in (1, 2, 7, 64, 1000):
        x = rng.standard_normal(n)
        np.testing.assert_allclose(np.asarray(ops.prefix_sum(jnp.asarray(x))), np.cumsum(x),
                                   rtol=1e-12, atol=1e-12)


def _square_sdf(x, y, a):
    outside = np.hypot(np.maximum(np.abs(x) - a, 0.0), np.maximum(np.abs(y) - a, 0.0))
    inside = -np.minimum(a - np.abs(x), a - np.abs(y))
    return np.where((np.abs(x) > a) | (np.abs(y) > a), outside, inside)


def test_square_distance_and_normal_are_exact():
    a = 0.7
    square = jnp.asarray([[-a, a, a, -a], [a, a, -a, -a]])   # clockwise
    g = np.linspace(-1.6, 1.6, 81)                            # includes the centre and both diagonals
    x, y = (c.ravel() for c in np.meshgrid(g, g, indexing="ij"))
    exact = _square_sdf(x, y, a)
    for poly in (square, square[:, ::-1]):                     # both orientations
        d, (nx, ny), _ = swimmer2d.polygon_distance(jnp.asarray(x), jnp.asarray(y), poly, chunk=3)
        np.testing.assert_allclose(np.asarray(d), exact, rtol=0.0, atol=1e-14)
        # the normal is the gradient of the exact distance where that is unique
        out = (np.abs(x) > a + 1e-9) | (np.abs(y) > a + 1e-9)
        gx = np.where(np.abs(x) > a, np.sign(x) * (np.abs(x) - a), 0.0)
        gy = np.where(np.abs(y) > a, np.sign(y) * (np.abs(y) - a), 0.0)
        norm = np.hypot(gx, gy)
        sel = out & (norm > 1e-9)
        np.testing.assert_allclose(np.asarray(nx)[sel], (gx / np.where(norm > 0, norm, 1))[sel], atol=1e-12)
        np.testing.assert_allclose(np.asarray(ny)[sel], (gy / np.where(norm > 0, norm, 1))[sel], atol=1e-12)
        inner = (np.abs(x) < a - 1e-9) & (np.abs(y) < a - 1e-9) & (np.abs(np.abs(x) - np.abs(y)) > 1e-9)
        ex = np.where(np.abs(x) > np.abs(y), np.sign(x), 0.0)
        ey = np.where(np.abs(y) > np.abs(x), np.sign(y), 0.0)
        np.testing.assert_allclose(np.asarray(nx)[inner], ex[inner], atol=1e-12)
        np.testing.assert_allclose(np.asarray(ny)[inner], ey[inner], atol=1e-12)


def _reference_sdf(px, py, poly):
    """Independent numpy reference: minimum over the edges, inside by the winding angle."""
    a, b = poly, np.roll(poly, -1, axis=1)
    best = np.full(px.shape, np.inf)
    angle = np.zeros(px.shape)
    for k in range(a.shape[1]):
        ex, ey = b[0, k] - a[0, k], b[1, k] - a[1, k]
        t = np.clip(((px - a[0, k]) * ex + (py - a[1, k]) * ey) / (ex * ex + ey * ey), 0.0, 1.0)
        best = np.minimum(best, np.hypot(px - a[0, k] - t * ex, py - a[1, k] - t * ey))
        ux, uy, vx, vy = a[0, k] - px, a[1, k] - py, b[0, k] - px, b[1, k] - py
        angle += np.arctan2(ux * vy - uy * vx, ux * vx + uy * vy)
    return np.where(np.abs(angle) > np.pi, -best, best)


def test_concave_polygon_matches_an_independent_reference():
    # a star with seven spikes: concave, many vertices on rays from the centre
    k = np.arange(14)
    rad = np.where(k % 2 == 0, 1.0, 0.45)
    poly = np.stack([rad * np.cos(np.pi * k / 7), rad * np.sin(np.pi * k / 7)])
    rng = np.random.default_rng(3)
    px, py = rng.uniform(-1.3, 1.3, 4000), rng.uniform(-1.3, 1.3, 4000)
    exact = _reference_sdf(px, py, poly)
    keep = np.abs(exact) > 1e-9
    d, _, _ = swimmer2d.polygon_distance(jnp.asarray(px), jnp.asarray(py), jnp.asarray(poly), chunk=5)
    np.testing.assert_allclose(np.asarray(d)[keep], exact[keep], rtol=0.0, atol=1e-14)
    # points on the ray through vertices (half-open crossing rule): the centre row y = 0
    gx = np.linspace(-1.2, 1.2, 241)
    d0, _, _ = swimmer2d.polygon_distance(jnp.asarray(gx), jnp.zeros_like(jnp.asarray(gx)),
                                     jnp.asarray(poly))
    ref0 = _reference_sdf(gx, np.zeros_like(gx), poly)
    keep0 = np.abs(ref0) > 1e-9
    np.testing.assert_allclose(np.asarray(d0)[keep0], ref0[keep0], rtol=0.0, atol=1e-14)


def test_constant_curvature_midline_is_a_circular_arc():
    radius = 0.8
    errors = []
    for n in (41, 81, 161):
        s = jnp.linspace(0.0, 1.0, n)
        r, theta = swimmer2d.curvature_midline(lambda s, t: jnp.full_like(s, 1.0 / radius))(s, 0.0)
        exact = np.stack([radius * np.sin(np.asarray(s) / radius),
                          radius * (1.0 - np.cos(np.asarray(s) / radius))])
        np.testing.assert_allclose(np.asarray(theta), np.asarray(s) / radius, atol=1e-14)
        errors.append(float(np.max(np.abs(np.asarray(r) - exact))))
    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert np.all(np.abs(orders - 2.0) < 0.05), (errors, orders)


def _swimmer(angle, n=161, width=0.06):
    s = np.linspace(0.0, 1.0, n)
    w = width * np.sqrt(np.abs(np.sin(np.pi * s)))
    w[0] = w[-1] = 0.0
    return swimmer2d.Swimmer2D(s, w, swimmer2d.angle_midline(angle))


def test_outline_centroid_is_the_frame_origin():
    sw = _swimmer(lambda s, t: 1.1 * s * jnp.sin(t))
    frame, rate = swimmer2d.kinematics(sw, 0.7)
    area, c = swimmer2d.polygon_moments(frame.outline)
    assert float(area) < 0.0                      # clockwise, as documented
    np.testing.assert_allclose(np.asarray(c), 0.0, atol=1e-15)
    _, c_rate = jax.jvp(lambda t: swimmer2d.polygon_moments(swimmer2d.body_frame(sw, t).outline)[1],
                        (jnp.asarray(0.7),), (jnp.asarray(1.0),))
    np.testing.assert_allclose(np.asarray(c_rate), 0.0, atol=1e-14)


def _full_measure(grid, sw, eps):
    """A window covering the whole grid, so every face is measured."""
    return swimmer2d.make_measure(grid, sw, eps, margin_cells=max(grid.shape))


def _min_image(r, length):
    return r - length * np.round(r / length)


def test_rigid_rotation_gives_the_rigid_velocity_field():
    omega, kappa = 0.7, 1.3
    sw = _swimmer(lambda s, t: kappa * s + omega * t)
    grid = Grid((64, 64), 2.0 / 64)
    measure = _full_measure(grid, sw, grid.h)
    xc, alpha, t = (1.03, 0.97), 0.4, 0.3
    smp = measure((jnp.asarray(xc[0]), jnp.asarray(xc[1])), jnp.asarray(alpha), jnp.asarray(t))
    # compare away from the seam half a period from x_c, where the window and the
    # nearest periodic image may disagree by one period (mu0 = 1 there)
    seam = 2.0 * grid.h
    inner = []
    for d in range(2):
        x, y = grid.faces(d)
        rx = _min_image(x - xc[0], grid.lengths[0])
        ry = _min_image(y - xc[1], grid.lengths[1])
        inner.append((np.abs(rx) < 0.5 * grid.lengths[0] - seam)
                     & (np.abs(ry) < 0.5 * grid.lengths[1] - seam))
        expected = -omega * ry if d == 0 else omega * rx
        np.testing.assert_allclose(np.asarray(smp.velocity[d])[inner[d]], expected[inner[d]],
                                   rtol=0.0, atol=1e-13)
    # the rigid modes carry it entirely: nothing is left after the momentum-free correction
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(2)]
    modes = rigid_modes(faces, (jnp.asarray(xc[0]), jnp.asarray(xc[1])), grid.lengths)
    weight = tuple(1.0 - kern0(dd / grid.h) for dd in smp.dist)
    free, c, _ = momentum_free(smp.velocity, modes, weight, grid.h**2)
    np.testing.assert_allclose(np.asarray(c), [0.0, 0.0, omega], atol=1e-13)
    assert max(float(np.max(np.abs(np.asarray(f))[m])) for f, m in zip(free, inner)) < 1e-13


def test_deformation_is_free_of_momentum_after_the_correction():
    sw = _swimmer(lambda s, t: 0.9 * jnp.sin(2.0 * jnp.pi * (s - t)) * s + 0.3 * t)
    grid = Grid((96, 64), 2.4 / 96)
    eps = grid.h
    measure = _full_measure(grid, sw, eps)
    xc = (jnp.asarray(1.2), jnp.asarray(0.8))
    smp = measure(xc, jnp.asarray(0.2), jnp.asarray(0.45))
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(2)]
    modes = rigid_modes(faces, xc, grid.lengths)
    weight = tuple(1.0 - kern0(dd / eps) for dd in smp.dist)
    vol = grid.h**2
    free, c, mass = momentum_free(smp.velocity, modes, weight, vol)
    assert float(jnp.max(jnp.abs(c))) > 1e-3        # the raw deformation carries momentum
    for e in modes:
        p = sum(float(jnp.sum(e[d] * weight[d] * free[d])) for d in range(2)) * vol
        scale = sum(float(jnp.sum(jnp.abs(e[d] * weight[d] * smp.velocity[d]))) for d in range(2)) * vol
        assert abs(p) < 1e-13 * scale, (p, scale)


def test_bending_divergence_matches_the_section_model():
    """``div u_def = -eta kappa_t / (1 - eta kappa)`` inside a body bending at uniform curvature."""
    kappa0, kappa1, t = 1.0, 0.8, 0.5
    kappa_t = kappa0 + kappa1 * t
    s = np.linspace(0.0, 1.0, 1601)
    w = 0.12 * np.sqrt(np.abs(np.sin(np.pi * s)))
    w[0] = w[-1] = 0.0
    sw = swimmer2d.Swimmer2D(s, w, swimmer2d.curvature_midline(lambda s, t: jnp.full_like(s, kappa0 + kappa1 * t)))
    frame, _ = swimmer2d.kinematics(sw, t)
    head = np.asarray(frame.midline[:, 0])
    errors = []
    for n in (64, 128):
        grid = Grid((n, n), 1.6 / n)
        xc = (0.8, 0.8)
        smp = _full_measure(grid, sw, grid.h)((jnp.asarray(xc[0]), jnp.asarray(xc[1])),
                                              jnp.asarray(0.0), jnp.asarray(t))
        div = np.asarray(divergence_source(smp.velocity, jnp.full(grid.shape, -1.0), grid.h,
                                                grid.h))           # (1 - mu0) = 1: the plain D u_def
        cx, cy = grid.centres()
        centre = np.asarray(xc) + head + np.array([0.0, 1.0 / kappa_t])
        rho = np.hypot(cx - centre[0], cy - centre[1])
        eta = 1.0 / kappa_t - rho
        exact = -eta * kappa1 / (1.0 - eta * kappa_t)
        # deep inside, away from the tips: the angle from the head along the arc
        arc = np.arctan2(cx - centre[0], centre[1] - cy) * (1.0 / kappa_t)
        deep = (np.asarray(smp.dist_c) < -2.0 * grid.h) & (arc > 0.25) & (arc < 0.75)
        assert deep.sum() > 20
        errors.append(float(np.max(np.abs(div - exact)[deep])))
    # the error at least halves from h = 0.025 to 0.0125, i.e. order above 1 on these two grids
    # (the fans of the polyline's nearest point made it grow instead, O(ds / h))
    assert errors[0] < 2e-3 and errors[1] < 0.5 * errors[0], errors


def test_window_follows_the_body_across_the_periodic_boundary():
    sw = _swimmer(lambda s, t: 0.8 * s * jnp.cos(t))
    grid = Grid((128, 64), 4.0 / 128)
    measure = swimmer2d.make_measure(grid, sw, grid.h)
    assert measure.window[0] < grid.shape[0]
    shift = 37
    a = measure((jnp.asarray(1.0), jnp.asarray(1.0)), jnp.asarray(0.3), jnp.asarray(0.2))
    # one period plus 37 cells further: the same body, rolled by 37 cells
    b = measure((jnp.asarray(1.0 + grid.lengths[0] + shift * grid.h), jnp.asarray(1.0)),
                jnp.asarray(0.3), jnp.asarray(0.2))
    for d in range(2):
        np.testing.assert_allclose(np.roll(np.asarray(a.dist[d]), shift, axis=0),
                                   np.asarray(b.dist[d]), atol=1e-12)
        np.testing.assert_allclose(np.roll(np.asarray(a.velocity[d]), shift, axis=0),
                                   np.asarray(b.velocity[d]), atol=1e-12)
    # the body lies inside the window with its margin
    assert float(a.extent) < measure.reach
    near = np.asarray(a.dist[0]) < 2.0 * grid.h
    assert near.sum() > 10
