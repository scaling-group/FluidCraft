"""Open thin surfaces (ref/structures/thin_body.py): T0-4 (the transfer J) and T0-5 (the distance field).

Written before the implementation.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref.structures import thin_body
from fluidcraft.ref.free_body import rigid_modes
from fluidcraft.ref.grid import Grid


def _grid_surface(xyz, half=0.0):
    """Triangles of a structured patch xyz (I, J, 3): each quad split along its (i, j)-(i+1, j+1) diagonal."""
    x = np.asarray(xyz, dtype=np.float64)
    ni, nj = x.shape[:2]
    idx = np.arange(ni * nj).reshape(ni, nj)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return thin_body.Mesh(x.reshape(-1, 3), tri, np.broadcast_to(np.asarray(half, np.float64), (ni * nj,)).copy())


def _grid2():
    return Grid((48, 40), 0.05)


def _grid3():
    return Grid((24, 20, 22), 0.1)


def _arc(n=33, radius=0.6, centre=(1.2, 1.0), span=(0.3, 2.4)):
    th = np.linspace(*span, n)
    return np.stack([centre[0] + radius * np.cos(th), centre[1] + radius * np.sin(th)], 1), th


def test_min_half_thickness():
    assert thin_body.min_half_thickness(1.0, 3) == pytest.approx(1.0 + 0.5 * math.sqrt(3))
    assert thin_body.min_half_thickness(1.0, 3) == pytest.approx(1.866, abs=1e-3)   # WaterLilyMeshBodies
    assert thin_body.min_half_thickness(2.0, 2, 0.5) == pytest.approx(2.0 * (0.5 + 0.5 * math.sqrt(2)))


# ------------------------------------------------------------------ T0-5: distance against closed forms

def test_segment_distance_exact():
    g = _grid2()
    mesh = thin_body.polyline([[0.7, 0.4], [1.6, 1.5]], half=0.02)
    imm, _ = thin_body.measure_open(g, mesh, t_min=0.0)
    a, b = np.array([0.7, 0.4]), np.array([1.6, 1.5])
    for d in range(2):
        x = np.stack([c.ravel() for c in g.faces(d)], 1)
        t = np.clip((x - a) @ (b - a) / np.dot(b - a, b - a), 0, 1)
        s = np.linalg.norm(x - (a + t[:, None] * (b - a)), axis=1)
        assert np.max(np.abs(np.asarray(imm.dist[d]).ravel() - (s - 0.02))) <= 1e-12


def test_arc_distance_within_chord_error():
    g = _grid2()
    pts, th = _arc()
    mesh = thin_body.polyline(pts)
    imm, _ = thin_body.measure_open(g, mesh, t_min=0.0)
    radius, centre = 0.6, np.array([1.2, 1.0])
    sag = radius * (1.0 - math.cos(0.5 * (th[1] - th[0])))
    for d in range(2):
        x = np.stack([c.ravel() for c in g.faces(d)], 1)
        ang = np.arctan2(x[:, 1] - centre[1], x[:, 0] - centre[0])
        inside = (ang > th[0] + 0.05) & (ang < th[-1] - 0.05)
        exact = np.abs(np.linalg.norm(x - centre, axis=1) - radius)
        err = np.abs(np.asarray(imm.dist[d]).ravel() - exact)[inside]
        assert np.max(err) <= sag * (1 + 1e-9) + 1e-12


def test_plane_patch_distance_exact():
    g = _grid3()
    u = np.linspace(0.5, 1.6, 7)
    w = np.linspace(0.4, 1.5, 6)
    xyz = np.stack(list(np.meshgrid(u, w, indexing="ij")) + [np.full((7, 6), 1.03)], -1)
    xyz = xyz[..., [0, 2, 1]]          # the patch in the plane x_1 = 1.03
    mesh = _grid_surface(xyz, half=0.01)
    imm, _ = thin_body.measure_open(g, mesh, t_min=0.0)
    for d in range(3):
        x = np.stack([c.ravel() for c in g.faces(d)], 1)
        cx = np.clip(x[:, 0], 0.5, 1.6)
        cz = np.clip(x[:, 2], 0.4, 1.5)
        s = np.sqrt((x[:, 0] - cx) ** 2 + (x[:, 1] - 1.03) ** 2 + (x[:, 2] - cz) ** 2)
        assert np.max(np.abs(np.asarray(imm.dist[d]).ravel() - (s - 0.01))) <= 1e-12


def test_sphere_patch_distance_within_chord_error():
    g = _grid3()
    radius, centre = 0.7, np.array([1.2, 1.0, 1.1])
    th = np.linspace(0.6, 1.9, 21)          # polar
    ph = np.linspace(-0.7, 0.7, 21)         # azimuth
    T, P = np.meshgrid(th, ph, indexing="ij")
    xyz = centre + radius * np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1)
    mesh = _grid_surface(xyz)
    imm, _ = thin_body.measure_open(g, mesh, t_min=0.0)
    # sag of a triangle with edges up to the diagonal of a (dth, dph) cell
    edge = radius * math.hypot(th[1] - th[0], ph[1] - ph[0])
    sag = radius - math.sqrt(radius**2 - (edge / math.sqrt(3)) ** 2)
    for d in range(3):
        x = np.stack([c.ravel() for c in g.faces(d)], 1)
        r = x - centre
        rho = np.linalg.norm(r, axis=1)
        t_x = np.arccos(np.clip(r[:, 2] / rho, -1, 1))
        p_x = np.arctan2(r[:, 1], r[:, 0])
        inside = (t_x > th[0] + 0.1) & (t_x < th[-1] - 0.1) & (p_x > ph[0] + 0.1) & (p_x < ph[-1] - 0.1)
        inside &= rho > 0.2
        exact = np.abs(rho - radius)
        err = np.abs(np.asarray(imm.dist[d]).ravel() - exact)[inside]
        assert inside.sum() > 100
        assert np.max(err) <= sag * (1 + 1e-9) + 1e-12


def test_every_band_face_has_a_closest_point():
    g = _grid2()
    pts, _ = _arc()
    imm, tr = thin_body.measure_open(g, thin_body.polyline(pts))
    for d in range(2):
        band = np.asarray(imm.mu0[d]) < 1.0
        assert band.any()
        el = np.asarray(tr.maps[d].el).reshape(g.shape)
        assert np.all((el[band] >= 0) & (el[band] < len(pts) - 1))
        assert np.all(np.isfinite(np.asarray(imm.dist[d])))


def test_minimum_thickness_core_on_every_line():
    """With t_min the sheet has a mu0 = 0 face on every grid line crossing it (any sub-cell position)."""
    for shift in (0.0, 0.13, 0.37, 0.5, 0.81):
        g = _grid2()
        x0 = 1.0 + shift * g.h
        mesh = thin_body.polyline([[x0 - 0.6, 0.2], [x0 + 0.6, 1.75]])   # oblique
        imm, _ = thin_body.measure_open(g, mesh)
        sdf_open = np.asarray(imm.dist[0])
        mu0 = np.asarray(imm.mu0[0])
        # every row (fixed x_1) that the sheet crosses well inside its ends
        for j in range(8, 32):
            row = mu0[:, j]
            if np.min(sdf_open[:, j]) < -g.h:
                assert np.any(row == 0.0), (shift, j)


# ------------------------------------------------------------------ T0-4: J and its transpose

@pytest.mark.parametrize("dim", [2, 3])
def test_transfer_adjoint(dim):
    rng = np.random.default_rng(3)
    if dim == 2:
        g = _grid2()
        pts, _ = _arc()
        mesh = thin_body.polyline(pts)
    else:
        g = _grid3()
        u = np.linspace(0.5, 1.6, 6)
        w = np.linspace(0.4, 1.5, 5)
        U, W = np.meshgrid(u, w, indexing="ij")
        xyz = np.stack([U, 1.0 + 0.2 * np.sin(2 * U) * np.cos(W), W], -1)
        mesh = _grid_surface(xyz)
    _, tr = thin_body.measure_open(g, mesh)
    V = jnp.asarray(rng.standard_normal(mesh.vertices.shape))
    f = tuple(jnp.asarray(rng.standard_normal(g.shape)) for _ in range(dim))
    jv = tr.apply(V)
    lhs = float(jnp.sum(V * tr.transpose(f)))
    rhs = float(sum(jnp.sum(a * b) for a, b in zip(jv, f)))
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs), 1.0)


@pytest.mark.parametrize("dim", [2, 3])
def test_transfer_rigid_modes(dim):
    """Rigid vertex velocities give the rigid velocity at every face: J's columns equal rigid_modes."""
    if dim == 2:
        g = _grid2()
        pts, _ = _arc()
        mesh = thin_body.polyline(pts)
    else:
        g = _grid3()
        u = np.linspace(0.5, 1.6, 6)
        w = np.linspace(0.4, 1.5, 5)
        U, W = np.meshgrid(u, w, indexing="ij")
        mesh = _grid_surface(np.stack([U, 1.0 + 0.2 * np.sin(2 * U) * np.cos(W), W], -1))
    _, tr = thin_body.measure_open(g, mesh)
    xc = tuple(float(c) for c in np.mean(mesh.vertices, axis=0))
    faces = tuple(tuple(jnp.asarray(c) for c in g.faces(d)) for d in range(dim))
    modes = rigid_modes(faces, xc)
    X = np.asarray(mesh.vertices) - np.asarray(xc)
    nmodes = len(modes)
    for k in range(nmodes):
        if k < dim:
            V = np.zeros_like(X)
            V[:, k] = 1.0
        elif dim == 2:
            V = np.stack([-X[:, 1], X[:, 0]], 1)
        else:
            axis = np.eye(3)[k - 3]
            V = np.cross(axis, X)
        jv = tr.apply(jnp.asarray(V))
        for d in range(dim):
            ref = np.asarray(modes[k][d])
            err = np.max(np.abs(np.asarray(jv[d]) - ref))
            assert err <= 1e-12 * max(1.0, np.max(np.abs(ref))), (k, d, err)


def test_open_end_moves_rigidly():
    """T2 revision 1: beyond an open end the faces get the end vertex's velocity plus the end segment's rigid
    rotation, not the segment's stretch rate extrapolated over the cap; beside the sheet J is unchanged."""
    g = _grid2()
    pts = np.stack([np.linspace(0.6, 1.8, 13), np.full(13, 1.0)], 1)       # straight, along x, 0.1 segments
    mesh = thin_body.polyline(pts)
    _, tr = thin_body.measure_open(g, mesh)
    # every vertex is pulled along the sheet at a rate proportional to its distance from the left end,
    # and the last segment is also turned: vertex 12 moves up
    V = np.zeros_like(pts)
    V[:, 0] = 0.3 * (pts[:, 0] - 0.6)
    V[-1, 1] = 0.2
    jv = tr.apply(jnp.asarray(V))
    t = pts[-1] - pts[-2]
    omega = (t[0] * (V[-1, 1] - V[-2, 1]) - t[1] * (V[-1, 0] - V[-2, 0])) / float(t @ t)
    n_end = 0
    for d in range(2):
        fm = tr.maps[d]
        x = np.stack([np.ravel(np.asarray(c)) for c in g.faces(d)], 1)
        end = np.asarray(fm.rigid_end) == 1.0
        el = np.asarray(fm.el)
        beyond_right = end & (el == len(pts) - 2)
        beyond_left = end & (el == 0)
        assert np.all(x[beyond_right, 0] >= pts[-1, 0] - 1e-12) and np.all(x[beyond_left, 0] <= pts[0, 0] + 1e-12)
        r = x[beyond_right] - pts[-1]
        ref = V[-1] + omega * np.stack([-r[:, 1], r[:, 0]], 1)[:, :]
        b = np.ravel(np.asarray(jv[d]))
        assert np.max(np.abs(b[beyond_right] - ref[:, d])) <= 1e-13
        assert np.max(np.abs(b[beyond_left] - V[0, d])) <= 1e-13      # the left end's segment does not turn
        # beside the sheet (closest point inside a segment) the velocity is the interpolated one
        inside = ~end & (x[:, 0] > 0.65) & (x[:, 0] < 1.65)
        if d == 0:
            assert np.max(np.abs(b[inside] - 0.3 * (x[inside, 0] - 0.6))) <= 1e-13
        n_end += int(beyond_right.sum())
    assert n_end > 0


def test_flat_end_is_the_box_distance():
    """T2 revision 2: ``end="flat"`` cuts the thick sheet square at its end vertices; near the body the distance
    is the box's signed distance (the default round cap reaches max(half, t_min) past each end)."""
    g = _grid2()
    pts = np.stack([np.linspace(0.6, 1.8, 13), np.full(13, 1.0)], 1)
    mesh = thin_body.polyline(pts, half=0.1)
    imm_f, _ = thin_body.measure_open(g, mesh, end="flat")
    imm_r, _ = thin_body.measure_open(g, mesh)
    for d in range(2):
        x, y = (np.asarray(c) for c in g.faces(d))
        qx, qy = np.abs(x - 1.2) - 0.6, np.abs(y - 1.0) - 0.1
        box = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
        band = np.abs(box) <= 2 * g.h
        assert np.max(np.abs(np.asarray(imm_f.dist[d])[band] - box[band])) <= 1e-12
        # the round cap is longer: on the mid-line past the end it is inside, the flat end is not
        tip = band & (np.abs(y - 1.0) < 1e-9) & (x > 1.8) & (x < 1.9)
        if tip.any():
            assert np.all(np.asarray(imm_r.dist[d])[tip] < 0.0) and np.all(np.asarray(imm_f.dist[d])[tip] > 0.0)


def test_flat_end_under_jit():
    """The flat end traces: the coupled step measures the sheet inside jit (vertices and half thickness traced)."""
    import jax
    g = _grid2()
    pts = np.stack([np.linspace(0.6, 1.8, 13), np.full(13, 1.0)], 1)
    mesh = thin_body.polyline(pts, half=0.1)
    f = jax.jit(lambda v, hh: thin_body.measure_open(g, thin_body.Mesh(v, mesh.elements, hh), end="flat")[0].dist[0])
    ref = thin_body.measure_open(g, mesh, end="flat")[0].dist[0]
    assert np.max(np.abs(np.asarray(f(jnp.asarray(pts), jnp.asarray(mesh.half))) - np.asarray(ref))) <= 1e-13
