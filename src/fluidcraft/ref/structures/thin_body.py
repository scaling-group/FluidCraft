"""Thin bodies as open surfaces: the minimum-thickness signed distance of BDIM-sigma and the transfer J.

A thin body is a mid-surface (a polyline in
2D, a triangle mesh in 3D) with a half thickness ``half`` per vertex. Every MAC face finds its closest
point ``q`` on the mid-surface; with ``r = x - q`` and ``s = |r|``:

* signed distance ``d = s - max(half(q), t_min)``, positive in the fluid, so both sides of the sheet are
  fluid and the sheet always holds a core with ``d <= -eps`` (``mu0 = 0``) on every grid line that
  crosses it (Lauber, Weymouth & Limbert 2022, eq. 24);
* normal ``n = r / s`` (the element normal where ``s`` is zero; there ``mu0 = 0`` and ``mu1 = 0``, so it
  does not enter the immersion);
* body velocity ``b(x) = v(q) + L_e r``: the velocity of the mid-surface at ``q`` plus the element's
  velocity gradient applied to the offset. ``L_e`` is the rate of the element frame ``[a, n]`` (2D) or
  ``[a_1, a_2, n]`` (3D) in that frame, so ``L_e r = alpha a_dot + gamma n_dot`` (2D) and
  ``alpha a1_dot + beta a2_dot + gamma n_dot`` (3D) with ``r = alpha a + gamma n`` etc. Off the
  mid-surface along the normal this is the Kirchhoff-Love kinematics ``v + zeta n_dot``; for a rigid
  motion of the vertices it is the rigid velocity at ``x`` itself (``L_e`` is then the spin).

``b`` is linear in the vertex velocities ``V``: :class:`Transfer` holds that map ``J`` (vertex
velocities to face body velocities) and its transpose ``J^T`` (face values to vertex loads), so the
power the immersion exchanges is the same on both sides, ``V . J^T f = (J V) . f``.

The minimum half thickness is ``t_min = (eps + sqrt(N) / 2) h``: with a kernel half width ``eps`` a
face lies in the core when ``d <= -eps``, and along any grid line the faces of one component are at most
``sqrt(N) h`` apart across the sheet. ``eps = h`` gives ``(1 + sqrt(N)/2) h``,
1.866 h in 3D, WaterLilyMeshBodies' default ``half_thk``.

The closest point is found by brute force over the elements (a loop with a running minimum), which is
what the reference layer needs; a narrow band with spatial hashing comes with the CUDA port (T3). Periodic
images of the surface are not searched: the surface must stay away from periodic seams.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..bdim import Immersion, immersion
from ..grid import Grid


def min_half_thickness(h: float, ndim: int, eps_cells: float = 1.0) -> float:
    """``(eps + sqrt(N)/2) h``: the smallest half thickness that keeps a ``mu0 = 0`` core."""
    return (float(eps_cells) + 0.5 * math.sqrt(ndim)) * float(h)


def thickened(s, half, t_min: float):
    """``d = s - max(half, t_min)`` (``s >= 0`` the distance to the mid-surface)."""
    return s - jnp.maximum(half, t_min)


# --------------------------------------------------------------------------- mid-surface meshes

@dataclass(frozen=True)
class Mesh:
    """A mid-surface: ``vertices`` (V, N), ``elements`` (E, N) vertex indices, ``half`` (V,) half thickness.

    2D: the elements are segments (2 vertices); 3D: triangles (3 vertices).
    """

    vertices: np.ndarray
    elements: np.ndarray
    half: np.ndarray

    @property
    def ndim(self) -> int:
        return int(self.vertices.shape[1])


def polyline(points, half=0.0) -> Mesh:
    """An open polyline through ``points`` (V, 2) with a uniform or per-vertex half thickness."""
    p = np.asarray(points, dtype=np.float64)
    e = np.stack([np.arange(len(p) - 1), np.arange(1, len(p))], axis=1)
    return Mesh(p, e, np.broadcast_to(np.asarray(half, dtype=np.float64), (len(p),)).copy())


def _closest_segments(p, verts, elems):
    """Closest point of ``p`` (P, 2) on the segments: (element, barycentric (P, 2), squared distance)."""
    a_all = verts[elems[:, 0]]
    b_all = verts[elems[:, 1]]

    def one(k, carry):
        best, el, t = carry
        a, b = a_all[k], b_all[k]
        ab = b - a
        tt = jnp.clip(((p - a) @ ab) / jnp.dot(ab, ab), 0.0, 1.0)
        q = a + tt[:, None] * ab
        d2 = jnp.sum((p - q) ** 2, axis=1)
        take = d2 < best
        return jnp.where(take, d2, best), jnp.where(take, k, el), jnp.where(take, tt, t)

    n = p.shape[0]
    init = (jnp.full(n, jnp.inf, p.dtype), jnp.zeros(n, jnp.int32), jnp.zeros(n, p.dtype))
    best, el, t = jax.lax.fori_loop(0, elems.shape[0], one, init)
    return el, jnp.stack([1.0 - t, t], axis=1), best


def _triangle_bary(p, a, b, c):
    """Barycentric coordinates of the closest point of ``p`` (P, 3) on triangle abc (Ericson 2005, 5.1.5)."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = ap @ ab, ap @ ac
    d3, d4 = bp @ ab, bp @ ac
    d5, d6 = cp @ ab, cp @ ac
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    def safe(num, den):
        return num / jnp.where(den != 0.0, den, 1.0)

    one, zero = jnp.ones_like(d1), jnp.zeros_like(d1)
    # interior
    den = va + vb + vc
    v_in, w_in = safe(vb, den), safe(vc, den)
    u, v, w = 1.0 - v_in - w_in, v_in, w_in
    # edge bc
    wbc = safe(d4 - d3, (d4 - d3) + (d5 - d6))
    m = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    u, v, w = jnp.where(m, zero, u), jnp.where(m, 1.0 - wbc, v), jnp.where(m, wbc, w)
    # edge ac
    wac = safe(d2, d2 - d6)
    m = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    u, v, w = jnp.where(m, 1.0 - wac, u), jnp.where(m, zero, v), jnp.where(m, wac, w)
    # vertex c
    m = (d6 >= 0.0) & (d5 <= d6)
    u, v, w = jnp.where(m, zero, u), jnp.where(m, zero, v), jnp.where(m, one, w)
    # edge ab
    vab = safe(d1, d1 - d3)
    m = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    u, v, w = jnp.where(m, 1.0 - vab, u), jnp.where(m, vab, v), jnp.where(m, zero, w)
    # vertex b
    m = (d3 >= 0.0) & (d4 <= d3)
    u, v, w = jnp.where(m, zero, u), jnp.where(m, one, v), jnp.where(m, zero, w)
    # vertex a
    m = (d1 <= 0.0) & (d2 <= 0.0)
    u, v, w = jnp.where(m, one, u), jnp.where(m, zero, v), jnp.where(m, zero, w)
    return u, v, w


def _closest_triangles(p, verts, elems):
    a_all, b_all, c_all = verts[elems[:, 0]], verts[elems[:, 1]], verts[elems[:, 2]]

    def one(k, carry):
        best, el, bu, bv, bw = carry
        a, b, c = a_all[k], b_all[k], c_all[k]
        u, v, w = _triangle_bary(p, a, b, c)
        q = u[:, None] * a + v[:, None] * b + w[:, None] * c
        d2 = jnp.sum((p - q) ** 2, axis=1)
        take = d2 < best
        return (jnp.where(take, d2, best), jnp.where(take, k, el), jnp.where(take, u, bu),
                jnp.where(take, v, bv), jnp.where(take, w, bw))

    n = p.shape[0]
    z = jnp.zeros(n, p.dtype)
    init = (jnp.full(n, jnp.inf, p.dtype), jnp.zeros(n, jnp.int32), z, z, z)
    best, el, u, v, w = jax.lax.fori_loop(0, elems.shape[0], one, init)
    return el, jnp.stack([u, v, w], axis=1), best


def closest(mesh: Mesh, points):
    """Closest points of ``points`` (tuple of N arrays) on ``mesh``: ``(element, bary, q, r)``, flattened.

    ``element`` (P,), ``bary`` (P, N) barycentric weights of the element's vertices, ``q`` (P, N) the
    closest point, ``r = x - q`` (P, N); P is the number of points.
    """
    verts = jnp.asarray(mesh.vertices)
    elems = jnp.asarray(mesh.elements)
    p = jnp.stack([jnp.ravel(jnp.asarray(c)) for c in points], axis=1)
    if mesh.ndim == 2:
        el, bary, _ = _closest_segments(p, verts, elems)
    elif mesh.ndim == 3:
        el, bary, _ = _closest_triangles(p, verts, elems)
    else:
        raise ValueError("meshes are 2D polylines or 3D triangle meshes")
    q = jnp.einsum("pk,pkn->pn", bary, verts[elems[el]])
    return el, bary, q, p - q


# --------------------------------------------------------------------------- element frames

def _frames(verts, elems):
    """Per element: tangents ``a`` (E, N-1, N), unit normal ``n`` (E, N) and the frame's area (length) ``J``."""
    x = verts[elems]                                   # (E, N, N)
    a = x[:, 1:, :] - x[:, :1, :]                      # (E, N-1, N)
    if verts.shape[1] == 2:
        t = a[:, 0, :]
        jac = jnp.sqrt(jnp.sum(t * t, axis=1))
        n = jnp.stack([-t[:, 1], t[:, 0]], axis=1) / jac[:, None]
    else:
        c = jnp.cross(a[:, 0, :], a[:, 1, :])
        jac = jnp.sqrt(jnp.sum(c * c, axis=1))
        n = c / jac[:, None]
    return a, n, jac


def _normal_rate(a, n, jac, adot):
    """Rate of the unit normal for tangent rates ``adot`` (E, N-1, N)."""
    if n.shape[1] == 2:
        t, td = a[:, 0, :], adot[:, 0, :]
        rot = jnp.stack([-td[:, 1], td[:, 0]], axis=1)
        return rot / jac[:, None] - n * (jnp.sum(t * td, axis=1) / jac**2)[:, None]
    cd = jnp.cross(adot[:, 0, :], a[:, 1, :]) + jnp.cross(a[:, 0, :], adot[:, 1, :])
    cd = cd - n * jnp.sum(n * cd, axis=1)[:, None]
    return cd / jac[:, None]


def _frame_coefficients(a, n, el, r):
    """Coordinates of ``r`` in the element frame: tangential (P, N-1) and normal (P,)."""
    ae, ne = a[el], n[el]
    gamma = jnp.sum(r * ne, axis=1)
    if ae.shape[1] == 1:
        t = ae[:, 0, :]
        alpha = (jnp.sum(r * t, axis=1) / jnp.sum(t * t, axis=1))[:, None]
        return alpha, gamma
    a1, a2 = ae[:, 0, :], ae[:, 1, :]
    g11, g12, g22 = jnp.sum(a1 * a1, 1), jnp.sum(a1 * a2, 1), jnp.sum(a2 * a2, 1)
    r1, r2 = jnp.sum(r * a1, 1), jnp.sum(r * a2, 1)
    det = g11 * g22 - g12 * g12
    return jnp.stack([(g22 * r1 - g12 * r2) / det, (g11 * r2 - g12 * r1) / det], axis=1), gamma


# --------------------------------------------------------------------------- the transfer J

@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FaceMap:
    """Closest-point data of one face component: element, barycentric weights, frame coefficients.

    ``rigid_end`` (P,) is 1 on faces whose closest point is an open end vertex of a 2D polyline (revision 1 of
    T2): those faces move with the end vertex and the end segment's rigid rotation, without the
    segment's stretch rate."""

    el: jax.Array
    bary: jax.Array
    alpha: jax.Array
    gamma: jax.Array
    rigid_end: jax.Array
    shape: tuple

    def tree_flatten(self):
        return (self.el, self.bary, self.alpha, self.gamma, self.rigid_end), self.shape

    @classmethod
    def tree_unflatten(cls, shape, children):
        return cls(*children, shape)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Transfer:
    """The linear map ``J``: vertex velocities (V, N) -> body velocity on the faces of each component.

    ``apply(V)`` is ``J V`` (a tuple with one array of the grid's shape per component); ``transpose(f)``
    is ``J^T f`` (vertex loads (V, N) from per-component face values). Built by :func:`measure_open`.
    """

    maps: tuple
    vertices: jax.Array
    elements: jax.Array

    def tree_flatten(self):
        return (self.maps, self.vertices, self.elements), None

    @classmethod
    def tree_unflatten(cls, _, children):
        return cls(*children)

    def velocity_at(self, fm: FaceMap, V, d: int):
        el = self.elements[fm.el]                                   # (P, N)
        a, n, jac = _frames(self.vertices, self.elements)
        vd = V[self.elements]                                        # (E, N, N)
        adot = vd[:, 1:, :] - vd[:, :1, :]
        ndot = _normal_rate(a, n, jac, adot)
        v_q = jnp.einsum("pk,pkn->pn", fm.bary, V[el])
        ad = adot[fm.el]                                             # (P, N-1, N)
        if V.shape[1] == 2:
            # beyond an open end: the end segment's rigid rotation only. The tangent rate minus its stretch
            # part, (t.adot / |t|^2) t, is omega x t, so alpha * that is omega x (the tangential part of r);
            # with gamma * ndot = omega x (the normal part) the face moves with v_end + omega x r. Without
            # this the cap's lever alpha = r.t / |t|^2 (about 4 on the T2 flag) turned a force on the cap into
            # a pair that crushed the last segment
            t = a[fm.el][:, 0, :]
            stretch = (jnp.sum(t * ad[:, 0, :], axis=1) / jnp.sum(t * t, axis=1))[:, None] * t
            ad = ad - (fm.rigid_end[:, None] * stretch)[:, None, :]
        lr = jnp.einsum("pj,pjn->pn", fm.alpha, ad) + fm.gamma[:, None] * ndot[fm.el]
        return (v_q + lr)[:, d].reshape(fm.shape)

    def apply(self, V):
        V = jnp.asarray(V)
        return tuple(self.velocity_at(fm, V, d) for d, fm in enumerate(self.maps))

    def transpose(self, f):
        V0 = jnp.zeros_like(self.vertices)
        (out,) = jax.linear_transpose(self.apply, V0)(tuple(jnp.asarray(x) for x in f))
        return out


def _rigid_end(nv: int, elems, el, bary, closed: bool):
    """1 where the closest point is an open end vertex of a 2D polyline (valence 1), else 0; 0 in 3D."""
    p = el.shape[0]
    if closed or elems.shape[1] != 2:
        return jnp.zeros(p)
    valence = jnp.zeros(nv, jnp.int32).at[elems.ravel()].add(1)
    open_end = valence == 1
    e = elems[el]                                                    # (P, 2)
    at0 = (bary[:, 0] == 1.0) & open_end[e[:, 0]]
    at1 = (bary[:, 1] == 1.0) & open_end[e[:, 1]]
    return jnp.where(at0 | at1, 1.0, 0.0)


def _open_ends(nv: int, elems):
    """2D polyline: the open end vertices (valence 1), each with the other vertex of its segment."""
    e = np.asarray(elems)
    valence = np.bincount(e.ravel(), minlength=nv)
    out = []
    for k in np.flatnonzero(valence == 1):
        row = int(np.flatnonzero((e == k).any(axis=1))[0])
        other = int(e[row, 1] if e[row, 0] == k else e[row, 0])
        out.append((int(k), other))
    return out


def flat_end_distance(points, dist, normals, verts, ends, half_end, reach):
    """Square ends (T2 revision 2): beyond the plane through an open end vertex, normal to its segment, the
    body is cut off. ``points`` (P, 2), ``dist`` (P,), ``normals`` (P, 2); ``ends`` from :func:`_open_ends`;
    ``half_end`` the half thickness used at each end (max(half, t_min)); only points within ``reach`` of the
    end vertex change. Box distance: ``hypot(tau, max(|r_n| - H, 0))`` beyond the plane (``tau > 0``),
    ``max(d, tau)`` before it."""
    for (k, other), H in zip(ends, half_end):
        ve = verts[k]
        t = ve - verts[other]
        t = t / jnp.sqrt(jnp.sum(t * t))
        nrm = jnp.stack([-t[1], t[0]])
        r = points - ve
        tau = r @ t
        rn = r @ nrm
        near = jnp.sqrt(jnp.sum(r * r, axis=1)) <= reach
        excess = jnp.maximum(jnp.abs(rn) - H, 0.0)
        beyond = jnp.hypot(tau, excess)
        safe = jnp.where(beyond > 0.0, beyond, 1.0)
        n_beyond = (tau[:, None] * t[None, :] + (excess * jnp.sign(rn))[:, None] * nrm[None, :]) / safe[:, None]
        cap = tau > dist                      # before the plane, the plane is nearer than the side
        d_new = jnp.where(tau > 0.0, beyond, jnp.maximum(dist, tau))
        n_new = jnp.where((tau > 0.0)[:, None], n_beyond, jnp.where(cap[:, None], t[None, :], normals))
        dist = jnp.where(near, d_new, dist)
        normals = jnp.where(near[:, None], n_new, normals)
    return dist, normals


def inside_polygon(mesh: Mesh, points):
    """Crossing-number test of the points (tuple of 2 arrays, flattened) against a closed 2D polygon."""
    verts = jnp.asarray(mesh.vertices)
    elems = jnp.asarray(mesh.elements)
    x = jnp.ravel(jnp.asarray(points[0]))
    y = jnp.ravel(jnp.asarray(points[1]))
    a_all, b_all = verts[elems[:, 0]], verts[elems[:, 1]]

    def one(k, odd):
        a, b = a_all[k], b_all[k]
        straddle = (a[1] > y) != (b[1] > y)
        xc = a[0] + (y - a[1]) * (b[0] - a[0]) / jnp.where(b[1] != a[1], b[1] - a[1], 1.0)
        return odd ^ (straddle & (x < xc))

    return jax.lax.fori_loop(0, elems.shape[0], one, jnp.zeros(x.shape, bool))


POCKET_SWEEPS = 6        # the link to the fluid grows this many cells (the band is at most 2 (eps + t_min) wide)
POCKET_THRESHOLD = 1e-12


def pin_pockets(imm: Immersion, centre_dist, sweeps: int = POCKET_SWEEPS,
                threshold: float = POCKET_THRESHOLD) -> Immersion:
    """Zero the faces of live cells that no path through faces with ``mu0 > threshold`` links to the fluid.

    A thickened sheet can enclose a few live cells between two rows of ``mu0 = 0`` faces: a Neumann pocket
    whose right-hand side need not sum to zero, so the projection has no solution there and the CG fails
    (T0-1). The link grows from the cells whose centre is in the fluid
    (``centre_dist > 0``); the pocket cells become dead and keep the body velocity. Same rule as the coupled
    step's weak-link pinning (:func:`fluidcraft.ref.free_body._pin_weak_cells`).
    """
    from ..free_body import _pin_weak_cells
    mu0 = _pin_weak_cells(imm.mu0, jnp.where(centre_dist > 0.0, 1.0, 0.0), threshold, sweeps)
    return Immersion(mu0, imm.mu1n, imm.body, imm.sigma, imm.dist, imm.normal)


def measure_open(grid: Grid, mesh: Mesh, velocity=None, eps_cells: float = 1.0,
                 t_min: float | None = None, closed: bool = False,
                 pin: bool = True, end: str = "round") -> tuple[Immersion, Transfer]:
    """BDIM data of an open thin surface on every face of ``grid``, and the transfer ``J``.

    ``velocity`` (V, N): the vertex velocities (default zero). ``t_min`` (default
    :func:`min_half_thickness` for ``eps_cells``) is the minimum half thickness; ``t_min = 0`` gives the
    plain distance minus the half thickness (no core guaranteed, the baseline of T0).
    ``pin`` (default True): :func:`pin_pockets` with the distance at the cell centres.

    ``closed=True`` (2D only): ``mesh`` is the boundary of a solid (segments ``(i, i + 1 mod V)``); the distance
    is signed by the crossing-number test, negative inside, with no thickening and the normal pointing
    into the fluid. The transfer is the same map from the boundary vertices.

    ``end`` (2D open polylines): ``"round"`` (default) caps an open end with the half thickness as radius, so
    the body reaches ``max(half, t_min)`` past the end vertex; ``"flat"`` (T2 revision 2) cuts it square at the
    end vertex (:func:`flat_end_distance`), for a thick solid whose tail face is the end of its mid-line.
    """
    if end not in ("round", "flat"):
        raise ValueError(f"unknown end {end!r}")
    n = grid.ndim
    if mesh.ndim != n:
        raise ValueError(f"a {mesh.ndim}D mesh on a {n}D grid")
    tm = min_half_thickness(grid.h, n, eps_cells) if t_min is None else float(t_min)
    verts = jnp.asarray(mesh.vertices)
    elems = jnp.asarray(mesh.elements)
    half = jnp.asarray(mesh.half)
    a, normal_e, _ = _frames(verts, elems)
    dist, normals, maps = [], [], []
    if end == "flat" and n == 2 and not closed:
        ends = _open_ends(int(np.shape(mesh.vertices)[0]), mesh.elements)
        h_end = [jnp.maximum(half[k], tm) for k, _ in ends]          # traced under jit (half may be)
        reach = (jnp.max(jnp.stack(h_end)) if ends else 0.0) + 2.0 * (eps_cells + 1.0) * grid.h
    for d in range(n):
        points = tuple(jnp.asarray(c) for c in grid.faces(d))
        p_pts = jnp.stack([jnp.ravel(c) for c in points], axis=1)
        el, bary, _, r = closest(mesh, points)
        s = jnp.sqrt(jnp.sum(r * r, axis=1))
        h_q = jnp.einsum("pk,pk->p", bary, half[elems[el]])
        positive = s > 1e-12 * grid.h
        nvec = jnp.where(positive[:, None], r / jnp.where(positive, s, 1.0)[:, None], normal_e[el])
        if closed:
            v = verts
            area = 0.5 * jnp.sum(v[:, 0] * jnp.roll(v[:, 1], -1) - jnp.roll(v[:, 0], -1) * v[:, 1])
            outward = jnp.where(area > 0.0, -1.0, 1.0) * normal_e[el]     # _frames gives the left normal
            sg = jnp.where(inside_polygon(mesh, points), -1.0, 1.0)
            dist.append((sg * s).reshape(grid.shape))
            nvec = jnp.where(positive[:, None], sg[:, None] * nvec, outward)
        else:
            dq = thickened(s, h_q, tm)
            if end == "flat" and n == 2:
                dq, nvec = flat_end_distance(p_pts, dq, nvec, verts, ends, h_end, reach)
            dist.append(dq.reshape(grid.shape))
        normals.append(tuple(nvec[:, e].reshape(grid.shape) for e in range(n)))
        alpha, gamma = _frame_coefficients(a, normal_e, el, r)
        maps.append(FaceMap(el, bary, alpha, gamma, _rigid_end(verts.shape[0], elems, el, bary, closed), grid.shape))
    transfer = Transfer(tuple(maps), verts, elems)
    V = jnp.zeros_like(verts) if velocity is None else jnp.asarray(velocity)
    body = transfer.apply(V)
    sigma = jnp.zeros(grid.shape, dtype=dist[0].dtype)
    imm = immersion(dist, normals, body, eps_cells * grid.h, sigma)
    if pin:
        centres = tuple(jnp.asarray(c) for c in grid.centres())
        el, bary, _, r = closest(mesh, centres)
        s = jnp.sqrt(jnp.sum(r * r, axis=1))
        if closed:
            dc = jnp.where(inside_polygon(mesh, centres), -1.0, 1.0) * s
        else:
            dc = thickened(s, jnp.einsum("pk,pk->p", bary, half[elems[el]]), tm)
            if end == "flat" and n == 2:
                pc = jnp.stack([jnp.ravel(c) for c in centres], axis=1)
                dc, _ = flat_end_distance(pc, dc, jnp.zeros_like(pc), verts, ends, h_end, reach)
        imm = pin_pockets(imm, dc.reshape(grid.shape))
    return imm, transfer


# --------------------------------------------------------------------------- forces

def body_impulse(stages, imm: Immersion, h: float):
    """Per-face impulse the immersed bodies give the fluid over one step of the bounded BDIM step, localized.

    For each stage k the fluid receives ``(mixed_k - f_k) - mu0 G phi_k``. The projection part of a pure
    fluid region, ``-G phi``, sums along every grid line to the potential at the domain ends (the pressure
    drop of a channel, not a body force), so it is removed: the local impulse is
    ``(mixed_k - f_k) + (1 - mu0) G phi_k``, zero where ``mu0 = 1``. Its sum is the momentum-exchange force
    of :mod:`fluidcraft.cases.flows.turek_hron_cfd_2d` (``sum_c phi div(mu0 e_j)`` equals ``sum_f (1 - mu0) d_j phi`` exactly).
    Stage weights 1/2 and 1 (Heun, WaterLily's second stage). ``stages`` is the dict of
    :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`.
    """
    from .. import ops
    out = []
    g1 = ops.gradient(stages["phi1"], h)
    g2 = ops.gradient(stages["phi2"], h)
    for d in range(len(imm.mu0)):
        s1 = (stages["mixed1"][d] - stages["f1"][d]) + (1.0 - imm.mu0[d]) * g1[d]
        s2 = (stages["mixed2"][d] - stages["w"][d]) + (1.0 - imm.mu0[d]) * g2[d]
        out.append(0.5 * s1 + s2)
    return tuple(out)
