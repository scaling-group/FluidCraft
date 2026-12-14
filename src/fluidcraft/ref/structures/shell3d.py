"""Rotation-free Kirchhoff-Love shells on Loop subdivision surfaces (Cirak, Ortiz & Schroeder 2000).

Structured patches only (what the reference layer needs): the control net is a lattice ``(I + 1) x (J + 1)``
of physical control points, each quad split into two triangles along its (i+1, j)-(i, j+1) diagonal, so every
vertex is regular (valence 6) and every element is a regular patch: its limit surface is the quartic box
spline over the 12 control points around it. The 12 basis functions are those of Cirak et al. (2000), with
the placement on the lattice found and checked numerically (partition of unity, exact linear reproduction,
C1 across element edges).

A ring of ghost control points surrounds the patch. Each ghost is an affine function of the physical control
points, set by the rule of its side:

* ``"extrapolate"``: ghost = 2 P_boundary - P_inner along the lattice line (free, simply supported and clamped
  edges; clamping fixes the boundary row and the next one);
* ``("mirror", axis, value)``: ghost = mirror image of the inner point across the plane ``x_axis = value``
  (symmetry planes; the boundary row's ``axis`` coordinate is fixed at ``value``).

The unknowns are the physical control point coordinates (3 per point). Each element's 12 control points are
gathered as affine combinations of unknowns (index and weight arrays), so the element energy is a function of
its own gathered unknowns and the solver of ``ref/structures/solid.py`` applies unchanged.

Energy (St. Venant-Kirchhoff in the shell's metrics, plane stress): per reference area
``1/2 [t H(eps, eps) + t^3/12 H(kappa, kappa)]`` with ``eps = (a_ab - A_ab)/2``, ``kappa = B_ab - b_ab`` and
``H^{abcd} = E/(1 - nu^2) [nu A^ab A^cd + (1 - nu)/2 (A^ac A^bd + A^ad A^bc)]``; 6-point Gauss rule (degree 4).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from . import solid

# placement of the 12 basis functions on the lattice (element vertices: 4 = (0,0) [u], 7 = (1,0) [v], 8 = (0,1) [w])
PLACE = {1: (0, -1), 2: (-1, 0), 3: (1, -1), 4: (0, 0), 5: (-1, 1), 6: (2, -1), 7: (1, 0), 8: (0, 1),
         9: (-1, 2), 10: (2, 0), 11: (1, 1), 12: (0, 2)}


def basis(v, w):
    """The 12 quartic box-spline basis functions at barycentric (u, v, w), u = 1 - v - w (Cirak et al. 2000)."""
    u = 1.0 - v - w
    return jnp.stack([
        u**4 + 2*u**3*v,
        u**4 + 2*u**3*w,
        u**4 + 2*u**3*w + 6*u**3*v + 6*u**2*v*w + 12*u**2*v**2 + 6*u*v**2*w + 6*u*v**3 + 2*v**3*w + v**4,
        6*u**4 + 24*u**3*w + 24*u**2*w**2 + 8*u*w**3 + w**4 + 24*u**3*v + 60*u**2*v*w + 36*u*v*w**2 + 6*v*w**3
        + 24*u**2*v**2 + 36*u*v**2*w + 12*v**2*w**2 + 8*u*v**3 + 6*v**3*w + v**4,
        u**4 + 6*u**3*w + 12*u**2*w**2 + 6*u*w**3 + w**4 + 2*u**3*v + 6*u**2*v*w + 6*u*v*w**2 + 2*v*w**3,
        2*u*v**3 + v**4,
        u**4 + 6*u**3*w + 12*u**2*w**2 + 6*u*w**3 + w**4 + 8*u**3*v + 36*u**2*v*w + 36*u*v*w**2 + 8*v*w**3
        + 24*u**2*v**2 + 60*u*v**2*w + 24*v**2*w**2 + 24*u*v**3 + 24*v**3*w + 6*v**4,
        u**4 + 8*u**3*w + 24*u**2*w**2 + 24*u*w**3 + 6*w**4 + 6*u**3*v + 36*u**2*v*w + 60*u*v*w**2 + 24*v*w**3
        + 12*u**2*v**2 + 36*u*v**2*w + 24*v**2*w**2 + 6*u*v**3 + 8*v**3*w + v**4,
        2*u*w**3 + w**4,
        2*v**3*w + v**4,
        2*u*w**3 + w**4 + 6*u*v*w**2 + 6*v*w**3 + 6*u*v**2*w + 12*v**2*w**2 + 2*u*v**3 + 6*v**3*w + v**4,
        w**4 + 2*v*w**3,
    ]) / 12.0


# 6-point Gauss rule on the triangle (degree 4), weights summing to 1/2
_A, _B = 0.445948490915965, 0.091576213509771
_WA, _WB = 0.223381589678011 / 2, 0.109951743655322 / 2
GAUSS = [(_A, _A, _WA), (1 - 2 * _A, _A, _WA), (_A, 1 - 2 * _A, _WA),
         (_B, _B, _WB), (1 - 2 * _B, _B, _WB), (_B, 1 - 2 * _B, _WB)]


def _tables(points):
    """N, dN (2, 12) and ddN (3: vv, vw, ww, 12) at the given (v, w) points."""
    def f(p):
        return basis(p[0], p[1])
    out = []
    for v, w, _ in points:
        p = jnp.array([v, w])
        n = f(p)
        d = jax.jacfwd(f)(p).T                  # (2, 12)
        hh = jax.hessian(f)(p)                  # (12, 2, 2)
        out.append((np.asarray(n), np.asarray(d), np.asarray(jnp.stack([hh[:, 0, 0], hh[:, 0, 1], hh[:, 1, 1]]))))
    return out


TABLES = None


def _tabs():
    global TABLES
    if TABLES is None:
        TABLES = _tables(GAUSS)
    return TABLES


def _surface_terms(x, n, d, dd):
    a1, a2 = d[0] @ x, d[1] @ x
    c = jnp.cross(a1, a2)
    jac = jnp.sqrt(c @ c)
    a3 = c / jac
    xvv, xvw, xww = dd[0] @ x, dd[1] @ x, dd[2] @ x
    a = jnp.array([[a1 @ a1, a1 @ a2], [a1 @ a2, a2 @ a2]])
    b = jnp.array([[xvv @ a3, xvw @ a3], [xvw @ a3, xww @ a3]])
    return a, b, jac


def _energy(qe, data):
    """``qe``: the element's unknowns (nu,); ``data``: map (36 nu), constants (36), reference control (36), E, nu, t."""
    n_u = (data.shape[0] - 75) // 36
    M = data[: 36 * n_u].reshape(36, n_u)
    c = data[36 * n_u: 36 * n_u + 36]
    X = data[36 * n_u + 36: 36 * n_u + 72].reshape(12, 3)
    E, nu, t = data[-3], data[-2], data[-1]
    x = (M @ qe + c).reshape(12, 3)
    total = 0.0
    for (n, d, dd), (_, _, wt) in zip(_tabs(), GAUSS):
        A, B, J = _surface_terms(X, n, d, dd)
        a, b, _ = _surface_terms(x, n, d, dd)
        Ai = jnp.linalg.inv(A)
        eps = 0.5 * (a - A)
        kap = B - b

        def hh(e):
            tr = jnp.sum(Ai * e)                       # A^ab e_ab
            m = Ai @ e @ Ai                            # A^ac e_cd A^db
            return E / (1.0 - nu * nu) * (nu * tr * tr + (1.0 - nu) * jnp.sum(m * e))

        total = total + wt * J * 0.5 * (t * hh(eps) + t**3 / 12.0 * hh(kap))
    return total


class Patch:
    """A structured Loop patch: ``geometry(s1, s2) -> (x, y, z)`` on the unit square of lattice coordinates
    ``s1 = i / I``, ``s2 = j / J``; ``sides`` = rules for (i = 0, i = I, j = 0, j = J); ``fix`` = extra fixed
    coordinates per boundary row, e.g. ``[("i1", (1, 2))]``."""

    def __init__(self, I: int, J: int, geometry, sides, E: float, nu: float, t: float, fix=()):
        self.I, self.J = I, J
        self.E, self.nu, self.t = E, nu, t
        nphys = (I + 1) * (J + 1)
        self.nq = 3 * nphys
        # affine map of every lattice point (i, j), -1 <= i <= I + 1, -1 <= j <= J + 1: (3, nq) matrix + (3,) const
        self.maps = {}
        for i in range(I + 1):
            for j in range(J + 1):
                m = np.zeros((3, self.nq))
                k = 3 * (i * (J + 1) + j)
                m[:, k:k + 3] = np.eye(3)
                self.maps[(i, j)] = (m, np.zeros(3))
        sides = list(sides)

        def rule(side, b, inner):
            mb, cb = self.maps[b]
            mi, ci = self.maps[inner]
            if side == "extrapolate":
                return 2.0 * mb - mi, 2.0 * cb - ci
            kind, axis, value = side
            R = np.eye(3)
            R[axis, axis] = -1.0
            off = np.zeros(3)
            off[axis] = 2.0 * value
            return R @ mi, R @ ci + off

        for j in range(J + 1):
            self.maps[(-1, j)] = rule(sides[0], (0, j), (1, j))
            self.maps[(I + 1, j)] = rule(sides[1], (I, j), (I - 1, j))
        for i in range(-1, I + 2):
            self.maps[(i, -1)] = rule(sides[2], (i, 0), (i, 1))
            self.maps[(i, J + 1)] = rule(sides[3], (i, J), (i, J - 1))
        s1 = np.arange(I + 1) / I
        s2 = np.arange(J + 1) / J
        S1, S2 = np.meshgrid(s1, s2, indexing="ij")
        xyz = np.stack(geometry(S1, S2), -1).reshape(-1, 3)
        self.q0 = xyz.ravel()
        self.fixed = np.zeros(self.nq, bool)
        for side, which in zip(sides, ("i0", "i1", "j0", "j1")):
            if side != "extrapolate":
                _, axis, value = side
                for k in self._row(which):
                    self.fixed[3 * k + axis] = True
                    self.q0[3 * k + axis] = value
        for which, axes in fix:          # extra fixed coordinates of a boundary row (rigid diaphragms)
            for k in self._row(which):
                for axis in axes:
                    self.fixed[3 * k + axis] = True
        self.elements = []          # (base, orientation): up (i, j, +1) or down (i, j, -1)
        for i in range(I):
            for j in range(J):
                self.elements.append((i, j, +1))
                self.elements.append((i, j, -1))

    def _row(self, which):
        I, J = self.I, self.J
        if which == "i0":
            return [0 * (J + 1) + j for j in range(J + 1)]
        if which == "i1":
            return [I * (J + 1) + j for j in range(J + 1)]
        if which == "j0":
            return [i * (J + 1) + 0 for i in range(I + 1)]
        return [i * (J + 1) + J for i in range(I + 1)]

    def element_points(self, el):
        i, j, o = el
        if o > 0:
            return [(i + PLACE[k][0], j + PLACE[k][1]) for k in range(1, 13)]
        return [(i + 1 - PLACE[k][0], j + 1 - PLACE[k][1]) for k in range(1, 13)]

    def element_map(self, el):
        """(36, nq) matrix and (36,) constant of the element's control coordinates."""
        ms, cs = [], []
        for p in self.element_points(el):
            m, c = self.maps[p]
            ms.append(m); cs.append(c)
        return np.concatenate(ms), np.concatenate(cs)

    def model(self, load=None) -> solid.Model:
        rows = [self.element_map(el) for el in self.elements]
        cols = [np.nonzero(np.any(m != 0.0, axis=0))[0] for m, _ in rows]
        n_u = max(len(c) for c in cols)
        dofs, data = [], []
        for (m, c), cl in zip(rows, cols):
            idx = np.zeros(n_u, int)
            idx[:len(cl)] = cl
            Me = np.zeros((36, n_u))
            Me[:, :len(cl)] = m[:, cl]
            X = m @ self.q0 + c
            dofs.append(idx)
            data.append(np.concatenate([Me.ravel(), c, X, [self.E, self.nu, self.t]]))
        blk = solid.Block(np.asarray(dofs), np.asarray(data), _energy, None)
        return solid.Model(self.q0.copy(), [blk], self.fixed.copy(), load=load)
