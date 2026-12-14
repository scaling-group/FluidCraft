"""Total-Lagrangian, geometrically nonlinear finite elements with pluggable element types.

A model is a vector of
nodal unknowns ``q`` (current positions, and rotations for beams) and blocks of elements. Every element
type is a strain energy ``W_e(q_e; data_e)`` of its own unknowns; the internal force and the tangent
stiffness are its gradient and Hessian (JAX), scattered into dense global arrays (the reference layer
works on small models; sparse storage comes with the CUDA port). Element types here:

* :func:`plane_strain_q2`: 9-node quadrilaterals, St. Venant-Kirchhoff, plane strain, 3 x 3 Gauss points;
* :func:`beam2d`: 2-node geometrically exact (Simo-Reissner) beams, unknowns ``(x, y, theta)`` per node,
  one Gauss point (reduced integration, free of shear locking).

Time integration is the generalized-alpha method (Chung & Hulbert 1993) with a Newton iteration in every
step; ``rho_inf = 1`` is the undamped average-acceleration limit. Statics is Newton with load steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np


# --------------------------------------------------------------------------- blocks and the model

@dataclass(frozen=True)
class Block:
    """Elements of one type: ``dofs`` (E, k) global indices, ``data`` (E, m) reference data,
    ``energy(q_e, data_e)`` the strain energy of one element, ``mass`` (E, k, k) element mass matrices."""

    dofs: np.ndarray
    data: np.ndarray
    energy: Callable
    mass: np.ndarray


@dataclass
class Model:
    """``q0`` (n,) the reference unknowns, ``blocks`` the elements, ``fixed`` (n,) bool Dirichlet mask
    (fixed unknowns keep their value of ``q0`` plus any prescribed change), ``load(t)`` (n,) external
    nodal forces (dead loads)."""

    q0: np.ndarray
    blocks: list
    fixed: np.ndarray
    load: Callable = None
    names: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.q0.size)


def _block_energy(b: Block, q):
    qe = q[jnp.asarray(b.dofs)]
    return jnp.sum(jax.vmap(b.energy)(qe, jnp.asarray(b.data)))


def energy(model: Model, q):
    return sum(_block_energy(b, q) for b in model.blocks)


def internal_force(model: Model, q):
    f = jnp.zeros(model.n, dtype=q.dtype)
    for b in model.blocks:
        qe = q[jnp.asarray(b.dofs)]
        fe = jax.vmap(jax.grad(b.energy))(qe, jnp.asarray(b.data))
        f = f.at[jnp.asarray(b.dofs)].add(fe)
    return f


def stiffness(model: Model, q):
    k = jnp.zeros((model.n, model.n), dtype=q.dtype)
    for b in model.blocks:
        qe = q[jnp.asarray(b.dofs)]
        ke = jax.vmap(jax.hessian(b.energy))(qe, jnp.asarray(b.data))
        d = jnp.asarray(b.dofs)
        k = k.at[d[:, :, None], d[:, None, :]].add(ke)
    return k


def mass_matrix(model: Model):
    m = np.zeros((model.n, model.n))
    for b in model.blocks:
        if b.mass is None:          # massless blocks (static-only elements)
            continue
        d = b.dofs
        np.add.at(m, (d[:, :, None], d[:, None, :]), b.mass)
    return jnp.asarray(m)


def _solve_free(k, r, fixed):
    """Solve ``k dq = r`` on the free unknowns (fixed ones stay)."""
    free = ~fixed
    kf = jnp.where(free[:, None] & free[None, :], k, jnp.eye(k.shape[0], dtype=k.dtype))
    return jnp.linalg.solve(kf, jnp.where(free, r, 0.0))


# --------------------------------------------------------------------------- statics

def solve_static(model: Model, loads, tol: float = 1e-11, maxiter: int = 50):
    """Newton for ``f_int(q) = load`` at each load vector of ``loads`` in turn (load stepping).

    Returns ``(q, history)`` with the iteration counts and final residuals per load step.
    """
    fixed = jnp.asarray(model.fixed)
    q = jnp.asarray(model.q0)
    fint = jax.jit(lambda q: internal_force(model, q))
    kmat = jax.jit(lambda q: stiffness(model, q))
    hist = []
    for f in loads:
        f = jnp.asarray(f)
        scale = max(float(jnp.max(jnp.abs(jnp.where(fixed, 0.0, f)))), 1e-300)
        for it in range(maxiter):
            r = jnp.where(fixed, 0.0, f - fint(q))
            res = float(jnp.max(jnp.abs(r))) / scale
            if res < tol:
                break
            dq = _solve_free(kmat(q), r, fixed)
            q = q + dq
            # converged to round-off: the update is below 1e-14 of the unknowns (stiff axial terms put a floor
            # on the force residual)
            if float(jnp.max(jnp.abs(dq))) <= 1e-14 * max(1.0, float(jnp.max(jnp.abs(q)))):
                r = jnp.where(fixed, 0.0, f - fint(q))
                res = float(jnp.max(jnp.abs(r))) / scale
                break
        hist.append({"iterations": it, "residual": res})
    return q, hist


# --------------------------------------------------------------------------- generalized-alpha

def galpha(rho_inf: float) -> dict:
    """Chung & Hulbert (1993) parameters for the spectral radius ``rho_inf`` at infinite frequency."""
    am = (2.0 * rho_inf - 1.0) / (rho_inf + 1.0)
    af = rho_inf / (rho_inf + 1.0)
    gamma = 0.5 - am + af
    beta = 0.25 * (1.0 - am + af) ** 2
    return {"am": am, "af": af, "gamma": gamma, "beta": beta}


def make_dynamic_step(model: Model, dt: float, rho_inf: float = 1.0, tol: float = 1e-12,
                      newton: int = 30, fixed_iterations: bool = False, extra_force=None, extra_mass=None):
    """One generalized-alpha step ``(q, v, a, t) -> (q, v, a, iterations, residual)``.

    Residual: ``M a_{n+1-am} + f_int(q_{n+1-af}) - f(t_{n+1-af}) - extra = 0`` for ``q_{n+1}`` with the
    Newmark relations. ``extra_force(t)`` (optional) adds a load at ``t_{n+1-af}`` (the fluid's, later).
    ``fixed_iterations`` runs exactly ``newton`` iterations (differentiable through a fori_loop).
    ``extra_mass`` (n, n), optional: added to the mass matrix (the Robin term of a partitioned coupling).
    """
    p = galpha(rho_inf)
    am, af, gamma, beta = p["am"], p["af"], p["gamma"], p["beta"]
    mmat = mass_matrix(model)
    if extra_mass is not None:
        mmat = mmat + extra_mass
    fixed = jnp.asarray(model.fixed)
    load = model.load if model.load is not None else (lambda t: jnp.zeros(model.n))

    def accel(qn1, q, v, a):
        return (qn1 - q - dt * v - dt * dt * (0.5 - beta) * a) / (beta * dt * dt)

    def residual(qn1, q, v, a, t):
        an1 = accel(qn1, q, v, a)
        qa = (1.0 - af) * qn1 + af * q
        ta = t + (1.0 - af) * dt
        f = load(ta) + (0.0 if extra_force is None else extra_force(ta))
        return mmat @ ((1.0 - am) * an1 + am * a) + internal_force(model, qa) - f

    def tangent(qn1, q):
        qa = (1.0 - af) * qn1 + af * q
        return mmat * ((1.0 - am) / (beta * dt * dt)) + (1.0 - af) * stiffness(model, qa)

    def newton_update(qn1, q, v, a, t):
        r = jnp.where(fixed, 0.0, residual(qn1, q, v, a, t))
        return qn1 - _solve_free(tangent(qn1, q), r, fixed), r

    def step(q, v, a, t):
        qn1 = q + dt * v + dt * dt * (0.5 - beta) * a          # predictor: a_{n+1} = 0
        qn1 = jnp.where(fixed, q, qn1)
        ta = t + (1.0 - af) * dt
        f_ext = load(ta) + (0.0 if extra_force is None else extra_force(ta))
        # the residual's scale: inertia, internal and external forces (a body at rest under a small load
        # would otherwise be measured against 1e-30 and never converge)
        scale = jnp.maximum(jnp.max(jnp.abs(mmat @ a)) + jnp.max(jnp.abs(internal_force(model, q)))
                            + jnp.max(jnp.abs(jnp.where(fixed, 0.0, f_ext))), 1e-30)

        if fixed_iterations:
            qn1 = jax.lax.fori_loop(0, newton, lambda _, x: newton_update(x, q, v, a, t)[0], qn1)
            k = newton
        else:
            qscale = jnp.maximum(1.0, jnp.max(jnp.abs(q)))

            def cond(s):
                k, _, res, dq = s
                # converged when the residual is small or the update is at round-off (stiff internal forces put
                # a floor on the residual of a body that barely moves)
                return (k < newton) & (res > tol) & (dq > 1e-14 * qscale)

            def body(s):
                k, x, _, _ = s
                x2, r = newton_update(x, q, v, a, t)
                return k + 1, x2, jnp.max(jnp.abs(r)) / scale, jnp.max(jnp.abs(x2 - x))

            k, qn1, _, _ = jax.lax.while_loop(cond, body, (0, qn1, jnp.inf, jnp.inf))
        res = jnp.max(jnp.abs(jnp.where(fixed, 0.0, residual(qn1, q, v, a, t)))) / scale
        an1 = accel(qn1, q, v, a)
        vn1 = v + dt * ((1.0 - gamma) * a + gamma * an1)
        an1 = jnp.where(fixed, 0.0, an1)
        vn1 = jnp.where(fixed, 0.0, vn1)
        return qn1, vn1, an1, k, res

    return step


# --------------------------------------------------------------------------- plane strain Q2, St. Venant-Kirchhoff

_G3 = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
_W3 = np.array([5.0, 8.0, 5.0]) / 9.0


def _q2_shape(xi, eta):
    """Shape functions and derivatives of the 9-node Lagrange quadrilateral; node order (i, j), i fastest."""
    def l(s):
        return jnp.stack([0.5 * s * (s - 1.0), 1.0 - s * s, 0.5 * s * (s + 1.0)])

    def dl(s):
        return jnp.stack([s - 0.5, -2.0 * s, s + 0.5])

    lx, ly, dx, dy = l(xi), l(eta), dl(xi), dl(eta)
    n = (ly[:, None] * lx[None, :]).ravel()
    nx = (ly[:, None] * dx[None, :]).ravel()
    ny = (dy[:, None] * lx[None, :]).ravel()
    return n, nx, ny


_Q2_TAB = []
for _j, _eta in enumerate(_G3):
    for _i, _xi in enumerate(_G3):
        _Q2_TAB.append((_xi, _eta, _W3[_i] * _W3[_j]))


def _q2_energy(qe, data):
    """``qe`` (18,): x0, y0, x1, y1, ... current; ``data`` (20,): reference x (9), y (9), lam, mu."""
    X, Y = data[0:9], data[9:18]
    lam, mu = data[18], data[19]
    x, y = qe[0::2], qe[1::2]
    w = 0.0
    for xi, eta, wt in _Q2_TAB:
        _, nx, ny = _q2_shape(jnp.asarray(xi), jnp.asarray(eta))
        J = jnp.array([[nx @ X, ny @ X], [nx @ Y, ny @ Y]])
        det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        Ji = jnp.array([[J[1, 1], -J[0, 1]], [-J[1, 0], J[0, 0]]]) / det
        # dN/dX = [nx ny] Ji  (rows: d/dxi, d/deta)
        dNdX = nx * Ji[0, 0] + ny * Ji[1, 0]
        dNdY = nx * Ji[0, 1] + ny * Ji[1, 1]
        F = jnp.array([[dNdX @ x, dNdY @ x], [dNdX @ y, dNdY @ y]])
        E = 0.5 * (F.T @ F - jnp.eye(2))
        tr = E[0, 0] + E[1, 1]
        psi = 0.5 * lam * tr * tr + mu * jnp.sum(E * E)
        w = w + wt * det * psi
    return w


def _q2_mass(X, Y, rho):
    m = np.zeros((9, 9))
    for xi, eta, wt in _Q2_TAB:
        n, nx, ny = (np.asarray(a) for a in _q2_shape(jnp.asarray(xi), jnp.asarray(eta)))
        J = np.array([[nx @ X, ny @ X], [nx @ Y, ny @ Y]])
        m += wt * np.linalg.det(J) * rho * np.outer(n, n)
    me = np.zeros((18, 18))
    me[0::2, 0::2] = m
    me[1::2, 1::2] = m
    return me


def plane_strain_q2(nodes_x, nodes_y, elements, node_dof, lam: float, mu: float, rho: float) -> Block:
    """A block of Q2 elements. ``elements`` (E, 9) node indices (local order (i, j), i fastest);
    ``node_dof`` (N, 2) the global unknowns of each node's x and y."""
    el = np.asarray(elements)
    X, Y = np.asarray(nodes_x)[el], np.asarray(nodes_y)[el]
    data = np.concatenate([X, Y, np.full((len(el), 1), lam), np.full((len(el), 1), mu)], axis=1)
    dofs = np.asarray(node_dof)[el].reshape(len(el), 18)
    mass = np.stack([_q2_mass(X[e], Y[e], rho) for e in range(len(el))])
    return Block(dofs, data, _q2_energy, mass)


# --------------------------------------------------------------------------- 2D geometrically exact beam

def _beam_energy(qe, data):
    """``qe`` = (x1, y1, th1, x2, y2, th2); ``data`` = (L0, EA, GA, EI, kappa0)."""
    L0, EA, GA, EI, k0 = data[0], data[1], data[2], data[3], data[4]
    dx, dy = qe[3] - qe[0], qe[4] - qe[1]
    th = 0.5 * (qe[2] + qe[5])
    c, s = jnp.cos(th), jnp.sin(th)
    g1 = (c * dx + s * dy) / L0 - 1.0
    g2 = (-s * dx + c * dy) / L0
    kap = (qe[5] - qe[2]) / L0 - k0
    return L0 * (0.5 * EA * g1 * g1 + 0.5 * GA * g2 * g2 + 0.5 * EI * kap * kap)


def beam2d(node_xy, node_theta, elements, node_dof, EA, GA, EI, rhoA, rhoI) -> Block:
    """A block of 2-node Simo-Reissner beams; ``node_dof`` (N, 3) the unknowns x, y, theta of each node.
    The reference curvature is taken from the nodal angles; mass: consistent for translations and rotations."""
    el = np.asarray(elements)
    p = np.asarray(node_xy)
    th = np.asarray(node_theta)
    L0 = np.linalg.norm(p[el[:, 1]] - p[el[:, 0]], axis=1)
    k0 = (th[el[:, 1]] - th[el[:, 0]]) / L0
    E = len(el)
    data = np.stack([L0, np.full(E, EA), np.full(E, GA), np.full(E, EI), k0], axis=1)
    dofs = np.asarray(node_dof)[el].reshape(E, 6)
    mass = np.zeros((E, 6, 6))
    c = np.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0
    for e in range(E):
        for comp, r in ((0, rhoA), (1, rhoA), (2, rhoI)):
            idx = [comp, 3 + comp]
            mass[e][np.ix_(idx, idx)] = r * L0[e] * c
    return Block(dofs, data, _beam_energy, mass)
