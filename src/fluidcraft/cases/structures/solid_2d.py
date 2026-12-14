"""T1a: the structure solver alone, 2D elements.

The models of the tests (``tests/suite/test_solid.py``): a large-deflection cantilever (:func:`cantilever`) with its
inextensible-elastica reference (:func:`elastica_tip`, :func:`beam_tip`), and the Turek-Hron CSM bar in plane strain,
St. Venant-Kirchhoff on Q2 (:func:`th_bar`).
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from fluidcraft.ref.structures import solid


# --------------------------------------------------------------------------- beams

def cantilever(n: int, EI: float = 1.0, EA: float = 1e7, GA: float = 1e7, rhoA: float = 1.0, rhoI: float = 1e-4,
               length: float = 1.0):
    """A straight beam along x, clamped at x = 0; unknowns (x, y, theta) per node."""
    xs = np.linspace(0.0, length, n + 1)
    node_xy = np.stack([xs, np.zeros_like(xs)], 1)
    node_dof = np.arange(3 * (n + 1)).reshape(n + 1, 3)
    el = np.stack([np.arange(n), np.arange(1, n + 1)], 1)
    blk = solid.beam2d(node_xy, np.zeros(n + 1), el, node_dof, EA, GA, EI, rhoA, rhoI)
    q0 = np.zeros(3 * (n + 1))
    q0[0::3], q0[1::3] = xs, 0.0
    fixed = np.zeros(q0.size, bool)
    fixed[:3] = True
    return solid.Model(q0, [blk], fixed), node_dof


def elastica_tip(alpha: float):
    """Tip (dx, dy) of the inextensible cantilever under a downward dead tip load, ``alpha = P L^2 / EI``."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    def rhs(s, y):
        th, k, x, z = y
        return [k, alpha * math.cos(th), math.cos(th), math.sin(th)]

    # EI th' = -P (x_L - x) for a downward tip load (th counter-clockwise), so EI th'' = P cos th, th'(L) = 0
    def tip_moment(k0):
        sol = solve_ivp(rhs, (0.0, 1.0), [0.0, k0, 0.0, 0.0], rtol=1e-13, atol=1e-13, method="DOP853")
        return sol.y[1, -1]

    k0 = brentq(tip_moment, -alpha - 1e-9, 0.0, xtol=1e-15, rtol=1e-15, maxiter=500)
    sol = solve_ivp(rhs, (0.0, 1.0), [0.0, k0, 0.0, 0.0], rtol=1e-13, atol=1e-13, method="DOP853")
    return float(sol.y[2, -1] - 1.0), float(sol.y[3, -1]), float(sol.y[0, -1])


def beam_tip(n: int, alpha: float, steps: int = 20):
    model, nd = cantilever(n)
    f = np.zeros(model.n)
    loads = []
    for k in range(1, steps + 1):
        f = np.zeros(model.n)
        f[nd[-1, 1]] = -alpha * k / steps
        loads.append(f)
    q, hist = solid.solve_static(model, loads)
    q = np.asarray(q)
    return q[nd[-1, 0]] - 1.0, q[nd[-1, 1]], q[nd[-1, 2]], max(h["iterations"] for h in hist), hist[-1]["residual"]


# --------------------------------------------------------------------------- Turek-Hron bar (plane strain Q2)

TH_CENTRE, TH_R = (0.2, 0.2), 0.05
TH_RIGHT, TH_Y0, TH_Y1 = 0.6, 0.19, 0.21


def th_bar(nx: int, ny: int, mu: float, nu_s: float = 0.4, rho: float = 1000.0, g: float = 2.0):
    """The Turek-Hron bar on (2 nx + 1) x (2 ny + 1) nodes; the left edge on the cylinder, clamped."""
    lam = 2.0 * mu * nu_s / (1.0 - 2.0 * nu_s)
    NX, NY = 2 * nx + 1, 2 * ny + 1
    ys = np.linspace(TH_Y0, TH_Y1, NY)
    xl = TH_CENTRE[0] + np.sqrt(TH_R ** 2 - (ys - TH_CENTRE[1]) ** 2)
    xi = np.linspace(0.0, 1.0, NX)
    X = xl[None, :] + xi[:, None] * (TH_RIGHT - xl[None, :])          # (NX, NY)
    Y = np.broadcast_to(ys[None, :], (NX, NY))
    nid = np.arange(NX * NY).reshape(NX, NY)
    elems = []
    for i in range(nx):
        for j in range(ny):
            loc = [nid[2 * i + a, 2 * j + b] for b in range(3) for a in range(3)]   # (i fastest, then j)
            elems.append(loc)
    node_dof = np.arange(2 * NX * NY).reshape(NX * NY, 2)
    blk = solid.plane_strain_q2(X.ravel(), Y.ravel(), np.asarray(elems), node_dof, lam, mu, rho)
    q0 = np.stack([X.ravel(), Y.ravel()], 1).ravel()
    fixed = np.zeros(q0.size, bool)
    fixed[node_dof[nid[0, :]].ravel()] = True
    mass = np.asarray(solid.mass_matrix(solid.Model(q0, [blk], fixed)))
    # gravity: f = M times the uniform acceleration (consistent nodal forces)
    acc = np.zeros(q0.size)
    acc[1::2] = -g
    fg = mass @ acc
    model = solid.Model(q0, [blk], fixed, load=lambda t: jnp.asarray(fg))
    a_node = nid[-1, ny]
    return model, node_dof[a_node], fg
