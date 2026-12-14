"""Closed polygons (measure_open closed=True) in ref/structures/thin_body.py and the IQN-ILS iteration of ref/structures/fsi2d.py (T2 groundwork)."""

import jax.numpy as jnp
import numpy as np

from fluidcraft.ref.structures import fsi2d, thin_body
from fluidcraft.ref.grid import Grid


def _closed_polygon(points):
    """A closed 2D polygon (V, 2): segments (i, i + 1 mod V), zero half thickness."""
    p = np.asarray(points, dtype=np.float64)
    i = np.arange(len(p))
    return thin_body.Mesh(p, np.stack([i, (i + 1) % len(p)], 1), np.zeros(len(p)))


def test_closed_rectangle_signed_distance():
    g = Grid((40, 32), 0.05)
    x0, x1, y0, y1 = 0.6, 1.4, 0.5, 0.9
    pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    imm, _ = thin_body.measure_open(g, _closed_polygon(pts), closed=True)
    for d in range(2):
        x, y = (np.asarray(c) for c in g.faces(d))
        qx, qy = np.abs(x - 1.0) - 0.4, np.abs(y - 0.7) - 0.2
        exact = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
        assert np.max(np.abs(np.asarray(imm.dist[d]) - exact)) <= 1e-12
        # the normal points into the fluid: d grows along it
        n0, n1 = (np.asarray(c) for c in imm.normal[d])
        far = np.abs(exact) > 0.06
        assert np.all(np.abs(np.hypot(n0, n1)[far] - 1.0) < 1e-12)


def test_clockwise_polygon_same_distance():
    g = Grid((40, 32), 0.05)
    pts = [[0.6, 0.5], [1.4, 0.5], [1.4, 0.9], [0.6, 0.9]]
    a, _ = thin_body.measure_open(g, _closed_polygon(pts), closed=True)
    b, _ = thin_body.measure_open(g, _closed_polygon(pts[::-1]), closed=True)
    for d in range(2):
        assert np.max(np.abs(np.asarray(a.dist[d]) - np.asarray(b.dist[d]))) <= 1e-12


def test_iqn_solves_a_linear_fixed_point():
    """x = S(F(x~)) = A x~ + c with a contraction-free A: IQN-ILS converges in about n + 1 evaluations."""
    rng = np.random.default_rng(0)
    n = 6
    A = np.eye(n) * -3.0 + 0.3 * rng.standard_normal((n, n))   # plain iteration diverges (|eig| > 1)
    c = rng.standard_normal(n)
    exact = np.linalg.solve(np.eye(n) - A, c)

    def evaluate(state, xt):
        x = A @ np.asarray(xt).ravel() + c
        return jnp.asarray(x.reshape(n, 1)), {"u": 0, "phi": 0, "q": 0, "v": 0, "a": 0}

    iqn = fsi2d.IQN(omega=0.1)
    state = (0, 0, 0, 0, 0, 0.0)
    _, _, rec = fsi2d.coupled_step(evaluate, state, np.zeros((n, 1)), np.zeros((n, 1)) + 10.0, 0.1, iqn,
                                 1e-12, 1e-12, maxit=30)
    assert rec["converged"]
    assert rec["iterations"] <= n + 3


