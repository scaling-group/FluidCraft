"""Gradient-based design through geometry programs (fluidcraft.ref.design).

The library's cylinder program (``diameter`` and ``centre`` declared differentiable) in the channel of the
differentiability tests (48 x 24 cells, parabolic inflow, convective outflow), on the prescribed step at rest with the
differentiable Poisson solve and the smooth ownership. Checks: the parameter vector and its bounds; the gradient of the
mean drag with respect to the program's parameters agrees with central differences; the preconditioner built once
with the gradient stopped gives the value and the gradient of the hierarchy built in every step; an inverse problem
(the cylinder's diameter and centre from wake probes) is solved by :func:`fluidcraft.ref.design.minimise`.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.geometry.program import load
from fluidcraft.ref import adjoint, boundary, design
from fluidcraft.ref.boundary import Side
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.prescribed_rigid import make_prescribed_step

NX, NY = 48, 24
H = 1.0 / NY
NU = 0.01
DT = 0.25 * H
STEPS = 8
PROG = load("cylinder2d")
BASE = PROG.resolve({"diameter": 0.24, "centre": (0.5, 0.46)})   # off the channel's middle: no symmetric zero


def _grid():
    return Grid.bounded((NX, NY), H, align=8)


def _bc():
    return ((Side("inflow", lambda q: (4.0 * q[1] * (1.0 - q[1]), np.zeros_like(q[1]))),
             Side("outflow", speed=2.0 / 3.0)), (Side("wall"), Side("wall")))


def _u0():
    grid = _grid()
    y = grid.faces(0)[1]
    return boundary.make_fill(grid, _bc())((jnp.asarray(4.0 * y * (1.0 - y)), jnp.zeros(grid.shape)))


PARAMS = design.parameters(PROG, BASE)
PROBES = [(int(x / H) + 1, int(y / H) + 1) for x in (0.9, 1.1, 1.3) for y in (0.35, 0.5, 0.65)]


def run(x, fixed=True):
    """Drag per step and the wake probes after the last step for the design vector ``x``."""
    grid = _grid()
    body = design.resting_body(PROG, PARAMS.unpack(x))
    step = make_prescribed_step(grid, NU, DT, _bc(), body, poisson=adjoint.solve_weighted_diff, ownership="smooth",
                                convection="central", tol=1e-12)
    pre = design.fixed_preconditioner(step, grid) if fixed else "mg"

    def body_step(carry, k):
        u, phi = carry
        u, phi, out = step(u, phi, k * DT, pre)
        return (u, phi), -out["impulse"][0] / DT

    (u, _), drag = adjoint.rollout(body_step, (_u0(), jnp.zeros(grid.shape)), STEPS)
    probes = jnp.stack([u[d][i, j] for (i, j) in PROBES for d in range(2)])
    return drag, probes


def mean_drag(x, fixed=True):
    return jnp.mean(run(x, fixed)[0])


def test_parameters_of_a_geometry_program():
    p = PARAMS
    assert p.labels == ("diameter", "centre[0]", "centre[1]")
    assert np.allclose(p.x0, [0.24, 0.5, 0.46])
    assert p.bounds[0] == (0.0, None) and p.bounds[1] == (None, None)
    back = p.unpack(p.x0)
    assert float(back["diameter"]) == 0.24 and tuple(float(v) for v in back["centre"]) == (0.5, 0.46)
    with pytest.raises(ValueError, match="not declared DIFFERENTIABLE"):
        design.parameters(load("naca4_2d"), load("naca4_2d").defaults(), ["thickness"])


def test_shape_gradient_matches_central_differences_and_the_preconditioner_is_free():
    x0 = jnp.asarray(PARAMS.x0)
    f = jax.jit(mean_drag)
    v, g = jax.jit(jax.value_and_grad(mean_drag))(x0)
    v_mg, g_mg = jax.jit(jax.value_and_grad(lambda x: mean_drag(x, fixed=False)))(x0)
    assert abs(float(v) - float(v_mg)) <= 1e-12 * abs(float(v_mg))
    assert float(jnp.max(jnp.abs(g - g_mg))) <= 1e-9 * float(jnp.max(jnp.abs(g_mg)))
    for k in range(3):                  # each derivative against its own central differences, relative to itself
        e_k = np.zeros(3)
        e_k[k] = 0.02
        rows = [(float(f(x0 + e * e_k)) - float(f(x0 - e * e_k))) / (2.0 * e) for e in (1e-2, 1e-3, 1e-4)]
        best = min(abs(r - 0.02 * float(g[k])) for r in rows) / abs(0.02 * float(g[k]))
        assert best <= 1e-6, (PARAMS.labels[k], float(g[k]), rows, best)


def test_inverse_problem_recovers_the_cylinder():
    x_true = np.array([0.26, 0.51, 0.44])
    data = jax.jit(lambda x: run(x)[1])(jnp.asarray(x_true))

    def misfit(x):
        return jnp.sum((run(x)[1] - data) ** 2)

    out = design.minimise(misfit, PARAMS.x0, bounds=PARAMS.bounds, maxiter=60, tol=1e-30)
    first = out["history"][0]["value"]
    assert out["value"] <= 1e-12 * first, (out["value"], first, out["message"])
    assert np.max(np.abs(out["x"] - x_true)) <= 1e-5, out["x"]


def test_gradients_of_a_batch_of_designs():
    """``jax.vmap`` of the gradient over two designs (the fixed preconditioner built inside each, its arrays passed as
    data into the Poisson solve's derivative rules) equals the gradients taken one at a time."""
    xs = jnp.asarray([PARAMS.x0, PARAMS.x0 + np.array([0.01, -0.01, 0.005])])
    batch = jax.jit(jax.vmap(jax.grad(mean_drag)))(xs)
    for k in range(2):
        one = jax.jit(jax.grad(mean_drag))(xs[k])
        assert float(jnp.max(jnp.abs(batch[k] - one))) <= 1e-10 * float(jnp.max(jnp.abs(one)))
