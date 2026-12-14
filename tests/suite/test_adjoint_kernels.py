"""A differentiable reference step with the CUDA primitives in its slots (needs the kernels and a GPU).

The periodic projection-BDIM step (``fluidcraft.ref.stepper.make_immersed_step``) takes the immersion
``kernels.bdim.mix`` (kernel C) in its immersion slot and the convection of the advection kernel (kernel A,
``N(u) = u - predictor(u, h, nu=0, dt=1)``) in its convection slot; the Poisson solve is
``fluidcraft.ref.adjoint.solve_weighted_diff``. Reverse mode then runs the adjoint kernels of both
primitives. The gradient through 10 steps, in a geometry parameter (the radius of a disc) and a body
velocity parameter (its rotation rate), is compared with the same step built from reference operators
only, and with central differences.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cuda import kernels
from fluidcraft.ref import adjoint, bdim, ops, stepper
from fluidcraft.ref.grid import Grid

pytestmark = pytest.mark.skipif(not kernels.available(),
                                reason=kernels.unavailable_reason() or "CUDA kernels unavailable")

N, NU, DT, STEPS = 32, 0.05, 0.02, 10


def _geometry(grid, p):
    radius, omega = p[0], p[1]
    dist, normal, body = [], [], []
    for d in range(2):
        x, y = (jnp.asarray(c) - np.pi for c in grid.faces(d))
        r = jnp.sqrt(x * x + y * y + 1e-300)
        dist.append(r - radius)
        normal.append((x / r, y / r))
        body.append(omega * (-y if d == 0 else x))
    return bdim.immersion(dist, normal, body, grid.h, jnp.zeros(grid.shape))


def _objective(p, use_kernels: bool):
    from fluidcraft.cuda.kernels import advect as kadv
    from fluidcraft.cuda.kernels import bdim as kbdim

    grid = Grid.periodic_box(N, 2)
    if use_kernels:
        def convection(u, h):
            return tuple(a - b for a, b in zip(u, kadv.predictor(u, h, 0.0, 1.0)))
        slots = {"immerse": kbdim.mix, "convection": convection}
    else:
        slots = {"convection": "central"}
    step = stepper.make_immersed_step(grid.h, NU, DT, tol=1e-12, poisson=adjoint.solve_weighted_diff, **slots)
    imm = _geometry(grid, p)
    xf, yf = grid.faces(0)
    xg, _ = grid.faces(1)
    u0 = (jnp.asarray(1.0 + 0.1 * np.sin(yf)), jnp.asarray(0.1 * np.cos(xg)))
    weight = jnp.asarray(np.sin(yf))

    def body(carry, k):
        u, phi = carry
        u, phi, _, _ = step(u, phi, imm)
        return (u, phi), None

    (u, _), _ = adjoint.rollout(body, (u0, jnp.zeros(grid.shape)), STEPS)
    return grid.h ** 2 * ops.fixed_sum(weight * u[0] ** 2)


def test_gradient_with_the_cuda_primitives_matches_the_reference():
    p = jnp.asarray([1.0, 0.3])
    f_ref = jax.jit(lambda q: _objective(q, False))
    f_k = jax.jit(lambda q: _objective(q, True))
    j_ref, j_k = float(f_ref(p)), float(f_k(p))
    assert abs(j_k - j_ref) <= 1e-12 * abs(j_ref)
    g_ref = np.asarray(jax.jit(jax.grad(lambda q: _objective(q, False)))(p))
    g_k = np.asarray(jax.jit(jax.grad(lambda q: _objective(q, True)))(p))
    assert np.max(np.abs(g_k - g_ref)) <= 1e-9 * np.max(np.abs(g_ref)), (g_k, g_ref)
    for i in range(2):
        d = jnp.zeros(2).at[i].set(1.0)
        best = min(abs((float(f_k(p + e * d)) - float(f_k(p - e * d))) / (2.0 * e) - g_k[i]) / abs(g_k[i])
                   for e in (1e-3, 1e-4, 1e-5))
        assert best <= 1e-6, (i, best)
