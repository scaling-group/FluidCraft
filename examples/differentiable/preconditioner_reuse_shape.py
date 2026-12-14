"""A shape gradient (the drag of examples/differentiable/shape_drag.py) with the multigrid hierarchy of the Poisson solve built in
every step ("mg", the steps' default) against one hierarchy built once per evaluation of the objective from the
current weights with the gradient stopped (adjoint.reusable_preconditioner): the preconditioner changes how fast CG
converges, not what it converges to, so value and gradient must agree to the solver tolerance.

    python examples/differentiable/preconditioner_reuse_shape.py <ny> <t_end>      (for example 64 1.0)
"""
import importlib.util, pathlib, sys, time
ny, t_end = int(sys.argv[1]), float(sys.argv[2])
repo = str(pathlib.Path(__file__).resolve().parents[2])
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
spec = importlib.util.spec_from_file_location("dsd", f"{repo}/examples/differentiable/shape_drag.py")
dsd = importlib.util.module_from_spec(spec); spec.loader.exec_module(dsd)
from fluidcraft.ref import adjoint, boundary
from fluidcraft.ref.boundary import poisson_weights
from fluidcraft.ref.prescribed_rigid import PrescribedBody, make_prescribed_step

dsd.T_END = t_end
dsd.T_AVG = 0.5 * t_end
grid, dt, steps, first, bc = dsd.setup(ny)
print(f"grid {grid.shape} steps {steps} dt {dt:.3e}", flush=True)

def objective(z, fixed):
    body = PrescribedBody(dsd.make_sdf(z), position=lambda t: (jnp.asarray(dsd.CENTRE[0]), jnp.asarray(dsd.CENTRE[1])),
                          velocity=lambda t: jnp.zeros(3) * t)
    step = make_prescribed_step(grid, dsd.NU, dt, bc, body, poisson=adjoint.solve_weighted_diff, ownership="smooth")
    pre = "mg"
    if fixed:
        imm = step.geometry(jnp.asarray(0.0))[0]
        mu = jax.tree_util.tree_map(jax.lax.stop_gradient, poisson_weights(imm, grid))
        pre = adjoint.reusable_preconditioner(mu, grid.h, periodic=grid.periodic)
    u0 = boundary.make_fill(grid, bc)((jnp.ones(grid.shape), jnp.zeros(grid.shape)))
    scale = 2.0 / (2.0 * dsd.RADIUS)

    def stepper(carry, k):
        u, phi = carry
        u, phi, out = step(u, phi, k * dt, pre)
        return (u, phi), scale * (-out["impulse"][0] / dt)

    _, c = adjoint.rollout(stepper, (u0, jnp.zeros(grid.shape)), steps)
    return c[first:].mean()

z = jnp.asarray([0.2, -0.05, 0.03, 0.01])
out = {}
for fixed in (False, True):
    f = jax.jit(jax.value_and_grad(lambda z: objective(z, fixed)))
    v, g = f(z); jax.block_until_ready(g)
    ts = []
    for _ in range(2):
        t0 = time.perf_counter(); v, g = f(z); jax.block_until_ready(g); ts.append(time.perf_counter() - t0)
    fwd = jax.jit(lambda z: objective(z, fixed)); fwd(z).block_until_ready()
    t0 = time.perf_counter(); fwd(z).block_until_ready(); tf = time.perf_counter() - t0
    out[fixed] = (float(v), np.asarray(g), min(ts), tf)
    print(("once" if fixed else "per step"), "value", float(v), "grad", np.asarray(g), "grad s", min(ts), "fwd s", tf, flush=True)
(v0, g0, t0_, f0), (v1, g1, t1_, f1) = out[False], out[True]
print("value rel diff", abs(v1 - v0) / abs(v0))
print("grad rel diff", float(np.max(np.abs(g1 - g0)) / np.max(np.abs(g0))))
print("speed-up gradient", t0_ / t1_, "forward", f0 / f1)
