# Differentiating whole steps

The 2D projection-BDIM steps of the reference layer (`fluidcraft.ref`, JAX in float64) are differentiable end
to end, in forward and in reverse mode, over one step and over hundreds of steps:

* the immersed step on periodic grids (`stepper.make_immersed_step`) and on bounded grids with walls, inflow and
  convective outflow (`boundary.make_bounded_immersed_step`);
* bodies at rest, in prescribed motion (`prescribed_rigid.make_prescribed_step`), free rigid bodies coupled to the
  flow (`free_body.make_coupled_step`) and hinged bodies (`hinged.make_hinged_step`), with derivatives in shape,
  motion and flow parameters;
* the force on a body (`prescribed`), so drag and lift can be objectives;
* the temperature coupled to the flow (`heat.make_step` with implicit conduction).

## How it works

Every operator of a step (convection, diffusion, BDIM mixing, ghost fills, the outflow correction) is a
composition of gathers, selects and arithmetic, which JAX differentiates as written. The Krylov solves are
differentiated implicitly, in `fluidcraft.ref.adjoint`:

* **Pressure Poisson solve.** `solve_weighted_diff` has the signature of `poisson.solve_weighted` and runs its
  forward arithmetic (the step's results do not change). For `A(mu) phi = rhs` with `A(mu) phi = D(mu G phi)`,
  the tangent is one more solve with the same operator, `A phi' = rhs' - D(mu' G phi)`, and the adjoint is one
  solve as well (`A` is symmetric): `rhs_bar = lambda`, `mu_bar_d = (G lambda)_d (G phi)_d` with
  `A lambda = phi_bar`. Both run the same multigrid-preconditioned CG through `jax.lax.custom_linear_solve`; no
  CG or multigrid iteration is differentiated or stored. The constant on the live cells (one per connected
  region) is projected out of the tangent and adjoint systems. Derivatives reach the BDIM weights `mu`, so a
  body's shape and position enter through the Poisson operator as well as through the mixing.
* **Implicit conduction.** `differentiable_solver(solver)` does the same for `helmholtz.make_solver`, with
  derivatives in the right-hand side.
* **Many steps.** `rollout(step, carry, n, segment=None)` runs the steps as a `lax.scan` with `jax.checkpoint` per
  step, or per segment of `segment` steps: the reverse pass stores one state per step (or per segment) and
  recomputes the rest.

## API

| Where | Argument | Effect |
|---|---|---|
| `stepper.make_immersed_step`, `boundary.make_bounded_immersed_step`, `prescribed_rigid.make_prescribed_step` | `poisson=adjoint.solve_weighted_diff` | differentiable projections |
| `free_body.make_coupled_step` (rigid body, without influence policies), `hinged.make_hinged_step` | `poisson=adjoint.solve_weighted_diff` | differentiable free-body steps; the stacked solves run as `jax.vmap` of one solve |
| `free_body.make_coupled_step` with a deforming body, `school3d.make_school_step` (3D) | `poisson=adjoint.solve_weighted_diff` | differentiable deforming-body steps (agreement with central differences 2.1e-6, see below) |
| `prescribed_rigid.make_prescribed_step` | `ownership="smooth"` | ownership weights smooth in the distance; the same force and derivative as the default mask while the body's band stays inside the ownership bound, and smooth also where a face that carries impulse crosses it |
| `heat.make_step` | `wrap_solver=adjoint.differentiable_solver` | differentiable implicit conduction |
| `adjoint.reusable_preconditioner(mu, h, periodic=...)` | the steps' `precond` argument | the multigrid hierarchy of a fixed geometry, built once outside the loop |
| `adjoint.rollout(step, carry, n, segment=K)` | | checkpointed loop of steps |

The defaults leave every step as it was.

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from fluidcraft.ref import adjoint, bdim, boundary
from fluidcraft.ref.boundary import Side
from fluidcraft.ref.grid import Grid

# a channel of 48 x 24 cells: parabolic inflow scaled by theta, convective outflow, a cylinder at rest
h = 1.0 / 24
grid = Grid.bounded((48, 24), h, align=8)
nu, dt, nsteps = 0.01, 0.25 * h, 20
bc = ((Side("inflow", lambda q: (4.0 * q[1] * (1.0 - q[1]), np.zeros_like(q[1]))),
       Side("outflow", speed=2.0 / 3.0)),
      (Side("wall"), Side("wall")))

def sdf(q):                                   # distance to a circle of radius 0.12 at (0.5, 0.5), normal
    dx, dy = q[0] - 0.5, q[1] - 0.5
    r = np.hypot(dx, dy)
    rs = np.where(r > 0.0, r, 1.0)
    return r - 0.12, (dx / rs, dy / rs)

imm = bdim.measure(grid, sdf, lambda q: (np.zeros_like(q[0]), np.zeros_like(q[0])))
pre = adjoint.reusable_preconditioner(boundary.poisson_weights(imm, grid), grid.h, periodic=grid.periodic)
u0 = boundary.make_fill(grid, bc)((jnp.zeros(grid.shape), jnp.zeros(grid.shape)))
phi0 = jnp.zeros(grid.shape)
i, j = int(1.2 / h) + grid.ghost[0], int(0.6 / h) + grid.ghost[1]

def probe(u):                                 # streamwise velocity at one face behind the cylinder
    return u[0][i, j]

def samples(theta):
    step = boundary.make_bounded_immersed_step(grid, nu, dt, bc, inflow_factor=lambda t: theta,
                                               poisson=adjoint.solve_weighted_diff)

    def body(carry, k):
        u, phi = carry
        u, phi, _ = step(u, phi, imm, pre, k * dt)
        return (u, phi), probe(u)

    _, out = adjoint.rollout(body, (u0, phi0), nsteps)
    return out

data = samples(jnp.asarray(1.2))              # synthetic measurements

def loss(theta):
    return jnp.sum((samples(theta) - data) ** 2)

value, grad = jax.jit(jax.value_and_grad(loss))(jnp.asarray(1.0))
print(float(value), float(grad))
```

Build a reusable preconditioner outside every traced function, from the weights of a geometry that does not
change during the loop. For a body at rest whose shape is a design parameter, `design.fixed_preconditioner`
builds the hierarchy once per evaluation of the objective (below). A body that moves during the loop builds its
hierarchy in every step (pass `"mg"`).

## Checks

All checks in float64. Case of the Taylor tests (`tests/suite/test_adjoint.py`, tables by `examples/differentiable/gradient_checks.py`): a
channel of 48 x 24 cells with a parabolic inflow, a convective outflow and a cylinder that heaves and rotates in
prescribed motion, QUICK convection, CG tolerance 1e-12. Parameters: the inflow amplitude, the cylinder radius
(through `mu0`, `mu1` and the Poisson operator), the heave amplitude and the rotation rate. The Taylor remainder is
`|J(p + e d) - J(p) - e g.d|` for e = 1e-1 .. 1e-7.

| Check | Scope | Result |
|---|---|---|
| Forward unchanged | bounded and periodic steps, 10 steps; temperature, 5 steps | bit-identical velocity and potential; the same temperature objective |
| Forward of the free-body steps | free and hinged bodies, 10 steps (stacked solves as `vmap`) | equal to the plain step to 1e-12 |
| Taylor, window kinetic energy | 4 parameters; 1, 10, 100, 200 steps | second order over 2 to 5 decades in every case, until the remainder reaches 4e-15 to 4e-13 |
| Central differences, same | same | gradient agreement 5e-13 to 4e-9 (relative) |
| Taylor, drag + 0.3 lift (smooth readout) | 4 parameters; 1, 10, 100, 200 steps | second order over 2 to 6 decades in every case; central differences 3e-13 to 4e-10 |
| Smooth against masked force readout | 10 steps | equal to 1e-12 |
| Dot product, tangent against adjoint | map u0 -> uN; 1, 10, 100 steps | relative mismatch 1.7e-14, 4.8e-16, 1.3e-13 |
| Solver tolerance | 10 steps, against CG tolerance 1e-13 | gradient error 1.8e-5, 2.6e-7, 1.2e-9, 4.1e-12, 5.4e-14 at 1e-4, 1e-6, 1e-8, 1e-10, 1e-12 |
| Checkpointing | none, per step, segments; 12 steps | the same gradient to 1e-12 |
| Reusable preconditioner | per step and segments; 12 steps | the same value to 1e-13 and gradient to 1e-11 |
| Free rigid body (B14 cavity, 32 x 32), central convection | external force and initial velocity; 1, 10, 100 steps | second order over 2 to 3 decades, until the remainder reaches about 1e-14; central differences 5e-15 to 6e-10 |
| Same, QUICK convection | same | central differences 2e-12 to 5e-10; the remainder has kinks (below) |
| Hinged body (`hinged`), central convection | a disc on an arm swinging in the channel; inflow amplitude; 10 steps | Taylor second order over two decades or more; central differences below 1e-6 |
| Pressure difference between two points (step pressure of `prescribed`) | inflow amplitude, radius, heave amplitude; 10 steps | Taylor second order over two decades or more; central differences below 1e-6 |
| Temperature with implicit conduction | inflow amplitude and initial temperature; 10 steps | Taylor second order; central differences below 1e-6 |
| 3D deforming body (one swimmer, 16 cells per length), `coupling` and `school` | amplitude of the initial flow; 3 steps | central differences 2.1e-6 |
| CUDA kernels in the step (H200) | BDIM mixing and advection kernels in the periodic step; 10 steps | gradient equal to the reference-layer gradient within 1e-9 |

### Cost of a gradient

`examples/differentiable/gradient_cost.py` on one H200: a channel of 384 x 192 cells with a fixed cylinder, the bounded step with the
differentiable Poisson solve, the gradient of a window energy averaged over the steps with respect to four inflow
coefficients; the multigrid hierarchy of the fixed geometry is built once (`adjoint.reusable_preconditioner`).
Time is the best of three runs after compilation; memory is XLA's temporary buffers of the compiled program. The
three tape strategies give the same gradient to 1.2e-15.

| Steps | Run | Time | Time / forward | Temporary memory |
|---|---|---|---|---|
| 100 | forward | 0.238 s | 1 | 9.9 MB |
| 100 | gradient, checkpoint per step | 0.892 s | 3.75 | 205.0 MB |
| 100 | gradient, segments of 10 steps | 1.189 s | 4.99 | 54.5 MB |
| 100 | gradient, no checkpoint | 0.624 s | 2.62 | 1207.9 MB |
| 200 | forward | 0.458 s | 1 | 9.9 MB |
| 200 | gradient, checkpoint per step | 1.737 s | 3.79 | 393.2 MB |
| 200 | gradient, segments of 10 steps | 2.301 s | 5.02 | 73.3 MB |
| 200 | gradient, no checkpoint | 1.207 s | 2.63 | 2399.5 MB |

Per-step checkpointing adds 1.88 MB per step (one state: velocity and potential on 392 x 200 stored cells),
segments of 10 steps 0.19 MB per step, no checkpointing 11.9 MB per step. The same forward with the hierarchy
built in every step (the steps' default, used for a body that moves) takes 2.491 s for 100 steps, 10.5 times
longer: on this grid the multigrid setup dominates the reference step on the H200.

## Design through geometry programs

`fluidcraft.ref.design` connects a geometry program's `DIFFERENTIABLE` parameters to these gradients:

* `design.parameters(program, params, names=None)`: the named parameters (default: the program's `DIFFERENTIABLE`
  list) as one vector `x0`, one entry per number and per coordinate of a point, with the bounds the program declares
  and `unpack(x)`, the program's full parameter dict with the entries of `x` in place (traced inside `jax.grad`);
* `design.resting_body(program, params)`: the program's body at rest as a `PrescribedBody` (the program places the
  body; rotations in the force read-out are about the origin);
* `design.fixed_preconditioner(step, grid)`: for a body that does not move during the loop of steps, the multigrid
  hierarchy of its geometry built once per evaluation of the objective, with the gradient stopped. The preconditioner
  changes how fast the CG converges, not what it converges to, and the implicit adjoint of the Poisson solve
  differentiates the operator alone, so the value and the gradient are those of the hierarchy built in every step,
  for one hierarchy instead of one per step (a moving body keeps building it per step);
* `design.minimise(objective, x0, bounds)`: `scipy.optimize.minimize` (L-BFGS-B by default) on the compiled value and
  gradient, with the history of every evaluation.

```python
from fluidcraft.geometry.program import load
from fluidcraft.ref import adjoint, design
from fluidcraft.ref.prescribed_rigid import make_prescribed_step

prog = load("cylinder2d")                               # DIFFERENTIABLE = ["diameter", "centre"]
p = design.parameters(prog, prog.resolve({"diameter": 0.24, "centre": (0.5, 0.5)}))

def mean_drag(x):
    step = make_prescribed_step(grid, nu, dt, bc, design.resting_body(prog, p.unpack(x)),
                                poisson=adjoint.solve_weighted_diff, ownership="smooth")
    pre = design.fixed_preconditioner(step, grid)

    def one(carry, k):
        u, phi = carry
        u, phi, out = step(u, phi, k * dt, pre)
        return (u, phi), -out["impulse"][0] / dt

    _, drag = adjoint.rollout(one, (u0, phi0), nsteps)
    return drag.mean()

result = design.minimise(mean_drag, p.x0, bounds=p.bounds)
```

An objective on a developed flow starts from a state reached by steps that are not differentiated: march the
start-up with the plain step (no `poisson=` option, no tape), then differentiate only the window of interest from
that state. The derivative then holds the start state fixed, which is what a design over a window of a periodic
flow wants; for a design that changes the start-up itself the start-up belongs inside the differentiated run.

```python
plain = jax.jit(make_prescribed_step(grid, nu, dt, bc, design.resting_body(prog, p.unpack(p.x0))))
u, phi = u0, phi0
for k in range(spin_up):                                  # no tape: any number of steps
    u, phi, _ = plain(u, phi, k * dt)

def window_drag(x):                                       # the window alone is differentiated
    step = make_prescribed_step(grid, nu, dt, bc, design.resting_body(prog, p.unpack(x)),
                                poisson=adjoint.solve_weighted_diff, ownership="smooth")
    pre = design.fixed_preconditioner(step, grid)

    def one(carry, k):
        uu, pp = carry
        uu, pp, out = step(uu, pp, (spin_up + k) * dt, pre)
        return (uu, pp), -out["impulse"][0] / dt

    _, drag = adjoint.rollout(one, (u, phi), window)
    return drag.mean()
```

Checks (`tests/suite/test_design.py`, float64, the channel of 48 x 24 cells with the library's cylinder): the gradient of
the mean drag over 8 steps with respect to the diameter and both coordinates of the centre agrees with central
differences within 1e-6; with the preconditioner built once the value equals that of the hierarchy built in every
step within 1e-12 and the gradient within 1e-9; the diameter and the centre of a cylinder are recovered from the
velocities at nine wake probes (L-BFGS-B, within 1e-5). On one H200 (`examples/differentiable/preconditioner_reuse_shape.py 64 1.0`:
the drag of `examples/differentiable/shape_drag.py` on 136 x 72 stored cells, 256 steps) the preconditioner built once gives the
same value and a gradient within 3e-17, the forward 1.66 times and the gradient 1.10 times faster than with the
hierarchy built in every step. For a moving body a hierarchy reused over segments of the run does not pay:
`examples/differentiable/preconditioner_reuse_moving.py` (the heaving cylinder) gives the same value and gradient (1e-14) with 2.3 times
(segments of 4 steps) and 3.4 times (10 steps) the CG iterations of the per-step hierarchy. A gradient over a sequence of control inputs (a torque, a
force, the inflow, a heat source per step) goes through `adjoint.controlled_rollout` ([control.md](control.md)).

## Demos

**Shape of least drag** (`examples/differentiable/shape_drag.py`). A body in a uniform stream at Re 40 (on the diameter of
the circle of the same area), outline `rho(theta) = R0 (1 + sum_k a_k cos k theta)`, k = 2 .. 5, symmetric about the
stream, at fixed area, with bounds on the amplitudes. The objective is the drag coefficient averaged over
2 <= t <= 3 of a start from uniform flow (768 steps on 128 x 64 cells), read with the smooth force readout; BFGS
from the circle. The mean drag coefficient falls from 2.209 to 1.522 in 40 iterations (48 gradients; the gradient
norm falls from 1.6 to 2.1e-6). The elongation amplitude settles inside its bound (a2 = 0.49 of 0.6), the
fourth-mode amplitude at its bound (a4 = 0.10). Independent forward runs of the plain step (no differentiable
parts) give 2.209 and 1.522 on the design grid (-31.1%) and 2.206 and 1.548 on 256 x 128 cells (-29.8%); over
10 <= t <= 12 they give the same reductions, so the design lowers the steady drag. The recorded result comes
from 40 iterations (the script's default is 25); the figure needs matplotlib, which no extra installs:

```bash
python examples/differentiable/shape_drag.py --maxiter 40 --out shape
uv pip install matplotlib
python examples/differentiable/shape_drag.py --plot shape/shape_drag.json
```

**Inflow from wake probes** (`examples/differentiable/inverse_inflow.py`). A channel with a fixed cylinder at Re 40; four
inflow modes are recovered from both velocity components at 8 x 6 probes behind the cylinder, sampled every 16 of
192 steps. BFGS from a one-mode profile: the misfit falls from 1.15e-2 to 8.4e-30 in 33 iterations and the
coefficients are recovered to 2.0e-14.

## What is differentiable

Differentiable and checked (2D): the immersed projection step on periodic and bounded grids (walls, inflow
scaled by a factor or given by profile coefficients, convective outflow with its flux correction); bodies at
rest, in prescribed motion, free rigid bodies (`free_body.make_coupled_step` without influence policies) and
hinged bodies (`hinged.make_hinged_step`); the force readout of `prescribed`; QUICK and central convection; the
weighted Poisson solve with derivatives in its weights; the temperature with implicit conduction coupled to the
flow; up to 200 steps with checkpointing, in forward and reverse mode. The CUDA kernels for BDIM mixing and
advection run inside such a step, and reverse mode uses their adjoint kernels. The 3D deforming-body steps
(`free_body.make_coupled_step` with a deforming body, `school3d.make_school_step`) give gradients along the
amplitude of the initial flow that agree with central differences to 2.1e-6 over 3 steps of one swimmer at 16
cells per length.

Objectives read the pressure through differences or gradients. The potential of the projection is determined up
to a constant on each connected region of live cells; the forward run leaves that constant where the CG ends,
and the derivative removes it, so the derivative of the potential at one point is that of the potential with
its mean over the live cells removed. Forces and velocities do not depend on the constant.

The upwind-biased convection schemes (QUICK, the default, and first-order upwind) take the upwind side by the
sign of the advecting velocity, and the limited QUICK also switches where its limiter becomes active: the flux
is continuous at these switches and its derivative jumps, and the gradient there is the derivative of the
branch taken. In the free-body case above, which starts from fluid at rest, the derivative along the initial x
velocity jumps by about 1.2e-7 of itself at one perturbation (1 step, between e = 2.0e-4 and 2.5e-4); with
central convection the Taylor remainder of the same case falls at second order.
