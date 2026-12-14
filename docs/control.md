# Control inputs

A step of a moving body can take an input from outside at every step: a force or torque on a body, its motion, the
inflow. This is the interface for reinforcement learning, closed-loop control and optimal control. It exists on
both layers with the same meaning, and the L2 judge holds the CUDA step to the reference step under inputs that
change from step to step.

## One interface: `fluidcraft.env.Env`

An `Env` drives a simulation from outside, step by step, for reinforcement learning, closed-loop control or
scripted inputs. It is built from a composition (`compose.toml`, the description the L2 judge holds both layers to)
or from any reference step that takes a control. Its action space is what the simulation's parts declare they take
from outside: the force or torque on a free body, the torque about a hinge, the motion of a body in prescribed motion,
the gait of a deforming body, the inflow, the heating. The solver computes the rest: the flow, how the bodies move in
response, the temperature. No case has code of its own in it.

```python
from fluidcraft.env import Env

env = Env.from_composition("cases/compose-two-leaflets/compose.toml", backend="device", control_steps=10)
env.action_space                      # {'torque': (2,)}: one torque per hinge
obs = env.reset(seed=0)               # the composition's fields: velocity, hinge angles, angular velocities, torques
for k in range(100):
    obs = env.step({"torque": policy(obs)})   # any subset of the action space; a name left out is no control
```

`backend="reference"` runs the JAX reference layer, `backend="device"` the CUDA layer; the actions go to the
composition's own steps (the reference step's `control`, the device's `set_control`, `set_inflow`, `set_gait` or
`set_source`). With `n > 1` environments every action and observation carries the environments on its leading axis.
`Env.from_step(step, state, observe)` does the same for a plain reference step `step(state, control)`, whose
`controls` attribute lists what it takes. `Env.from_device(make, observe)` does it for a module of the CUDA layer
(`Rigid3D`, `Flow3D`, `Swim3D`, `Deform3D`, `Heat3D`): `make()` builds one with its start state, once per
environment at every reset, and its `controls` are the action space. A composition declares its inputs in its
setup's `control_spec()`; every step and device module lists its own in `controls`.

```python
env = Env.from_device(lambda: make_swimmer(), control_steps=5)    # a Swim3D with recoil "translation"
env.action_space                      # {'force': (4,), 'gait': None}: the gait takes the gait state's shape
obs = env.reset()
obs = env.step({"gait": 1.3})         # the swimmer's gait 1.3 times as fast over the next five steps
```

## Reference layer

Every moving-body step takes `control=None` (the default; the step is the one without it, bit for bit) or a dict
of named values for this step, held over both stages of the step. The values may be traced, so one compiled step
serves every control, `jax.vmap` batches it and `jax.grad` reaches it.

| Step | Names |
|---|---|
| `boundary.make_bounded_immersed_step` | keyword `inflow` (with the per-call immersion `imm` and body force `force`) |
| `prescribed_rigid.make_prescribed_step` | `position`, `velocity`, `orientation` (the pose at the end of the step), `inflow` |
| `hinged.make_hinged_step` | `torque` (one per body, added to `Hinge.torque`), `inflow` |
| `free_body.make_coupled_step`, rigid body | `force` (generalized, added to `RigidBody.force`), `inflow` (with `bc`) |
| `free_body.make_coupled_step`, deforming body | `force` (generalized, added to `DeformingBody.force`), `gait` (the rate of the gait state) |
| `heat.make_step`, `heat.make_stages` | `source` (heat source per volume, a scalar or a cell field, added to `th.source`) |

`inflow` scales the velocities of the inflow sides in place of `inflow_factor`. A scalar holds the factor over the
step; a pair `(g_start, g_end)` takes the two as `inflow_factor(t)` and `inflow_factor(t + dt)` would, so a
controller that passes its previous and its new factor changes the inflow linearly over the step instead of in a
jump at its start. Forces and torques are over the fluid density, as the body's own. Unknown names and wrong shapes
are refused: a torque has one entry per hinged body, a force one per generalized mode, a pose the body's dimension.

```python
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from fluidcraft.ref.hinged import Hinge, initial_state, make_hinged_step

step = jax.jit(make_hinged_step(grid, nu, dt, [Hinge(sdf, hinge)], bc=bc))
state = initial_state(grid, [0.0], u0)
for k in range(100):
    torque = policy(state)                          # any controller
    state = step(state, {"torque": jnp.asarray([torque])})
```

### Gait

A deforming body's state holds its gait state in the slot of the time: the time itself, or a vector that its
midline reads, such as a phase and an amplitude (`angle(s, z) = z[1] sin(2 pi (s - z[0]))`). `control={"gait": rate}`
holds the gait state's rate over the step: the shape is measured at `z` and `z + dt rate`, and the deformation
velocity is the derivative of the body frame along `rate` (`swimmer2d.kinematics(swimmer, z, rate)`, also in 3D), so a
controller that speeds the gait up, slows it down or changes its amplitude moves the body continuously, with the
deformation velocity of the change. Without the control the gait state is the time and the step is the one without
it. A gait state that is a vector needs `make_measure(..., times=...)` to list gait states, from which the measurement
window is sized. In 3D a driven gait needs `recoil="translation"` or `"none"`: the heading of `"full"` is
integrated over the time of a fixed gait, and the step's momentum-free correction removes the frame's rotation in
either case.

A deforming part of `prescribed_deforming.make_deforming_step` (a wall given as `part(points, t)`, such as the left heart) takes
the same control with a scalar rate: the second argument of the part is its gait state, the step measures the part at
`z + dt rate` with its surface velocity times `rate` (`prescribed_deforming.rated`), and `stages["t1"]` is the next gait state.
The motion is played faster, slower, stopped or backwards as the controller sets it, step by step.

### Many environments

`fluidcraft.env.StepEnvs(make, n, control_steps)` batches any controlled step with `jax.vmap`.
`make(params) -> step(state, control) -> (state, obs)` builds the step of one environment from its parameters (a
pytree, traced: a viscosity, an amplitude or a shape parameter may differ between environments). In parameters and
controls a scalar leaf is the same in every environment and every other leaf carries the `n` environments on its
leading axis; nothing is guessed from shapes. `reset(state, params)` starts every environment from one shared
state (`per_env=True`: one state each); `reset_where(mask, state)` starts again only the environments where `mask`
is true; `healthy()` says which environments have a finite state. `step(control)` holds the control over
`control_steps` solver steps and returns the observations of every step. Floating leaves are taken in float64.

```python
from fluidcraft.env import StepEnvs

def make(p):
    step = make_hinged_step(grid, p["nu"], dt, [Hinge(sdf, hinge)], bc=bc)
    def one(state, control):
        new = step(state, control)
        return new, {"angle": new[2][0], "torque": new[4]["torque"][0]}
    return one

envs = StepEnvs(make, n=64, control_steps=10)
envs.reset(initial_state(grid, [0.0], u0), {"nu": nus})          # nus: (64,)
obs = envs.step({"torque": torques})                              # torques: (64, 1), held for 10 steps
envs.reset_where(np.abs(obs["angle"][:, -1]) > 1.0, initial_state(grid, [0.0], u0))
```

### Gradients through a control sequence

`adjoint.controlled_rollout(step, state, controls, observe, segment)` runs one step per entry of `controls`
(leaves with the steps on the leading axis, scanned as the loop's input) with the checkpointing of
`adjoint.rollout`. With the differentiable Poisson solve
(`poisson=adjoint.solve_weighted_diff`), `jax.grad` of an objective of the observations gives the gradient with
respect to the whole control sequence in one reverse pass ([differentiability.md](differentiability.md)).

## CUDA layer

`Rigid3D`, `RigidGroup3D` and `Swim3D` have `set_control(force)`: a generalized force over the fluid
density per unknown (all bodies' modes in a row; the torque about the axis for a hinged box), added to the bodies'
own external force from the next step on, until it is set again. `Swim3D.set_gait(rate)`
(the swimmer of the compositions; `swim3d.GaitDrive3D`) drive the swimmer's gait: before each later
`advance` the rows of the kinematics table that its steps read are computed by the reference layer's kinematics along
the rate and written to the device, so the recorded step does not change. `Deform3D.set_gait(rate)` drives a deforming
part: it measures the part at the next gait state with the reference's own function, as it does for every step. The
force is a small array in the device state of the
bodies, read by the Schur solve of every stage; the recorded CUDA graph does not change, and the array goes with
the state through snapshots, restores and the float64 step redone after a stalled float32 V-cycle. The residual
adds it as `ext + ctl`, the order of the reference layer, so a zero control gives the step without it bit for bit.
`Flow3D`, `Rigid3D` and `RigidGroup3D` built with a tabulated inflow (`inflow_factor` and `factor_steps`) take
`set_inflow(g)`: every following step takes the factors `g` (a scalar held over the step, or the pair at its start and
end) as the reference step does for `control={"inflow": g}`; it rewrites the device's table of factors.
On the 2D fixed-body step, `Flow2D.set_actuation` (the body velocity) and `set_boundary` are its inputs
([envs.md](envs.md)). The temperature step `Heat3D` built with `source_control=True` takes `set_source(q)`: the heat
source of the next steps becomes `th.source + q`, the sum the reference step forms for `control={"source": q}`.

## The judge under control inputs

`cases/compose-two-leaflets-controlled` is the composition of two hinged leaflets (`Rigid3D` against
`hinged.make_hinged_step`) with a torque from outside on each hinge at every step, drawn by the judge. On one H200
(`examples/control/composition_lockstep.py`, 20 steps, seed 7) every check of the L2 judge passes: largest relative
differences over the run 2.0e-15 (velocity), 6.5e-14 (potential), 2.4e-16 (angles), 2.5e-16 (angular velocities) and
1.0e-14 (fluid torque), the CG iterations equal on both sides at every step, and the device run repeated bit for bit.
The same composition without the torques gives differences of the same size (1.7e-15, 3.5e-14, 1.8e-16, 2.4e-16,
3.3e-14). The GPU tests of `tests/suite/test_cuda_control.py` (11) pass on the same node.

## Cost

`examples/control/step_cost.py` on one H200 (float64 V-cycle; best of three runs of 50 steps): a new control
before every step against the same steps launched one by one without it. The free sphere of V1 (`Rigid3D`, 32,768
cells): 44.8 ms per step, 0.1% more with a control every step. K4's eel at 16 cells per length (`Step3DM`, graph
drive, 32,768 cells): 38.7 ms per step, the difference within 0.4% either way, the spread of the timings.

## Checks

Reference layer (`tests/suite/test_control.py`, float64 on a CPU):

- a torque, force or inflow given as a control equals the same value given to the body or as a constant inflow
  factor, bit for bit (hinged disc in a channel, free disc in a cavity, free disc in a channel, 2D swimmer, the
  bounded step); a ramped inflow equals a linear inflow factor within 1e-13; a prescribed pose or orientation given
  as a control equals the body's own motion functions bit for bit; a heat source given as a control equals the
  same constant source given as `source_time` bit for bit; unknown names and wrong shapes are refused;
- without a control, several steps of the bounded step (both forms), the prescribed, hinged, free rigid (with walls
  and on a bounded grid) and deforming steps and of the temperature step (implicit and explicit conduction) give the
  same bits as before the change;
- every member of a `StepEnvs` batch equals its own run within 1e-12 (every leaf of the state, the step record
  included, under torques that change between calls); a masked reset starts only the chosen environments again;
- the gradient with respect to a sequence of six torques agrees with central differences within 1e-6, and with
  segments of the rollout within 1e-12; a torque sequence of eight steps found by L-BFGS-B through this gradient
  (`design.minimise`) brings the hinged disc to a target angle within 5% (optimal control);
- a gait rate of 1 is the step without control (2D bit for bit, 3D to 6.5e-16); a rate of 2 equals the gait twice as
  fast; a (phase, amplitude) gait with the amplitude held equals the fixed swimmer; a changing amplitude keeps the
  momentum of a neutrally buoyant, force-free swimmer below 1e-12; the swimmer's displacement has a gradient with
  respect to a sequence of gait rates that agrees with central differences (`tests/suite/test_gait.py`); a deforming part
  at rate 1 is the step without control bit for bit, at a rate r the motion r times as fast (within 1e-12), at rate
  0 a wall standing still;
- `Env.from_device` hands each action to the module's setter before the step and sets a name left out back to no
  control (zero force and source, the gait at rate one); an inflow, once given, has to be given at every step
  (`tests/suite/test_env.py`, with a stand-in module);
- the L2 lockstep passes the same control to both twins in the run, the single steps and the reference's own
  round-off twins, and its digest of the controls tells their order and missing steps apart.

CUDA layer (`tests/suite/test_cuda_control.py`, one H200): under gait rates that change every step, `Swim3D`
follows the reference's deforming step within 1e-6 of the field (the bound of the device against the reference for
the eel) and `Deform3D` (the left heart beating faster and slower) within 1e-10; a rate of one is the run without
the control within 1e-12 (swimmers) and 1e-14 (the heart); `Env.from_device` on `Swim3D` gives the same bits as the
module's own setters.
