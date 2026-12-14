# Batched environments

`fluidcraft.cylinder_envs2d` runs many cases of one grid at once on one GPU, for design search and reinforcement learning.
A batch of `n` environments shares the grid and the time step; each environment has its own state and its own
parameters, and an action that can change between steps. The interface is gym-like: `reset` sets the parameters
and the initial state, `step` advances a fixed number of solver steps and returns observations.

## Cases

| Case | Geometry | Per environment | Action | Backends |
|---|---|---|---|---|
| `CylinderChannel2D` | the channel of benchmark B2 (Schäfer & Turek 2D-2: height 0.41, parabolic inflow, convective outflow, no-slip walls), fixed cylinder of diameter 0.1 at (0.2, 0.2) | Reynolds number, rotation rate; peak inflow speed on the `cuda` backend (`inflow=True`) | rotation rate | `cuda`, `ref` |
| `HeavingCylinder2D` | the same channel, cylinder in prescribed transverse motion `y(t) = 0.2 + A D sin(2 pi F Ubar t / D)` | Reynolds number, amplitude `A` (diameters), frequency `F = f D / Ubar` | none (the motion is a parameter) | `ref` |

The cylinder is immersed by BDIM mixing with a band of one cell on each side, and the convection scheme is the
central one (the scheme of the 2D fixed-body CUDA step). `Re = Ubar D / nu` with `Ubar = 2 um / 3` of each
environment; force coefficients are `2 F / (Ubar^2 D)` per unit length and density. The rotation rate is
`alpha = Omega D / (2 Ubar)`, positive counter-clockwise. The grid levels are those of B2: level 0, 1 and 2 have
`D / h` = 15.1, 30.2 and 60.5 (336 x 64, 672 x 128 and 1344 x 256 cells with ghost layers). One time step
serves the batch; it is set by the case from the largest viscosity, inflow speed and body speed it allows
(`re_min`, `um_max`, `alpha_max`, `amplitude_max`, `frequency_max`), and parameters outside that range are refused.

## Backends

- `cuda`: the whole-step CUDA solver (`fluidcraft.cuda.Flow2D`) with an environment axis: every
  per-environment field is stored once per environment, the launch grid carries the environment index, and the
  conjugate-gradient solve keeps one set of scalars per environment, so a converged environment stops changing
  while the others iterate. The viscosity, the body velocity (`a m` for a fixed face field `m`) and the boundary
  data (side velocities, outflow speeds, constant fluxes) may differ per environment; the immersion weights, the
  multigrid hierarchy and the grid are shared. Built for sm_90, tested on H200.
- `ref`: `jax.vmap` of the reference step (`fluidcraft.ref`), in float64. It runs on any JAX device, also
  without the CUDA extension, and it is the judge of the CUDA backend. For the heaving cylinder it measures the
  moving geometry and rebuilds the multigrid hierarchy of every environment at every step.

## Example

```python
import jax
import numpy as np
from fluidcraft.cylinder_envs2d import CylinderChannel2D, CylinderEnvs2D

jax.config.update("jax_enable_x64", True)
case = CylinderChannel2D(level=1, re_min=60.0, alpha_max=1.0)
envs = CylinderEnvs2D(case, n=256, backend="cuda", control_steps=20, mg_dtype=np.float32, probes=True,
            options={"graph": 1, "tail": 1})     # the settings of the throughput table below
obs = envs.reset(re=np.linspace(60.0, 200.0, 256), alpha=0.0)
for k in range(100):
    action = np.clip(-0.5 * obs["probes"][:, 1, 1], -1.0, 1.0)  # any policy: (256,) rotation rates
    obs = envs.step(action)
    # obs["c_d"], obs["c_l"]: (256, 20) force coefficients of every step; obs["probes"]: (256, 6, 2)
```

`obs` holds `t`, `c_d` and `c_l` (n, control_steps), the CG iterations of both projections of every step
(n, control_steps, 2), the probe velocities (n, P, 2) with `probes=True` (on the CUDA backend this copies the
whole state from the device), and for the heaving cylinder its position `y` (n, control_steps).

## Correctness

`tests/suite/test_cylinder_envs2d.py` (13 test cases on an H200; the four that need no CUDA extension also run on a CPU). In every batch the
members differ in their parameters and start from different states, so their conjugate-gradient solves stop
after different numbers of iterations; each test checks that the members do differ.

- CUDA backend, every member against a solver of one environment built with that member's viscosity, rotation and
  boundary conditions on the unbatched path: equal bit for bit in velocity, potential, forces and CG iteration
  counts, across a change of the action, for the float64 baseline path, the float32 V-cycle path and the fused
  float32 path; the same with a peak inflow per environment (float64 baseline and fused float32).
- CUDA backend against the reference step of the reference layer run alone: velocity and force within 1e-10
  relative for the float64 V-cycle and within 1e-9 for the float32 V-cycle (the tolerances of the CUDA step's own
  tests), also when the initial state carries the boundary values of another inflow.
- Reference backend (`jax.vmap`), the fixed cylinder with rotation and the heaving cylinder, against the reference
  step run alone: velocity, potential and force within 1e-12 relative, CG iteration counts equal. The batched and
  the single graph are compiled separately by XLA, so their rounding may differ; the measured differences are of
  order 1e-15.

The finest grid of the throughput table resolves the case: at Re 100 without rotation, the batch's step gives on
1344 x 256 cells (D/h 60.5) c_Dmax 3.189, c_Lmax 0.952 and St 0.303 against the reference ranges 3.22 to 3.24,
0.99 to 1.01 and 0.295 to 0.305 of Schäfer & Turek: drag 1.0% and lift 3.9% below the lower bounds, the Strouhal
number inside. On 672 x 128 cells (D/h 30.2) the misses are 2.1% (drag) and 10.6% (lift), on 336 x 64 cells
(D/h 15.1) 2.2% and 23%; the Strouhal number is inside on all three grids (0.303 to 0.304). These runs are one
environment at Re 100 marched 10 s from B2's initial state with the batch's step (float32 V-cycle, CG tolerance
1e-10); BDIM is first order at the wall.

## Throughput

One H200, the channel cylinder with vortex shedding (unsteady), Reynolds numbers 60 to 200 and rotation rates
-1 to 1 spread over the batch (on the CUDA backend also peak inflow speeds 1.0 to 1.8), starting from the flow at
Re 100 marched 3000 steps. Environment-steps per second: on the CUDA backend the better of two timings of 20 steps
after two warm-up steps; on the reference backend one timing of one call of 10 steps, after a first call that
compiles. "Solo" is one environment, so N solo runs in sequence run at the N = 1 rate and the last column is the
batch against them. CG tolerance 1e-10 throughout.

| Backend, precision of the V-cycle | Grid (D/h) | N = 1 | N = 8 | N = 64 | N = 256 | N = 1024 | Best | Best / N = 1 |
|---|---|---|---|---|---|---|---|---|
| CUDA, float32 | 336 x 64 (15.1) | 1,024 | 5,400 | 10,796 | 12,170 | 12,441 | 12,441 | 12.2x |
| CUDA, float64 | 336 x 64 (15.1) | 842 | 4,060 | 8,094 | 8,729 | 8,817 | 8,845 (N = 4096) | 10.5x |
| reference under vmap, float64 | 336 x 64 (15.1) | 350 | 2,141 | 6,281 | 7,873 | 8,313 | 8,313 | 23.7x |
| CUDA, float32 | 672 x 128 (30.2) | 684 | 2,401 | 3,580 | 3,767 | 3,791 | 3,791 | 5.5x |
| reference under vmap, float64 | 672 x 128 (30.2) | 281 | 1,099 | 1,833 | 1,998 | 2,044 | 2,044 | 7.3x |
| CUDA, float32 | 1344 x 256 (60.5) | 370 | 882 | 994 | 998 | 999 | 1,001 (N = 512) | 2.7x |
| reference under vmap, float64 | 1344 x 256 (60.5) | 153 | 380 | 480 | 495 | 489 | 495 (N = 256) | 3.2x |

- The batch pays most where one case leaves the GPU idle: 12.2 times at 336 x 64, 5.5 times at 672 x 128, 2.7
  times at 1344 x 256 (the grid on which the case is resolved, see Correctness), where it saturates from about
  64 environments.
- At large N the reference layer under `jax.vmap` comes close to the CUDA backend: at 336 x 64 with the same
  float64 V-cycle the CUDA batch is 2.4 times faster for one environment and 1.06 times at its best; with the
  float32 V-cycle the CUDA batch is 1.5 times (336 x 64) to 2.0 times (1344 x 256) the reference's best.
- Memory per environment on the CUDA backend: 4.3 MB at 336 x 64 (float32 V-cycle), 17.2 MB at 672 x 128, 68.8 MB
  at 1344 x 256; the largest batches that ran are 32768, 8192 and 2048 environments (the CUDA backend takes at most
  65535 environments).
- The fused CUDA path (fused stage and multigrid kernels) batches but saturates below the baseline path used
  above: at 336 x 64, 1,022 environment-steps per second for one environment and at most 8,921 (N = 256), against
  12,441 for the baseline path; at 1344 x 256, 301 and at most 772 against 370 and 1,001.

The heaving cylinder (reference backend; geometry and multigrid hierarchy rebuilt per environment and step;
Re 60 to 200, amplitudes 0 to 0.5 D and frequencies 0.1 to 0.4 spread over the batch; one timing of one call of
10 steps after a first call that compiles):

| Grid (D/h) | N = 1 | N = 8 | N = 64 | N = 256 | N = 1024 | Best / N = 1 |
|---|---|---|---|---|---|---|
| 336 x 64 (15.1) | 283 | 1,638 | 4,128 | 5,310 | 5,823 | 20.6x |
| 672 x 128 (30.2) | 228 | 857 | 1,324 | 1,507 | 1,537 | 6.7x |
| 1344 x 256 (60.5) | 125 | 291 | 373 | 390 | out of memory | 3.1x |

Runs: `python -m tests.benchmarks.batched_envs throughput|ref|heave [out.json]` (task BE) with the variables described
in `tests/benchmarks/batched_envs.py`.

## Examples of use

A sweep of 112 environments (Re 50 to 200 in steps of 10, rotation 0 to 1.5 in steps of 0.25) on 1344 x 256 cells
ran in one batch for 6 s of flow time after a common start (the flow at Re 100 marched 4 s by one environment):
43,552 steps in 70 minutes on one H200, all members finite; mean drag, mean lift (negative for counter-clockwise
rotation, the Magnus direction), lift amplitude and Strouhal number per member.

A sweep of 128 heaving cylinders at Re 100 (8 amplitudes 0 to 0.5 D, 16 frequencies 0.1 to 0.45) on 672 x 128 cells,
8 s in one batch: 28,200 steps in 42 minutes, all finite. Without heaving the lift oscillates at F = 0.300; with
heaving the lift frequency equals the heave frequency (within the spectral resolution of 0.025) for
F = 0.287 to 0.45 at A = 0.07 D, widening to F = 0.24 to 0.45 from A = 0.29 D (lock-in).
On 1344 x 256 cells (8 amplitudes x 8 frequencies 0.1 to 0.45, 64 cylinders, 56,399 steps in 158 minutes, all
finite) the unforced lift oscillates at F = 0.300 as well, and the lift follows the heave for F = 0.30 to 0.45 at
A = 0.07 D and for F = 0.25 to 0.45 from A = 0.21 D.
