<div align="center">

# FluidCraft: a digital CFD engineer powered by an agent-native solver

[![python](https://img.shields.io/badge/-Python_%3E%3D3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![license](https://img.shields.io/badge/License-Apache_2.0-blue.svg?labelColor=gray)](LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/scaling-group/FluidCraft/pulls)
[![GitHub stars](https://img.shields.io/github/stars/scaling-group/FluidCraft?style=social)](https://github.com/scaling-group/FluidCraft/stargazers)

[Scientific Computing and Intelligence Group (Scaling Group) @ NUS](https://scaling-group.github.io)

[Project Page](https://scaling-group.github.io/fluidcraft/)

</div>

FluidCraft stands on two pillars. The **agent-native CFD solver** is built and optimized by AI agents for GPU speed,
and structured for agents to call, compose, and extend safely under automated verification. The **digital CFD
engineer** is an AI agent that takes over the CFD setup grind (domain, boundaries, numerical schemes, execution, and
case-specific verification) while leaving the key decisions it cannot make to you.

[Agent-native solver](#agent-native-cfd-solver) · [Digital CFD engineer](#digital-cfd-engineer) ·
[Get started](#start-in-two-minutes) · [Features](#ready-for-simulation-optimization-and-control) ·
[Results](#three-unsteady-flows) · [Validation](#validation) · [Documentation](#documentation)

<p align="center">
<a href="docs/showcases/heart.md"><img src="docs/images/showcase-heart.gif" width="32%" alt="Blood flow in a left heart from cine MRI"></a>
<a href="docs/showcases/chip.md"><img src="docs/images/showcase-chip.gif" width="32%" alt="Water through an array of silicon micropillars, heat and flow computed together"></a>
<a href="docs/showcases/fish.md"><img src="docs/images/showcase-fish.gif" width="32%" alt="Two self-propelled eels coupled to the flow"></a>
<br><sub>Heart from cine MRI · chip cooling through silicon micropillars · two eels in tandem, each on one NVIDIA H200</sub>
</p>

## Agent-native CFD solver

Built and optimized by AI agents for GPU speed, and structured for agents to call, compose, and extend safely under
automated verification.

### Optimized by AI agents for GPU speed

AI agents push performance directly on the GPU, capturing entire time steps in a single CUDA graph, while
step-by-step checks against an independent fp64 reference keep every optimization mathematically faithful.

3D Taylor-Green vortex, Re 1600, 512³ cells, to t* = 10, wall time relative to FluidCraft (51.2 s, median of three
launches on one H200):

| Code | Method | Grid | Hardware | Relative wall time |
| --- | --- | --- | --- | --- |
| FluidCraft | Cartesian FVM + BDIM immersed boundary, multigrid Poisson | 512³ cells | one H200 | 1× |
| CaNS 4.3 | Cartesian FD + FFT direct Poisson (canonical boxes only) | 512³ cells | one H200 | 1.4× |
| WaterLily.jl 1.11 | Cartesian FVM + BDIM immersed boundary, multigrid Poisson | 512³ cells | one H200 | 4.7× |
| NekRS v26.0 | Spectral-element method (SEM), unstructured hex | 392³ points | one H200 | more than 17× |
| PyFR 3.1 | Flux reconstruction (high-order explicit, Ma 0.1) | 512³ points | one H200 | about 320× |
| OpenFOAM v2406 | Unstructured body-fitted FVM (PISO) | 512³ cells | 16 CPU cores | 2,400× |

CaNS uses a specialized FFT-based direct Poisson solver restricted to canonical rectangular domains with standard boundary conditions and cannot handle arbitrary complex or moving immersed geometries; FluidCraft stays 1.4× faster even on CaNS's home turf while supporting general immersed and moving boundaries (and 4.7× faster than WaterLily.jl in the same BDIM class). NekRS ran on 392³ points, fewer than 512³, so its factor is a lower bound.

### Structured for AI agents to call and extend

The codebase is designed for AI coding agents to drive and extend directly, with structured
[skills](skills), CLI tools, and scoped file permissions instead of opaque GUI workflows. Four levels define what an
agent may edit, from running benchmarks to adding numerical methods, with every change checked against an
independent, read-only verification suite the agent cannot edit.

| Level | What the agent does | Gate |
| --- | --- | --- |
| 0. Run & quote | Query validated benchmarks, estimate accuracy and runtime on your machine, and run existing cases. | run certificate |
| 1. Adapt cases | Change parameters and boundary values, or define custom shapes as signed-distance geometry programs. | on-grid geometry and validation-envelope checks |
| 2. Compose physics | Combine 3D moving bodies, heat transfer, and buoyancy modules from the verified CUDA core. | 20-step match to the fp64 JAX reference, and conservation |
| 3. Extend numerical methods | Add a new convection scheme, immersed-boundary method, or pressure preconditioner, and optimize its CUDA kernels. | frozen criteria, held-out order of accuracy, and a zero-regression suite |

## Digital CFD engineer

A clear division of roles between you and the AI agent, paired with an interactive workflow that goes beyond plain chat.

### Division of roles: you make the key decisions, the AI agent handles the CFD

The AI agent eliminates the CFD setup grind (domain, boundaries, numerical schemes, execution, and case-specific
verification), while leaving the key decisions it cannot make to you.

| You: key decisions | AI agent: all the CFD details |
| --- | --- |
| **Define the flow problem:** geometry, operating conditions, and the question you need answered. | **Builds and checks the setup:** domain, boundaries, numerical settings, on-grid geometry checks, and 3D GPU memory checks. |
| **Approve the setup:** review the domain and boundary preview before any compute starts. | **Quotes accuracy vs. compute:** matches a validated benchmark, estimates accuracy and runtime across grids on your GPU, and flags out-of-scope regimes upfront. |
| **Decide accuracy vs. runtime:** choose how fast or accurate the answer must be; the agent never decides "good enough" for you. | **Runs and streams progress:** executes on GPU or CPU and streams live force histories and flow animations to your browser. |
| **Steer or stop anytime:** request further refinement, adjust parameters, or stop a run at any point. | **Verifies your specific case:** checks coarse-vs-fine sensitivity or three-grid convergence (GCI) and reports results beside benchmark accuracy. |

### Chat + on-demand GUI: interact by natural language and an on-demand browser GUI

Instead of a static CFD menu tree, every `fluidcraft session` opens an on-demand local browser GUI (the run page) tailored
to your case and synced in real time with natural-language chat:

- **Natural language chat:** describe your flow problem in plain words, ask questions, adjust physical assumptions, or
  request custom analyses and plots.
- **On-demand browser GUI:** adapts to your case with 3D previews, live flow films, and other custom views, plus buttons
  to run, refine, or stop.
- **Real-time two-way sync:** chat and GUI share one live session, so every button click, edit, or note on the page is
  read by the AI agent as your decision, letting you switch seamlessly between typing and clicking.

## Start in two minutes

FluidCraft runs on a laptop CPU, a consumer RTX GPU, or an H200 server, and works with any AI coding agent that has
a shell (Claude Code, Codex, Gemini CLI, Cursor).

> [!IMPORTANT]
> FluidCraft is driven by a coding agent that you run yourself, such as Claude Code or Codex. It does not provide AI
> service access or share credentials; each agent session uses the account you configure with its provider.

With your AI coding agent:

```
git clone https://github.com/scaling-group/FluidCraft
cd FluidCraft
./install.sh          # install package and build CUDA layer (if GPU present)
fluidcraft session    # start job runner and open the on-demand browser GUI
# then open your AI coding agent here (Claude Code, Codex, ...) and describe your flow
```

`fluidcraft session` prints the address of the run page. Start your AI coding agent in the same folder and describe
what you want to simulate ([docs/getting-started.md](docs/getting-started.md)). A quick check on
the CPU, without an agent:

```
git clone https://github.com/scaling-group/FluidCraft
cd FluidCraft
./install.sh --no-cuda                       # install CPU reference layer only
fluidcraft certify taylor-green-abc --quick  # run a quick verification check on CPU
```

This runs the 2D Taylor-Green vortex and the 3D ABC flow on the reference layer and prints a certificate, in a few
seconds on a CPU. Python 3.12 or newer is needed. `./install.sh` installs the package into the active environment or
a new `.venv`, and on Linux with an NVIDIA GPU also builds the CUDA layer ([docs/install.md](docs/install.md);
other GPUs in [docs/gpus.md](docs/gpus.md)).

## Example session: building a 3D swimming eel

How a single plain-language prompt becomes a verified 3D fluid-structure simulation, with you making the key
decisions while the AI agent handles the CFD.

1. **Describe.** Talk to any AI coding agent with a shell; it reads FluidCraft's skills and drives the solver tools
   for you. The prompt: "Build a self-propelled 3D eel that swims in still water." Other questions work the same
   way, such as "What are the drag and shedding frequency of a cylinder at Re 150?"
2. **Design.** Working in a clean copy of the repository without our hand-written fish cases, the agent wrote the eel
   composition and its plotting from scratch: the Kern & Koumoutsakos (2006) body with the Carling reference gait,
   free degrees of freedom, and a body-following damping window, benchmarked against the validated 3D cylinder. It
   drew the 3D domain before running any CFD.

   <p align="center">
   <img src="docs/images/eel-design-3d.png" width="720" alt="The eel in its box, with the damping zones that follow it, drawn before running CFD">
   <br><sub>The setup the agent drew before any CFD: the eel in its box, with damping zones that follow it.</sub>
   </p>

3. **Adjust.** You review the preview and change anything before compute starts. Here the agent put three decisions
   to the user:

   | Agent asked | User decided |
   | --- | --- |
   | Gait: reference motion or optimized? | Reference motion. |
   | Keep the proposed domain and damping zones? | Yes; expand them for finer grids. |
   | Laptop: JAX reference only, or build CUDA too? | Reference only; run the fine grid on an H200. |

4. **Run.** You track progress in your browser and stop or redirect at any time. Here the coarse laptop pass was
   stopped on request and moved to an H200, where the composition passed every independent gate check against the
   fp64 JAX reference.
5. **Answer.** The agent returned the swimming speed of every period, from rest onward, together with a film of the
   flow.

   <p align="center">
   <img src="docs/images/eel-built.webp" width="600" alt="Film of the agent-built eel swimming from rest, seen from above, with the vortices it sheds">
   <br><sub>The agent-built eel swimming from rest on an H200, seen from above, with the vortices it sheds.</sub>
   </p>

## Ready for simulation, optimization, and control

Beyond single runs, FluidCraft supports parallel GPU batches, end-to-end differentiation, closed-loop control,
moving-body FSI, heat transfer, and integration with any AI coding agent.

- **Batched** (design search and RL). Run up to 1,024 environments in parallel on one GPU through a Gym-like
  `reset` / `step` API (`fluidcraft.cylinder_envs2d`). Every CUDA batch member matches a solo run bit for bit, and
  `fluidcraft.env.StepEnvs` batches any controlled reference step via `jax.vmap` ([docs/envs.md](docs/envs.md)).
- **Differentiable** (inverse design). Forward and reverse-mode gradients through whole 2D reference steps, including
  immersed bodies, forces, and implicit heat conduction, using implicit adjoints through the Poisson solve with
  checkpointed multi-step rollouts ([docs/differentiability.md](docs/differentiability.md)).
- **Controllable** (active flow control). Feed time-varying actions into every step: cylinder rotation rate on CUDA
  batches, plus inflow speed, body pose and velocity, hinge torque, generalized force, gait rate, and heat source in
  the JAX reference layer, ready for RL or gradient-based optimal control ([docs/control.md](docs/control.md)).
- **Moving bodies and FSI.** Fixed, prescribed, rigid, hinged, deforming, and self-propelled bodies enter as
  signed-distance functions on Cartesian grids with no body-fitted remeshing. Rigid and deforming bodies couple
  implicitly via a Schur complement without FSI sub-iterations.
- **Heat and buoyancy.** Forced convection, conjugate heat transfer across fluid and solid regions, and Boussinesq
  natural convection, verified on heated cavities, cross-flow cylinders, conjugate steps, and micropillar cooling.
- **Any AI coding agent.** Works out of the box with Claude Code, Codex, Gemini CLI, or Cursor through shell skills,
  paired with an on-demand browser GUI where every button click and parameter edit syncs back to the agent.

The method: a staggered Cartesian grid with an exact projection, Heun's method with a full projection in each stage,
QUICK convection by default, and bodies immersed by the boundary data immersion method (BDIM).

## Three unsteady flows

Moving heart walls, conjugate chip cooling, and self-propelled swimmers, all running on Cartesian grids with
signed-distance bodies on a single NVIDIA H200, without body-fitted remeshing.

| Flow | What runs | Grid and cost | Result |
| --- | --- | --- | --- |
| [Left heart from cine MRI](docs/showcases/heart.md) (biomechanics, Re 4693) | prescribed ventricular wall motion from volunteer MRI, with the left atrium, the mitral funnel, and the ascending aorta, compared against 4D-flow MRI | 2.2×10⁷ cells, 51 min per heartbeat | mitral peak speed 0.59 m/s against 0.55 m/s in the MRI |
| [Silicon micropillar cooling](docs/showcases/chip.md) (conjugate heat transfer, 2.3 W/mm²) | water flow and silicon heat conduction computed together | 5.86×10⁷ cells, 532 ms per step | pressure drop 51.15 kPa, die temperature rise 13.8 K |
| [Two eels in tandem](docs/showcases/fish.md) (moving FSI, Re 7143) | two 3D self-propelled swimmers coupled implicitly to the flow in a leader-following window, with no FSI sub-iterations | 5.0×10⁷ cells, 910 ms per step | a single eel in the fast gait swims 0.470 body lengths per period (extrapolated) against 0.47 published |

Each page gives the setup, the grids, the cost, and the command that reruns it; the
launchers are in [examples/showcases/](examples/showcases/README.md), and `examples/showcases/fish/render_swim.py` turns the eel frames into films.

## Validation

The catalogue holds 25 cases with results on record, 15 of them validated against at least two independent
sources. A few of them:

| Case | FluidCraft | Reference |
| --- | --- | --- |
| 2D Taylor-Green vortex, 3D ABC flow | observed order 1.995 to 2.000 in space and 2.00 to 2.03 in time | exact solutions, formal order 2 |
| CUDA layer against the reference layer | velocity and pressure agree to 7e-15 (relative); repeats bitwise identical | the JAX reference layer |
| Fixed cylinder, Re 100 | St 0.1666 at D/h 16 | 0.162 to 0.167, five sources |
| Schäfer-Turek 3D-1Z, Re 20, with the sub-cell wall shift | inside the benchmark intervals on all three grids; c_D +0.21% and Δp -0.26% on the finest | Schäfer & Turek (1996); John (2002) |
| Settling sphere, Uhlmann & Dušek case A | 1.2816 (extrapolated), observed order 1.99 | 1.285, spectral element |
| Lid-driven cavity, Re 100 and 1000 | centerline velocity extrema within 0.006% and 0.064% | Botella & Peyret (1998); Erturk et al. (2005) |
| Differentially heated cube, Ra 1e4 to 1e6 | hot-wall Nusselt numbers within 0.67% of the reference, 0.01% from our OpenFOAM runs | Wakashima & Saitoh (2004) |

Every comparison, with its grids, orders, and sources, is in [docs/validation.md](docs/validation.md).

## Documentation

| Page | What it answers |
| --- | --- |
| [getting-started.md](docs/getting-started.md) | from install to your first result with an AI agent, the run page, where results are kept |
| [install.md](docs/install.md), [gpus.md](docs/gpus.md) | the two layers step by step; what runs on the A40 and on laptop GPUs |
| [tools.md](docs/tools.md) | every tool the agent can call, with its inputs and what it returns |
| [harness.md](docs/harness.md) | the catalogue, case files and their knobs, cost quotes, certificates, the gates, geometry programs |
| [validation.md](docs/validation.md) | every case on record with its sources, grids, and status |
| [showcases/](docs/showcases) | heart, chip cooling, and fish |
| [envs.md](docs/envs.md), [control.md](docs/control.md), [differentiability.md](docs/differentiability.md) | batches, control inputs, and gradients |
| [cores.md](docs/cores.md) | the solver-core contract and how to add a core |
| [AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md) | the guide for AI coding agents and for people changing the code |

## Acknowledgement

FluidCraft's immersed-boundary core builds on the boundary data immersion method of Gabriel D. Weymouth and his
collaborators; their solvers Lily Pad and WaterLily.jl were an inspiration for this work, and we are grateful that
they publish their methods and code in the open. Weymouth & Yue, J. Comput. Phys. (2011); Maertens & Weymouth,
Comput. Methods Appl. Mech. Eng. (2015); Weymouth, Lily Pad (2015); Weymouth & Font, WaterLily.jl, Comput. Phys.
Commun. (2025).

Heart geometry and 4D-flow MRI data: Obermeier et al., GAMM-Mitteilungen (2023), CC BY 4.0. Chip cooling geometry
modeled on Lien et al. (IEEE ECTC 2024 and 2025) with our own parameters. Eel gait after Kern & Koumoutsakos (2006).

## How to cite

A technical report is in preparation. Until it appears, please cite this repository:

```bibtex
@software{fluidcraft,
  title  = {FluidCraft: a digital CFD engineer powered by an agent-native solver},
  year   = {2026},
  url    = {https://github.com/scaling-group/FluidCraft},
  note   = {Apache License 2.0}
}
```

## License and contributing

Apache License 2.0 ([LICENSE](LICENSE)). Dependencies, the reference data shipped with the validation cases, and the
heart data fetched at run time (Obermeier et al., CC BY 4.0) are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
AI agents helped write and optimize the code.
