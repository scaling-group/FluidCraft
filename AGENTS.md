# Guide for coding agents working on FluidCraft

Read this before changing code in this repository. People contributing by hand will find the same rules in
[CONTRIBUTING.md](CONTRIBUTING.md).

## Layout

| Path | What |
| --- | --- |
| `src/fluidcraft/ref` | the JAX reference layer (fp64): grid, operators, stepper, BDIM, multigrid, body coupling, heat, nested grids. It defines what every operator computes. |
| `src/fluidcraft/cuda` | Python entry points of the CUDA layer: `step3d`, `poisson3d`, `heat3d`, `rigid3d`, `deform3d`, `swim3d`, `ib3d`, `step2d` and `body2d` (2D), and others; `cuda.kernels`: bindings of the basic CUDA kernels |
| `cuda/` | CUDA sources, one folder per extension module; `cuda/install.sh` builds and installs them |
| `src/fluidcraft/cases` | the validation and verification cases, one module per case family in the physics subpackages `flows`, `heat`, `bodies` and `structures` (shared parts in `common`, reference data in `data`), each with a `CASES` mapping run by `fluidcraft score` |
| `src/fluidcraft/harness` | the catalogue (`catalogue.json`), `advise`, `certify`, knobs and `case.toml`, envelope, cost, `fluidcraft gate` with the level table and thresholds (`gates/`), level 2 (`compose/`), level 3 (`operators/`, `operator_slots.json`) |
| `src/fluidcraft/geometry` | geometry programs, the shapes library and their gates |
| `src/fluidcraft/core` | the solver cores behind `--core`: the contract, the projection core and the registration of further cores |
| `src/fluidcraft/cylinder_envs2d.py` | batched 2D cylinder-channel environments (`fluidcraft.cylinder_envs2d`); `StepEnvs` is in `fluidcraft.env` |
| `src/fluidcraft/agent` | the agent tools: `fluidcraft session` and `fluidcraft call` |
| `cases/` | case variants (`case.toml`, `geometry.py`), level-2 manifests (`compose.toml`) and level-3 criteria |
| `tests/` | the test suite (`tests/suite`, pytest), solver checks (`tests/checks`: the CUDA layer against the reference layer step by step, time order, precision), speed measurements (`tests/benchmarks`), comparisons with OpenFOAM and WaterLily.jl (`tests/comparisons`) |
| `examples/` | differentiability (gradients, inverse inflow, shape design) and control examples; the showcase launchers with their table scripts (`examples/showcases/`), and the swim renderer beside the fish launchers |
| `skills/` | four agent skills, one per level of change (0 to 3) |
| `docs/` | installation, harness, agent tools, solver cores, batched environments, differentiability, validation, showcase pages |

## Commands

```
uv pip install -e ".[dev]"                                     # reference layer, any machine with JAX
python -c "import fluidcraft; fluidcraft.status()"             # what loads: reference layer, CUDA modules, GPU
fluidcraft list                                                # every case as <module>.<name>
fluidcraft info <catalogue id or case>                         # validated quantities, sources, grids, misses, cost
fluidcraft advise "<problem in one sentence>"                  # nearest catalogue cases, grid, cost quote
fluidcraft score <case> [--quick]                              # run a case, JSON report with its checks
fluidcraft certify <case> [--quick | --report <file>]          # certificate of checks; exit 0 pass, 1 fail, 3 unavailable
pytest tests/suite                                                   # the suite (CUDA tests skip without the CUDA layer)
cuda/install.sh                                                # build the CUDA layer (Linux, CUDA 12, sm_90)
python -m tests.checks.periodic_step3d D2 --quick                       # CUDA layer against the reference layer, three 32^3 cases
fluidcraft envelope <case> --spec cases/<name>/case.toml       # distance of a variant from its catalogue entry
fluidcraft geometry check cases/<name>/case.toml               # gates of a geometry program on the case's grid
fluidcraft compose gate cases/<name>/compose.toml              # level 2: the gates of a composition
fluidcraft operator gate <name>                                # level 3: the gate pipeline of an operator option
fluidcraft gate [--judge <commit>] [<candidate>]     # a change through the gates of its level on a judge commit
fluidcraft session                                   # the jobs and the run page; tools: fluidcraft call <tool>
```

The CUDA layer is built for sm_90 and tested on H200; elsewhere only the reference layer runs. Set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` before Python starts when the CUDA layer is used ([docs/install.md](docs/install.md)).
In scripts of your own, turn on float64 (`jax.config.update("jax_enable_x64", True)`) before creating arrays; the
bench entry points and the tests do it themselves.

## Levels of change and their skills

Every change belongs to one level. Each level has a contract (the paths it may touch, its tools, its gate and what
a pass means), written at the top of its skill; the allowed paths are the judge's table
`src/fluidcraft/harness/gates/levels.json`, and each level includes the gates of the levels below it.

0. [skills/fluidcraft-ask](skills/fluidcraft-ask/SKILL.md): read only. Start here: `fluidcraft advise`, read the
   three matches, their status and their misses, run the nearest case in quick mode and read its certificate.
1. [skills/fluidcraft-adapt-case](skills/fluidcraft-adapt-case/SKILL.md): a variant of a catalogue case as
   `cases/<name>/case.toml` (its declared knobs, boundary values) and optionally `cases/<name>/geometry.py` (a shape
   as a signed-distance program, checked with `fluidcraft geometry check`). A new knob is level 2 and keeps the old value as its default.
2. [skills/fluidcraft-compose-physics](skills/fluidcraft-compose-physics/SKILL.md): a composition on the 3D CUDA
   core (fixed, rigid, hinged, deforming or self-propelled bodies; temperature, conjugate heat transfer, buoyancy)
   with its manifest `cases/<name>/compose.toml`, gated by `fluidcraft compose gate` (recipe, lockstep against the
   reference twin, conservation, isolation, affected tests and catalogue cases).
3. [skills/fluidcraft-change-operator](skills/fluidcraft-change-operator/SKILL.md): a new option of a core
   operator slot (`fluidcraft operator slots`: `convection`, `immerse`, `closure`, `corrector`, `precond`).
   Freeze the criteria first (`fluidcraft operator init`), commit them alone, then write the reference layer and
   the CUDA layer and run `fluidcraft operator gate`.

`fluidcraft gate` runs a change (a commit, a branch, a patch or the working tree) through the gates of its level on
a checkout of a fixed judge commit; the level is the lowest one whose allowed paths hold every path the change
touches (`--scope <scope>` overrides it): the paths it touches, the hash of the protected files (gates,
thresholds, catalogue, reference data, existing tests), a static scan, and the level's gates with thresholds read
from the judge. Its certificate records the judge commit, the hashes, the nonce of the held-out checks and every
check. Do not edit protected files; a change that needs it is a different level or a decision for a person.

Before a change starts, `fluidcraft plan` (the tool `plan`) lists the stages its level needs with the expected time of each and the total; tell the user that time and the status page the tool names, and wait for long runs instead of starting others. A long stage is never a reason to stop or skip a run: only the user stops one. After writing or editing a case.toml or compose.toml, `fluidcraft preview` (the tool `preview`) draws the setup in seconds on the CPU (box, body, boundaries, grids, memory, estimate); show it to the user, adjust and preview again as they ask, and start no solver run before the user's explicit OK. Then the first look (`fluidcraft look`, the tool `look`: the coarsest grid for a short time, with frames and a film); report the dominant period and the suggested output interval and let the user confirm or change the output intervals; then stage by stage (`fluidcraft refine`, the tool `refine`: a finer grid from the last state for a few periods), each time the numbers, the difference to the previous stage and the next choices with cells, memory and time (plan's choices: refine, the certified ladder, long statistics, or stop), and the user picks. The finer grid, the run length and the output intervals are the user's choice: no threshold of the agent's own, no verdict that a result is good enough (an opinion only when marked as a suggestion). The user can act on the run page too (Edit form, stage buttons, Stop, notes): call `session_events` before every reply and at each stage end, and take those actions as the user's decisions.

The tools named here (`plan`, `preview`, `look`, `refine`, `design`, `run_design`, `session_events`, ...) are called
from the shell as `fluidcraft call <tool> key=value ...` while the user's `fluidcraft session` runs
(`fluidcraft call --list` prints them with their arguments; without a session a call runs in its own process and
waits for the jobs it starts; [docs/tools.md](docs/tools.md) describes each). Every tool is open; each change is
gated at the level of what it touches.

[docs/harness.md](docs/harness.md) describes the catalogue statuses, the ranking of `advise`, the checks of
`certify`, the envelope, the cost model and the gates of every level.

## Verification rules

- **Criteria before runs.** Write what will be measured and the thresholds before the run that is meant to show it.
- **Reference layer first.** A new operator goes into `src/fluidcraft/ref` first, as a named option whose default is
  the old behaviour, with its observed order measured on exact or manufactured solutions over at least three grids
  (`fluidcraft score taylor_green_abc.run` and the time-order cases; `taylor_couette_2d.run` when the wall is involved).
- **Lockstep on the device.** A CUDA path is compared with the reference layer step by step, fp64, pressure tolerance
  1e-10: about 1e-12 to 1e-10 relative for a change of arithmetic, bitwise identity for a change of data movement only,
  bitwise identity between two runs of the same path. Arithmetic lives in point functions shared by the kernels;
  kernels move data. No atomics, no fast-math.
- **Observed order, not formal order.** Report the order measured on three grids (refinement ratio at least 1.3), the
  Richardson value and the GCI. BDIM is first order at the wall, and with a fixed body the observed order in time is
  0.26 to 0.44; do not call a result second order without saying where.
- **Certify.** `fluidcraft certify <case> --quick` for every case the change touches (on an H200 for device paths);
  `--report <file>` for full runs. A passing certificate says the run is healthy by its checks; validation is the
  catalogue entry with its sources.
- **Never edit expected values to pass.** Do not change a test's expected value, a threshold, a reference number in a
  case or in `catalogue.json`, or a recorded result to make a check pass. If a number moves, find the cause and report
  it.
- **Existing results stay.** With a new option off, every case gives the same numbers as before (bitwise on device
  paths), and the full suite keeps its pass and skip counts apart from the tests you add.
- **State numbers with their scope.** Grid, hardware, solver path, settings, and the misses in the same sentence.
  Accuracy is judged only against at least two independent sources; single-source comparisons and swimming speeds are
  reported, not judged. Speed is stated for unsteady flows and moving boundaries, with both sides' settings and the
  median of three launches.

## Where to look

- [README.md](README.md): what FluidCraft is, the algorithm in brief, speed with its scope.
- [docs/validation.md](docs/validation.md): the validation record, each miss beside its number.
- [docs/harness.md](docs/harness.md) and [docs/tools.md](docs/tools.md): the harness, its levels and gates, the agent
  tools.
- [docs/cores.md](docs/cores.md), [docs/envs.md](docs/envs.md), [docs/differentiability.md](docs/differentiability.md):
  the solver cores, batched environments and whole-step derivatives.
- [docs/install.md](docs/install.md): the CUDA build, the extension modules and their CMake options.
- [examples/showcases/README.md](examples/showcases/README.md): the launchers of the three showcases.
