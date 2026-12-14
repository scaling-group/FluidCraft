# The agent harness: catalogue, advise, certify

FluidCraft ships a small harness for people and agents who set up flow problems: a catalogue of validated cases,
a command that points a new problem at the nearest of them (`fluidcraft advise`), and a command that runs a case
and returns a certificate of checks (`fluidcraft certify`). `fluidcraft info <case>` prints a catalogue entry
with the case's own documentation and its knobs; a variant of a case is written as a `case.toml` (`--spec`), and
`fluidcraft envelope` and `fluidcraft cost` place a variant against its catalogue entry and price it.
`fluidcraft gate` runs a change through the gates of its level on a fixed judge commit. Four skills for agents, one
per level (0 read only, 1 a case variant, 2 a composition, 3 an operator), are in `skills/`; agents call the
same tools from the shell with `fluidcraft call <tool>` (beside `fluidcraft session`; [tools.md](tools.md)).

## The catalogue (`src/fluidcraft/harness/catalogue.json`)

A case is in the catalogue when it has a result on record: the quantity, the reference value with its source
(cited by paper, or "analytic", "exact", "our OpenFOAM run"), our value, the error, the grids, the convection
scheme and wall treatment, the recorded cost (all on one H200; derived numbers are marked "arithmetic"), and the
recorded misses, stated with the numbers. Each entry has one status:

| Status | Meaning |
|---|---|
| `code-verification` | compared with an exact or analytic solution |
| `validated` | compared with at least two independent sources (our own OpenFOAM run counts as one); quantities outside the sources' range are listed as misses with their distance |
| `report-only` | one source, one comparison party, or a swimming speed: reported, not judged |
| `showcase` | a demonstration whose checks are verification (exact heat input, energy balance, volume conservation) and grid-to-grid differences, with no external reference: reported, not judged |

Speed is stated only for unsteady flows, with its scope (hardware, solver path, settings). Steady cases carry a
cost, never a speed-up.

## `fluidcraft advise`

Input: a short description (`fluidcraft advise "3D sphere at Re 300, wake shedding"`) or a JSON spec
(`--spec spec.json` with `geometry`, `dim`, `Re`, `Ra`, `Pr`, `body` (none, fixed, prescribed, free, hinged,
deforming, self-propelled), `heat` (none, forced, conjugate, buoyancy), `steady`, `target_error`, `cells`,
`steps`, and for the step count of version 2 `T` (convective time units), `cells_per_length`, `cfl`, `ratio`).

First, the validation case (`validation_case`): a validated or code-verification case of the catalogue with the
same main physics (flow family, 2D or 3D when given, where an entry with `physics.dim` "generic" runs both, heat transfer, fixed or moving body; the shape may differ)
whose recorded Re, Ra and Pr are each within a factor of 3 of the problem's. A new case run with its settings is
taken to be as accurate as it, so the user need not validate again; when the case has recorded grids
(`anchors.json`) they give the recommended resolution and the accuracy and time of each grid (`design`). When no case qualifies, the answer says so and names
the nearest case with what keeps it out; a published case of the same physics and range, or a comparison with a
classic solver (OpenFOAM, Fluent), would then give the basis.

Then, for the three nearest catalogue cases:

- why each was chosen and how it differs. The ranking adds fixed weights: same geometry 3 (same family 1.5),
  same dimension 1, same body motion 2 (same moving/fixed class 1), same heat transfer 2 (heat on one side only
  -2), Reynolds number inside the recorded range 1.5 (otherwise -0.5 per decade outside), a judged entry 0.5;
- a grid: the coarsest recorded grid whose recorded error is within the target (1% by default), or the finest
  recorded grid with "target not reached";
- a cost quote: with `cells` and `steps`, the recorded nanoseconds per cell-step of the nearest recorded run times
  cells times steps, labelled as an estimate (and memory where a per-cell figure is recorded); otherwise the
  recorded runs as they are. The CUDA layer is built for sm_90 and tested on H200; on other hardware only the JAX
  reference layer runs (see `fluidcraft cost calibrate` below for a timing measured there);
- a quote of version 2 (`cost_v2`, see "Cost" below): steps from the time-step limits, a cost per cell-step fitted
  per solver path, and the price of the quick run (where on record); with `cells` and a step count (`steps`, or
  `T` with `cells_per_length`) in the spec also the prices of the finest grid and a three-grid ladder;
- plain notes: a steady laminar problem with fixed geometry is likely cheaper on a body-fitted steady solver;
  compressible flow with shocks needs a different solver; above
  Re 1e4 there is no recorded run and no turbulence model; quantities at the wall are first order (BDIM).

## `fluidcraft certify <case> [--quick] [--spec case.toml] [--report <file>] [--report-out <file>]`

Runs the case (its quick mode with `--quick`, or with `quick = true` in the case.toml) through the same registry
as `fluidcraft score`, or reads a stored report with `--report`, and prints a certificate of version 2
(`fluidcraft-certificate/2`); `--report-out` also keeps the case's report, the results the certificate checks. Before anything runs, the case's knobs are resolved (below); when the case.toml
does not validate, or a `FLUIDCRAFT_*` environment variable is set that the case does not declare, the case is
not run and the certificate fails. Exit codes: 0 pass, 1 fail, 3 unavailable, 4 incomplete.

A certificate records:

- `subject`: the case, the core, every knob value it ran with (`spec`), where each came from (case.toml, an
  environment variable or the default), the `FLUIDCRAFT_*` environment of the run, the SHA-256 of the defining
  values (`spec_sha256`: two certificates with the same hash ran the same variant), the regime numbers the knobs
  give (for example Re and KC), the convection scheme and the grid knob;
- `anchor`: the catalogue entry the case belongs to, its status and the SHA-256 of the catalogue. The status is
  the entry's, not the run's;
- `trust`: the distance vector of the run from the entry's envelope, its class (inside, adjacent, outside), the
  claim that class allows and the evidence levels that passed;
- `provenance`: the commit, whether the checkout had uncommitted changes, the SHA-256 of those changes and the
  files they touch (outside a git checkout: the package version);
- `hardware` (backend, device, JAX, float64, Python, a machine identity: the host name hashed with a random salt
  kept in `~/.fluidcraft/host_salt`) and `run` (mode, seconds, SHA-256 of the report);
- `checks`: each with its value, threshold, the source of the threshold, its gate and its evidence level;
- `summary` (pass, fail, n/a, required checks missing), `verdict`, `says`, `does_not_say`, and `id`, the
  SHA-256 of all of the above. `--report` on a stored certificate recomputes the id: an edited certificate fails.

Evidence levels: E0 self-reported (the case's own checks), E1 health, E2 consistency (device against the
reference layer, batched against single runs), E3 verification (order of accuracy, conservation, divergence),
E4 coverage (inside the envelope of a catalogue entry), E5 validation (catalogue admission with sources and a
human sign-off; no command produces it).

| Check | Level | Passes when |
|---|---|---|
| `spec.schema` | E1 | every knob set is declared by the case, and every value parses and is one of its choices |
| `env.declared` | E1 | no `FLUIDCRAFT_*` variable is set that neither the case's knobs nor the process-wide list (`FLUIDCRAFT_FIELDS_DIR`, the CMake options `FLUIDCRAFT_WITH_*`) declare |
| `ran` | E1 | the case returned a report |
| `finite` | E1 | every final state and every listed result is finite; when no state was observed (cases on the CUDA layer keep no JAX state), or when only the case's own flags say finite, every number of the report is read and must be finite; a report with nothing numeric fails |
| `errors` | E1 | no error message written into the report by the case (other than a missing CUDA layer) |
| `conservation`, `divergence`, `injected_heat` (per case) | E3 | a number read from the report is within the catalogue's threshold: post-projection divergence below 1e-6 (3D channel cases); heat injected into the micropillar case within 1e-12 (relative) of the exact input (recorded 1.3e-14), and its time-mean outlet temperature rise within 0.5% of the energy balance (recorded 0.024% to 0.11%; only after the time means, so `n/a` in a quick run, which stops during the spin-up) |
| `quick_reference` (per case) | E3 | a number of the quick run is within a reference that holds on the quick grid: for the Taylor-Green case the observed order in space within 2.0 +/- 0.1 and in time within 1.8 to 2.2 |
| `envelope` | E4 | the run is inside its catalogue entry's envelope (otherwise `n/a`, with the reasons) |
| `case_checks` | E0 | every other check the case writes is true (in quick mode the kept checks of stability, determinism, round-off exactness, conservation and divergence) |
| `observed` | E1 | at least one check could be read |
| `device` | E1 | the report does not say that the CUDA extension is not built or that there is no CUDA device |

Required checks: `ran`, `finite`, `errors`, `spec.schema`, `env.declared`, every per-case check of the catalogue
(in a quick run those whose absence the catalogue explains are not required) and, in a quick run, every
`quick_reference`. The verdict is `fail` when a check of level E1 to E4 fails or the case reports a failure of its
own; `unavailable` when the case could not start here (its CUDA extension is not built, or there is no CUDA
device) and no check that saw a number failed, or when the case is run by its own module command (then certify its
report with `--report`); `incomplete` when a required check is missing or `n/a`, or when more result checks are
`n/a` than pass; `pass` otherwise. A check of level E0 never makes a certificate pass. A CUDA runtime error (out
of memory, an illegal address, a failed launch) is a failure. A passing certificate says that the run is healthy
by these checks, with the claim of its envelope class; it never says "validated": validation is the catalogue
entry with its sources.

A catalogue case is certified with the settings its validation recorded wherever the user sets nothing else: the
convection scheme of the entry's results (through the case's scheme knob, or as the default scheme of the run when
the case has none) and the numerical knobs the catalogue records with a single value (for B3 the wall shift).
Each such value appears in `subject.spec` with the source `catalogue anchor` and enters the hash. A scheme given
with `--convection`, in the case.toml or by a knob's environment variable is the user's and is measured as it is:
QUICK on a case whose results used the central scheme stays outside. A quick run that leaves the case's quick-mode
values (its quick grid, its short run) as they are is the anchor's own quick mode; it can be inside, and it is
still a health check with no coverage evidence.

`--report` reads a stored report: the knob values are the ones `fluidcraft score` wrote into it (`knobs`); a
report without them gets `spec.schema` `n/a` and the verdict `incomplete`. A stored certificate given to
`--report` is read under the rules of its version: version 1 certificates (`fluidcraft-certificate/1`) are shown
with `schema: 1` and their own verdict, with the note that they do not record the parameters a case ran with.
The recorded demonstration ([demo/README.md](demo/README.md)) was made with version 1, before the knobs existed.

## Knobs and `case.toml`

A bench case declares its knobs beside `CASES` (`fluidcraft.harness.knobs.Knob`): name, kind, default (and the
quick-mode default), choices, the environment variable that sets it, its role (physics, numerics, resolution,
run budget, output folder), the values the catalogue has results for and, where it applies, the regime numbers a
value gives. `fluidcraft info <case>` lists them. Declared today: `taylor_green_abc.run` (grids, viscosities, time spans,
CFL, scheme), `oscillating_cylinder_2d.run` (the (Re, KC) case, `FLUIDCRAFT_OSCILLATING_CYLINDER_CASE`; D/h; domain; periods; boundary; BDIM variant; wall
shift; band; tolerance; scheme), `schaefer_turek_2d.run` (grid levels, `FLUIDCRAFT_SCHAEFER_TUREK_2D_LEVELS`), `chip_micropillars_3d.run` (grids, rows, flow rate;
the `FLUIDCRAFT_MICROPILLARS_*` variables), `eel_3d.run` (the swims, `FLUIDCRAFT_EEL_3D_RUNS`; checkpoints, budget, frames),
`turek_hron_cfd_2d.run` (grid levels), `cube_natural_convection_3d.run` (the `Ra:n` runs, end time, budget, start states), `coldplate_hotspot_3d.run` (grids, Re, budget,
start state), `eel_2d.run` (the swims, budget; the checkpoint folders are read from their variables only),
`sphere_3d.run` (Re, the reference length, the box, cells per length, the BDIM variants), `cylinder_re100_2d.run`
(Re, the box, D/h, the grid and length of the first look), `cylinder_re3900_3d.run` (Re, spanwise cells, scheme, span, end time,
set-up device), `naca0012_2d.run` (Re, grid, trailing edge, scheme, wall shift, tolerance, end time),
`lid_driven_cavity_2d.run` (Re, grid, scheme, end time), `cavity_natural_convection_2d.run` (Ra, Pr, domain or
immersed walls, grid, scheme, end time) and `heated_cylinder_2d.run` (Re, Pr, wall condition, D/h, the box, wall
shift, scheme, time span): 17 of the catalogue's 25 entries. Every catalogue case that reads an environment
variable declares it.

`sphere_3d.run` (`sphere-re100-3d`, `sphere-re300-3d`) runs at `re` (default 100; recorded 100 and 300; below 200 the run
is steady and lasts 25 time units, from 200 on it lasts 110) in a box `lateral` x `lateral` x `length` (6, 16)
with the body `upstream` (4) behind the inflow, on the grids `d` (16, 24, 32; quick 8; 16 is the coarsest judged)
and with the BDIM variants `walls` (`standard`, `shift`). All lengths are in the unit `reference_length` names:

- `"case"` (default): the case's diameter, 1. A `[geometry]` body of another `LENGTH` (a sphere of diameter 1.15)
  runs in the case's box and grids at `re` on the case's diameter, so its Reynolds number on its own length is
  `re` times the ratio of the lengths (115).
- `"body"`: the `LENGTH` of the `[geometry]` program's body. Re, the box, the grid spacing, the time and the
  coefficients are in that unit: the run is the case scaled with the body. "The same Re for a sphere 15% larger"
  is `reference_length = "body"` with `diameter = 1.15`.

For a body whose `LENGTH` differs from the case's, the report adds `reference_length` (both lengths, their
ratio, Re on each) and, beside every drag coefficient on the reference area, `c_d_body_area` (`c_d_mean_body_area`
for a periodic run): the force over the reference area scaled by the squared ratio of the lengths, that is the
coefficient divided by that squared ratio on the case's length and the coefficient itself on the body's length.

```toml
[case]
anchor = "sphere-re100-3d"
level = 1

[knobs]
reference_length = "body"

[geometry]
program = "sphere3d"
params = { diameter = 1.15 }
```
A case with knobs runs as `run(quick=False, spec=None)`; without a spec it reads its environment variables and
defaults exactly as before.

A variant is written as a `case.toml`:

```toml
[case]
anchor = "oscillating-cylinder-2d"   # catalogue id
level = 1                         # 0 read-only, 1 parameters and shapes, 2 composition, 3 operators

[knobs]                           # only knobs the case declares
case = "re35kc1"
d = [16]

[run]
quick = true
```

`fluidcraft case new <anchor> <file>` writes one with every knob of the anchor's case commented out at its
default. `[case]` may also name `bench` (must be the anchor's bench case) and `core`; `[geometry]` (`program`, `params`,
`differentiable`) is passed to cases that take a shape program. `fluidcraft score --spec case.toml` and
`fluidcraft certify --spec case.toml` run it; a value set both in the case.toml and, differently, by its
environment variable is refused. `fluidcraft score` writes the resolved values, their sources and their hash into
the report (`knobs`).

## `fluidcraft preview <case id | case.toml | compose.toml> [--out DIR]`

The setup before anything is computed, in seconds on the CPU (no solver, no GPU, no CUDA layer): `setup.json` (the
box, the body's bounding box, centre and reference length, the grid of every ladder level with its cells per
length and cell count, every face's boundary type, Re and the other knobs, the GPU memory each grid needs on this
machine, the plan's estimate per stage and in total), three slices through the body's centre
(`slice_xy.png`, `slice_xz.png`, `slice_yz.png`: the box and its size, the body filled grey, inflow arrows, the
faces' types, the coarse grid as light lines; for a composition also the heated, cooled and insulated walls and
gravity) and `body_points.json` (the body's surface, for the run page's 3D view). The body comes from the case's
geometry program (a library shape or the case's own `geometry.py`, through `sdf(points, p)`) placed by its anchor
and knobs, a composition's from its setup.

## `fluidcraft plan [--scope <scope>] [--spec case.toml | --compose compose.toml | --operator <name>] [--probe]`

The scopes are, from level 0 to level 3, `catalogue`, `spec`, `compose` and `operator`; without `--scope` the plan
takes it from what the change brings (`--operator`, `--compose`, `--spec`, or none for `catalogue`). The stages a
change of level N needs, in order, with the expected wall time of each and the total; nothing runs unless `--probe`
is given. Level 1: geometry check, quick certificate, full certificate on the grid ladder, gate;
level 2: compose check, compose gate with `--regress`, gate; level 3: operator gate, the full test suite with the
option off (`option.off`, run by the operator gate with `--run-suite`), gate. Each stage has `estimate_s`,
`range_s` and a basis:

| Basis | From |
|---|---|
| measured N runs here | the stage history of this machine (`stage_history.jsonl` in the session's job folders, one line per finished job; `--history <folder>`) |
| recorded N runs on H200 | `src/fluidcraft/harness/stage_timings.json`: the stages measured on one H200 in the agent trial and the acceptance runs, runs that shared the GPU left out |
| full suite of a fresh tree | the full suite of a freshly installed tree (no JAX compilation cache yet) measured on one H200: 6.3 h; the development repository's suite runs with a warm cache took about half that and are kept apart (`warm_cache_seconds`) |
| cost model | for a case that lists its simulations (`PLAN` in its bench module: B22), the cells and steps of every simulation from the case.toml's knobs, priced with nanoseconds per cell-step and start-up interpolated from recorded H200 runs |
| coarse probe | the cost model rescaled by a quick run here (`--probe`; the tool's `probe`) |

A range from recorded runs spans 0.85 times the fastest to 1.25 times the slowest (0.7 to 1.5 times a single
run); a cost-model range spans 0.85 to 1.35 times the estimate (a run that shares the GPU with another job took up
to 1.3 times as long). The full suite is priced as one GPU's seconds (the recorded single-GPU runs, or this
machine's runs with their shards' GPUs counted) over the number of GPUs present (`--gpus`, default every GPU the
process sees), with 15% for uneven shards; its runs here enter the history with every shard's seconds. On another
GPU model the recorded H200 numbers are only a start: `--probe` rescales the cost model by a quick run, and the
stage history replaces the table as soon as this machine has finished runs. The total adds the stages one after
another, with the agent's own work as one more line.
For the agent trial's final tasks the totals were 34 to 62 min for level 1 (the agent took 36.7), 68 to 134 min for
level 2 (86.3) and 30 to 64 min for level 3 (45.4).

## Envelope and distance (`fluidcraft envelope <case> [--spec case.toml] [--quick]`)

Every catalogue entry has an `envelope` generated from its records and its case's knobs
(`python -m fluidcraft.harness.envelope --write`; nothing is rerun): the regime its results cover (from the
recorded knob values where the case declares them, otherwise the entry's regime), the recorded values of the other
knobs, the geometry class, the solver path, the convection schemes and wall treatments of its results, and its
grid knob with the coarsest judged value. A run is placed against it by a distance vector, one entry per axis:

| Axis | Distance |
|---|---|
| regime | per number, decades outside the recorded range, `abs(log10(x / nearest end))`, 0 inside; unknown when the entry records no range for that number; the numbers are taken at the body's length (below) |
| knobs | the knobs whose value is not among the recorded values (a knob without a recorded list counts its full-run default as recorded) |
| geometry | for the anchor's own library program named by its library name (for example `program = "sphere3d"`) with changed parameters, the relative change of every parameter against the anchor's values: a number against the anchor's value, each coordinate of a point against the shape's reference length; any other program is named as a different program, including a byte-identical copy made with `geometry show --copy-to` (it is not in the library) |
| composition | a different core, added modules |
| operators | a convection scheme the entry's results did not use |
| resolution | the grid knob against the judged grids: inside the ladder, below the judged grids, above the recorded grids |

Classes: `inside` (every axis zero, resolution not below the judged grids): "inside the recorded envelope of
<entry>"; `adjacent` (composition, operators and knobs as recorded, resolution not below the judged grids, and
either only regime numbers differ, each by at most 0.3 decades, or only shape parameters, each by at most 10%):
"adjacent to a validated case, verification checks only, not validated"; `outside` otherwise: "new result,
verification checks only, not validated". Trust does not cross cores.

Effective regime. A knob whose regime numbers are built on the body's length declares how they scale with it
(`scales_with_length`, a power per number, or a function of the resolved values giving them: B22's `re` scales
with power 1 when `reference_length = "case"` and not at all on the body's length; a Keulegan-Carpenter number on
the diameter would scale with power -1). When a `[geometry]` program's `LENGTH` differs from that of the
anchor's own program at the case's frame by the ratio `r`, the regime axis measures `x r^power` and the distance
lists these numbers under `regime_from_length` (the knob's value, the effective value, the power, the ratio, and
`value_decades`, how far the knob's own value lies outside the recorded range). A number that moved only with the
body's length (`value_decades` 0) is the same change as the shape's: the run stays `adjacent` when
the shape changes by at most 10% and that number by at most 0.3 decades. The sphere of diameter 1.1 on B22 is
`adjacent` (Re 110, 0.041 decades; diameter 10%); diameter 1.15 is `outside` on either reference length (Re 115
or 100; diameter 15%). Where several catalogue entries share a bench case (`sphere-re100-3d` at Re 100,
`sphere-re300-3d` at Re 300), each entry's regime keeps the recorded knob values inside its own recorded regime. `fluidcraft envelope` prints the resolved
values, the distance vector and the class without running anything.

## Cost (`fluidcraft cost quote|calibrate`, and in `advise`)

Every `advise` match and `fluidcraft cost quote <catalogue id> [--cells N] [--steps N | --T t --cells-per-length n
--Re r] [--ratio r] [--cfl c]` carry a quote of version 2:

- steps from the time-step limits, `dt = min(CFL h / U, sigma h^2 / nu)` in units of the reference length and
  velocity, `sigma = 1 / (2 d)` (explicit viscosity; 0.25 in 2D, 1/6 in 3D), CFL 0.25 by default; the quote says
  which limit decides;
- nanoseconds per cell-step per solver path from the catalogue's recorded runs on one H200: a path with runs at
  two or more grid sizes is fitted as `c(N) = a + b / N` (`b` is the fixed cost of a step, which dominates small
  grids); a path with one run uses it and says "single point: extrapolated, error unknown"; every price carries
  the range of the recorded values of its path;
- prices on one H200: the quick run (recorded seconds, where on record), the finest grid, and a three-grid ladder
  with refinement ratio 1.5, each grid priced with its own cells and steps (in 3D with the convective limit the
  ladder costs about 1.22 times the finest grid at a constant cost per cell-step).

`fluidcraft cost calibrate` times the reference layer's periodic step (central scheme, 128^3 cells, 20 steps,
median of three) on this machine and keeps it in `~/.fluidcraft/calibration.json`, labelled "measured here".
With the same measurement on record for one H200 (`calibration_h200.json` beside the catalogue), `advise` scales
the quotes of the reference-layer paths to this machine. The CUDA layer is built for sm_90 and tested on H200:
its paths are quoted for H200 only.

## Hardware tiers

The harness picks the tier of the machine it runs on (`fluidcraft.harness.tier.detect`):

| Tier | Machine | What runs |
|---|---|---|
| A | an NVIDIA GPU of compute capability 9.0 (H200 class) with the CUDA layer | everything, on the fast path |
| B | another NVIDIA GPU with the CUDA layer (its portable build), measured on the GPUs the installation guide lists | everything, slower |
| C | no NVIDIA GPU on the machine | the JAX reference layer, on the CPU |

The tier comes from the machine (`nvidia-smi`, the driver's device nodes, JAX), so `JAX_PLATFORMS=cpu` on an
H200 is still tier A. On tiers A and B the device lockstep is required as before; a GPU machine whose CUDA layer is
missing or broken gets ordinary `n/a` rows and an `incomplete` verdict. On tier C, as the judge process itself
finds it, the stages only the CUDA layer can run
(`compose.recipe`, `compose.lockstep`, `compose.repeat`, `cuda.lockstep`, the device repeat of `cuda.determinism`)
are `n/a` with the reason "no CUDA device layer on this machine", the conservation checks of a composition run on
its reference twin, and a gate whose every other required check passes gives the verdict `pass (reference layer)`
(exit code 0). Its certificate names what did not run (`device_lockstep`: `run` false, the checks, and where they
run: a machine with the CUDA layer or the project's CI before the change merges). Certificates and gate reports
record the tier, the device and the backend in their hardware block; `FLUIDCRAFT_TIER=C` shows what a machine
without a GPU would get, is recorded (`forced`), and never makes a GPU machine's gate pass. `compose check` on tier
C reads the manifest only and stays `incomplete`. `fluidcraft plan` scales the H200 record by this machine's calibration on tiers
B and C (`fluidcraft cost calibrate`; its own measured runs come first), says so when there is none, and names the
GPU memory a stage needs where the build can estimate it; it never refuses a stage.

## `fluidcraft gate [--scope <scope>] [--judge <rev>] [<candidate>]`

Runs a change through the gates of a harness level on a checkout of a fixed judge commit, so that the code,
the thresholds and the reference data that judge the change are never the change's own. The gate infers the level
from the paths the change touches; `--scope catalogue|spec|compose|operator` (levels 0 to 3) sets it. The levels:

| Level | The candidate may | Allowed paths (`src/fluidcraft/harness/gates/levels.json`) |
|---|---|---|
| 0 | change nothing | none |
| 1 | set parameters, boundaries and shapes of a case | add or edit `cases/<name>/case.toml` and `cases/<name>/geometry.py` |
| 2 | compose existing modules | level 1, plus `cases/<name>/compose.toml`; new bench modules, new tests (`tests/suite/test_*.py`) and new CUDA sources; an existing bench module may only gain a `KNOBS` table; `CMakeLists.txt` files |
| 3 | add a core operator as a new option | level 2, plus `cases/<name>/criteria.*` (new files), the reference layer, the fast and kernel layers, the core contract and the CUDA sources; the slot table may only gain entries |

Steps:

1. The judge commit (default `main`) is checked out in a temporary worktree, and the rest of the command runs in a
   fresh Python interpreter whose `fluidcraft` package is that checkout.
2. The candidate becomes one patch: a commit or branch (its diff from the merge base with the judge), a patch
   file, or, without the argument, the working tree (committed, uncommitted and untracked files). Every path is
   checked against the level. A change fails here, before anything is applied or run, when it modifies a
   protected path (the harness package with its gates, thresholds and catalogue; the geometry library; reference
   data; the existing tests; the shape examples), adds a path that no level allows (test and import hooks such as
   `conftest.py` or `*.pth`, packaging files, hidden files, compiled code), deletes a file, adds a symbolic link,
   an executable or binary file, or a path that a case-insensitive file system would map elsewhere.
3. The patch is applied to the judge tree in git (no file on disk changes yet). The protected files must hash the
   same as the judge's (`judge.tree`), and the static scan must be clean:
   - `scan.env`: every `FLUIDCRAFT_*` name the candidate adds is in the judge tree or declared by a knob in a
     `KNOBS` table; a name assembled at run time fails;
   - `scan.python`: a geometry program imports only JAX, NumPy, `math`, `functools`, `typing`, `dataclasses`,
     `fluidcraft.ref` and `fluidcraft.geometry`, and opens no file; level-2 and level-3 code imports no network,
     process or dynamic-loading module and no other framework, reads no environment variable, imports nothing of
     the harness except the knob class, assigns into no imported module and uses no JAX host callback (for an
     existing file only what the candidate adds counts);
   - `scan.cuda` (levels 2 and 3): no atomics, no fast-math flag or intrinsic, no GPU architecture other than
     sm_90, no call from C++ into a Python framework;
   - `scan.defaults` (level 3): an existing convection scheme keeps its definition and the default scheme stays.
4. Only then is the checkout moved to the patched tree and the level's gates run (each level includes the gates
   of the levels below it). Thresholds come from the judge's tables in `src/fluidcraft/harness/gates/`. Candidate
   code runs in child interpreters, as child processes with the caller's permissions; the verdict is computed in
   the judge's process.

Held-out checks: the gate draws a nonce (or takes `--seed`), records it in the certificate, and derives from it
every random input of the gates: the seeds of the operator gates' held-out order, triad, lockstep and determinism
checks, the sample points of the geometry checks, and the random smooth starting states of the composition
lockstep (`fluidcraft.harness.heldout.smooth_field`). `--heldout <folder>` adds a fixed
regression set kept outside the repository (`regression.json`: code and recorded values); the certificate shows
each entry's name and relative difference, not its values.

The certificate (`fluidcraft-certificate/2`, one JSON object on standard output) records `judge_commit`,
`judge_tree_sha256` (SHA-256 over the protected files' paths, modes and contents), `gates_sha256` (the judge's
tables), `candidate_diff_sha256` (the patch), `files_touched`, the nonce and every derived seed, and each check
with its value, threshold, the table it came from and whether it is held out. The verdict is `fail` when any check
fails, `incomplete` when a gate that the level requires did not run (not built yet, or its result could not be
read), and `pass` otherwise. A held-out failure while every public check passes is listed under `signoff_needed`.
Exit codes: 0 pass, 1 fail, 4 incomplete, 2 a usage or git error. Options: `--repo`, `--seed`, `--heldout`,
`--out <file>`, `--keep` (keep the temporary checkout), `--timeout` (seconds per gate subprocess).

A gate is a function registered in a module of `fluidcraft.harness.gates`; the pipeline imports every module of
that package:

```python
from fluidcraft.harness.gates import check, register

@register("compose.lockstep", evidence="E2", owner="compose")
def lockstep(ctx):
    limit = ctx.threshold("compose.lockstep")       # from the judge's tables only
    proc = ctx.python("...")                        # candidate code in a child interpreter rooted at ctx.root
    ...
    return check("compose.lockstep", worst, limit, "pass" if worst <= limit else "fail")
```

`ctx` also gives `level`, `root` (the patched checkout), `judge_commit`, `files` (each changed file with its
judge and candidate bytes), `touched(glob)`, `nonce`, `seed(label)` and `rng(label)` (recorded draws). Which
gates a level runs and requires is data: `levels.json` lists them with `required` and `when` (a glob or a list of
globs: the gate applies only when the candidate touches a matching file), and every other JSON file of the
package may add gates and thresholds. A gate that raises becomes a failed check.

## Geometry programs (`fluidcraft geometry`)

A body is a small Python program, `geometry.py`, that a case spec names in its `[geometry]` table:

```toml
[case]
bench = "naca0012_2d.run"

[geometry]
program = "geometry.py"            # or a library name: cylinder, sphere, naca4, egg_pillars
params = { thickness = 0.15, alpha_deg = 4.0 }
differentiable = []                # parameters handed to gradients (declared DIFFERENTIABLE by the program)
```

The program declares `DIM`, its parameters (`PARAMS = {"name": Param(default, kind, min=, max=, doc=)}`, kinds
float, int, point, choice, bool) and `DIFFERENTIABLE`, and defines `sdf(points, p) -> (distance, normal)` (distance
positive in the fluid, unit normal into the fluid) and `velocity(points, t, p)` (the surface velocity; zeros for
a body at rest). Optional: `LENGTH` (the parameter that is the reference length), `BOX(p)` (a box holding the
body), `VOLUME(p)` (the exact volume, area in 2D), `HOST = True` for a NumPy-only program. A traceable program writes
its arithmetic with `xp = namespace(points)` (from `fluidcraft.geometry`): NumPy for the host measurement of a
case, `jax.numpy` under `jax.jit` and `jax.grad`. The shape does not depend on time; a body that moves through the
box or changes its shape is a composition (level 2).

A case puts the body where its own body was: the parameters the program shares with the case's library program
(`centre` and `diameter` of B22's sphere; chord, angle of attack and pivot of XC2's section) default to the case's
values, and the spec's `params` override them. `sphere_3d.run` (`sphere-re100-3d`, `sphere-re300-3d`), `naca0012_2d.run`
(`naca0012-2d`) and `schaefer_turek_2d.run` (`schaefer-turek-2d`) read the table; the body is measured once with its surface velocity
at t = 0, and the force coefficients keep the case's reference area, chord or diameter (B2's pressure-difference
probes stay at the cylinder's front and rear points; B22 adds the drag coefficient on the body's own area and can
run on the body's own length, see "Knobs and `case.toml`"). `oscillating_cylinder_2d.run` (`oscillating-cylinder-2d`) reads it too: the case
moves the body by the program's `centre`, so the program needs that parameter, the table cannot set it, the
program must be traceable, and the body's velocity is the case's motion. Without a `[geometry]` table these cases
run as recorded.

| Command | What it does |
|---|---|
| `fluidcraft geometry show` | the shapes library and the cases a program can enter |
| `fluidcraft geometry show <name> [--case <case>] [--copy-to cases/<name>/geometry.py]` | a program's parameters and declarations; where a case puts it; a copy to start a new shape from |
| `fluidcraft geometry check <case.toml or case> [--quick] [--grid <name>] [--nonce <hex>]` | the geometry gates on the case's grid (default: its coarsest recorded grid), one JSON object; exit 1 when a gate fails |

`fluidcraft gate --scope spec` runs these gates on every touched `case.toml` with a `[geometry]` table, whether it
names its own `geometry.py` or a library shape with changed `params` (for example `program = "sphere3d"`,
`params = { diameter = 1.1 }`), and on the `case.toml` next to a touched `geometry.py`. For a `case.toml` without
a `[geometry]` table the geometry rows say that they do not apply.

The gates (thresholds in `src/fluidcraft/harness/gates/geometry.json`; `h` is the case's spacing at the body,
`eps` the BDIM half band; sample points are random, seeded by the nonce):

| Gate | Pass when |
|---|---|
| `geom.trace` | `jax.jit(sdf)` equals the NumPy evaluation to 1e-12 and `jax.grad` gives finite derivatives for the differentiable parameters (`n/a` for a host program) |
| `geom.eikonal` | `| |grad d| - 1 | <= 0.05` in the band `|d| < 2 eps` away from kinks (medial axis, joins), and kinks are at most 5% of the band |
| `geom.normal` | the returned normal is within 5 degrees of `grad d / |grad d|`, of unit length, and distance, normal and velocity are finite |
| `geom.thickness` | at most 1% of the surface is thinner than 3 cells (local thickness from the inward normal), or no more than the case's own body plus 1% |
| `geom.clearance` | every side of the box is at least 0.85 of the case's own clearance away, in body lengths (a body 10% larger than the case's passes) |
| `geom.closed` | no solid on a side of the box where the case has none, a non-empty inside, a step of `-d n` lands on the surface (0.1 cell) and `d` grows along `n` everywhere sampled |
| `geom.volume` | the volume by a smoothed-step quadrature is within 1% of `VOLUME(p)` (`n/a` without one) |
| `default.bitwise` | the case run with no spec and with the spec of its defaults gives equal reports apart from wall clocks; the library program reproduces the case's own shape function bit for bit on the default grids |

The shapes library (`src/fluidcraft/geometry/shapes/`) holds the bodies of the cases as programs: `cylinder2d` (B2,
B3), `sphere3d` (B22), `naca4_2d` (XC2; a host program, the exact distance to the outline polyline) and `egg_pillars3d`
(H11; a host program, the distance transform of the pillar outlines on a 1 um lattice). Each reproduces its
case's original shape function bit for bit on every default grid of the case
(`python -m fluidcraft.geometry.bitwise <case> ... [--runs]`).

## L2: compositions (`fluidcraft compose check|gate <compose.toml>`)

A composition puts modules of the 3D CUDA core at points of its time step: the temperature with or without its
buoyancy force (`Heat3D`), rigid bodies (`Rigid3D`, at most 4 bodies and 8 unknowns), a deforming body
(`Deform3D`), a swimmer (`Swim3D`, always in the window that follows the lead swimmer, with damping zones on its
open sides), an immersed boundary (`MarkerIB2D`). One step is the fixed sequence of points
`pre-step | scalar 1 | flow 1 (pre-stage ... post-stage) | flow 2 (...) | scalar 2 | post-step`
(`cuda/step3d/include/fluidcraft/step3d/recipe.h`). A manifest `cases/<name>/compose.toml` states the core, the
modules and the points each one occupies, the setup function that builds the device composition and its twin in
the JAX reference layer, and the reference constructor the twin is built on:

```toml
[composition]
name = "cylinder-heat-buoyancy"
step = "step3d.Flow3D"
setup = "fluidcraft.cases.common.compositions_3d:cylinder_heat"
reference = "fluidcraft.ref.buoyancy.make_step"
params = { cells = 28 }

[[modules]]
cls = "heat3d.Heat3D"
args = { buoyancy = true, scheme = "limited" }
points = ["scalar *", "flow * pre-stage", "post-step"]     # "*" stands for any one word
```

The setup returns an object with `initial(rng)` (the start state, perturbed with the gate's random generator),
`device(state)` and `reference(state)` (twins that step one step at a time and return their fields and CG
iterations) and `context()` (the grid, the time step and the boundary conditions the conservation checks need).
`fluidcraft.cases.common.compositions_3d` holds two examples: a heated solid cylinder in a closed box with buoyancy
(`cases/compose-cylinder-heat`) and two hinged leaflets in a channel (`cases/compose-two-leaflets`).

`fluidcraft compose check` runs the manifest check and builds the device composition without stepping it (the
recipe's Collect mode); `fluidcraft compose gate` runs every gate. Both print `{composition, checks, verdict}`
(exit 0 for `pass`); `--evidence <file>` writes the per-step numbers. The thresholds and the table of modules (the
points each module records at, the points it must occupy, the points a coupling adds, its conservation checks,
the catalogue entries and tests it affects) are judge-side, in `src/fluidcraft/harness/gates/compose.json`.

| Gate | Passes when |
|---|---|
| `compose.manifest` | every class is known, every declared point is one the module records at, the required points are declared, a coupling switched on in `args` (`buoyancy`) has its points and its points are not declared without it, the body limits hold, a swimmer has its window |
| `compose.recipe` | the points at which each module records launches in the built device composition equal the declared points (a module that did not join the recipe shows here: `recipe()` alone does not report it), no undeclared module, the step order holds |
| `compose.lockstep` | 20 steps of the device composition against its reference twin in float64 (CG tolerance 1e-10) from a start state drawn with the gate's seed (recorded; a start that does not depend on the seed fails): velocity, temperature and body state within 1e-10 relative per step, the potential on the live cells whose largest face weight is at least 1e-6 (means removed) within 1e-8, the CG iterations equal |
| `compose.repeat` | a second device run from the same start ends bit for bit equal |
| `compose.invariants` | the conservation checks of the core and of every module, computed from the device fields of each step: divergence on the live cells (`max |D u| h / U`) at most 1e-6; heat balance of a closed box (every flow side a wall or slip side, every temperature side a given flux, no held cell) at most 1e-6 of the step's heat input; hinge angles within their stops |
| `compose.isolation` | against the judge commit (`--judge-commit <rev>`; without it the gate is `n/a`) only files were added outside the protected paths (the CUDA layer, the reference layer, the device classes, the harness, the tests) and no existing case module changed, so every composition without the new parts runs the same code |
| `regress.affected` | the tests of the core and of every module pass and the catalogue entries they affect certify `pass` in quick mode (with `--regress`; without it the gate is `n/a`) |

The verdict is `fail` when a gate fails and `incomplete` (exit 1) when a gate is `n/a` (no CUDA device, no
`--judge-commit`, or no `--regress`). A complete verdict needs the CUDA layer and both flags:

```bash
fluidcraft compose gate cases/<name>/compose.toml --judge-commit <rev> --regress
```

`<rev>` is the commit the composition started from (for example `main`); `compose.isolation` compares the working
tree with it, untracked files counted as added. A passing gate says that the device composition reproduces its
reference twin step by step, keeps the declared conserved quantities and leaves the existing compositions alone; a
new composition is not in the catalogue, so its results carry verification checks only until it enters the
catalogue with sources.

## Level 3: core operators (`fluidcraft operator`)

A level-3 change adds a named option to an operator slot of the time step. The slots, their reference-layer
parameters, registries, contracts, CUDA points, kernels, tests and affected catalogue entries are listed in
`src/fluidcraft/harness/operator_slots.json` (`fluidcraft operator slots`): `convection`, `immerse`, `closure`,
`corrector`, `precond`. An option never changes the numbers of an existing option or of the default.

1. **Criteria first.** `fluidcraft operator init <name> --slot <slot> --option <option>` writes
   `cases/<name>/criteria.json` (the slot's template: expected orders and windows, tolerances, device paths,
   regression cases, the baseline the suite must reproduce) and `criteria.md` (the reasons), and freezes them:
   their SHA-256 goes into `criteria.lock.json` and the files become read-only. With `--draft` the files are
   written for editing and `fluidcraft operator freeze <name>` freezes them. The freeze is complete when the
   three files are committed alone, before any code of the option. The lock file is written by
   `fluidcraft operator freeze` in your own repository and binds the criteria to your commit, so the example's
   lock (`cases/weno3`) is not shipped: freeze its criteria in your repository to gate the option there.

   Frozen criteria change only by a signed revision: edit the files, then
   `fluidcraft operator refreeze <name> --reason <text> --signer <role>`. The revision is added to the lock with
   the previous revision's hashes, the reason, the signer's role and the normative fields that changed, and the
   criteria folder is committed alone. Every field of `criteria.json` is normative except its explanatory texts
   (`description`, `why`, `what`, `source`, `baseline_source` and keys ending in `_why`); `criteria.md` holds the
   reasons. A revision that changes a normative field (an order, a window, a tolerance, a device path, a case, a
   run line, a baseline) is signed by the project owner (`--signer owner`); a revision whose normative fields are
   unchanged may be signed by the project lead (`--signer lead`). The signer is a role, never a person's name.
2. **Gates.** `fluidcraft operator gate <name>` runs the pipeline in this order, each check with its value,
   threshold, the source of the threshold and its verdict:

| Gate | What the judge measures | Threshold |
|---|---|---|
| `criteria.frozen` | the criteria files hash to their latest revision; the revisions form an unbroken chain, each signed by a role, a normative change by the project owner (recomputed from the committed files); the first freeze and every revision were committed alone and nothing touches the criteria after the latest revision | equal |
| `ref.order` | the operator's truncation error on smooth periodic fields (2D 16 to 256, 3D 16 to 64 cells per 2 pi, against the exact derivative by automatic differentiation), and the periodic step against the exact Taylor-Green (2D) and ABC (3D) solutions in space and by self-convergence in time, with the option passed explicitly; finest-pair orders | the criteria's windows; no window may start below 1.8 |
| `ref.order.heldout` | the operator's order on random manufactured fields drawn from the gate's nonce (random wave vectors, amplitudes, phases and means; a different number of cells on every axis) | the criteria's window: every draw's finest-pair order at or above its low end, the lowest draw at or below its high end (a steep random field can show a finest pair above the window on correct code) |
| `cuda.lockstep` | for each device path the criteria name: the device right-hand side and six steps against the reference (fp64 V-cycles, CG tolerance 1e-10), from a fixed and from a random initial state | the criteria's tolerances, at most 1e-12 (right-hand side) and 1e-10 (step); equal CG iterations |
| `ref.triad` | the reference operator's JVP against central differences and the dot-product test of its VJP, on a random field | at most 1e-5 and 1e-11 |
| `cuda.triad` | a new differentiable kernel (forward, tangent, adjoint as in `tests/suite/test_cuda_kernels.py`); does not apply when the option adds none | the kernel tests |
| `cuda.determinism` | the jitted step twice, and under `jax.vmap` against single runs; the device runs repeated | bit for bit |
| `option.off` | the full test suite with the option off, run here with `--run-suite` (sharded over the GPUs present, one child per GPU, balanced by the files' recorded times) or read from `--suite-run <run directory>`; the run must be of the same code (a hash of the files on disk in `src`, `cuda` and `tests`, committed or not); no failure; every test file of the judge (collected at the judge commit) with at least the judge's tests; the passed count equal to the judge's tests that passed plus the new tests; the baseline's skip count; no skip whose reason names the option or a changed file | equal |
| `regress.catalogue` | quick runs (`certify --quick`) of the affected cases with the option on and off, each under a scheme the gate sets (the default, then the option; the catalogue anchor of `fluidcraft certify` is not applied), recording the schemes each run took from `ops.CONVECTION`; full-size reports (`--regress-report CASE=FILE`) whose own scheme is the option, against the catalogue's source range | pass, and the on run built the option (the off run did not); inside the range |
| `perf.step` | seconds per call of the reference operator and nanoseconds per cell-step of the device step, against the default scheme, median of three | recorded only |

   Without `--keep-going` the pipeline stops after the first stage with a failed check. `--stages` runs a subset
   (for example the CPU stages on one machine and the CUDA stages on a GPU), and `--regress quick|full` one half of
   `regress.catalogue`; `fluidcraft operator merge` joins parts run on the same code (the git trees of `src`,
   `cuda`, `tests` and the criteria folder) with the same criteria hash. The report's verdict is `fail` when a check fails, `incomplete` when a
   required gate has no counted result here, `pass` otherwise; exit codes 0, 1, 2. The nonce of the held-out checks
   is in the report.

   `fluidcraft gate --scope operator [<candidate>]` runs the same pipeline on the judge commit with the candidate applied:
   every stage, once, in a child interpreter, in 64-bit floats as `operator gate` runs them; the certificate
   holds a row `operator.environment` that says so. `criteria.frozen` reads the history of the criteria from
   the candidate's own commits in its repository (a commit or branch at its commit; the working tree at `HEAD`,
   with its uncommitted criteria files counted), not from the checkout, which holds the whole candidate as one
   commit. A patch file has no commits and fails `criteria.frozen.history`. `option.off` reads the suite run of
   `operator gate --run-suite` (`gate --scope operator --suite-run <run directory>`; the tools: `operator_gate` with
   `run_suite=true`, then `gate` with `suite_run` set to the job's `suite/` folder), checked against the code of
   the checkout, so the suite runs once per candidate. The baseline is the judge's own collection, not a second
   full run on the judge commit: what this does not see is a judge test the change turns into a skip whose reason
   names neither the option nor a changed file, while the skip count still equals the baseline's.
3. **What a pass means.** The option reaches the orders its frozen criteria state, also on fields the candidate
   could not see; the device reproduces the reference step by step; nothing changes with the option off; the
   affected validated entries stay within their sources with the option on. A pass does not make the option a
   default (a person decides) and says nothing about speed.

### Worked example: the convection option `weno3`

`weno3` is QUICK with WENO-Z weights: at a flux point the advected value combines QUICK's two two-point
candidates, `(3 c - up) / 2` and `(c + dn) / 2`, with QUICK's linear weights 1/4 and 3/4 made nonlinear by
`alpha_k = d_k (1 + tau / (beta_k + eps))`, `beta0 = (c - up)^2`, `beta1 = (dn - c)^2`, `tau = |beta0 - beta1|`,
`eps = h^2`. Smooth data gives QUICK; at a jump the candidate across it drops out (QUICK's overshoot of 1/8 on a
step becomes 0.3% at `h = 0.1`). It is `ops.CONVECTION["weno3"]` (`fluidcraft --convection weno3`) and scheme
code 3 of the 3D core (`Flow3D`); the other device steps refuse the name. Its criteria (`cases/weno3`) were frozen
in a commit of their own before the option's code, from measurements of the existing schemes.

**How the criteria changed.** The gate failed twice before it passed, each time on something the criteria got
wrong, and each correction is a signed revision in the lock:

1. The first criteria named a full-size regression run of the fixed cylinder at Re 100 (D/h 16, blockage 1.25%)
   with the inflow 10 D upstream for 150 time units. There `weno3` gave a Strouhal number of 0.1681, outside the
   sources' 0.162 to 0.167, and `regress.catalogue` failed. The same run line gave 0.1693 with the central scheme
   and 0.1691 with QUICK: it was not the run behind the catalogue's value, which puts the inflow 20 D upstream and
   runs 300 time units. (A later revision signed by the project lead only reworded two explanatory sentences.)
2. Revision 2, signed by the project owner, set the run line to the recorded setup. The regression then passed,
   but one held-out field drawn by the gate gave a finest-pair order of 2.351 in the maximum norm on the 3D
   ladder of three grids, above the window of 1.85 to 2.15. On that field QUICK gives 2.02 and the central scheme
   1.95, and with a fourth grid `weno3` gives 2.044 with the same error as QUICK: the WENO weights add error on the
   coarsest grid of a steep field, and three grids left it in the finest pair.
3. Revision 3, signed by the project owner, gives the 3D held-out ladder four grids; the window is unchanged.

**The gate on revision 3** (one H200, 64-bit floats; finest-pair orders) passes every stage that applies:

| Check | weno3 | Window |
|---|---|---|
| criteria: hash, chain of four revisions, history | pass | equal; signed; committed alone |
| operator, smooth field, 2D 128/256 (RMS, max) | 2.001, 2.008 | 1.9 to 2.1 |
| operator, smooth field, 3D 32/64 (RMS, max) | 2.029, 2.037 | 1.9 to 2.1 |
| operator, held-out random fields: the gate's four draws; 48 checks over six nonces | 1.989 to 2.025; 1.954 to 2.079 | 1.85 to 2.15 |
| step, Taylor-Green 2D 128/256: velocity RMS, max; pressure RMS | 2.63, 2.21; 2.03 | at least 1.9; 1.9 to 2.1 |
| step, ABC 3D 32/64: velocity RMS; pressure RMS | 4.26; 2.07 | at least 1.9; 1.9 to 2.1 |
| step, time, Taylor-Green 2D on 64 cells, 160/320 steps: velocity, pressure | 2.018, 2.018 | 1.8 to 2.2 |
| CUDA (`Flow3D`) against the reference: right-hand side; six steps, velocity and potential | 1.4e-16; 1.4e-15, 1.4e-13, equal CG iterations | 1e-13; 1e-12 |
| JVP against differences; VJP dot-product test | 3.6e-10; 4.1e-16 | 1e-6; 1e-12 |
| two runs; `vmap` against single runs; repeated device runs | bitwise | bitwise |
| full test suite with the option off | 1,419 passed, 8 skipped (the baseline's reasons) | the baseline plus the new tests |
| quick runs (`certify --quick`) of seven affected cases, option on and off | pass | pass |
| fixed cylinder at Re 100, D/h 16, recorded setup: Strouhal number | 0.1654 | 0.162 to 0.167 |
| cost per step, `Flow3D`, periodic 64 x 128 x 128 | 2.46 ns per cell-step (QUICK 2.31) | recorded |

The differentiable-kernel stage (`cuda.triad`) does not apply: `weno3` adds no differentiable kernel. The device
lockstep ran on two boxes, from a fixed and from a random start. The step's velocity order above 2 is QUICK's as
well (2.59 and 2.20 in 2D, 4.28 in 3D, measured before the option existed): on these grids QUICK's convection
error is still giving way to the second-order error of the rest of the step, so the criteria bound that order
from below only.

A deliberately broken copy, with a sign typo in the first candidate (`(3 c + up) / 2`), fails `ref.order` and the
pipeline stops there: operator orders -0.007 (2D RMS) and -0.05 (3D RMS), step velocity orders 0.99 (2D) and
0.97 (3D), pressure -0.12. Its time order stays 2.02: a self-convergence test in time does not see a spatial
inconsistency, which is why the gate measures both.

## Solver cores (`--core`)

A case description (`fluidcraft.core.contract.CaseDescription`) states a problem in physical units: the box and
the kind of each side (periodic, wall, inflow, outflow), the fluid, the bodies by their signed distance functions,
the start, the end time, the observables (forces, pressure probes, pressure differences) and the reference
velocity and length. A core turns a description and a resolution (cells per reference length) into histories of
the observables and the final fields (`fluidcraft.core`). The default core, `projection`, is the incompressible
projection method on the staggered grid with bodies by BDIM, and runs every case. Further cores register
themselves and bring the catalogue blocks of the entries they run ([cores.md](cores.md)):
`fluidcraft --core <name> list` prints the cases of a core, and `fluidcraft --core <name> score|info|certify <case>`
takes a catalogue id or case id to the entry's block for that core, whose status, results, misses and certificate
checks replace the entry's own; an entry without the block is refused with the cores it has. Without `--core`
every command runs on the projection core.

## Catalogue ids

The ids that `fluidcraft info`, `advise` and `certify` know (from `src/fluidcraft/harness/catalogue.json`):

| id | case | status | bench case |
| --- | --- | --- | --- |
| `taylor-green-abc` | 2D Taylor-Green vortex and 3D ABC flow: order of accuracy against the exact solution | code-verification | `taylor_green_abc.run` |
| `taylor-couette-2d` | Taylor-Couette flow between two immersed cylinders: torque against the analytic solution | code-verification | `taylor_couette_2d.run` |
| `schaefer-turek-2d` | Channel flow around a cylinder, Schaefer & Turek 2D-1 (Re 20) and 2D-2 (Re 100) | validated | `schaefer_turek_2d.run` |
| `turek-hron-cfd-2d` | Cylinder with a rigid flag in a channel, Turek & Hron CFD1 to CFD3 (Re 20 to 200) | report-only | `turek_hron_cfd_2d.run` |
| `cylinder-re100-2d` | Fixed cylinder in a uniform stream at Re 100 (Strouhal number); spring-mounted cylinder reported | validated | `cylinder_re100_2d.run` |
| `oscillating-cylinder-2d` | Cylinder oscillating in line in fluid at rest (Re 100, KC 5) | validated | `oscillating_cylinder_2d.run` |
| `taylor-green-re1600-3d` | 3D Taylor-Green vortex at Re 1600 (transition): dissipation rate against a spectral reference | report-only | `taylor_green_re1600_3d.run` |
| `sphere-re100-3d` | Fixed sphere in a uniform stream, Re 100 (steady wake) | validated | `sphere_3d.run` |
| `sphere-re300-3d` | Fixed sphere in a uniform stream, Re 300 (periodic shedding) | validated | `sphere_3d.run` |
| `schaefer-turek-3d-1z` | Cylinder in a 3D channel, Schaefer & Turek 3D-1Z (Re 20, steady) | validated | `schaefer_turek_3d_1z.run` |
| `schaefer-turek-3d-3z` | Cylinder in a 3D channel with time-dependent inflow, Schaefer & Turek 3D-3Z | validated | `schaefer_turek_3d_3z.run` |
| `cylinder-re3900-3d` | Fixed circular cylinder at Re 3900 with a periodic span of pi D (turbulent wake, no turbulence model) | validated | `cylinder_re3900_3d.run` |
| `naca0012-2d` | NACA 0012 at Re 1000 and 10 degrees on static nested grids (unsteady) | validated | `naca0012_2d.run` |
| `settling-sphere-3d` | A sphere settling freely in fluid at rest (Uhlmann & Dusek case A) | validated | (report only: use --report) |
| `cavity-natural-convection-2d` | Differentially heated square cavity, Ra 1e3 to 1e6 (Boussinesq) | validated | `cavity_natural_convection_2d.run` |
| `lid-driven-cavity-2d` | Lid-driven square cavity, Re 100 to 2500 (steady) | validated | `lid_driven_cavity_2d.run` |
| `cube-natural-convection-3d` | Differentially heated cube, Ra 1e4 to 1e6, flow and temperature on the 3D core | validated | `cube_natural_convection_3d.run` |
| `heated-cylinder-2d` | Isothermal heated cylinder in cross-flow, Re 10 to 40, Pr 0.7 | validated | `heated_cylinder_2d.run` |
| `backward-step-conjugate-2d` | Backward-facing step with a heat-conducting slab, Re 800 (conjugate heat transfer) | validated | (report only: use --report) |
| `coldplate-hotspot-3d` | Copper cold plate with four channels and a hot spot, Re 500 (steady conjugate heat transfer) | report-only | `coldplate_hotspot_3d.run` |
| `chip-micropillars-3d` | Water through staggered silicon micropillars on a heated die (showcase; geometry modelled on a published structure with our own parameters) | showcase | `chip_micropillars_3d.run` |
| `eel-3d` | Self-propelled 3D eel (anguilliform swimmer), two gaits, swimmer-following window | report-only | `eel_3d.run` |
| `eel-2d` | Self-propelled 2D eel on a body-following nested grid | report-only | `eel_2d.run` |
| `left-heart-3d` | Left heart with atrium and aorta from MRI, prescribed wall motion, Re 4693 (showcase) | report-only | (report only: use --report) |
| `bileaflet-valve-3d` | Bileaflet mechanical heart valve with hinged rigid leaflets in pulsatile flow, Re 7200 | report-only | (report only: use --report) |
