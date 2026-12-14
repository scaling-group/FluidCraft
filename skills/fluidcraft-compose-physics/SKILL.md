---
name: fluidcraft-compose-physics
description: Level 2 of the FluidCraft harness. Compose bodies and physics on the 3D core - fixed, rigid, hinged, deforming or swimming bodies, temperature, conjugate heat transfer, buoyancy - from the existing device classes (Flow3D, Heat3D, Rigid3D, Deform3D, Swim3D), declared in a composition file, checked against the recipe slots and in lockstep against the JAX reference layer, then gated and certified. Also the level for a new knob on a case. Not for new arithmetic in an operator (level 3).
---

# Compose bodies and physics (level 2)

## Contract

| | |
|---|---|
| May touch | everything of level 1; `cases/<name>/compose.toml`; a new case module `src/fluidcraft/cases/<subpackage>/<new>.py` (subpackage `flows`, `heat`, `bodies` or `structures`) with its reference composition; a `KNOBS` declaration (new knob, old value as default) in an existing bench module; a new C++ `Module` whose arithmetic transcribes an existing reference-layer function and which uses existing `Point`s |
| May not touch | arithmetic of existing modules or reference functions, the order or set of `Point`s, existing tests, thresholds, reference data, the catalogue |
| Tools (`fluidcraft call <tool>` beside `fluidcraft session`) | the level-1 tools, `compose_check`, `compose_gate`, `gate` with `scope="compose"` |
| Command line | `fluidcraft compose check <compose.toml>`, `compose gate <compose.toml> --judge-commit <rev> --regress`, `gate --scope compose` |
| A pass means | the device composition equals the reference composition step by step, the modules' invariants hold, existing compositions are unchanged, and the affected validated cases stay within their thresholds |

## Steps

Time first. Long runs are normal: a full certificate on a grid ladder or a gate with regression runs takes from half an hour to two hours on one H200, and the full test suite of an operator change several hours. Before starting, call `plan` with the scope and the file, tell the user the expected time it returns and the page it names (`run_page` when the server serves the run page, else `status_page`), and go on. Wait for each run with `job_status` or `job_result` and `wait_seconds`, as often as it takes: a long stage is never a reason to stop, skip or shorten a run, and only the user stops one (`job_cancel`). A run that passes its upper estimate shows `over_estimate`: tell the user, keep waiting, and do not start other runs to pass the time.

Setup first, then the user's OK. After writing or editing the case file (the compose.toml), call `preview` with it (seconds, on the CPU; nothing is computed) and show the user the setup: a few words on the box, the body, the boundaries, the grid and the estimate, with the run page link, where the slices and a 3D view are. Change the file as the user asks and preview again, as often as needed. Start no run (`certify`, `score`, `compose_gate`, `gate`) before the user says, in their own words, that the setup is right. Then run the first look (`look`: the coarsest grid for a short time, seconds to minutes, frames on the run page and a film; seeing the flow, not a result) and show the user the film. Then offer the next step with its estimate from `plan`: the quick certificate, the full certified grid ladder (on this machine, or on a server GPU), or fewer ladder levels; the user picks, and you run what they pick. Answer with the result and the film. When the estimate is long (over about an hour), offer the cheaper choices that `preview` and `plan` list (for example the quick certificate only, the grid ladder's two coarsest grids, or a server GPU), each with its estimate; the user chooses, and nothing is blocked by time. Call `session_events` before every reply and at the end of every stage: the user may edit the case, start or stop a stage, or leave a note on the run page, and their page actions are their decisions. Report numbers and the next choices with their estimates; never decide for the user that a result is good enough.

1. Pick the classes (`fluidcraft.cuda`): `step3d.Flow3D` (bounded flow, `imm=` fixed body), `heat3d.Heat3D` (with
   the core built `prepare=False`; `buoyancy=(g, beta, t_ref)`), `rigid3d.Rigid3D` (at most 4 bodies, 8 unknowns),
   `deform3d.Deform3D`, `swim3d.Swim3D`. Each mirrors a reference function (`boundary`, `heat`, `buoyancy`,
   `coupling`, `hinged`, `deforming`, `body3d`, `follow`).
2. Swimmers always run in a non-periodic window that follows the lead body's centroid, with damping zones on all
   open sides (`fringe=`); a periodic box fails the gate.
3. Write `compose.toml` (step, grid, modules with the points they occupy, the reference constructor, invariants).
   Grid rules: stored axes 1 and 2 multiples of 32, axis 0 halvable to the coarsest multigrid level.
4. `compose_check`: the declared points against `recipe()` (a module that did not join shows as a missing slot,
   not an error). It needs the CUDA layer for the recipe part; without it the check is `n/a` and the verdict
   `incomplete`.
5. `compose_gate` (CUDA layer; with `regress` 35 to 50 minutes on one H200, most of it the quick certificates of
   the affected catalogue cases; wait with `job_status` and `wait_seconds`) with `judge` set to the commit the work started from (for example `main`)
   and `regress=true`; on the command line
   `fluidcraft compose gate cases/<name>/compose.toml --judge-commit <rev> --regress`. Without them
   `compose.isolation` and `regress.affected` are `n/a` and the verdict is `incomplete` (exit 1). Then `gate` with
   `scope="compose"`.

## Level-2 checks (all computed by the judge)

The level-1 checks; `compose.recipe` (declared points equal `recipe()`, no empty slot, order of
`step_points()`); `compose.lockstep` (same grid, dt and random start state from the judge's seed, fp64, CG
tolerance 1e-10, velocity, pressure, temperature and body state each step: relative difference at most 1e-10);
`compose.repeat` (two runs bit for bit); `compose.invariants` (each module's declared conservation, for example
injected heat against the exact input within 1e-12, divergence after projection below 1e-6); `compose.isolation`
(existing compositions bit for bit); `regress.affected` (quick runs of the validated entries the modules touch);
`grid.ladder` (full runs).

## What to tell the user

A new composition has no anchor in the catalogue, so its envelope is `outside`: "new result; lockstep,
conservation and regression checks passed; not validated". It enters the catalogue only with a result on record,
at least two independent sources, its grids and misses, and a human sign-off.
