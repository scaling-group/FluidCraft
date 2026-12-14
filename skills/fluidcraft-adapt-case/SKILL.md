---
name: fluidcraft-adapt-case
description: Level 1 of the FluidCraft harness. Run a variant of a catalogue case - other knob values (Reynolds number, grid, case parameters), other boundary values, another body shape as a signed-distance program - through a case specification (case.toml, geometry.py), gate it and certify it. Use when a user wants a variant of a case already in the FluidCraft catalogue; not for adding bodies, motion or heat, or a new knob (level 2), nor for changing a solver operator (level 3).
---

# Adapt an existing case (level 1)

## Contract

| | |
|---|---|
| May touch | `cases/<name>/case.toml` and `cases/<name>/geometry.py` (new folder). Nothing else: no file under `src/`, `cuda/`, `tests/`, the catalogue or the gate files |
| Knobs | only those the anchor case declares (`KNOBS`), with values of their declared type; a knob that does not exist is a level-2 change |
| Tools (`fluidcraft call <tool>` beside `fluidcraft session`) | the level-0 tools (`envelope` and `score`/`certify` with `spec`), `case_new`, `geometry_check`, `gate` with `scope="spec"` |
| Command line | `fluidcraft case new <id> cases/<name>/case.toml`, `envelope --spec`, `score --spec`, `certify --spec`, `geometry check <case.toml>`, `gate --scope spec` |
| Gate | `gate --scope spec`: the change is applied to a checkout of the judge, files outside the allowed paths fail at once, then every level-1 check runs |
| A pass means | a legal specification and a sound geometry ran and stayed healthy, and the default path is unchanged; the distance to the anchor is on record in the `certify --spec` certificate |

## Steps

Time first. Long runs are normal: a full certificate on a grid ladder or a gate with regression runs takes from half an hour to two hours on one H200, and the full test suite of an operator change several hours. Before starting, call `plan` with the scope and the file, tell the user the expected time it returns and the page it names (`run_page` when the server serves the run page, else `status_page`), and go on. Wait for each run with `job_status` or `job_result` and `wait_seconds`, as often as it takes: a long stage is never a reason to stop, skip or shorten a run, and only the user stops one (`job_cancel`). A run that passes its upper estimate shows `over_estimate`: tell the user, keep waiting, and do not start other runs to pass the time.

Setup first, then the user's OK. After writing or editing the case file (the case.toml), call `preview` with it (seconds, on the CPU; nothing is computed) and show the user the setup: a few words on the box, the body, the boundaries, the grid and the estimate, with the run page link, where the slices and a 3D view are. Change the file as the user asks and preview again, as often as needed. Start no run (`certify`, `score`, `compose_gate`, `gate`) before the user says, in their own words, that the setup is right. Then run the first look (`look`: the coarsest grid for a short time, seconds to minutes, frames on the run page and a film; seeing the flow, not a result) and show the user the film. After the first look report the dominant period of the lift and the suggested output interval the run page shows, and ask the user to confirm or change the output intervals (force history sample, frames, checkpoint) before any finer stage. Then go stage by stage: after each, report the current numbers (mean and amplitude of the forces over the last periods, the Strouhal number), the difference to the previous stage (the error estimate of the coarser grid) and the next choices with their cells, memory and time (`plan`'s choices: extend the first look, refine to a finer grid from the last state with `refine` for a few periods, the certified ladder, long statistics, or stop here), then ask; the user picks, and you run what they pick. Never decide for the user that a result is good enough, and apply no threshold of your own: an opinion is allowed when it is plainly marked as a suggestion. Call `session_events` before every reply and at the end of every stage: the user may edit the case, start or stop a stage, or leave a note on the run page, and their page actions are their decisions. Answer with the numbers and the film. When the estimate is long (over about an hour), offer the cheaper choices that `preview` and `plan` list (for example the quick certificate only, the grid ladder's two coarsest grids, or a server GPU), each with its estimate; the user chooses, and nothing is blocked by time.

The experiment first, then its resolution. Design the experiment from what the user wants (the body, the physics, the box, the quantities wanted) and write it as the case file; then call `design` with it and show the user, in one message, the experiment as written (the preview) together with the recommended resolution: the validation case it rests on (same main physics, numbers within a factor of 3), the recommended grid and why (the coarsest on which the validation case lies within 1% of the published results), the accuracy to expect there and the time here, and any note that the box or the physics differ from the validation case's. Do not lead with a list of choices; the other resolutions are there when the user asks or wants to trade time for accuracy. The user may change anything; edit the case file, preview and call `design` again. After the user's OK, call `run_design` (with `d` when the user chose another resolution): it writes the resolution and the validation case's numerical settings into the case file, keeps the box and the physics, and runs the first look and that grid from its state in one go. When it ends, report the numbers beside the accuracy the validation case gives at that resolution. Where `design` says the case has no validation case, say so and go stage by stage as below; the stage-by-stage controls are also there for a user who asks for them.

1. Anchor: `advise`, then `case_info <id>` (as level 0). Note the anchor's status, regime, recorded grids and
   misses.
2. `case_new` writes `cases/<name>/case.toml` with every declared knob of the anchor at its default: `[case]`
   anchor and level, `[knobs]`, `[run]`; set the values you need, and optionally `[geometry]` with
   `program = "geometry.py"` and its parameters, or a library shape with changed parameters. `envelope` with the
   file says how far it is from the anchor. `case_info` lists the knobs with their documentation: read which
   quantities stay fixed when a shape parameter changes. For `sphere-re100-3d` (`sphere_3d.run`) the knob
   `reference_length` decides it: `"case"` (default) keeps the case's diameter as the unit of Re, the box and the
   coefficients, so a larger sphere runs at a larger Re in the same box; `"body"` runs the case scaled with the
   body (same Re on the body's own diameter, box scaled with it):

   ```toml
   [case]
   anchor = "sphere-re100-3d"
   level = 1

   [knobs]
   reference_length = "body"

   [geometry]
   program = "sphere3d"
   params = { diameter = 1.15 }

   [run]
   quick = true
   ```
3. Shape (optional), `geometry.py`: `DIM`, `PARAMS = {name: Param(...)}`, `DIFFERENTIABLE`,
   `sdf(points, p) -> (distance, normal)` (distance positive in the fluid, unit normal into the fluid) and
   `velocity(points, t, p)` (zeros for a body at rest); optionally `LENGTH`, `BOX(p)`, `VOLUME(p)`. Arithmetic
   through `xp = namespace(points)`, closed form (no root finding, no loops over data, no branches on array
   values), so that it runs under NumPy, `jax.jit` and `jax.grad`. A body that moves or deforms is level 2.
   `fluidcraft geometry show` lists the library shapes; `show <name> --copy-to cases/<name>/geometry.py` starts
   from one.
4. `geometry_check`: trace, Eikonal residual in the BDIM band (at most 0.05), normal angle (at most 5 degrees),
   thickness (at least 3 cells: a wall about two cells thick lets flow through), clearance to the box sides,
   closed body inside the box, volume against `VOLUME` (1%).
5. `score` with `spec` and `quick=true`: it must run and stay finite. Then `gate` with `scope="spec"` (it takes the
   working tree as it is: keep only `case.toml`, `geometry.py` and `README.md` in `cases/<name>/`). `[run] quick`
   in the file decides the mode of `score` and `certify` with that spec; set `quick = false` for full runs. B22's
   full run is one simulation per grid and wall variant: about 36 minutes on one H200 for `d = [16, 24, 32]` with
   one variant, twice that with both; the catalogue's judged values use `walls = ["shift"]`. A full `certify` keeps
   the case's report: its answer carries `report_summary` (the drag coefficient of every grid) and `report_file`.
6. Numbers you report need three grids with a refinement ratio of at least 1.3 (observed order, Richardson
   extrapolation, GCI of Celik et al. 2008); two grids give a difference, not an error estimate.

## Level-1 checks (all computed by the judge)

`judge.paths` (only the allowed paths), `judge.tree` (the protected files hash as the judge's), `scan.env` (no
undeclared `FLUIDCRAFT_*` name), `scan.python` (no network, process, environment or judge access), `spec.schema`
(knobs declared, types and choices legal), `spec.layout` (the case's layout rules, where it declares them),
`run.health` (ran, finite, no error, device), `run.reference` (the anchor's quick-grid reference where it has one;
optional), `default.bitwise` (the anchor's default specification gives the same report bit for bit),
`geom.trace`, `geom.eikonal`, `geom.normal`, `geom.thickness`, `geom.clearance`, `geom.closed` (for a
`geometry.py`), `geom.volume` (optional, against `VOLUME`), `heldout.regression` (optional, with `--heldout`).
A required check that is `n/a` makes the certificate `incomplete`, not `pass`. The distance to the anchor
(`trust.distance`) and the grid ladder are not gate checks: `certify --spec` records the distance.

## What to tell the user

- Envelope `inside`: "within the validated range of <anchor>, checks passed".
- Envelope `adjacent` (within 0.3 decades in Re or Ra, or within 10% in one geometry parameter): "adjacent to a
  validated case", with the distance.
- Envelope `outside`: "new result; verification checks only, not validated".
- A quick certificate is a health check only. Report the number with grid, scheme, cost and every check that did
  not pass, in the same sentence.
