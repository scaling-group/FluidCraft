# The agent tools: `fluidcraft session` and `fluidcraft call`

The tools below are methods of one toolbox. A coding agent with a shell calls them as `fluidcraft call <tool>
key=value ...` (or one JSON object); while `fluidcraft session` runs in the repository, the call goes
to that session, which runs the jobs and the run page, so the agent's runs and the user's page actions share one
job runner. `fluidcraft call --list` prints the tools with their arguments, checked the same way as
below. Without a session, a call runs in its own process and waits for the jobs it starts.

```bash
fluidcraft session --case cases/cylinder-staged/case.toml   # the user's terminal: jobs, run page, design
fluidcraft call design target=cases/cylinder-staged/case.toml         # the agent
fluidcraft call run_design target=cases/cylinder-staged/case.toml
fluidcraft call session_events since=0
```

Every run is a local process of `fluidcraft` (or of `python -m fluidcraft.agent.worker`), started from the
repository root on this machine.

Options of `fluidcraft session` and `fluidcraft call`:

| Option | Meaning |
|---|---|
| `--root DIR` | the folder runs start in and file arguments must lie in (default: the current folder); use the repository root |
| `--workdir DIR` | where job folders are kept (default `<root>/.fluidcraft/jobs`) |
| `--max-jobs N` | runs at once (session; default 2); further runs wait in a queue |
| `--scope <scope>` | a cap: only the tools up to that scope, of `catalogue`, `spec`, `compose` and `operator` in that order (default operator: every tool; each change is gated at the scope of what it touches) |

The levels follow the skills in `skills/`: level 0 reads the catalogue and runs existing cases
(`fluidcraft-ask`), level 1 adds the gates of a case variant (`fluidcraft-adapt-case`), level 2 the composition
gates (`fluidcraft-compose-physics`), level 3 the operator gates (`fluidcraft-change-operator`). The level of a
change is decided by what it touches; nobody has to name it.

## Example requests

What a user can ask, in plain words, and the level each request turns out to be:

| Level | Example request | What the agent does |
|---|---|---|
| 0 | "Can FluidCraft give me the drag of a sphere at Re 100? How accurate, and what would it cost?" | `advise`, `case_info`, `cost_quote`, a quick `certify`; answers with the catalogue's value, sources, misses and price |
| 1 | "What is the drag of a sphere 15% larger than the catalogue's, at the same Reynolds number? I want a certificate and the change gated." | `case_new`, a `case.toml` with `[geometry]` and the knobs (here `reference_length = "body"`), `envelope`, `geometry_check`, `certify` with `spec`, `gate` with `scope="spec"` |
| 2 | "Simulate a heated solid sphere in a closed box where the temperature drives the flow by buoyancy, and get it through the checks for new physics combinations." | a `compose.toml` and a setup module next to `cases/compose-cylinder-heat`, `compose_check`, `compose_gate` with `judge` and `regress`, `gate` with `scope="compose"` |
| 3 | "Add a limited convection scheme as a new option, with criteria frozen first, and take it through the operator gate." | `operator_slots`, `operator_init`, criteria set from a measurement and frozen, the option in the reference layer, `operator_gate`, `gate` with `scope="operator"` |

Times on one H200: a level-0 or level-1 quick certificate takes one to two minutes and `gate --scope spec` about five;
`compose_gate` with `regress` takes 35 to 50 minutes (most of it the quick certificates of the affected heat cases)
and `gate --scope compose` as long again; the level-3 pipeline about 25 minutes without the full suite.

## Tools

Every tool returns one JSON object. Every argument has a description, a type, and its enumeration or bounds where
the domain has them; `fluidcraft call --list` lists them.

| Tool | Level | What it does |
|---|---|---|
| `list_cases` | 0 | the catalogue (id, title, status, case to run, physics, cores), filtered by core, status or text; with `bench=true` every runnable case id |
| `case_info` | 0 | a case's catalogue entry (validated quantities with sources, grids, misses, recorded cost), the knobs a `case.toml` may set (name, kind, default, choices, recorded values, documentation) and its docstrings |
| `list_cores` | 0 | the solver cores (`projection` and every registered core) and the entries each runs |
| `advise` | 0 | the nearest catalogue cases for a problem (a sentence or a spec), with a grid, a cost quote and notes |
| `look` | 0 | the first look after the user's OK: the case's coarsest grid for a short physical time (long enough for the flow to form; t = 12 for the sphere), frames every few seconds on the run page and a film; seconds to a few minutes, also on a laptop; not a certificate (`fluidcraft look`) |
| `refine` | 0 | one stage of the ladder after the first look: the grid with `resolution` cells per length (a finer grid of the case, or the first look's own to extend it), started from the last stage's saved state (`FLUIDCRAFT_INIT_FROM`, interpolated and projected) for `duration`, with the output intervals `history_dt`, `frame_dt` and `state_every` (default: the user's setting on the run page); its numbers and their difference to the previous stage show on the run page; the user picks every stage (`fluidcraft refine`) |
| `design` | 0 | the resolution of the experiment the case file describes: its validation case (same main physics, numbers within a factor of 3), the recommended grid (the coarsest on which the validation case lies within 1% of the published results) with the accuracy to expect and this machine's time, the other grids of its ladder, and notes where the box or the physics differ |
| `run_design` | 0 | run the experiment at resolution `d` (default: the case's own, else the recommended one): the grid and the validation case's numerical settings written into the case.toml, the box and the physics kept, then the first look and that grid from its state in one go (staged cases) or one run (other cases) |
| `session_events` | 0 | what the user did on the run page since `since` (edits of the case with their diff, undo, output intervals, stages started or stopped, stop here, notes) and the agent's own runs, with times; call it before every reply and at each stage end |
| `preview` | 0 | the setup of a catalogue case, a case.toml or a compose.toml before anything is computed (seconds, on the CPU, no GPU): box, body, every face's boundary type, gravity and heated walls of a composition, the grids of the ladder, the GPU memory of each grid here and the plan's estimate; three slice pictures and the body's surface points, shown in the run page's Setup section with a 3D view; every new preview replaces the last one there (`fluidcraft preview`) |
| `plan` | 0 | the stages a change of a level needs (L1: geometry check, quick certificate, full certificate on the grid ladder, gate; L2: compose check, compose gate, gate; L3: operator gate, the full test suite with the option off (run by `operator_gate` with `run_suite=true`, sharded over the GPUs present), gate), each with `estimate_s`, `range_s` and its basis, the total and a one-line message for the user; it writes the plan's status page and names it (`status_page`, `status_url` with `--status-port`); `probe` runs the case's quick mode first and rescales the cost model (`fluidcraft plan`) |
| `envelope` | 0 | the distance of a case or a case specification from its entry's validated envelope, axis by axis, and the class (inside, adjacent, outside); nothing runs (`fluidcraft envelope`) |
| `cost_quote` | 0 | quick, finest-grid and three-grid cost of a catalogue case from recorded runs or this machine's calibration (`fluidcraft cost quote`) |
| `score` | 0 | run a case (`fluidcraft score`), quick mode by default (a health check on a coarse grid, not the validated result); options `core`, `convection`, `spec` (the path of a `case.toml`, for example `cases/<name>/case.toml`) |
| `certify` | 0 | run a case or read a stored report and return the certificate (`fluidcraft certify`); `spec` as for `score`; `out` writes a copy of the certificate: a bare file name goes into the job's folder (not one of the files the server keeps there), a path into the job folders or inside the repository's working tree is refused (a git-ignored path is kept); a run keeps the case's report (its results, for example the force coefficients of every grid) as `report.json` in the job's folder; the finished job's answer names it (`report_file`) and carries `report_summary`, every number of the report with long histories shortened to their length and last value |
| `read_certificate` | 0 | a stored certificate (file or job) with a digest: verdict, failed and `n/a` checks, what it says |
| `job_status`, `job_result`, `job_cancel`, `list_jobs` | 0 | follow, read or stop a run; `job_status` and `job_result` take `wait_seconds` (0 to 600, default 0) and answer as soon as the job ends |
| `envs` | 0 | batched environments (`fluidcraft.cylinder_envs2d`): a batch of channels with a rotating cylinder, per-environment forces, and the batch against single runs |
| `gradient` | 0 | value and gradient through the time steps of the reference layer (`fluidcraft.ref.adjoint`) of a flow objective, with central-difference checks |
| `case_new` | 1 | write `cases/<name>/case.toml` from an anchor's knobs at their defaults (`fluidcraft case new`) |
| `gate` | 1 | every gate of a scope on a candidate change, in a checkout of the judge (`fluidcraft gate --scope <scope>`); `judge` defaults to `main`; at level 3, `suite_run` is the `suite/` folder of an `operator_gate` job that ran the full suite on the same code; without `candidate` the change is the working tree of the root's repository, untracked files included, so a stray file there fails `judge.paths` |
| `geometry_check` | 1 | the geometry gates of a case specification: trace, Eikonal residual, normals, thickness, clearance, closure (`fluidcraft geometry check`, quick grid by default) |
| `compose_check` | 2 | a composition's modules against the recipe slots (`fluidcraft compose check`) |
| `compose_gate` | 2 | the level-2 gate of a composition: lockstep against the reference layer, repeat, invariants, isolation against `judge`, and with `regress` the affected tests and catalogue entries (`fluidcraft compose gate`) |
| `operator_slots` | 3 | the operator slots and their tests (`fluidcraft operator slots`) |
| `operator_init` | 3 | the criteria files of an operator change, from the slot's template (`fluidcraft operator init`) |
| `operator_freeze` | 3 | freeze draft criteria (`fluidcraft operator freeze`) |
| `operator_gate` | 3 | the level-3 gates of an operator change in pipeline order; `regress` picks the halves of `regress.catalogue`; `run_suite=true` runs the full test suite with the option off for `option.off` into `suite/` of the job's folder (hours; `fluidcraft operator gate --run-suite`) |

`envelope`, `cost_quote` and the gate tools run the `fluidcraft` subcommand named in brackets. A build whose
`fluidcraft` does not have that subcommand answers `{"available": false, "message": "not available in this build:
..."}`; the toolbox reads the subcommands from the command's own help when it first needs them. `score` and
`certify` take `spec` (a `case.toml`) when `fluidcraft score --help` lists `--spec`.

Resources: `fluidcraft://catalogue` (the catalogue JSON) and `fluidcraft://levels` (the tools of each level and
the session's level).
Prompts: `level0` to `levelN` for a session of level N, each the text of that level's skill from `skills/`
in the root folder (contract, steps, checks, what a pass means).

## Runs and job handles

`score`, `certify`, `envs`, `gradient` and the gate tools start a job: a local subprocess with its own folder
(`<workdir>/job-0001-certify/`: `job.json`, `stdout.txt`, `stderr.txt`, `result.json`). The tool waits up to
`wait_seconds` (default 60, at most 600; 0 returns at once) and then answers with

```json
{"job_id": "job-0001-certify", "tool": "certify", "status": "running", "exit_code": null,
 "command": "fluidcraft certify taylor-green-abc --quick", "seconds": 5.0,
 "folder": ".fluidcraft/jobs/job-0001-certify", "result": null}
```

or, when the run finished in time, the same object with `status: "finished"`, the exit code and `result` (the JSON
the command printed: a report, a certificate, a gate result). `job_status` and `job_result` read the job later;
`job_cancel` stops it. Exit codes are the command's own: for `certify` 0 pass, 1 fail, 3 unavailable, 4 incomplete
(a required check missing, certificate schema 2).

A result larger than 200,000 characters is left in `result.json` and named in `result_file`. Each run is started
under a small wrapper in a process group of its own, which writes the run's process id (`pid.json`) and its exit
code (`exit.json`) into the job folder. A run outlives the session that started it: a session started later on the same `--workdir` lists it as
`detached` until it ends, then `finished` with its result. A job that was queued when its session stopped, or that stopped without writing `exit.json`, is listed as `lost`.

### The run page

`fluidcraft runs serve [--port N] [--workdir DIR]`, and every `fluidcraft session`, serves one page that
shows a run while it goes: the case or composition, the level, the hardware tier and device, the files the run
changed, the time against the plan's estimate (over the estimate is said plainly; it is no failure), the plan's
steps with their state (waiting, running, done, failed, stopped), elapsed time, estimate and job, the last log
lines of the running step with a Stop button (the same as `job_cancel`), the checks of every finished report and
certificate as plain sentences with the verdict and what it shows and does not show (the raw JSON one click
away), and the pictures and films in the job folders. It listens on 127.0.0.1 only and needs the token in its URL;
a stop must come from the page itself (its Origin). On a server, start it there and open it from your machine
through an SSH tunnel: `ssh -L N:127.0.0.1:N host`, then the printed URL.

The run page's Setup section shows the newest preview (slices, the key numbers, a 3D view, the estimate)
with the line "Waiting for your OK in the chat. Nothing is computed yet." until a run starts; it stays above the
steps afterwards. A run started by `certify`, `score`, `compose_gate` or `gate` gets `FLUIDCRAFT_FRAMES` (its job
folder's `frames/`): the page's Live picture section shows the newest frame while it runs, a scrubber over all
frames, and the film (`film.mp4`) or the frames as a player at the end.

### Waiting for a run

Call `plan` before a change starts and tell the user the expected time and the status page. A job's status carries `status_page` (and `status_url` while a session serves the run page): a page in the job's folder that reloads itself every 5 s while the job runs and shows the stage, the estimate and range, the time elapsed, the progress, the time left, the state and the last lines of the run's log; `status.html` in the job folders lists the plan's stages against the jobs that ran them. Only the user stops a run (`job_cancel`); no time limit ends one. A job's status also carries `expected` (the estimate, range and basis of its stage), `eta_s` while it runs, `progress` when the run prints step counters (`step k/N`) or gate names, and `over_estimate` once it runs past the upper end of its range. Every finished job adds its wall time to `stage_history.jsonl` in the job folders, and `plan` prefers those runs of this machine to the ones recorded on one H200.

Start a run with a `wait_seconds` that covers a quick run, or with 0 to start several runs side by side, then wait
with `job_status` or `job_result` and their own `wait_seconds` (up to 600 per call): the call answers as soon as
the job ends. An agent may send its next call only when the current one has answered, so a call that
waits also holds the calls after it. At most `--max-jobs` runs go at once; a queued job's status carries `queue`
(the reason, the running jobs it waits for in `waiting_for`, the queued jobs `ahead` of it). A started job's
status gives `queued_seconds` (time in the queue; `seconds` counts from the start of the run) and, when other jobs
of the session ran at the same time, their ids in `sharing_with`: they share the machine's GPU and CPU, so each
takes longer than alone.

## The two built-in computations

- `envs`: `fluidcraft.cylinder_envs2d.CylinderEnvs2D` on `CylinderChannel2D` (the Schaefer-Turek 2D-2 channel with a cylinder that may
  rotate; grid level -1 is a smoke-test grid, levels 0, 1, 2 give D/h 15.1, 30.2, 60.5). Backend `ref` is
  `jax.vmap` of the reference step and runs on a CPU; `cuda` is the whole-step CUDA solver with its environment
  axis. With `check`, the first and the last environment are marched alone with the reference step and their
  forces compared with the batch (`batch.equals_single`, relative difference at most 1e-10).
- `gradient`: the window kinetic energy behind a heaving, rotating cylinder in a channel (48 x 24 cells; the
  problem of `tests/suite/test_adjoint.py`), mean over the steps plus its final value, and its gradient with respect to
  inflow amplitude, radius, heave amplitude and rotation rate, in reverse mode through every step. With `check`,
  each derivative is compared with central differences at five steps; the best agreement must be within a
  relative 1e-6 (the bar of `tests/suite/test_adjoint.py`). The tool computes the gradient of this one fixed
  problem (`src/fluidcraft/agent/gradient_channel2d.py`); other objectives use `fluidcraft.ref.adjoint` directly
  ([differentiability.md](differentiability.md)).

## Tests

`tests/suite/test_tools.py` calls every tool through `fluidcraft.agent.call.invoke` (the path of `fluidcraft call`, with
the same argument checks) on the CPU with quick cases. `tests/suite/test_jobs.py` covers waiting for a job, the
`queue`, `queued_seconds` and `sharing_with` fields, where certify's `out` may write, and the descriptions of the
tools.
