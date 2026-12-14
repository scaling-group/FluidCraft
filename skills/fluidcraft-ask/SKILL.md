---
name: fluidcraft-ask
description: Level 0 of the FluidCraft harness (read only). Answer a flow question with what FluidCraft already has - pick the nearest catalogue case, quote its validated numbers, sources, misses and cost, run an existing case in quick mode and read its certificate. Use for "can FluidCraft do X", "what would it cost", "show me it works"; not when the answer needs a changed case (level 1), new physics (level 2) or a new operator (level 3).
---

# Ask the catalogue (level 0)

## Contract

| | |
|---|---|
| May touch | nothing in the repository; runs write only their own job folders and `--out` files |
| Tools (`fluidcraft call <tool>` beside `fluidcraft session`) | `advise`, `design`, `run_design`, `list_cases`, `case_info`, `list_cores`, `envelope`, `cost_quote`, `score`, `certify`, `read_certificate`, `job_status`, `job_result`, `job_cancel`, `list_jobs`, `envs`, `gradient` |
| Same on the command line | `fluidcraft advise`, `list`, `info`, `envelope`, `cost quote`, `score`, `certify` (with `--core <name>` for another registered core) |
| Gate | the certificate of an existing case (`certify`, quick mode first) |
| A pass means | the run is healthy by the certificate's checks; validation is the catalogue entry with its sources |

## Steps

Time first. Long runs are normal: a full certificate on a grid ladder or a gate with regression runs takes from half an hour to two hours on one H200, and the full test suite of an operator change several hours. Before starting, call `plan` with the scope and the file, tell the user the expected time it returns and the page it names (`run_page` when the server serves the run page, else `status_page`), and go on. Wait for each run with `job_status` or `job_result` and `wait_seconds`, as often as it takes: a long stage is never a reason to stop, skip or shorten a run, and only the user stops one (`job_cancel`). A run that passes its upper estimate shows `over_estimate`: tell the user, keep waiting, and do not start other runs to pass the time.

Setup first, then the user's OK. After writing or editing the case file (a catalogue id or a case.toml), call `preview` with it (seconds, on the CPU; nothing is computed) and show the user the setup: a few words on the box, the body, the boundaries, the grid and the estimate, with the run page link, where the slices and a 3D view are. Change the file as the user asks and preview again, as often as needed. Start no run (`certify`, `score`, `compose_gate`, `gate`) before the user says, in their own words, that the setup is right. Then run the first look (`look`: the coarsest grid for a short time, seconds to minutes, frames on the run page and a film; seeing the flow, not a result) and show the user the film. After the first look report the dominant period of the lift and the suggested output interval the run page shows, and ask the user to confirm or change the output intervals (force history sample, frames, checkpoint) before any finer stage. Then go stage by stage: after each, report the current numbers (mean and amplitude of the forces over the last periods, the Strouhal number), the difference to the previous stage (the error estimate of the coarser grid) and the next choices with their cells, memory and time (`plan`'s choices: extend the first look, refine to a finer grid from the last state with `refine` for a few periods, the certified ladder, long statistics, or stop here), then ask; the user picks, and you run what they pick. Never decide for the user that a result is good enough, and apply no threshold of your own: an opinion is allowed when it is plainly marked as a suggestion. Call `session_events` before every reply and at the end of every stage: the user may edit the case, start or stop a stage, or leave a note on the run page, and their page actions are their decisions. Answer with the numbers and the film. When the estimate is long (over about an hour), offer the cheaper choices that `preview` and `plan` list (for example the quick certificate only, the grid ladder's two coarsest grids, or a server GPU), each with its estimate; the user chooses, and nothing is blocked by time.

The experiment first, then its resolution. Design the experiment from what the user wants (the body, the physics, the box, the quantities wanted) and write it as the case file; then call `design` with it and show the user, in one message, the experiment as written (the preview) together with the recommended resolution: the validation case it rests on (same main physics, numbers within a factor of 3), the recommended grid and why (the coarsest on which the validation case lies within 1% of the published results), the accuracy to expect there and the time here, and any note that the box or the physics differ from the validation case's. Do not lead with a list of choices; the other resolutions are there when the user asks or wants to trade time for accuracy. The user may change anything; edit the case file, preview and call `design` again. After the user's OK, call `run_design` (with `d` when the user chose another resolution): it writes the resolution and the validation case's numerical settings into the case file, keeps the box and the physics, and runs the first look and that grid from its state in one go. When it ends, report the numbers beside the accuracy the validation case gives at that resolution. Where `design` says the case has no validation case, say so and go stage by stage as below; the stage-by-stage controls are also there for a user who asks for them.

1. `advise` with the user's problem in one sentence (or `spec` field by field). Tell the user its
   `validation_case` first: the validated case their problem lands on (same physics, Re, Ra and Pr within a
   factor of 3), so they need not validate again, or, when there is none, that the accuracy has no recorded basis
   yet and what would give one. Then read every match and every note. A steady laminar problem with fixed geometry gets a note that a body-fitted steady solver is likely
   cheaper: tell the user first.
2. `case_info <id>`: the validated quantities with their sources, grids, misses and recorded cost. Quote the
   status as it is: `code-verification` and `validated` are judged against sources; `report-only` and `showcase`
   are reported, not judged.
3. Cost: `cost_quote <id>` (with `cells` or `cells_per_length`, `T`, `Re`) gives the quick, finest-grid and
   three-grid prices; `advise` with `spec.cells` and `spec.steps` scales a recorded run (one H200). The CUDA
   layer is built for sm_90 and tested on H200; elsewhere the JAX reference layer runs.
4. To show it works: `certify <id> quick=true`. A run longer than `wait_seconds` returns a job handle; follow it
   with `job_status` and `job_result`. `read_certificate` digests a stored certificate or a finished job.
   `unavailable` means the case cannot start here (no CUDA layer), not that it failed.
5. Answer with the catalogue's number, its source and its misses in the same sentence. A quick certificate is a
   health check, never a validation.

`envs` marches a batch of channels with a rotating cylinder (batched environments); `gradient` returns the
gradient of a flow objective through the time steps with central-difference checks. Both run on a CPU.
