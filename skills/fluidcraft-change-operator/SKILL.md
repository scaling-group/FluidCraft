---
name: fluidcraft-change-operator
description: Level 3 of the FluidCraft harness. Add a core numerical operator to FluidCraft as a named option - a convection scheme, implicit viscosity, another immersion operator, a corrector, smoother or preconditioner - with criteria frozen first, the JAX reference layer next (order of accuracy, including held-out manufactured solutions), the CUDA layer last (lockstep, determinism), and the option-off suite equal to the baseline. Use only for operator-level changes of the incompressible solver; compressible flow with shocks is another solver.
---

# Change a core operator (level 3)

## Contract

| | |
|---|---|
| May touch | `cases/<name>/criteria.md` and `criteria.json` (first, then frozen); a new named option in a reference-layer slot (`convection`, `immerse`, `closure`, `corrector`, `precond`) with the old behaviour as default; new CUDA point functions, kernels and `Sub` points; a row of the slot table; new test files `tests/suite/test_<option>.py` |
| May not touch | the numbers of an existing option, existing tests, the baseline, thresholds, reference data, frozen criteria; no atomics, no fast-math, no new GPU architecture (built for sm_90) |
| Tools (`fluidcraft call <tool>` beside `fluidcraft session`) | the level-2 tools, `operator_slots`, `operator_init`, `operator_gate`, `gate` with `scope="operator"` |
| Command line | `fluidcraft operator slots`, `operator init <name> --slot <slot> --option <option> [--draft]`, `operator freeze <name>`, `operator gate <name> [--stages ...] [--suite-run DIR | --run-suite]`, `operator merge <report>...` (CPU part, GPU part and suite in one report), `gate --scope operator` |
| A pass means | the option reaches the order its criteria state (on held-out manufactured solutions too), the CUDA layer reproduces the reference layer step by step, the whole code base is unchanged with the option off, and validated entries stay within their sources with the option on |

## Steps

Time first. Long runs are normal: a full certificate on a grid ladder or a gate with regression runs takes from half an hour to two hours on one H200, and the full test suite of an operator change several hours. Before starting, call `plan` with the scope and the file, tell the user the expected time it returns and the page it names (`run_page` when the server serves the run page, else `status_page`), and go on. Wait for each run with `job_status` or `job_result` and `wait_seconds`, as often as it takes: a long stage is never a reason to stop, skip or shorten a run, and only the user stops one (`job_cancel`). A run that passes its upper estimate shows `over_estimate`: tell the user, keep waiting, and do not start other runs to pass the time.

The user's OK first. Before any gate runs, show the user the frozen criteria and the plan (the stages and their estimate, with the run page link) and start no run (`operator_gate`, `gate`) before the user says, in their own words, to go ahead. A case the option is measured on can be shown with `preview`. The run page shows the newest picture of a run while it runs and the film at the end. When the estimate is long (over about an hour), offer the cheaper choices that `preview` and `plan` list (for example the quick certificate only, the grid ladder's two coarsest grids, or a server GPU), each with its estimate; the user chooses, and nothing is blocked by time.

1. `operator_slots`, then `operator_init` with the slot and the option name: it writes the criteria from the
   slot's template. State the formal order, the cases that measure it, the windows, and what must not change.
   Freeze the criteria before any code (`draft=false`, or freeze the draft); changing frozen criteria needs a
   human sign-off. Set the windows from a measurement, not from the template alone: the template's windows suit
   QUICK-like schemes; a limited or nonlinear scheme can show finest-pair orders well above 2 on the template's
   grids (the weno3 example in docs/harness.md needed two revisions for this reason). Measure the existing
   schemes on the same ladders first (`operator_gate` with `gates=["ref.order"]` on an existing option's
   criteria, or the numbers in docs/harness.md), then write windows that a correct implementation meets.
2. Reference layer: the option behind its slot argument, switched on by a command-line option and an
   `ops.default_<option>` context (as `--convection`). `operator_gate` with `gates=["criteria.frozen",
   "ref.order", "ref.order.heldout"]` runs the CPU part.
3. CUDA layer: one point function per arithmetic, kernels only move data; each new `Sub` point has one reference
   function and one test in the slot table.
4. `operator_gate` with `run_suite=true` for the whole pipeline on a machine with the CUDA layer: it also runs the
   full test suite with the option off (`option.off`), sharded over the GPUs present, into `suite/` of the job's
   folder. This is the longest stage (hours: `plan` gives the estimate); wait for it. Then `gate` with `scope="operator"`
   and `suite_run` set to that `suite/` folder, so the gate reads the same run instead of starting another. The
   run belongs to the code it ran on: edit a file of `src`, `cuda` or `tests` after it and `option.off` fails
   until the suite runs again.

## Level-3 checks (all computed by the judge, in this order)

`criteria.frozen` (hash equal to the frozen one); `ref.order` (at least three grids on exact solutions, the
Taylor-Green and ABC flows run with the new option passed explicitly, in space and in time; the order within the
criteria's window); `ref.order.heldout` (the operator's truncation error on random smooth fields from the judge's
seed, unequal axes); `ref.triad` (JVP against differences and the VJP dot-product test of the reference operator,
for every option); `cuda.lockstep` (fp64, CG tolerance 1e-10, random start: relative difference at most 1e-10; bit
for bit for pure data movement); `cuda.triad` for differentiable kernels (forward against reference 1e-12 in fp64,
adjoint dot product 1e-12); `cuda.determinism` (reference repeat and vmap against single bit for bit, device
repeat); `option.off` (the full suite with the option off, on the same code: no failure, every test of the judge
present, the judge's passed tests plus the new ones, the baseline's skips, and no skip whose reason names the option
or a changed file); `regress.catalogue` (quick certificates of the affected validated entries with the option on and off);
`perf.step` (cost per step on one H200, median of three; recorded, not a gate). The path and static scan
(allowed paths; no atomics, fast-math, new architecture or calls into other array libraries) runs in `gate
--scope operator`. A gate that does not apply to the option is listed with `applies: false`. Exit codes: 0 pass, 1 fail,
2 incomplete.

## What to tell the user

A pass does not make the option a default (a human decision) and does not mean it is faster (speed is a separate
measurement, stated for unsteady flows and moving boundaries only). Report the measured orders with their grids,
the cost per step against the old operator, and every miss.
