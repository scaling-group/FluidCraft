# Recorded demonstration: an agent uses the harness end to end

One session in which an agent (Claude Code) takes a fluid-dynamics question, finds the nearest validated case
with `fluidcraft advise`, reads it with `fluidcraft info`, changes the case following the skill
`skills/fluidcraft-adapt-case`, and certifies the changed case with `fluidcraft certify --quick`. Everything ran
on a laptop CPU with the JAX reference layer (fp64); no GPU was used.

Files in this folder:

| File | What |
|---|---|
| `session.log` | every command as run, its output, exit code and wall time (long JSON trimmed, with a note at each cut) |
| `change.diff` | the change to `src/fluidcraft/cases/bodies/oscillating_cylinder_2d.py` |
| `certificate.json` | the certificate of the changed case, (Re 35, KC 1), quick mode |

The change is kept only as `change.diff`; it was reverted after the recording and is not part of the
source tree. To replay it: `git apply docs/demo/change.diff`.

Placeholders: `<host>` replaces the machine name in the certificates' `environment.host` field, and
`<recorder>/` the folder of the recorder's own helper scripts (outside the repository). Commands ran from the
repository root as `python -m fluidcraft.cli ...`, which is the entry point of the `fluidcraft` command,
with `PYTHONPATH=src`. Environment: JAX 0.12.0.1 on one CPU device, x64 on, Python 3.13.12.

## The request

> I want to know the in-line force on a cylinder that oscillates in still water at a low Keulegan-Carpenter number,
> Re 35 and KC 1. Is your solver any good for that, what would a run cost, and can you show me it works?

## Transcript

Wall times are those of the whole command (interpreter start, JAX compilation and the run).

| Step | Command | Wall time | Result |
|---|---|---|---|
| 0a | `fluidcraft list` (set-up check) | 3.6 s | 269 cases |
| 0b | `fluidcraft certify taylor-green-abc --quick` (set-up check) | 6.9 s | pass, observed orders 2.00 (space), 2.02 (time) |
| 1 | `fluidcraft advise "2D cylinder oscillating in fluid at rest, Re 35, KC 1, 2% on the force"` | 1.9 s | first match `oscillating-cylinder-2d` (validated) |
| 2 | `fluidcraft info oscillating-cylinder-2d` | 3.2 s, rerun 3.5 s | entry and docstring (see the note on the rerun below) |
| 3 | `fluidcraft score oscillating_cylinder_2d.run --quick --out demo_out/score_before.json` | 52.9 s | passed; the anchor's quick run before any change |
| 4a | the change (three edits) | under a minute, not timed | `change.diff` |
| 4b | `python -m pytest tests/suite/test_oscillating_cylinder_2d.py -q` | 637.1 s | 8 passed |
| 5a | `FLUIDCRAFT_OSCILLATING_CYLINDER_CASE=re35kc1 fluidcraft certify oscillating-cylinder-2d --quick --out demo_out/cert_re35kc1.json` | 41.5 s | **pass** |
| 5b | `fluidcraft certify oscillating-cylinder-2d --quick --out demo_out/cert_re100kc5.json` | 54.3 s | pass |
| 5c | `fluidcraft score oscillating_cylinder_2d.run --quick --out demo_out/score_after.json` | 54.0 s | passed |
| 5d | compare the reports of steps 3 and 5c | 0.1 s | equal apart from wall-clock and environment fields |
| 5e | `FLUIDCRAFT_OSCILLATING_CYLINDER_CASE=re35kc1 fluidcraft score oscillating_cylinder_2d.run --quick --out demo_out/score_re35kc1.json` | 41.4 s | the quick numbers of (35, 1) |
| 6 | `fluidcraft advise --spec demo_out/spec.json` | 1.9 s | cost estimate for a full run |

The session took 17 minutes from the first command to the last; the module's tests (step 4b) took 10.6 of them.

### Step 1: advise

```
Problem as read: geometry=cylinder, dim=2, Re=35.0, body=prescribed, target_error=0.02, heat=none

1. oscillating-cylinder-2d: Cylinder oscillating in line in fluid at rest (Re 100, KC 5)  [validated; judged against its sources]
   why: same geometry (cylinder); 2D; same body motion (prescribed); Re 35 inside the recorded Re 35 to 100
   run: fluidcraft score oscillating_cylinder_2d.run
   grid: no recorded grid ladder with errors; see the entry's validated grids
   recorded (recorded): D/h 128 (2048^2 stored cells); JAX reference layer; cells 4.1943e+06, ms_per_step 36.21
   misses: Without the wall shift the inertia coefficient does not converge.

2. schaefer-turek-2d: ... [validated]   (body fixed, not prescribed)
3. turek-hron-cfd-2d: ...   [report-only]  (body fixed, not prescribed)

CUDA layer: built for sm_90, tested on H200 (every recorded cost is one H200). Other GPUs and CPUs: only the JAX
reference layer runs; no timing on record there (no measurement).
```

(Matches 2 and 3 shortened here; in full in `session.log`.)

*Decision.* All three matches were read. Only the first has the same body motion (a prescribed oscillation in fluid
at rest); the other two are fixed cylinders in a channel. No steady-flow note was printed, which is right: the
flow is unsteady. So the anchor is `oscillating-cylinder-2d`. Its recorded cost is for one H200; this laptop runs the
reference layer only, with no timing on record, so any timing from this session is a laptop number and nothing
more.

### Step 2: info

The entry is validated for (Re, KC) = (100, 5): c_d and c_i against four sources, -0.20% and +0.69% from
Dütsch et al. (1998) after a measured domain correction, second order over four grids up to D/h 128, with the
wall shift. The recorded miss: without the wall shift the inertia coefficient does not converge. The knob listed
is the module's own spec (`Re, KC, D/h`, "recorded: Re 100 KC 5, D/h up to 128; Re 35 KC 1").

The docstring shows two things that decide the next step. First, the module already holds (35, 1) as a case
(`PARAMETERS["re35kc1"]`) with two reference entries: the computation of Dütsch et al. (1998, table 2: c_d 5.39,
c_i 1.36) and Wang's (1968) small-KC theory as Dütsch et al. quote it (c_d 4.848, c_i 1.382). Second, `run()`,
which `score` and `certify` call, always runs (100, 5).

*Decision.* The catalogue judges only (100, 5). Re 35 is inside the recorded Re range, but (35, 1) has no judged
entry, so whatever comes out of this session for (35, 1) is reported, not judged. The skill says to prefer a case's
own knobs over editing its module. The module's own command already reaches (35, 1)
(`python -m fluidcraft.cases.bodies.oscillating_cylinder_2d --out-dir DIR case=re35kc1,d=16,L=7.75,periods=1`), but `certify --quick` goes
through `run()`, which has no such knob. So the smallest change is a knob on `run()`, with the old case as
the default.

*Recorder note.* The first `info` call printed the ü of "Dütsch" in the console's code page, which the recorder
decoded as two replacement characters and then failed to echo. The command itself had exited 0. It was rerun with
`PYTHONIOENCODING=utf-8`; the two outputs differ only in that line (both are in `session.log`). Every later
command ran with that setting.

### Step 3: run small before changing anything

Following the skill ("`fluidcraft score <case> --quick` first"), the anchor's quick mode was scored before the
change: D/h 16 in a 7.75 D box (128^2 stored cells), one period after the quarter-period start (1,035 steps), QUICK
convection, no wall shift. It passed (`ran`, `finite`), with 26.2 ms per step after 21.2 s of compilation. This
report is also the baseline for checking that the default path is unchanged.

### Step 4: the change

```diff
@@ -67,6 +67,7 @@ from __future__ import annotations
 import argparse
 import json
 import math
+import os
 import platform
 import sys
 import time
@@ -575,17 +576,23 @@ def environment() -> dict:
 def run(quick: bool = False) -> dict:
-    """``fluidcraft score oscillating_cylinder_2d.run``: (100, 5) on D/h = 16 and 32 (quick: one short coarse run). Reported, not judged."""
+    """``fluidcraft score oscillating_cylinder_2d.run``: (100, 5) on D/h = 16 and 32 (quick: one short coarse run). Reported, not judged.
+
+    ``FLUIDCRAFT_OSCILLATING_CYLINDER_CASE`` picks another key of ``PARAMETERS`` (default ``re100kc5``, the recorded case).
+    """
+    case = os.environ.get("FLUIDCRAFT_OSCILLATING_CYLINDER_CASE", "re100kc5")
+    if case not in PARAMETERS:
+        raise ValueError(f"FLUIDCRAFT_OSCILLATING_CYLINDER_CASE={case!r}; have {sorted(PARAMETERS)}")
     if quick:
-        sims = [simulate("re100kc5", 16, domain=7.75, periods=1)]
+        sims = [simulate(case, 16, domain=7.75, periods=1)]
     else:
-        sims = [simulate("re100kc5", d) for d in (16, 32)]
+        sims = [simulate(case, d) for d in (16, 32)]
     ...
-            "reference": REFERENCE["re100kc5"], "checks": checks, "passed": all(checks.values())}
+            "reference": REFERENCE[case], "checks": checks, "passed": all(checks.values())}
```

(Full diff with context in `change.diff`.) The knob follows the pattern of the other cases' environment knobs
(`FLUIDCRAFT_SCHAEFER_TUREK_2D_LEVELS`). The wall-shift knob the script lists as optional was left out to
keep the change small; for a reportable number it is needed (step 6).

*Decision.* The existing tests of the module (step 4b, 8 passed) test the prescribed-motion step, the force
analysis, the grids and the checkpoints; none of them calls `run()`. So they show the module still works, but not
that the default of the new knob is the old case. That was shown directly instead: the quick report of the default
was scored again after the change (step 5c) and compared field by field with the one from before the change
(step 5d). Leaving out the wall-clock fields (`seconds`, `compile_seconds`, `ms_per_step`, `ns_per_cell_step`) and
the environment, the two reports are equal, down to the last digit of c_d = 2.310203516453426,
c_i = 1.4620404293293339 and the divergence 4.87e-14.

### Step 5: certify

Certificate of the changed case (`certificate.json`):

```json
{
 "certificate": "fluidcraft-certificate/1",
 "case": "oscillating_cylinder_2d.run",
 "catalogue_id": "oscillating-cylinder-2d",
 "catalogue_status": "validated",
 "mode": "quick",
 "source": "run",
 "checks": [
  {"name": "ran", "value": true, "threshold": "the case returned a report", "verdict": "pass"},
  {"name": "finite",
   "value": {"source": "the case's checks and the quick rule", "flags": {"finite": true}},
   "threshold": "every final state and listed result finite", "verdict": "pass"},
  {"name": "quick_reference", "value": null, "threshold": null, "verdict": "n/a",
   "note": "no quick-grid reference on record for this case"}
 ],
 "verdict": "pass",
 "convection_default": "quick",
 "environment": {"jax": "0.12.0.1", "backend": "cpu", "devices": ["cpu:0"], "x64": true,
                 "python": "3.13.12", "host": "<host>"},
 "seconds": 38.2269929000031,
 "report_sha256": "bdc4286182cbb1aa68c2571ff62cf9ca811af88c1b78597ffb75a129da1be9ae",
 "says": "the run is healthy by these checks; validation is the catalogue entry with its sources"
}
```

(Shown here with each check on one line; the file is the certificate as written, with the host replaced.) The
certificate of the default case (step 5b) has the same three checks and verdict `pass`, in 51.0 s of run time
(printed in full in `session.log`).

*Reading the certificate.* The run started, returned a report and stayed finite; there is no quick-grid reference
for this case, so the third check is `n/a` with the reason. The verdict `pass` means the run is healthy by these
checks. It says nothing about how close c_d and c_i are to their sources.

Two things in the certificate need care. It does not name the (Re, KC) that ran: the header is the anchor's, and
`catalogue_status: "validated"` is the status of the (100, 5) entry, not of this run. A reader of the certificate
alone could not tell that (35, 1) ran. That is why step 5e scored the same variant and read the case from the
report: `b3_re35kc1_d16_L7.75_p1_quick`, Re 35, KC 1, 480 steps per period, 600 steps. The wall times agree with
that too (41 s for 600 steps against 54 s for the default's 1,035).

The quick numbers of (35, 1), reported, not judged: on D/h 16 in a 7.75 D box, over the first full period only,
QUICK convection, no wall shift, c_d = 5.07 and c_i = 1.437. Against Dütsch et al. (table 2) that is -6.0% and
+5.7%; against Wang's theory +4.5% and +4.0%. These differences say little: one coarse grid, the first period
after the start (the recorded runs use ten), a box half the recorded width, and no wall shift, without which the
inertia coefficient does not converge on this case.

### Step 6: cost quote and the next step

A run worth reporting would follow the validated recipe of the anchor: the 15.5 D box, ten periods, the wall shift
on. At D/h 128 that is 2048^2 stored cells and 3,792 steps per period, 38,868 steps with the quarter-period start.

```
$ fluidcraft advise --spec demo_out/spec.json
  # spec.json: {"geometry": "cylinder", "dim": 2, "body": "prescribed", "Re": 35, "cells": 4194304, "steps": 38868}
1. oscillating-cylinder-2d: ... [validated; judged against its sources]
   cost: about 0.391 GPU hours on one H200 (estimate scaled from a recorded run (D/h 128 (2048^2 stored cells); JAX reference layer))
```

The estimate is the recorded 36.21 ms per step times 38,868 steps (1,407 s); it is an estimate, for one H200
running the reference layer. The agent's closing answer to the user:

- The nearest validated case is the same flow at (Re 100, KC 5), judged against four sources. (Re 35, KC 1) is
  inside its recorded Re range but has no judged entry, so a result there is reported, not judged, against the two
  references the module holds (Dütsch et al. 1998, table 2, and Wang's theory as they quote it).
- The case now runs at (35, 1) through one environment knob, the default unchanged, and its quick run is healthy
  by the certificate's checks. The quick numbers are not a result.
- For a number to report: three grids with a refinement ratio of at least 1.3 (for example D/h 64, 96, 128), the
  wall shift on (`shift=1` in the module's spec), ten periods, then the observed order, Richardson extrapolation
  and the grid convergence index, and `fluidcraft certify oscillating-cylinder-2d --report <report.json>` on each full
  run. The finest grid is about 0.4 GPU hours on one H200 by the estimate above; on a CPU only the reference
  layer runs, with no timing on record.

## What this shows and what it does not

It shows the harness used as designed, on a CPU, by an agent: advise ranked the right anchor first and gave its
status, miss and hardware line; info carried the docstring with the module's references; the skill's rule for a
changed case (a knob whose default is the old value) was followed and the default checked field by field against a report from
before the change; certify ran the changed case and returned a passing certificate whose `says` line states its scope.

It is one session with one change to a case, on quick coarse runs. The certificate of a quick run is a health check,
not a validation, and the (35, 1) numbers above are reported from one coarse grid, not judged. New compositions,
new operators and the CUDA layer were not part of this session.
