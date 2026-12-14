#!/usr/bin/env python
"""Fish showcase, single eel: the 3D anguilliform swimmers with the carling and kern_fast gaits swimming
freely from rest (four degrees of freedom), on the core path (``fluidcraft.cuda.swim3d.Swim3D``,
extension ``_fluidcraft_step3d``), module ``fluidcraft.cases.bodies.eel_3d``, entry ``run``.
See examples/showcases/README.md.

    python examples/showcases/fish/run_eel.py --out <folder> [--set 64-128 | --set 256 --gait carling|kern_fast]
                                     [--quick] [--budget <s>] [--dry-run]

Settings are those of the recorded runs: box 4L x 2L x 1L with a window that follows the swimmer in x and y (damping
zones ax=-1.5, wx=0.5, ay=1.0, wy=0.5; z periodic), QUICK convection, 16 periods, speed averaged over [14T, 16T].

* ``--set 64-128``: carling and kern_fast at L/h 64 and 128 and kern_fast at L/h 64 with the CG tolerance 1e-8 (one
  report, as the recorded run; budget 5 700 s, checkpoint every 2 periods).
* ``--set 256 --gait carling`` (or kern_fast): one gait at L/h 256 (1024 x 512 x 256
  cells), frames of the last 2 periods at 24 per period in the recorded view, checkpoint every period. The recorded
  runs were cut into three segments of 5 100 s (``--budget 5100``, then the same command again); without ``--budget``
  the run goes to the end.

A run that stops at its budget resumes from ``<out>/ckpt/<run>/state.npz`` when the same command is given again.
Afterwards the grid study (observed order, extrapolated speed, GCI, literature bands) is computed by
examples/showcases/fish/table_eel.py from every report in ``<out>``. ``--quick``: the module's quick mode (carling,
L/h 32, 0.25 period).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _launch  # noqa: E402

from fluidcraft.cases.bodies import eel_reference_3d  # noqa: E402

MODULE = "fluidcraft.cases.bodies.eel_3d"
NEEDS = ("_fluidcraft_poisson3d", "_fluidcraft_step3d")
WINDOW = "4x2x1:16/ax=-1.5/wx=0.5/ay=1.0/wy=0.5/conv=quick"
RUNS_64_128 = " ".join([f"carling:128:{WINDOW}", f"kern_fast:128:{WINDOW}", f"carling:64:{WINDOW}",
                        f"kern_fast:64:{WINDOW}",
                        f"kern_fast:64:4x2x1:16:float32:reuse:1e-8/ax=-1.5/wx=0.5/ay=1.0/wy=0.5/conv=quick"])
VIEW_256 = "-0.75:2.25/-0.6:0.6/-0.3:0.3"


def stopped_at_budget(report: str) -> bool:
    """Whether the SWV report says the run stopped at its time budget and nothing else failed (exit 1 is then the
    planned stop at a checkpoint, and the same command resumes the run)."""
    if not os.path.exists(report):
        return False
    with open(report) as fh:
        checks = json.load(fh).get("checks", {})
    others = [v for k, v in checks.items() if k != "all_complete"]
    return bool(others) and all(others) and checks.get("all_complete") is False


def steps(a) -> list:
    out = os.path.abspath(a.out)
    ckpt = os.path.join(out, "ckpt")
    if a.quick:
        return [_launch.module_step("quick: carling, L/h 32, 0.25 period", a.python, MODULE,
                                    ["run", "--quick", "--out", os.path.join(out, "quick", "SWV.json")], {},
                                    os.path.join(out, "quick", "SWV.log"))]
    if a.set == "64-128":
        tag = "lh64-128"
        env = {"FLUIDCRAFT_EEL_3D_RUNS": RUNS_64_128, "FLUIDCRAFT_EEL_3D_BUDGET": a.budget or "5700",
               "FLUIDCRAFT_EEL_3D_EVERY": "2", "FLUIDCRAFT_EEL_3D_CKPT": ckpt}
    else:
        if a.gait is None:
            raise SystemExit("--set 256 needs --gait carling or --gait kern_fast")
        gait = a.gait
        tag = f"lh256-{gait}"
        env = {"FLUIDCRAFT_EEL_3D_RUNS": f"{gait}:256:{WINDOW}", "FLUIDCRAFT_EEL_3D_FRAMES": "2",
               "FLUIDCRAFT_EEL_3D_FPP": "24", "FLUIDCRAFT_EEL_3D_VIEW": VIEW_256, "FLUIDCRAFT_EEL_3D_EVERY": "1",
               "FLUIDCRAFT_EEL_3D_CKPT": ckpt}
        if a.budget:
            env["FLUIDCRAFT_EEL_3D_BUDGET"] = a.budget
    report = os.path.join(out, tag, "SWV.json")
    run = _launch.module_step(f"SWV {tag}", a.python, MODULE, ["run", "--out", report], env,
                              os.path.join(out, tag, "SWV.log"))
    run.accept = lambda rc: rc == 1 and stopped_at_budget(report)
    reports = sorted(set(glob.glob(os.path.join(out, "lh*", "SWV.json")) + [report]))
    summary = _launch.tool_step("grid study (examples/showcases/fish/table_eel.py)", a.python, "fish/table_eel.py",
                                ["--swv", *reports, "--out", os.path.join(out, "summary.json")],
                                os.path.join(out, "summary.txt"))
    return [run, summary]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="examples/showcases/fish/run_eel.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--set", default="64-128", choices=("64-128", "256"))
    p.add_argument("--gait", default=None, choices=eel_reference_3d.GAITS, help="with --set 256")
    p.add_argument("--budget", default=None, help="seconds before the run stops at its next checkpoint")
    p.add_argument("--quick", action="store_true")
    _launch.add_common(p)
    a = p.parse_args(argv)
    return _launch.execute(steps(a), a, NEEDS)


if __name__ == "__main__":
    raise SystemExit(main())
