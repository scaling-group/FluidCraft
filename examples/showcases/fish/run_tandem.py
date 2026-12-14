#!/usr/bin/env python
"""Fish showcase, tandem eels: two swimmers with the Kern fast gait in line, centres 1.5 L apart, each free in four degrees of freedom,
on the 3D core's swimmers (``fluidcraft.cuda.swim3d``, extension ``_fluidcraft_step3d``), module
``fluidcraft.cases.bodies.eel_school_3d``, entry ``tandem_pair``. See examples/showcases/README.md.

    python examples/showcases/fish/run_tandem.py --out <folder> [--run inphase128|behind128|set64|single128|all] [--quick]
                                        [--dry-run]

Settings are those of the recorded runs: box 6L x 4L x 1L whose window follows the leader (body 0) with damping
zones in x and y (the y zones 2 L either side of the leader), z periodic, QUICK convection, 20 periods.

* ``inphase128``: the pair in phase at L/h 128, frames every 0.25 period from 8T;
* ``behind128``: the pair with the follower 0.5 period behind, L/h 128;
* ``set64``: the single fish and the pair in phase at L/h 64, frames every 0.125 period from 8T;
* ``single128``: the single fish in the same window at L/h 128.

Frames go to ``<out>/<run>/fields`` (render with examples/showcases/fish/render_swim.py). The in-wake table (each fish against the single
fish of the same grid, over the last two whole periods before the follower's lateral offset first exceeds 0.1 L)
comes from examples/showcases/fish/table_tandem.py over every report in ``<out>``. ``--quick``: the module's quick mode (L/h 32, one
period) for the single fish and the pair in the same window.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _launch  # noqa: E402

MODULE = "fluidcraft.cases.bodies.eel_school_3d"
NEEDS = ("_fluidcraft_step3d",)
COMMON = {"FLUIDCRAFT_EEL_SCHOOL_TEND": "20", "FLUIDCRAFT_EEL_SCHOOL_FOLLOW": "0", "FLUIDCRAFT_EEL_SCHOOL_AY": "2.0",
          "XLA_PYTHON_CLIENT_ALLOCATOR": "platform"}
RUNS = {
    "inphase128": {"FLUIDCRAFT_EEL_SCHOOL_RES": "128", "FLUIDCRAFT_EEL_SCHOOL_RUNS": "tandem2_y4:0/0", "FLUIDCRAFT_EEL_SCHOOL_FRAMES": "0.25",
                   "FLUIDCRAFT_EEL_SCHOOL_FRAMES_FROM": "8"},
    "behind128": {"FLUIDCRAFT_EEL_SCHOOL_RES": "128", "FLUIDCRAFT_EEL_SCHOOL_RUNS": "tandem2_y4:0/-0.5"},
    "set64": {"FLUIDCRAFT_EEL_SCHOOL_RES": "64", "FLUIDCRAFT_EEL_SCHOOL_RUNS": "single_y4 tandem2_y4:0/0",
              "FLUIDCRAFT_EEL_SCHOOL_FRAMES": "0.125", "FLUIDCRAFT_EEL_SCHOOL_FRAMES_FROM": "8"},
    "single128": {"FLUIDCRAFT_EEL_SCHOOL_RES": "128", "FLUIDCRAFT_EEL_SCHOOL_RUNS": "single_y4"},
}


def steps(a) -> list:
    out = os.path.abspath(a.out)
    if a.quick:
        env = {"FLUIDCRAFT_EEL_SCHOOL_FOLLOW": "0", "FLUIDCRAFT_EEL_SCHOOL_AY": "2.0", "XLA_PYTHON_CLIENT_ALLOCATOR": "platform",
               "FLUIDCRAFT_EEL_SCHOOL_RUNS": "single_y4 tandem2_y4:0/0",
               "FLUIDCRAFT_FIELDS_DIR": os.path.join(out, "quick", "fields")}
        return [_launch.module_step("quick: single and pair, L/h 32, 1 period", a.python, MODULE,
                                    ["tandem_pair", "--quick", "--out", os.path.join(out, "quick", "MBP.json")], env,
                                    os.path.join(out, "quick", "MBP.log"))]
    names = list(RUNS) if a.run == "all" else [a.run]
    st, reports = [], set(glob.glob(os.path.join(out, "*", "MBP.json")))
    reports.discard(os.path.join(out, "quick", "MBP.json"))
    for name in names:
        report = os.path.join(out, name, "MBP.json")
        reports.add(report)
        env = {**COMMON, **RUNS[name], "FLUIDCRAFT_FIELDS_DIR": os.path.join(out, name, "fields")}
        st.append(_launch.module_step(f"MBP {name}", a.python, MODULE, ["tandem_pair", "--out", report], env,
                                      os.path.join(out, name, "MBP.log")))
    st.append(_launch.tool_step("in-wake table (examples/showcases/fish/table_tandem.py)", a.python, "fish/table_tandem.py",
                                [*sorted(reports), "--out", os.path.join(out, "school.png"),
                                 "--table", os.path.join(out, "school_table.json")],
                                os.path.join(out, "school_table.txt")))
    return st


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="examples/showcases/fish/run_tandem.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--run", default="all", choices=(*RUNS, "all"))
    p.add_argument("--quick", action="store_true")
    _launch.add_common(p)
    a = p.parse_args(argv)
    return _launch.execute(steps(a), a, NEEDS)


if __name__ == "__main__":
    raise SystemExit(main())
