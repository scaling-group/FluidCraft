#!/usr/bin/env python
"""Heart showcase: the left heart (ventricle with the wall motion of a volunteer's cine MRI, left atrium, aorta, open
mitral leaflets as a funnel) at Re 4693, on the core path (``fluidcraft.cuda.deform3d.Deform3D``, extension
``_fluidcraft_step3d``), module ``fluidcraft.cases.bodies.left_heart_3d``, case ``run``. See examples/showcases/README.md.

    python examples/showcases/heart/run.py --data <MRI folder> --out <folder> [--level G1|G2|both] [--quick] [--geom]
                                  [--cache <folder>] [--dry-run]

The data come from examples/showcases/heart/fetch_data.py. Settings are those of the recorded runs: ``--step 2 --mitral funnel
--re 4693 --dense 1``, 8 cycles from rest, the module's time filter (spline 2e-7), CG mode ``compute``; G1 with a
25 000 s budget, G2 with 40 000 s per segment. G2 runs as recorded: a first segment with the default acceptance gate of
the CG guard, then (when the guard stops it) a continuation from its last checkpoint with ``--cg-accept 100``; when the
first segment finishes on its own, the continuation is skipped. The headline table (G1 against G2, phase means over
cycles 3-8) is then computed by examples/showcases/heart/table.py from G1 and the G2 segments.

``--quick``: G1 for 0.1 cycle without dense frames (a check that the build, the data and the tables work; about
360 steps). ``--geom``: first the geometry checks of the reference layer (``lv2 geom``), which also build and cache
the distance tables.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _launch  # noqa: E402

MODULE = "fluidcraft.cases.bodies.left_heart_3d"
CASE = ["--step", "2", "--mitral", "funnel", "--re", "4693"]
NEEDS = ("_fluidcraft_poisson3d", "_fluidcraft_step3d")
BUDGET = {"G1": "25000", "G2": "40000"}


def finished(folder: str, level: str) -> bool:
    path = os.path.join(folder, f"lv2_{level}.json")
    if not os.path.exists(path):
        return False
    with open(path) as fh:
        return json.load(fh).get("status") == "done"


def steps(a) -> list:
    out = os.path.abspath(a.out)
    data = os.path.abspath(a.data)
    cache = os.path.abspath(a.cache or os.path.join(out, "cache"))
    env = {"FLUIDCRAFT_FIELDS_DIR": os.path.join(out, "fields")}
    common = [*CASE, "--data", data, "--cache", cache]
    st = []
    if a.geom:
        st.append(_launch.module_step("geometry checks (lv2 geom, G1)", a.python, MODULE,
                                      ["geometry", *common, "--level", "G1", "--out", os.path.join(out, "geom", "geom.json")],
                                      env, os.path.join(out, "geom", "geom.log")))
    if a.quick:
        st.append(_launch.module_step("quick: G1, 0.1 cycle", a.python, MODULE,
                                      ["run", *common, "--level", "G1", "--cycles", "0.1", "--budget", "3600",
                                       "--out", os.path.join(out, "quick")], env, os.path.join(out, "quick.log")))
        return st
    levels = ["G1", "G2"] if a.level == "both" else [a.level]
    if "G1" in levels:
        st.append(_launch.module_step("G1, 8 cycles", a.python, MODULE,
                                      ["run", *common, "--dense", "1", "--level", "G1", "--cycles", "8", "--budget",
                                       BUDGET["G1"], "--out", os.path.join(out, "G1")], env,
                                      os.path.join(out, "G1.log")))
    if "G2" in levels:
        first, second = os.path.join(out, "G2a"), os.path.join(out, "G2b")
        seg1 = _launch.module_step("G2, first segment (default CG acceptance gate)", a.python, MODULE,
                                   ["run", *common, "--dense", "1", "--level", "G2", "--cycles", "8", "--budget",
                                    BUDGET["G2"], "--out", first], env, os.path.join(out, "G2a.log"))
        # the recorded first segment was stopped by the CG guard (exit 1) and left checkpoint_last.npz to continue from
        seg1.accept = lambda rc: rc == 1 and os.path.exists(os.path.join(first, "checkpoint_last.npz"))
        st.append(seg1)
        cont = _launch.module_step("G2, continuation from the last checkpoint with --cg-accept 100 (skipped when the "
                                   "first segment finished)", a.python, MODULE,
                                   ["run", *common, "--cg-accept", "100", "--dense", "1", "--level", "G2", "--cycles",
                                    "8", "--budget", BUDGET["G2"], "--resume",
                                    os.path.join(first, "checkpoint_last.npz"), "--out", second], env,
                                   os.path.join(out, "G2b.log"))
        cont.skip = lambda: finished(first, "G2")
        st.append(cont)
    if levels == ["G1", "G2"]:
        def s2c_argv(g2):
            return [a.python, os.path.join(_launch.SHOWCASES, "heart", "table.py"), "--runs", os.path.join(out, "G1"), g2,
                    "--out", os.path.join(out, "s2c"), "--mri", data]

        s2c = _launch.Step("headline table (examples/showcases/heart/table.py; G2a alone when the first segment finished)",
                           s2c_argv(f"{first}+{second}"), log=os.path.join(out, "s2c.log"))
        s2c.argv_fn = lambda: s2c_argv(first if finished(first, "G2") else f"{first}+{second}")
        st.append(s2c)
    return st


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="examples/showcases/heart/run.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--data", required=True, help="the MRI folder of figshare 24615102 (fetch_data.py prints it)")
    p.add_argument("--cache", default=None, help="folder of the distance tables (default <out>/cache)")
    p.add_argument("--level", default="both", choices=("G1", "G2", "both"))
    p.add_argument("--quick", action="store_true", help="G1 for 0.1 cycle")
    p.add_argument("--geom", action="store_true", help="run the geometry checks (lv2 geom) first")
    _launch.add_common(p)
    a = p.parse_args(argv)
    if not a.dry_run and not os.path.exists(os.path.join(a.data, "time-resolved", "timepoints.csv")):
        p.error(f"{a.data} is not the MRI folder (no time-resolved/timepoints.csv); run fetch_data.py first")
    return _launch.execute(steps(a), a, NEEDS)


if __name__ == "__main__":
    raise SystemExit(main())
