#!/usr/bin/env python
"""Chip-cooling showcase (H11): water through staggered silicon micropillars over a uniformly heated die, flow and
conjugate heat transfer together, on the core path (``fluidcraft.cuda.step3d.Flow3D`` for the flow with QUICK
convection, ``fluidcraft.cuda.heat3d.Heat3D`` for the temperature; extension ``_fluidcraft_step3d``), module
``fluidcraft.cases.heat.chip_micropillars_3d``, entry ``run``. See examples/showcases/README.md.

    python examples/showcases/chip/run.py --out <folder> [--grid base|refined] [--rows 12|24] [--quick] [--dry-run]

Settings are those of the recorded runs: 3.6 L/min per die, the module's fixed case (water at 40 C, 2.3 W/mm2,
silicon 130 W/m K), frames of the last flow-through time kept (``FLUIDCRAFT_MICROPILLARS_FRAMES=1``) and the time budgets
of the recorded runs (base grid 12 rows 9 000 s, 24 rows 27 000 s, refined grid 126 000 s). A run that reaches its
budget leaves a checkpoint in ``<out>`` and resumes when started again with the same settings. The table (and the
grid comparison H11-5 once both grids of 12 rows are in ``<out>``) comes from examples/showcases/chip/table.py.

``--quick``: the module's quick mode (base grid, 12 rows, a 300 s budget; ends with a checkpoint, not with the means).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _launch  # noqa: E402

MODULE = "fluidcraft.cases.heat.chip_micropillars_3d"
NEEDS = ("_fluidcraft_poisson3d", "_fluidcraft_step3d")
GRIDS = {"base": "1", "refined": "2"}                        # cells per 6.25 um: h = 6.25 um and 3.125 um
BUDGET = {("base", 12): "9000", ("base", 24): "27000", ("refined", 12): "126000"}
ENV = {"XLA_PYTHON_CLIENT_ALLOCATOR": "platform"}             # as the recorded runs; the large grids need it


def steps(a) -> list:
    out = os.path.abspath(a.out)
    if a.quick:
        env = {**ENV, "FLUIDCRAFT_MICROPILLARS_DIR": os.path.join(out, "quick")}
        return [_launch.module_step("quick: base grid, 12 rows, 300 s", a.python, MODULE,
                                    ["run", "--quick", "--out", os.path.join(out, "quick", "H11.json")], env,
                                    os.path.join(out, "quick", "H11.log"))]
    key = (a.grid, a.rows)
    if key not in BUDGET:
        raise SystemExit(f"no recorded run for --grid {a.grid} --rows {a.rows}; recorded: "
                         + ", ".join(f"--grid {g} --rows {r}" for g, r in BUDGET))
    tag = f"{a.grid}_r{a.rows}"
    env = {**ENV, "FLUIDCRAFT_MICROPILLARS_GRIDS": GRIDS[a.grid], "FLUIDCRAFT_MICROPILLARS_ROWS": str(a.rows),
           "FLUIDCRAFT_MICROPILLARS_BUDGET": a.budget or BUDGET[key], "FLUIDCRAFT_MICROPILLARS_FRAMES": "1",
           "FLUIDCRAFT_MICROPILLARS_DIR": os.path.join(out, tag)}
    report = os.path.join(out, tag, "H11.json")
    run = _launch.module_step(f"H11, {a.grid} grid, {a.rows} rows", a.python, MODULE, ["run", "--out", report], env,
                              os.path.join(out, tag, "H11.log"))
    reports = sorted(set(glob.glob(os.path.join(out, "*_r*", "H11.json")) + [report]))   # this run and earlier ones
    table = _launch.tool_step("headline table (examples/showcases/chip/table.py)", a.python, "chip/table.py",
                              [*reports, "--out", os.path.join(out, "h11_table.json")],
                              os.path.join(out, "h11_table.txt"))
    return [run, table]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="examples/showcases/chip/run.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--grid", default="base", choices=sorted(GRIDS), help="base: h = 6.25 um; refined: 3.125 um")
    p.add_argument("--rows", type=int, default=12, choices=(12, 24), help="rows of pillars along the flow")
    p.add_argument("--budget", default=None, help="seconds of stepping per launch (default: the recorded budget)")
    p.add_argument("--quick", action="store_true")
    _launch.add_common(p)
    a = p.parse_args(argv)
    return _launch.execute(steps(a), a, NEEDS)


if __name__ == "__main__":
    raise SystemExit(main())
