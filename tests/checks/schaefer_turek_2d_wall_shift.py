"""Wall-shift variants of the Schaefer-Turek channel (:mod:`fluidcraft.cases.flows.schaefer_turek_2d`).

BDIM with and without the sigma-dependent shift of the signed distance, tests 2D-1 and 2D-2 on grid levels 0 to 2
(the quick run: level -1), with the orders of every quantity against the reference interval. A study of the
immersion, not a scored case.

    python -m tests.checks.schaefer_turek_2d_wall_shift [--quick] [--out FILE]
"""

from __future__ import annotations

import jax

from fluidcraft.cases.common import convection_scheme as _conv
from fluidcraft.cases.flows.schaefer_turek_2d import REFERENCE, _case_orders, _row

# BDIM with and without the sigma-dependent shift of the signed distance, levels 0 to 2.
VARIANTS_SHIFT = (
    ("bdim", {"scheme": "bdim"}, (0, 1, 2)),
    ("bdim_shift", {"scheme": "bdim", "wall_shift": True}, (0, 1, 2)),
)


def wall_shift(quick: bool = False, variants=VARIANTS_SHIFT,
               case_name: str = "tests.checks.schaefer_turek_2d_wall_shift") -> dict:
    """Both tests for every variant, the histories dropped from the rows."""
    out = []
    for name, opts, levels in variants:
        if quick:
            levels = (-1,)
        entry = {"variant": name, "options": opts, "results": {}, "orders": {}}
        for case in ("2D-1", "2D-2"):
            rows = [dict(_row(level, case, quick, **dict(opts)), variant=name) for level in levels]
            for r in rows:
                r.pop("history", None)
                r.pop("history_last_second", None)
            entry["results"][case] = rows
            entry["orders"][case] = _case_orders(case, rows) if len(rows) > 1 else {}
        out.append(entry)
    return {"case": case_name, "impl": "ref", "quick": quick, "variants": out,
            "reference": REFERENCE, "checks": {}, "passed": True}


CASES = {"wall_shift": wall_shift}


@_conv.entry
def main(argv=None) -> int:
    import argparse
    import json

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.schaefer_turek_2d_wall_shift",
                                     description="wall-shift variants of the Schaefer-Turek channel")
    parser.add_argument("--quick", action="store_true", help="grid level -1 only")
    parser.add_argument("--out", help="write the JSON report to this file")
    args = parser.parse_args(argv)
    report = _conv.stamp(wall_shift(quick=args.quick))
    text = json.dumps(report, indent=2, default=float)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
