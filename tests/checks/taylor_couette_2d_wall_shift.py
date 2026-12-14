"""Wall-shift variants of the Taylor-Couette flow (:mod:`fluidcraft.cases.flows.taylor_couette_2d`).

BDIM with the sigma-dependent shift of the signed distance (``measure(..., wall_sigma)``) against plain BDIM, at
three sigmas and two kernel widths, each on its own family of grids (:func:`taylor_couette_2d.run_grid`); the
observed orders of every error norm per variant. A study of the immersion, not a scored case.

    python -m tests.checks.taylor_couette_2d_wall_shift [--quick] [--out FILE]
"""

from __future__ import annotations

import jax

from fluidcraft.cases.common import convection_scheme as _conv
from fluidcraft.cases.common.convergence import observed_orders
from fluidcraft.cases.flows.taylor_couette_2d import ORDER_KEYS, run_grid

# BDIM with the sigma-dependent shift of the signed distance (measure(..., wall_sigma)) against
# plain BDIM, at three sigmas and two kernel widths.
VARIANTS_SHIFT = (
    ("once", {"corrector": "once"}, (32, 64, 128, 256)),
    ("once_shift", {"corrector": "once", "wall_shift": True}, (32, 64, 128, 256)),
    ("once_sigma0.05", {"corrector": "once", "safety": 0.05}, (32, 64, 128, 256)),
    ("once_shift_sigma0.05", {"corrector": "once", "safety": 0.05, "wall_shift": True},
     (32, 64, 128, 256)),
    ("once_sigma0.01", {"corrector": "once", "safety": 0.01}, (32, 64, 128)),
    ("once_shift_sigma0.01", {"corrector": "once", "safety": 0.01, "wall_shift": True},
     (32, 64, 128)),
    ("once_eps2", {"corrector": "once", "eps_cells": 2.0}, (32, 64, 128, 256)),
    ("once_eps2_shift", {"corrector": "once", "eps_cells": 2.0, "wall_shift": True},
     (32, 64, 128, 256)),
)


def wall_shift(quick: bool = False, variants=VARIANTS_SHIFT,
               case: str = "tests.checks.taylor_couette_2d_wall_shift") -> dict:
    """Every variant on its grids (the first two grids with ``quick``)."""
    out = []
    for name, opts, ns in variants:
        if quick:
            ns = ns[:2]
        rows = [dict(run_grid(n, **opts), variant=name) for n in ns]
        out.append({"variant": name, "options": opts, "grids": rows,
                    "orders": {k: observed_orders([r[k] for r in rows]) for k in ORDER_KEYS}})
    return {"case": case, "impl": "ref", "quick": quick, "variants": out,
            "grids": [r for v in out for r in v["grids"]],
            "checks": {}, "passed": True}


CASES = {"wall_shift": wall_shift}


@_conv.entry
def main(argv=None) -> int:
    import argparse
    import json

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.taylor_couette_2d_wall_shift",
                                     description="wall-shift variants of the Taylor-Couette flow")
    parser.add_argument("--quick", action="store_true", help="the first two grids of every variant")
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
