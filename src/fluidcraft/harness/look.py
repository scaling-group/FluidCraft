"""The first look (``fluidcraft look <case | case.toml>``, the tool ``look``): the case's coarsest grid for a
short physical time, long enough for the flow to form (the sphere's wake: t = 12 diameters over U), with frames
written densely (``FLUIDCRAFT_FRAME_EVERY`` 0.05, ``FLUIDCRAFT_FRAME_SECONDS`` 2 unless set) and the film at the
end. It is the first thing to run after the user's OK: seconds to a few minutes even on a laptop's reference
layer. It is not a certificate: its report says ``look: true`` and the run page shows it as "first look, coarse
grid: for seeing the flow, not a result".

A bench module offers it through ``LOOK = {case: function(spec) -> report}`` and ``LOOK_PLAN = {case:
function(values) -> [{label, cells, steps}]}`` (for ``fluidcraft plan``); cases without them say so.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from .. import case_registry

FRAME_EVERY, FRAME_SECONDS = "0.05", "2"
NOT_A_RESULT = "first look, coarse grid: for seeing the flow, not a result"


def _target(target: str, root: Path):
    """``(bench, spec dict or None)`` of a catalogue id or a case.toml."""
    from . import spec as spec_mod

    path = Path(target)
    if not path.is_absolute():
        path = root / path
    if path.suffix == ".toml" and path.exists():
        cs = spec_mod.load(path)
        spec = cs.spec()
        if cs.geometry and "program" in cs.geometry:
            prog = str(cs.geometry["program"])
            if prog.endswith(".py") and not Path(prog).is_absolute():
                spec["geometry"] = dict(spec["geometry"], program=str((path.parent / prog).resolve()))
        return cs.bench, spec
    from ..geometry import case_geometry

    return case_geometry.find(target).case, None


def look(target: str, root=".") -> dict:
    root = Path(root).resolve()
    bench, spec = _target(target, root)
    module, case = bench.split(".", 1)
    mod = case_registry.module(module)
    fn = (getattr(mod, "LOOK", None) or {}).get(case)
    if fn is None:
        raise ValueError(f"{bench} has no first look yet; run its quick certificate instead")
    os.environ.setdefault("FLUIDCRAFT_FRAME_EVERY", FRAME_EVERY)
    os.environ.setdefault("FLUIDCRAFT_FRAME_SECONDS", FRAME_SECONDS)
    report = fn(spec)
    report.update(look=True, says=NOT_A_RESULT, target=str(target))
    return report


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="fluidcraft look", description="the first look: the case's coarsest grid for "
                                 "a short time, with frames and a film (seconds to minutes; not a certificate)")
    ap.add_argument("target", help="a catalogue id or a case.toml")
    ap.add_argument("--root", type=Path, default=Path("."))
    from .ladder import add_output_flags, apply_output

    add_output_flags(ap)
    a = ap.parse_args(argv)
    apply_output(a.history_dt, a.frame_dt, a.state_every)
    import jax

    jax.config.update("jax_enable_x64", True)
    rep = look(a.target, a.root)
    print(json.dumps(rep, indent=1, default=str))
    return 0 if rep.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
