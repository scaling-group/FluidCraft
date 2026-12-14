"""Field snapshots of benchmark runs, kept for inspection.

A benchmark calls :func:`save` with the final state of a run. Nothing happens
unless the environment variable ``FLUIDCRAFT_FIELDS_DIR`` names a folder (a run
gives it a folder of its own). Each snapshot is one
compressed ``.npz`` file with float32 arrays and the geometry needed to place
them:

* ``u0``, ``u1`` (``u2``): MAC velocity components, ``u_d`` on the lower d-face;
* ``p`` (optional): a cell-centred pressure or potential;
* ``sdf`` (optional): the body's signed distance at the cell centres
  (positive in the fluid), whose zero contour is the outline;
* ``h``, ``origin`` (coordinates of the corner of stored cell 0), ``lo`` and
  ``hi`` (the interior cells, so that ghost layers can be cropped), ``time``;
* ``meta``: a JSON string with whatever the benchmark wants to label.
"""

from __future__ import annotations

import json
import os
import re

import numpy as np

ENV = "FLUIDCRAFT_FIELDS_DIR"


def enabled() -> bool:
    """Snapshots are written, or a quick run records their finiteness (:func:`fluidcraft.cases.common.quick_run.watch`)."""
    from fluidcraft.cases.common import quick_run

    return bool(os.environ.get(ENV)) or quick_run.watching()


def _clean(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=+-]+", "_", name)


def save(case: str, name: str, grid, u, p=None, sdf=None, time: float | None = None, origin=None,
         **meta) -> str | None:
    """Write one snapshot ``<case>-<name>.npz`` into ``$FLUIDCRAFT_FIELDS_DIR``; returns its path or None.

    ``origin`` is the physical position of the corner of stored cell 0 (default: the grid's own
    frame, interior corner at 0); a patch of a nested grid passes its own.
    """
    from fluidcraft.cases.common import quick_run

    quick_run.record(case, name, u, p)
    folder = os.environ.get(ENV)
    if not folder:
        return None
    os.makedirs(folder, exist_ok=True)
    ghost = tuple(getattr(grid, "ghost", None) or (0,) * grid.ndim)
    cells = tuple(getattr(grid, "cells", None) or grid.shape)
    arrays = {f"u{d}": np.asarray(c, dtype=np.float32) for d, c in enumerate(u)}
    if p is not None:
        arrays["p"] = np.asarray(p, dtype=np.float32)
    if sdf is not None:
        arrays["sdf"] = np.asarray(sdf, dtype=np.float32)
    lo = np.asarray(ghost, dtype=np.int64)
    corner = -lo * float(grid.h) if origin is None else np.asarray(origin, dtype=np.float64)
    path = os.path.join(folder, f"{_clean(case)}-{_clean(name)}.npz")
    np.savez_compressed(path, h=np.float64(grid.h), origin=corner, lo=lo,
                        hi=lo + np.asarray(cells, dtype=np.int64),
                        time=np.float64(np.nan if time is None else time),
                        meta=json.dumps({"case": case, "name": name, **meta}, default=str), **arrays)
    return path
