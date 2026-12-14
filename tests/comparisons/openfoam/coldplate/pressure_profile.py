#!/usr/bin/env python3
"""H4q: the pressure along the channel from our OpenFOAM flow solutions.

Reads the converged kinematic pressure of a flow case (``flow-L<k>/<last time>/p``), the cell centres and volumes
of the same fluid mesh written by the conjugate case (``cht-L<k>-trunc/<time>/fluid/{C,V}``; the two
``polyMesh/points`` files are checked to be byte for byte equal after the header first) and the inlet-face mean (``inletP``
function object). Per x column of cells (one blockMesh block: every column has the same dx) the volume-weighted
mean of p, i.e. the cross-section area-weighted mean, in Pa. Nothing is recomputed.

Usage: pressure_profile.py <run dir> --levels 0 1 2 --out <json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_case as mc  # noqa: E402
import post  # noqa: E402


CORE_UM = (3 * 467.0 / 64, 3 * 467.0 / 32)        # three fluidcraft cells at nz = 64 and nz = 32


def digest(path: Path) -> str:
    """Hash of the file after its FoamFile header (the header names the region, the points do not)."""
    text = path.read_bytes()
    body = text[text.index(b"}", text.index(b"FoamFile")) + 1:]
    return hashlib.sha256(body).hexdigest()


def level_profile(run: Path, level: int) -> dict:
    flow = run / f"flow-L{level}"
    cht = run / f"cht-L{level}-trunc"
    tdir = post.times(flow, "p")[-1]
    p = post.internal(tdir / "p", 1)
    cdirs = sorted([d for d in cht.iterdir() if (d / "fluid" / "C").exists() and (d / "fluid" / "V").exists()],
                   key=lambda d: float(d.name))
    cdir = cdirs[0] / "fluid"
    pts_flow = flow / "constant" / "polyMesh" / "points"
    pts_cht = cht / "constant" / "fluid" / "polyMesh" / "points"
    same = digest(pts_flow) == digest(pts_cht)
    if not same:
        raise SystemExit(f"L{level}: the flow and cht fluid meshes differ ({pts_flow} vs {pts_cht})")
    c = post.internal(cdir / "C", 3)
    v = post.internal(cdir / "V", 1)
    assert len(c) == len(p) == len(v), (len(c), len(p), len(v))
    key = np.round(c[:, 0] * 1e9).astype(np.int64)          # columns by centre x (nm)
    cols, inv = np.unique(key, return_inverse=True)
    vol = np.bincount(inv, weights=v)
    pbar = np.bincount(inv, weights=v * p) / vol * mc.RHO
    x_mm = cols * 1e-6
    counts = np.bincount(inv)
    inlet = post.fo_table(flow, "inletP")
    # core means: cells at least d from the four channel walls (y = 0 bottom, y = depth top,
    # z = RIB and RIB + width sides), d = three fluidcraft cells at nz = 64 and at nz = 32
    wall = np.minimum.reduce([c[:, 1], mc.CHAN_H - c[:, 1], c[:, 2] - mc.RIB, mc.RIB + mc.CHAN_W - c[:, 2]])
    core = {}
    for d_um in CORE_UM:
        w = v * (wall >= d_um * 1e-6)
        core[f"{d_um:g}"] = (np.bincount(inv, weights=w * p) / np.bincount(inv, weights=w) * mc.RHO).tolist()
    return {"level": level, "time_dir": str(tdir), "centres_dir": str(cdir), "points_equal": same,
            "cells": int(len(p)), "columns": int(len(cols)), "cells_per_column": [int(counts.min()), int(counts.max())],
            "x_mm": x_mm.tolist(), "pbar_pa": pbar.tolist(), "p_inlet_face_pa": float(mc.RHO * inlet[-1, 1]),
            "p_outlet_face_pa": 0.0, "length_mm": mc.LENGTH * 1e3, "pcore_pa": core}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = {"label": post.LABEL, "run": str(a.run), "rho": mc.RHO, "u_in": mc.U_IN,
           "levels": [level_profile(a.run, k) for k in a.levels]}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for lv in out["levels"]:
        print(f"L{lv['level']}: {lv['cells']} cells, {lv['columns']} columns, inlet face {lv['p_inlet_face_pa']:.1f} Pa,"
              f" first column x = {lv['x_mm'][0]:.4f} mm p = {lv['pbar_pa'][0]:.1f} Pa, last x = {lv['x_mm'][-1]:.3f}"
              f" mm p = {lv['pbar_pa'][-1]:.2f} Pa")


if __name__ == "__main__":
    main()
