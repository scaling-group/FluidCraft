#!/usr/bin/env python3
"""Summary (JSON) and picture of one OpenFOAM run of the 3D-1Z case built by make_case.py.

Reads, in the case directory: ``postProcessing/forceCoeffs`` (c_D, c_L per iteration),
``postProcessing/surfaces/<last>`` (pressure on the cylinder faces, the plane z = 0.2),
``postProcessing/lines/<last>`` (pressure along the x axis ahead of and behind the cylinder at
z = H / 2), ``postProcessing/inletFlux`` and the solver and mesh logs.

Delta P = p(0.45, 0.20, 0.205) - p(0.55, 0.20, 0.205), two ways:

* ``delta_p_wall``: the mean of the four cylinder faces that share each point (each point is a
  vertex of the surface mesh); these are the wall values the solver itself integrates for the
  force (zero-gradient: the value of the first cell);
* ``delta_p_extrapolated``: a quadratic fit of the pressure along the line through the point,
  on 0.6 to 4 first-cell heights from the wall, evaluated at the wall.

Usage: post.py <case directory> [--out <directory for the JSON and the PNG>]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_case as mc  # noqa: E402

REFERENCE = {
    "c_d": 6.1853267, "c_l": 9.4009839e-3, "delta_p": 0.170826996,
    "source": "John (2002), section 5",
    "intervals_1996": {"c_d": [6.05, 6.25], "c_l": [0.008, 0.010], "delta_p": [0.165, 0.175]},
    "openfoam_bmt": {"L2": {"cells": 49152, "c_d": 6.19702, "c_l": 0.01099},
                     "L3": {"cells": 393216, "c_d": 6.19362, "c_l": 0.01001},
                     "L4": {"cells": 3145728, "c_d": 6.18931, "c_l": 0.00973}},
}


def latest(path: Path) -> Path:
    dirs = [d for d in path.iterdir() if d.is_dir()]
    return max(dirs, key=lambda d: float(d.name))


def raw(path: Path) -> np.ndarray:
    return np.loadtxt(path, comments="#", ndmin=2)


def case_info(case: Path) -> dict:
    out = {}
    for token in (case / "case.txt").read_text().split("\n")[0].split():
        key, value = token.split("=", 1)
        out[key] = value
    return out


def first_cell(level: int) -> float:
    """Height of the first cell on the x axis (radial line of length 0.155 from the cylinder)."""
    n = mc.counts(level)["radial"]
    length = mc.CENTRE[0] - 0.5 * mc.DIAMETER - mc.XA
    r = mc.RADIAL_RATIO ** (1.0 / (n - 1))
    return length * (r - 1.0) / (r ** n - 1.0)


def wall_pressure(faces: np.ndarray, point) -> dict:
    d = np.linalg.norm(faces[:, :3] - np.asarray(point), axis=1)
    order = np.argsort(d)[:4]
    return {"value": float(faces[order, 3].mean()), "faces": faces[order, :4].tolist(),
            "distances": d[order].tolist()}


def extrapolated(line: np.ndarray, a: float) -> dict:
    s, p = line[:, 0], line[:, 1]
    sel = (s >= 0.6 * a) & (s <= 4.0 * a)
    coef = np.polyfit(s[sel], p[sel], 2)
    return {"value": float(np.polyval(coef, 0.0)), "samples": int(sel.sum()),
            "range": [0.6 * a, 4.0 * a], "nearest_sample": float(p[0])}


def residuals(log: Path) -> dict:
    out, iters = {}, 0
    pattern = re.compile(r"Solving for (\w+), Initial residual = ([0-9.eE+-]+)")
    for line in log.read_text().splitlines():
        if line.startswith("Time = "):
            iters = int(float(line.split("=")[1]))
            out = {}
        m = pattern.search(line)
        if m and m.group(1) not in out:
            out[m.group(1)] = float(m.group(2))
    text = log.read_text()
    clock = re.findall(r"ExecutionTime = ([0-9.]+) s\s+ClockTime = ([0-9.]+) s", text)
    return {"iterations": iters, "initial_residuals_last": out,
            "execution_seconds": float(clock[-1][0]) if clock else None,
            "clock_seconds": float(clock[-1][1]) if clock else None}


def mesh_info(log: Path) -> dict:
    text = log.read_text()
    out = {}
    for key, pattern in (("cells", r"cells:\s+(\d+)"), ("max_aspect_ratio", r"Max aspect ratio = ([0-9.eE+-]+)"),
                         ("max_non_orthogonality_deg", r"non-orthogonality Max: ([0-9.eE+-]+)"),
                         ("max_skewness", r"Max skewness = ([0-9.eE+-]+)")):
        m = re.search(pattern, text)
        out[key] = float(m.group(1)) if m else None
    out["cells"] = int(out["cells"]) if out["cells"] is not None else None
    out["mesh_ok"] = "Mesh OK" in text
    return out


def summarize(case: Path) -> dict:
    info = case_info(case)
    level = int(info["level"])
    coeff = raw(case / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat")
    it, cd, cl = coeff[:, 0], coeff[:, 1], coeff[:, 4]
    surf = latest(case / "postProcessing" / "surfaces")
    lines = latest(case / "postProcessing" / "lines")
    faces = raw(surf / "p_cylinder.raw")
    a = first_cell(level)
    front_w, rear_w = wall_pressure(faces, mc.FRONT), wall_pressure(faces, mc.REAR)
    front_e = extrapolated(raw(lines / "front_p.xy"), a)
    rear_e = extrapolated(raw(lines / "rear_p.xy"), a)
    flux = raw(case / "postProcessing" / "inletFlux" / "0" / "surfaceFieldValue.dat")
    out = {
        "case": "3D-1Z", "solver": "OpenFOAM v2406 simpleFoam", "level": level, "div": info["div"],
        "cells_planned": int(info["cells"]), "mesh": mesh_info(case / "log.checkMesh"),
        "first_cell_height": a, "d_over_first_cell": mc.DIAMETER / a,
        **residuals(case / "log.simpleFoam"),
        "c_d": float(cd[-1]), "c_l": float(cl[-1]),
        "c_d_change_last_100": float(cd[-1] - cd[max(len(cd) - 101, 0)]),
        "c_l_change_last_100": float(cl[-1] - cl[max(len(cl) - 101, 0)]),
        "c_d_change_last_500": float(cd[-1] - cd[max(len(cd) - 501, 0)]),
        "c_l_change_last_500": float(cl[-1] - cl[max(len(cl) - 501, 0)]),
        "delta_p_wall": front_w["value"] - rear_w["value"],
        "delta_p_extrapolated": front_e["value"] - rear_e["value"],
        "delta_p_parts": {"front_wall": front_w, "rear_wall": rear_w, "front_line": front_e, "rear_line": rear_e},
        "inlet_flux": float(-flux[-1, 1]), "inlet_flux_exact": mc.UBAR * mc.H ** 2,
        "sampled_time": surf.name, "reference": REFERENCE,
    }
    out["deviation_percent"] = {
        "c_d": 100.0 * (out["c_d"] / REFERENCE["c_d"] - 1.0),
        "c_l": 100.0 * (out["c_l"] / REFERENCE["c_l"] - 1.0),
        "delta_p_wall": 100.0 * (out["delta_p_wall"] / REFERENCE["delta_p"] - 1.0),
        "delta_p_extrapolated": 100.0 * (out["delta_p_extrapolated"] / REFERENCE["delta_p"] - 1.0),
    }
    out["history"] = {"iteration": it[::10].tolist(), "c_d": cd[::10].tolist(), "c_l": cl[::10].tolist()}
    return out


def picture(case: Path, summary: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    surf = latest(case / "postProcessing" / "surfaces")
    u = raw(surf / "U_plane.raw")
    p = raw(surf / "p_plane.raw")
    x, y = u[:, 0], u[:, 1]
    speed = np.linalg.norm(u[:, 3:6], axis=1)
    tri = Triangulation(x, y)
    cx = x[tri.triangles].mean(axis=1) - mc.CENTRE[0]
    cy = y[tri.triangles].mean(axis=1) - mc.CENTRE[1]
    tri.set_mask(np.hypot(cx, cy) < 0.5 * mc.DIAMETER)
    theta = np.linspace(0.0, 2.0 * math.pi, 200)
    circle = (mc.CENTRE[0] + 0.5 * mc.DIAMETER * np.cos(theta), mc.CENTRE[1] + 0.5 * mc.DIAMETER * np.sin(theta))

    fig = plt.figure(figsize=(12.0, 8.6), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.25, 1.1])
    title = (f"OpenFOAM v2406 simpleFoam, channel cylinder 3D-1Z (Re 20), mesh level {summary['level']}: "
             f"{summary['mesh']['cells']:,} cells, convection {summary['div']}")
    fig.suptitle(title, fontsize=12)

    ax = fig.add_subplot(grid[0, :])
    c = ax.tricontourf(tri, speed, levels=np.linspace(0.0, max(0.5, float(speed.max())), 21), cmap="viridis")
    ax.fill(*circle, color="0.6", zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim(0.0, mc.LENGTH)
    ax.set_ylim(0.0, mc.H)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Speed |u| [m/s] on the plane z = {mc.PICTURE_Z} m (cylinder grey; walls at y = 0 and 0.41 m)")
    fig.colorbar(c, ax=ax, shrink=0.9, label="|u| [m/s]")

    for col, (field, label, cmap) in enumerate(((speed, "|u| [m/s]", "viridis"), (p[:, 3], "p / rho [m$^2$/s$^2$]", "coolwarm"))):
        ax = fig.add_subplot(grid[1, col])
        near = (x > 0.2) & (x < 1.0)
        levels = np.linspace(float(field[near].min()), float(field[near].max()), 25)
        c = ax.tricontourf(tri, field, levels=levels, cmap=cmap, extend="both")
        ax.fill(*circle, color="0.6", zorder=3)
        ax.plot([mc.FRONT[0], mc.REAR[0]], [mc.FRONT[1], mc.REAR[1]], "k^", ms=5, zorder=4)
        ax.set_aspect("equal")
        ax.set_xlim(0.25, 0.95)
        ax.set_ylim(0.0, mc.H)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title("Speed near the cylinder" if col == 0 else "Pressure (triangles: the two points of Delta P)",
                     fontsize=10)
        fig.colorbar(c, ax=ax, shrink=0.9, label=label)

    hist = summary["history"]
    for col, (key, ref, name) in enumerate((("c_d", REFERENCE["c_d"], "c_D"), ("c_l", REFERENCE["c_l"], "c_L"))):
        ax = fig.add_subplot(grid[2, col])
        ax.plot(hist["iteration"], hist[key], lw=1.2, label="OpenFOAM")
        ax.axhline(ref, color="k", ls="--", lw=0.8, label=f"John (2002): {ref:.6g}")
        final = summary[key]
        span = max(abs(final - ref) * 3.0, abs(ref) * 0.01)
        ax.set_ylim(min(final, ref) - span, max(final, ref) + span)
        ax.set_xlabel("SIMPLE iteration")
        ax.set_ylabel(name)
        ax.set_title(f"{name} = {final:.6g} after {summary['iterations']} iterations "
                     f"({summary['deviation_percent'][key]:+.3f} %)", fontsize=10)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=90)      # small files
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.case
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(args.case)
    name = f"cyl3d_L{summary['level']}_{summary['div']}"
    summary["picture"] = f"{name}.png"
    picture(args.case, summary, out / f"{name}.png")
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    dev = summary["deviation_percent"]
    print(f"{name}: cells={summary['mesh']['cells']} iters={summary['iterations']} "
          f"c_d={summary['c_d']:.6f} ({dev['c_d']:+.3f}%) c_l={summary['c_l']:.6f} ({dev['c_l']:+.2f}%) "
          f"dp_wall={summary['delta_p_wall']:.6f} ({dev['delta_p_wall']:+.3f}%) "
          f"dp_extrap={summary['delta_p_extrapolated']:.6f} ({dev['delta_p_extrapolated']:+.3f}%) "
          f"flux={summary['inlet_flux']:.8f}/{summary['inlet_flux_exact']:.8f}")


if __name__ == "__main__":
    main()
