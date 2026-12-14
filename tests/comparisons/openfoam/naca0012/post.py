#!/usr/bin/env python3
"""Summary (JSON) and pictures of one OpenFOAM run of the NACA 0012 case built by make_case.py.

Reads ``postProcessing/forceCoeffs/*/coefficient.dat`` (C_d along the stream, C_l across it,
both with 1/2 rho U^2 c) and the last sampled plane of ``postProcessing/surfaces``.

Averaging: the window [t0, t1] (the last 40 c / U) is cut to whole lift periods, from
the first to the last upward crossing of C_l through its window mean; means are trapezoid
integrals over that span. Frequency f = (number of periods) / (span). Two Strouhal numbers:
``st_chord`` = f c / U and ``st_sin_alpha`` = f c sin(alpha) / U (the frontal height as length).
``halves`` are the same means over the first and the second half of the periods (stationarity).

Usage: post.py <case directory> [--out <directory>]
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
    "c_l": [0.4158, 0.4180, 0.4188, 0.4192], "c_d": [0.1648, 0.1650, 0.1651, 0.1647],
    "labels": ["Kurtulus coarse", "Kurtulus medium", "Kurtulus fine", "Mittal & Tezduyar 1994"],
    "source": "Kurtulus (2022) table 1 (Fluent; Mittal & Tezduyar quoted there)",
}


def case_info(case: Path) -> dict:
    out = {}
    for token in (case / "case.txt").read_text().split("\n")[0].split():
        if "=" in token:
            key, value = token.split("=", 1)
            out[key] = value
    return out


def history(case: Path):
    parts = []
    for d in sorted((case / "postProcessing" / "forceCoeffs").iterdir(), key=lambda p: float(p.name)):
        parts.append(np.loadtxt(d / "coefficient.dat", comments="#", ndmin=2)[:, [0, 1, 4]])
    data = np.concatenate(parts, axis=0)
    _, first = np.unique(data[::-1, 0], return_index=True)      # a restart repeats times: keep the last
    data = data[::-1][first]
    return data[:, 0], data[:, 1], data[:, 2]


def crossings(t, y):
    k = np.nonzero((y[:-1] < 0.0) & (y[1:] >= 0.0))[0]
    return t[k] - y[k] * (t[k + 1] - t[k]) / (y[k + 1] - y[k])


def mean_between(t, y, a, b):
    sel = (t >= a) & (t <= b)
    ts = np.concatenate([[a], t[sel], [b]])
    ys = np.concatenate([[np.interp(a, t, y)], y[sel], [np.interp(b, t, y)]])
    return float(np.sum(0.5 * (ys[1:] + ys[:-1]) * np.diff(ts)) / (b - a))


def statistics(t, cd, cl, t0, t1) -> dict:
    sel = (t >= t0) & (t <= t1)
    ts, cds, cls = t[sel], cd[sel], cl[sel]
    ups = crossings(ts, cls - cls.mean())
    out = {"window": [float(t0), float(t1)], "periods": int(max(len(ups) - 1, 0))}
    if len(ups) < 3:
        out.update({"periodic": False, "c_l_mean": float(cls.mean()), "c_d_mean": float(cds.mean())})
        return out
    a, b = float(ups[0]), float(ups[-1])
    full = (ts >= a) & (ts <= b)
    periods = np.diff(ups)
    f = (len(ups) - 1) / (b - a)
    half = ups[(len(ups) - 1) // 2]
    out.update({
        "periodic": True, "span": [a, b],
        "c_l_mean": mean_between(ts, cls, a, b), "c_d_mean": mean_between(ts, cds, a, b),
        "c_l_amplitude": float(0.5 * (cls[full].max() - cls[full].min())),
        "c_d_amplitude": float(0.5 * (cds[full].max() - cds[full].min())),
        "c_l_max": float(cls[full].max()), "c_l_min": float(cls[full].min()),
        "frequency": float(f), "st_chord": float(f), "st_sin_alpha": float(f * math.sin(math.radians(mc.ALPHA_DEG))),
        "period_mean": float(periods.mean()), "period_min": float(periods.min()), "period_max": float(periods.max()),
        "halves": {"c_l_mean": [mean_between(ts, cls, a, half), mean_between(ts, cls, half, b)],
                   "c_d_mean": [mean_between(ts, cds, a, half), mean_between(ts, cds, half, b)]},
    })
    return out


def solver_info(case: Path) -> dict:
    out = {}
    log = case / "log.pimpleFoam"
    if log.exists():
        text = log.read_text()
        co = re.findall(r"Courant Number mean: ([0-9.eE+-]+) max: ([0-9.eE+-]+)", text)
        clock = re.findall(r"ExecutionTime = ([0-9.]+) s\s+ClockTime = ([0-9.]+) s", text)
        if co:
            tail = np.array(co[len(co) // 2:], dtype=float)
            out["courant_max_second_half"] = float(tail[:, 1].max())
            out["courant_mean_second_half"] = float(tail[:, 0].mean())
        if clock:
            out["execution_seconds"] = float(clock[-1][0])
            out["clock_seconds"] = float(clock[-1][1])
            out["steps_logged"] = len(clock)
    chk = case / "log.checkMesh"
    if chk.exists():
        text = chk.read_text()
        for key, pattern in (("cells", r"cells:\s+(\d+)"), ("max_aspect_ratio", r"Max aspect ratio = ([0-9.eE+-]+)"),
                             ("max_non_orthogonality_deg", r"non-orthogonality Max: ([0-9.eE+-]+)"),
                             ("max_skewness", r"Max skewness = ([0-9.eE+-]+)")):
            m = re.search(pattern, text)
            out[key] = float(m.group(1)) if m else None
        if out["cells"] is not None:
            out["cells"] = int(out["cells"])
        out["mesh_ok"] = "Mesh OK" in text
    return out


def outline(te: str) -> np.ndarray:
    upper = mc.front_polyline(te) + mc.rear_polyline(te)[1:]
    lower = [(x, -y) for x, y in reversed(upper)]
    return np.array(upper + lower)


def to_stream(x, y):
    a = math.radians(mc.ALPHA_DEG)
    return x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a)


def pictures(case: Path, summary: dict, out: Path, name: str, t, cd, cl) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MplPath
    from matplotlib.tri import Triangulation

    files = []
    label = (f"OpenFOAM v2406 pimpleFoam, NACA 0012, Re 1000, angle of attack {mc.ALPHA_DEG:g} deg, "
             f"{summary['level']} mesh ({summary['cells']:,} cells), {summary['te']} trailing edge, "
             f"dt = {summary['dt']:.4g} c/U")
    stats = summary["statistics"]

    fig, axes = plt.subplots(2, 1, figsize=(11.0, 6.4), sharex=True, constrained_layout=True)
    fig.suptitle(label, fontsize=11)
    for ax, y, key, sym in ((axes[0], cl, "c_l_mean", "C_l"), (axes[1], cd, "c_d_mean", "C_d")):
        ax.plot(t, y, lw=0.7)
        if stats.get("periodic"):
            ax.axvspan(*stats["span"], color="0.85", zorder=0)
        ax.axhline(stats[key], color="k", ls="--", lw=0.8)
        late = y[t >= 0.2 * t[-1]]
        pad = 0.15 * (late.max() - late.min() + 1e-9)
        ax.set_ylim(late.min() - pad, late.max() + pad)
        ax.set_ylabel(sym)
        ax.set_title(f"{sym}(t); dashed: mean over the grey span = {stats[key]:.5f}", fontsize=10)
    axes[1].set_xlabel("t U / c")
    path = out / f"{name}_history.png"
    fig.savefig(path, dpi=90)
    plt.close(fig)
    files.append(path.name)

    surf_root = case / "postProcessing" / "surfaces"
    if surf_root.exists():
        last = max((d for d in surf_root.iterdir() if d.is_dir()), key=lambda d: float(d.name))
        vort = np.loadtxt(last / "vorticity_plane.raw", comments="#", ndmin=2)
        xs, ys = to_stream(vort[:, 0], vort[:, 1])
        keep = (xs > -1.5) & (xs < 9.0) & (np.abs(ys) < 2.5)
        xs, ys, w = xs[keep], ys[keep], vort[keep, 5]
        tri = Triangulation(xs, ys)
        body = np.column_stack(to_stream(*outline(summary["te"]).T))
        centroids = np.column_stack([xs[tri.triangles].mean(axis=1), ys[tri.triangles].mean(axis=1)])
        tri.set_mask(MplPath(body).contains_points(centroids))
        fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.6), constrained_layout=True,
                                 gridspec_kw={"height_ratios": [1.0, 1.25]})
        fig.suptitle(label, fontsize=11)
        for ax, (x0, x1, y0, y1), lim in ((axes[0], (-1.0, 8.0, -1.5, 1.5), 8.0), (axes[1], (-0.3, 1.9, -0.5, 0.45), 30.0)):
            c = ax.tricontourf(tri, w, levels=np.linspace(-lim, lim, 41), cmap="RdBu_r", extend="both")
            ax.fill(body[:, 0], body[:, 1], color="0.35", zorder=3)
            ax.set_aspect("equal")
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_xlabel("x / c (along the free stream)")
            ax.set_ylabel("y / c")
            fig.colorbar(c, ax=ax, shrink=0.85, label="vorticity  [U / c]")
        axes[0].set_title(f"Vorticity at t = {float(last.name):g} c/U, stream from the left (airfoil grey, nose up)", fontsize=10)
        axes[1].set_title("The same near the airfoil", fontsize=10)
        path = out / f"{name}_vorticity.png"
        fig.savefig(path, dpi=90)
        plt.close(fig)
        files.append(path.name)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.case
    out.mkdir(parents=True, exist_ok=True)
    info = case_info(args.case)
    t, cd, cl = history(args.case)
    t1 = float(t[-1])
    t0 = max(t1 - 40.0, 0.5 * t1)
    summary = {
        "case": "NACA 0012, Re 1000, alpha 10 deg", "solver": "OpenFOAM v2406 pimpleFoam",
        "level": info["level"], "te": info["te"], "a4": float(info["a4"]),
        "te_thickness": max(float(info["te_thickness"]), 0.0), "cells": int(info["cells"]),
        "dt": float(info["dt"]), "t_end": float(t[-1]), "steps": int(len(t)),
        **solver_info(args.case),
        "statistics": statistics(t, cd, cl, t0, t1),
        "earlier_window": statistics(t, cd, cl, max(t0 - (t1 - t0) / 2.0, 0.0), t0),
        "definitions": {"c_l": "force across the stream / (0.5 rho U^2 c)", "c_d": "force along the stream / (0.5 rho U^2 c)",
                        "st_chord": "f c / U", "st_sin_alpha": "f c sin(alpha) / U",
                        "f": "whole lift periods in the window / their span"},
        "reference": REFERENCE,
    }
    outer = int(info.get("outer", 1))
    summary["outer_correctors"] = outer
    far = info.get("far", "circle")
    summary["far"] = far
    name = (f"naca0012_{info['level']}_{info['te']}_dt{float(info['dt']):.6g}" + (f"_outer{outer}" if outer != 1 else "")
            + ("_box" if far == "box" else ""))
    summary["pictures"] = pictures(args.case, summary, out, name, t, cd, cl)
    stride = max(1, len(t) // 4000)
    summary["history"] = {"t": t[::stride].tolist(), "c_d": cd[::stride].tolist(), "c_l": cl[::stride].tolist()}
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    s = summary["statistics"]
    print(f"{name}: cells={summary['cells']} t_end={summary['t_end']:g} periods={s['periods']} "
          f"C_l={s['c_l_mean']:.5f} C_d={s['c_d_mean']:.5f} "
          + (f"St_c={s['st_chord']:.5f} St_sin={s['st_sin_alpha']:.5f} C_l amp={s['c_l_amplitude']:.5f}" if s.get("periodic") else "not periodic"))


if __name__ == "__main__":
    main()
