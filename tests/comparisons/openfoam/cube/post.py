#!/usr/bin/env python3
"""Summaries (JSON), the three-mesh series and the pictures of the cube runs built by make_case.py.

``case``: one run. Reads the last two written times (T, U; C from writeCellCentres on the last),
the solver log and checkMesh; writes <out>/cube_<case directory name>.json. Quantities
(velocities in units of U, Nusselt numbers in k dT / H):

* ``nu_hot_mean``: area mean of the solver's own wall gradient (1 - T_P) / x_P on x = 0;
  ``nu_hot_mean_3pt``: the same with the quadratic through the wall value and the first two cells;
* ``nu_mid_mean``: area mean over x = 0.5 of u T / alpha - dT/dx from the two cell layers next to it;
* ``nu_cold_mean``: area mean of T_P / (1 - x_P) on x = 1 (the energy balance);
* ``nu_hot_max``: the largest local hot-wall value (two-point gradient), vertex of the parabola
  through the discrete maximum and its neighbours along y and along z;
* ``u1max`` (and ``z_u1max``): the largest u_x on x = 0.5, y = 0.5; ``u3max`` (``x_u3max``): the
  largest u_z on y = 0.5, z = 0.5; the line values are the means of the four cells around the line,
  the maximum the vertex of the parabola through the discrete maximum and its neighbours.

``series``: per Ra the three meshes, observed order p = ln((f2 - f3) / (f1 - f2)) / ln 2 and the
Richardson value f1 + (f1 - f2) / (2^p - 1) (also with p = 2), JSON and text table; one picture per
Ra on the finest mesh: isotherms and velocity on the mid-plane y = 0.5.

Usage: post.py case <case directory> --out <dir>
       post.py series <summary JSON files> --out <dir>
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

QUANTITIES = ("nu_hot_mean", "nu_hot_mean_3pt", "nu_mid_mean", "nu_cold_mean", "nu_hot_max",
              "u1max", "z_u1max", "u3max", "x_u3max")
LABEL = "our OpenFOAM computation"


def case_info(case: Path) -> dict:
    return dict(tok.split("=", 1) for tok in (case / "case.txt").read_text().split("\n")[0].split())


def times(case: Path) -> list[Path]:
    out = []
    for d in case.iterdir():
        if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name) and float(d.name) > 0:
            out.append(d)
    return sorted(out, key=lambda d: float(d.name))


def read_internal(path: Path, ncells: int, width: int) -> np.ndarray:
    text = path.read_text()
    m = re.search(r"internalField\s+nonuniform\s+List<\w+>\s*(\d+)\s*\(", text)
    if not m:
        raise ValueError(f"{path}: no nonuniform internalField")
    count = int(m.group(1))
    assert count == ncells, (path, count, ncells)
    end = text.index("\n)", m.end())
    body = text[m.end():end].replace("(", " ").replace(")", " ")
    arr = np.array(body.split(), dtype=float)
    return arr.reshape(count, width) if width > 1 else arr


def parabola_vertex(xs, fs) -> tuple[float, float]:
    a, b, c = np.polyfit(np.asarray(xs, float), np.asarray(fs, float), 2)
    if a >= 0:     # not a maximum: keep the discrete point
        k = int(np.argmax(fs))
        return float(xs[k]), float(fs[k])
    xv = -b / (2.0 * a)
    return float(xv), float(np.polyval((a, b, c), xv))


def line_max(coord: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    k = int(np.argmax(values))
    k = min(max(k, 1), len(values) - 2)
    return parabola_vertex(coord[k - 1:k + 2], values[k - 1:k + 2])


def geometry(info: dict) -> dict:
    n, delta = int(info["n"]), float(info["delta"])
    x = mc.nodes(n, delta)
    return {"n": n, "nodes": x, "centres": 0.5 * (x[:-1] + x[1:]), "widths": np.diff(x)}


def quantities(T: np.ndarray, U: np.ndarray, g: dict, alpha: float) -> dict:
    """T[k, j, i], U[k, j, i, 3] with i along x, j along y, k along z."""
    n, xc, w = g["n"], g["centres"], g["widths"]
    area = np.outer(w, w)                          # [k, j]
    x1, x2 = xc[0], xc[1]
    nu2 = (1.0 - T[:, :, 0]) / x1
    t1, t2 = T[:, :, 0] - 1.0, T[:, :, 1] - 1.0
    nu3 = -(t1 * x2 ** 2 - t2 * x1 ** 2) / (x1 * x2 * (x2 - x1))
    nu_cold = T[:, :, -1] / (1.0 - xc[-1])
    h = n // 2
    tl, tr = T[:, :, h - 1], T[:, :, h]
    ul, ur = U[:, :, h - 1, 0], U[:, :, h, 0]
    mid = 0.25 * (ul + ur) * (tl + tr) / alpha - (tr - tl) / (xc[h] - xc[h - 1])
    out = {
        "nu_hot_mean": float((nu2 * area).sum() / area.sum()),
        "nu_hot_mean_3pt": float((nu3 * area).sum() / area.sum()),
        "nu_cold_mean": float((nu_cold * area).sum() / area.sum()),
        "nu_mid_mean": float((mid * area).sum() / area.sum()),
    }
    k, j = np.unravel_index(int(np.argmax(nu2)), nu2.shape)
    kk, jj = min(max(k, 1), n - 2), min(max(j, 1), n - 2)
    zv, fz = parabola_vertex(xc[kk - 1:kk + 2], nu2[kk - 1:kk + 2, j])
    yv, fy = parabola_vertex(xc[jj - 1:jj + 2], nu2[k, jj - 1:jj + 2])
    out.update({"nu_hot_max": float(max(fz, fy, nu2[k, j])), "nu_hot_max_discrete": float(nu2[k, j]),
                "y_nu_hot_max": yv, "z_nu_hot_max": zv})
    ux = U[:, h - 1:h + 1, h - 1:h + 1, 0].mean(axis=(1, 2))        # along z
    uz = U[h - 1:h + 1, h - 1:h + 1, :, 2].mean(axis=(0, 1))        # along x
    out["z_u1max"], out["u1max"] = line_max(xc, ux)
    out["x_u3max"], out["u3max"] = line_max(xc, uz)
    return out


def residuals(log: Path) -> dict:
    last, iters = {}, 0
    pattern = re.compile(r"Solving for (\w+), Initial residual = ([0-9.eE+-]+)")
    text = log.read_text()
    for line in text.splitlines():
        if line.startswith("Time = "):
            iters = int(float(line.split("=")[1]))
            last = {}
        m = pattern.search(line)
        if m and m.group(1) not in last:
            last[m.group(1)] = float(m.group(2))
    clock = re.findall(r"ExecutionTime = ([0-9.]+) s\s+ClockTime = ([0-9.]+) s", text)
    conv = re.search(r"SIMPLE solution converged in ([0-9.eE+-]+) iterations", text)
    return {"iterations": iters, "initial_residuals_last": last, "max_initial_residual_last": max(last.values()) if last else None,
            "residual_control_met": bool(conv), "clock_seconds": float(clock[-1][1]) if clock else None,
            "fatal_error": "FOAM FATAL" in text}


def mesh_info(log: Path) -> dict:
    text = log.read_text()
    out = {}
    for key, pattern in (("cells", r"cells:\s+(\d+)"), ("max_aspect_ratio", r"Max aspect ratio = ([0-9.eE+-]+)"),
                         ("max_non_orthogonality_deg", r"non-orthogonality Max: ([0-9.eE+-]+)")):
        m = re.search(pattern, text)
        out[key] = float(m.group(1)) if m else None
    out["cells"] = int(out["cells"]) if out["cells"] is not None else None
    out["mesh_ok"] = "Mesh OK" in text
    return out


def load(case: Path, tdir: Path, g: dict) -> tuple[np.ndarray, np.ndarray]:
    n = g["n"]
    T = read_internal(tdir / "T", n ** 3, 1).reshape(n, n, n)
    U = read_internal(tdir / "U", n ** 3, 3).reshape(n, n, n, 3)
    return T, U


def summarize(case: Path) -> dict:
    info = case_info(case)
    ra, n = float(info["ra"]), int(info["n"])
    alpha = 1.0 / math.sqrt(ra * mc.PR)
    g = geometry(info)
    written = times(case)
    if not written:
        raise SystemExit(f"{case}: no written time (see log.solver)")
    last = written[-1]
    # the cell order: i fastest, then j, then k (checked against writeCellCentres)
    C = read_internal(last / "C", n ** 3, 3).reshape(n, n, n, 3)
    xc = g["centres"]
    order_err = max(float(np.abs(C[..., 0] - xc[None, None, :]).max()),
                    float(np.abs(C[..., 1] - xc[None, :, None]).max()),
                    float(np.abs(C[..., 2] - xc[:, None, None]).max()))
    T, U = load(case, last, g)
    q = quantities(T, U, g, alpha)
    out = {"label": LABEL, "case": "cube", "case_dir": str(case.resolve()), "solver": "OpenFOAM v2406 buoyantBoussinesqSimpleFoam",
           "ra": ra, "n": n, "pr": mc.PR, "delta": float(info["delta"]), "div": info["div"],
           "relax": [float(info["relax_u"]), float(info["relax_t"]), float(info["relax_p"])],
           "consistent": info["consistent"] == "1",
           "mesh": mesh_info(case / "log.checkMesh"), "first_cell_width": float(g["widths"][0]),
           "centre_cell_width": float(g["widths"][n // 2]), "cell_centre_order_error": order_err,
           **residuals(case / "log.solver"), "time": last.name, **q}
    if len(written) >= 2:
        prev = written[-2]
        qp = quantities(*load(case, prev, g), g, alpha)
        out["previous_time"] = prev.name
        out["relative_change"] = {k: abs(q[k] - qp[k]) / max(abs(q[k]), 1e-300) for k in QUANTITIES}
        out["max_relative_change"] = max(out["relative_change"].values())
    hist = case / "postProcessing" / "wallNu" / "0" / "surfaceFieldValue.dat"
    if hist.exists():
        rows = []
        for line in hist.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.replace("(", " ").replace(")", " ").split()
            rows.append((float(parts[0]), -float(parts[1])))
        rows = np.array(rows)
        out["history"] = {"iteration": rows[::10, 0].tolist(), "nu_hot_mean": rows[::10, 1].tolist()}
    return out


def case_main(args) -> None:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    s = summarize(args.case)
    name = f"cube_{args.case.name}"
    (out / f"{name}.json").write_text(json.dumps(s, indent=1) + "\n")
    print(f"{name}: iters={s['iterations']} res={s['max_initial_residual_last']:.2e} "
          f"converged={s['residual_control_met']} Nu_hot={s['nu_hot_mean']:.6f} Nu_mid={s['nu_mid_mean']:.6f} "
          f"Nu_cold={s['nu_cold_mean']:.6f} Nu_max={s['nu_hot_max']:.5f} u1max={s['u1max']:.6f}@{s['z_u1max']:.4f} "
          f"u3max={s['u3max']:.6f}@{s['x_u3max']:.4f} change={s.get('max_relative_change', float('nan')):.1e}")


def richardson(f3: float, f2: float, f1: float) -> dict:
    d32, d21 = f2 - f3, f1 - f2
    out = {"coarse": f3, "medium": f2, "fine": f1, "richardson_p2": f1 + d21 / 3.0}
    if d32 * d21 > 0 and abs(d21) > 0:
        p = math.log(d32 / d21) / math.log(2.0)
        out.update({"monotone": True, "order": p, "richardson": f1 + d21 / (2.0 ** p - 1.0) if p > 0 else None})
    else:
        out.update({"monotone": False, "order": None, "richardson": None})
    return out


def picture(case: Path, s: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info = case_info(case)
    g = geometry(info)
    n, xc = g["n"], g["centres"]
    T, U = load(case, times(case)[-1], g)
    h = n // 2
    tm = T[:, h - 1:h + 1, :].mean(axis=1)            # [k, i] on y = 0.5
    um = U[:, h - 1:h + 1, :, 0].mean(axis=1)
    wm = U[:, h - 1:h + 1, :, 2].mean(axis=1)
    speed = np.hypot(um, wm)
    # uniform grid for the streamlines (separable linear interpolation)
    m = 200
    ug = np.linspace(xc[0], xc[-1], m)

    def regrid(f):
        a = np.array([np.interp(ug, xc, row) for row in f])
        return np.array([np.interp(ug, xc, col) for col in a.T]).T

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2), constrained_layout=True)
    fig.suptitle(f"{LABEL}: cube, Ra = {s['ra']:.0e}, Pr = {mc.PR}, mid-plane y = 0.5, "
                 f"{n}$^3$ graded cells (OpenFOAM v2406)", fontsize=11)
    ax = axes[0]
    c = ax.contourf(xc, xc, tm, levels=np.linspace(0.0, 1.0, 21), cmap="coolwarm")
    cs = ax.contour(xc, xc, tm, levels=np.linspace(0.05, 0.95, 19), colors="k", linewidths=0.6)
    ax.clabel(cs, cs.levels[::3], fmt="%.2f", fontsize=7)
    fig.colorbar(c, ax=ax, shrink=0.85, label="T")
    ax.set_title(f"Isotherms (steps of 0.05); hot wall x = 0, cold wall x = 1\n"
                 f"Nu_mean (hot wall) = {s['nu_hot_mean']:.4f}", fontsize=9)
    ax2 = axes[1]
    c2 = ax2.contourf(xc, xc, speed, levels=21, cmap="viridis")
    ax2.streamplot(ug, ug, regrid(um), regrid(wm), color="w", linewidth=0.6, density=1.3, arrowsize=0.7)
    ax2.plot([0.5], [s["z_u1max"]], "r^", ms=6, label=f"u1max = {s['u1max']:.4f} at z = {s['z_u1max']:.4f}")
    ax2.plot([s["x_u3max"]], [0.5], "ms", ms=6, label=f"u3max = {s['u3max']:.4f} at x = {s['x_u3max']:.4f}")
    ax2.legend(fontsize=7, loc="lower center")
    fig.colorbar(c2, ax=ax2, shrink=0.85, label="(u$_x^2$ + u$_z^2$)$^{1/2}$ / U")
    ax2.set_title("In-plane speed and streamlines (velocity in units of U)", fontsize=9)
    for a in axes:
        a.set_aspect("equal")
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.set_xlabel("x")
        a.set_ylabel("z (gravity along -z)")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def series_main(args) -> None:
    """Three meshes per Ra from the given summary JSON files (one per Ra and n)."""
    summaries = [json.loads(p.read_text()) for p in args.summaries]
    args.out.mkdir(parents=True, exist_ok=True)
    out, lines = {"label": LABEL, "by_ra": {}}, []
    keys = QUANTITIES + ("y_nu_hot_max", "z_nu_hot_max")
    for ra in sorted({s["ra"] for s in summaries}):
        group = {s["n"]: s for s in summaries if s["ra"] == ra}
        if sorted(group) != [32, 64, 128]:
            print(f"Ra {ra:g}: meshes {sorted(group)} (need 32, 64, 128)")
            continue
        entry = {"meshes": {str(k): {f: group[k].get(f) for f in
                                     ("case_dir", "div", "iterations", "max_initial_residual_last",
                                      "residual_control_met", "max_relative_change")} for k in (32, 64, 128)}}
        for q in keys:
            entry[q] = richardson(group[32][q], group[64][q], group[128][q])
        tag = f"{ra:.0e}".replace("+0", "")
        lines.append(f"Ra {tag} ({LABEL}; convection {group[128]['div']})")
        lines.append(f"  {'quantity':16s} {'n=32':>11s} {'n=64':>11s} {'n=128':>11s} {'order':>7s} "
                     f"{'Richardson':>11s} {'R(p=2)':>11s}")
        for q in keys:
            r = entry[q]
            order = f"{r['order']:.2f}" if r["order"] is not None else "nonmon"
            rich = f"{r['richardson']:.6g}" if r["richardson"] is not None else "-"
            lines.append(f"  {q:16s} {r['coarse']:11.6g} {r['medium']:11.6g} {r['fine']:11.6g} {order:>7s} "
                         f"{rich:>11s} {r['richardson_p2']:11.6g}")
        name = f"cube_ra{tag}_n128_midplane.png"
        picture(Path(group[128]["case_dir"]), group[128], args.out / name)
        entry["picture"] = name
        out["by_ra"][tag] = entry
    (args.out / "cube_series.json").write_text(json.dumps(out, indent=1) + "\n")
    (args.out / "cube_series.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("case")
    a.add_argument("case", type=Path)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("series")
    b.add_argument("summaries", type=Path, nargs="+", help="summary JSON files, one per Ra and mesh")
    b.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "case":
        case_main(args)
    else:
        series_main(args)


if __name__ == "__main__":
    main()
