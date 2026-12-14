#!/usr/bin/env python3
"""Summaries (JSON), mesh series and pictures of the coldplate runs built by make_case.py.

``case`` on a flow case: pressure drop rho (mean p on the inlet - 0 on the outlet), volume flux,
residuals. On a cht case: outlet bulk (flux-weighted) temperature and its rise against the energy
balance; the width-averaged temperature of the base bottom (patch face values, weighted by face
width) at the four stations (linear in x between face centres); for the full base also on the
truncation plane (5007.2 um above the bottom) and the thermocouple plane (3175 um above the
bottom), both face planes, from the two adjacent cell layers by linear interpolation in y; the
mean and maximum of the bottom face. Every value also on the previous written time (the change).

``series``: per case kind the three levels, observed order and Richardson value; pictures on the
finest level (mid-channel plane z = W/2 and the cross-section at x = L/2).

Usage: post.py case <case directory> --out <dir>
       post.py series <summary JSON files> --out <dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_case as mc  # noqa: E402

LABEL = "our OpenFOAM computation"
C0 = 273.15


def case_info(case: Path) -> dict:
    out = {}
    for line in (case / "case.txt").read_text().splitlines():
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                out[k] = v
    return out


def times(case: Path, sub: str = "") -> list[Path]:
    out = [d for d in case.iterdir() if d.is_dir() and re.fullmatch(r"[0-9.eE+-]+", d.name) and float(d.name) > 0
           and (not sub or (d / sub).exists())]
    return sorted(out, key=lambda d: float(d.name))


def numbers(text: str, width: int) -> np.ndarray:
    arr = np.array(text.replace("(", " ").replace(")", " ").split(), dtype=float)
    return arr.reshape(-1, width) if width > 1 else arr


def list_after(text: str, start: int, width: int) -> np.ndarray:
    m = re.compile(r"nonuniform\s+List<\w+>\s*(\d+)\s*\(").search(text, start)
    count = int(m.group(1))
    end = text.index("\n)", m.end())
    arr = numbers(text[m.end():end], width)
    assert len(arr) == count, (count, len(arr))
    return arr


def internal(path: Path, width: int) -> np.ndarray:
    text = path.read_text()
    return list_after(text, text.index("internalField"), width)


def patch_value(path: Path, patch: str, width: int) -> np.ndarray:
    text = path.read_text()
    b = text.index("boundaryField")
    m = re.compile(r"\n\s*" + re.escape(patch) + r"\s*\n\s*\{").search(text, b)
    v = text.index("value", m.end())
    return list_after(text, v, width)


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
    clock = re.findall(r"ClockTime = ([0-9.]+) s", text)
    return {"iterations": iters, "initial_residuals_last": last,
            "max_initial_residual_last": max(last.values()) if last else None,
            "residual_control_met": "solution converged" in text,
            "clock_seconds": float(clock[-1]) if clock else None, "fatal_error": "FOAM FATAL" in text}


def fo_table(case: Path, name: str) -> np.ndarray:
    files = sorted(glob.glob(str(case / "postProcessing" / "**" / name / "**" / "surfaceFieldValue.dat"), recursive=True))
    rows = []
    for line in Path(files[-1]).read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        rows.append([float(v) for v in line.replace("(", " ").replace(")", " ").split()])
    return np.array(rows)


def mesh_ok(log: Path) -> dict:
    text = log.read_text()
    m = re.search(r"cells:\s+(\d+)", text)
    a = re.search(r"Max aspect ratio = ([0-9.eE+-]+)", text)
    return {"cells": int(m.group(1)) if m else None, "max_aspect_ratio": float(a.group(1)) if a else None,
            "mesh_ok": "Mesh OK" in text}


# ---------------------------------------------------------------- flow

def summarize_flow(case: Path) -> dict:
    info = case_info(case)
    p = fo_table(case, "inletP")
    q = fo_table(case, "flux")
    res = residuals(case / "log.solver")
    dp = mc.RHO * p[-1, 1]
    k = np.searchsorted(p[:, 0], p[-1, 0] - 500)
    return {"label": LABEL, "kind": "flow", "level": int(info["level"]), "case_dir": str(case.resolve()),
            "mesh": mesh_ok(case / "log.checkMesh"), **res,
            "dp_pa": float(dp), "dp_change_last_500": float(abs(dp - mc.RHO * p[k, 1]) / abs(dp)),
            "volume_flux": float(q[-1, 1]), "volume_flux_exact": mc.U_IN * mc.CHAN_W * mc.CHAN_H,
            "u_in": mc.U_IN, "d_h": mc.D_H}


# ---------------------------------------------------------------- conjugate case

def keyed(xz: np.ndarray) -> list:
    return [(int(round(a * 1e10)), int(round(b * 1e10))) for a, b in xz]


def width_profile(x: np.ndarray, z: np.ndarray, t: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Width-weighted mean of t over z at each x (structured rows), sorted by x."""
    kx = np.round(x * 1e10).astype(np.int64)
    xs = np.unique(kx)
    prof = np.array([(t[kx == v] * w[kx == v]).sum() / w[kx == v].sum() for v in xs])
    return xs / 1e10, prof


def at_stations(xs: np.ndarray, prof: np.ndarray) -> list:
    return [float(np.interp(s, xs, prof)) for s in mc.STATIONS]


def solid_geometry(case: Path) -> dict:
    last = times(case, "solid/C")[-1]
    C = internal(last / "solid" / "C", 3)
    V = internal(last / "solid" / "V", 1)
    Cb = patch_value(last / "solid" / "C", "bottom", 3)
    return {"C": C, "V": V, "Cb": Cb}


def plane_profile(g: dict, T: np.ndarray, y_plane: float) -> tuple[np.ndarray, np.ndarray]:
    C, V = g["C"], g["V"]
    ky = np.round(C[:, 1] * 1e10).astype(np.int64)
    ys = np.unique(ky) / 1e10
    lo, hi = ys[ys < y_plane].max(), ys[ys > y_plane].min()
    sel_lo = np.abs(C[:, 1] - lo) < 1e-10
    sel_hi = np.abs(C[:, 1] - hi) < 1e-10
    # sort on coordinates rounded to 0.1 nm (raw floats differ in the last bits between blocks)
    order_lo = np.lexsort((np.round(C[sel_lo, 2] * 1e10), np.round(C[sel_lo, 0] * 1e10)))
    order_hi = np.lexsort((np.round(C[sel_hi, 2] * 1e10), np.round(C[sel_hi, 0] * 1e10)))
    xz_lo, xz_hi = C[sel_lo][order_lo][:, [0, 2]], C[sel_hi][order_hi][:, [0, 2]]
    assert np.abs(xz_lo - xz_hi).max() < 1e-10, "layers do not match"
    a = (y_plane - lo) / (hi - lo)
    t = (1 - a) * T[sel_lo][order_lo] + a * T[sel_hi][order_hi]
    # weights: cell widths in z, proportional to V / (dx dy) with dx, dy constant along a row
    w = V[sel_lo][order_lo]
    return width_profile(xz_lo[:, 0], xz_lo[:, 1], t, w)


def bottom_profile(g: dict, Tb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    C, V, Cb = g["C"], g["V"], g["Cb"]
    ymin = C[:, 1].min()
    sel = np.abs(C[:, 1] - ymin) < 1e-10
    vol = dict(zip(keyed(C[sel][:, [0, 2]]), V[sel]))
    w = np.array([vol[k] for k in keyed(Cb[:, [0, 2]])])
    xs, prof = width_profile(Cb[:, 0], Cb[:, 2], Tb, w)
    return xs, prof, w


def cht_values(case: Path, tdir: Path, g: dict, base: str) -> dict:
    T = internal(tdir / "solid" / "T", 1)
    Tb = patch_value(tdir / "solid" / "T", "bottom", 1)
    tb = mc.BASE[base]
    xs, prof, w = bottom_profile(g, Tb)
    out = {"bottom_stations_c": [v - C0 for v in at_stations(xs, prof)],
           "bottom_mean_c": float((Tb * w).sum() / w.sum() - C0), "bottom_max_c": float(Tb.max() - C0),
           "bottom_max_x_mm": float(g["Cb"][int(np.argmax(Tb)), 0] * 1e3)}
    if base == "full":
        out["trunc_plane_stations_c"] = [v - C0 for v in at_stations(*plane_profile(g, T, -mc.BASE["trunc"]))]
        out["tc_plane_stations_c"] = [v - C0 for v in at_stations(*plane_profile(g, T, -tb + mc.TC_HEIGHT))]
    return out


def flat(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, list):
            for i, x in enumerate(v):
                out[f"{k}[{i}]"] = x
        else:
            out[k] = v
    return out


def summarize_cht(case: Path) -> dict:
    info = case_info(case)
    base, level = info["base"], int(info["level"])
    written = times(case, "solid/T")
    g = solid_geometry(case)
    vals = cht_values(case, written[-1], g, base)
    bulk = fo_table(case, "outletBulk")
    mdot = mc.RHO * mc.U_IN * mc.CHAN_W * mc.CHAN_H
    rise = bulk[-1, 1] - mc.T_IN
    heat_in = mc.Q_FLUX * mc.WIDTH * mc.LENGTH
    out = {"label": LABEL, "kind": "cht", "base": base, "level": level, "case_dir": str(case.resolve()),
           "mesh_fluid": mesh_ok(case / "log.checkMesh.fluid"), "mesh_solid": mesh_ok(case / "log.checkMesh.solid"),
           **residuals(case / "log.solver"), "time": written[-1].name,
           "outlet_bulk_c": float(bulk[-1, 1] - C0), "bulk_rise_k": float(rise),
           "balance_rise_p_over_n_k": mc.POWER / mc.CHANNELS / (mdot * mc.CP),
           "balance_rise_qwl_k": heat_in / (mdot * mc.CP),
           "heat_in_qwl_w": heat_in, "p_over_n_w": mc.POWER / mc.CHANNELS, "mdot_kg_s": mdot,
           "q_flux": mc.Q_FLUX, "stations_mm": [s * 1e3 for s in mc.STATIONS], **vals}
    out["bulk_rise_over_qwl_balance"] = out["bulk_rise_k"] / out["balance_rise_qwl_k"]
    if len(written) >= 2:
        prev = cht_values(case, written[-2], g, base)
        a, b = flat(vals), flat(prev)
        out["previous_time"] = written[-2].name
        out["max_abs_change_k"] = max(abs(a[k] - b[k]) for k in a if not k.endswith("_x_mm"))
        k = np.searchsorted(bulk[:, 0], float(written[-2].name))
        out["bulk_change_k"] = float(abs(bulk[-1, 1] - bulk[min(k, len(bulk) - 1), 1]))
    return out


def case_main(args) -> None:
    info = case_info(args.case)
    s = summarize_flow(args.case) if info["kind"] == "flow" else summarize_cht(args.case)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"coldplate_{args.case.name}"
    (args.out / f"{name}.json").write_text(json.dumps(s, indent=1) + "\n")
    if s["kind"] == "flow":
        print(f"{name}: iters={s['iterations']} res={s['max_initial_residual_last']:.1e} dp={s['dp_pa']:.3f} Pa "
              f"flux={s['volume_flux']:.6e}/{s['volume_flux_exact']:.6e}")
    else:
        print(f"{name}: iters={s['iterations']} res={s['max_initial_residual_last']:.1e} bulk rise={s['bulk_rise_k']:.5f} K "
              f"(balance qWL {s['balance_rise_qwl_k']:.5f}, P/N {s['balance_rise_p_over_n_k']:.5f}) bottom "
              f"{[round(v, 4) for v in s['bottom_stations_c']]} mean={s['bottom_mean_c']:.4f} max={s['bottom_max_c']:.4f} "
              f"change={s.get('max_abs_change_k', float('nan')):.1e}")


# ---------------------------------------------------------------- series and pictures

def richardson(f0: float, f1: float, f2: float) -> dict:
    d10, d21 = f1 - f0, f2 - f1
    out = {"coarse": f0, "medium": f1, "fine": f2, "richardson_p2": f2 + d21 / 3.0}
    if d10 * d21 > 0 and abs(d21) > 0:
        p = math.log(d10 / d21) / math.log(2.0)
        out.update({"monotone": True, "order": p, "richardson": f2 + d21 / (2.0 ** p - 1.0) if p > 0 else None})
    else:
        out.update({"monotone": False, "order": None, "richardson": None})
    return out


def picture(s: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    case = Path(s["case_dir"])
    last = times(case, "solid/T")[-1]
    tb = mc.BASE[s["base"]]
    parts = []
    for r in ("fluid", "solid"):
        C = internal(last / r / "C", 3)
        T = internal(last / r / "T", 1) - C0
        parts.append((r, C, T))
    zc, xm = 0.5 * mc.WIDTH, 0.5 * mc.LENGTH
    fig = plt.figure(figsize=(13.0, 6.0), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=[2.4, 1.0])
    fig.suptitle(f"{LABEL}: one Qu & Mudawar channel, Re 890, q'' = {mc.Q_FLUX / 1e6:.4f} MW/m$^2$, "
                 f"{'truncated' if s['base'] == 'trunc' else 'full'} base ({tb * 1e6:.1f} um), level {s['level']} "
                 f"(fluid {s['mesh_fluid']['cells']:,}, copper {s['mesh_solid']['cells']:,} cells)", fontsize=10)
    # mid-channel plane: the two cell layers next to z = W/2 (a face plane), averaged
    pts, vals = [], []
    for r, C, T in parts:
        dz = np.abs(C[:, 2] - zc)
        sel = dz <= dz.min() * (1 + 1e-6)
        pts.append(C[sel][:, :2])
        vals.append(T[sel])
    P, V = np.vstack(pts), np.concatenate(vals)
    key = np.round(P * 1e10).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    Vm = np.bincount(inv, V) / np.bincount(inv)
    xy = uniq / 1e10
    ax = fig.add_subplot(grid[0, 0])
    tri = Triangulation(xy[:, 0] * 1e3, (xy[:, 1] + tb) * 1e3)
    c = ax.tricontourf(tri, Vm, levels=24, cmap="inferno")
    ax.tricontour(tri, Vm, levels=12, colors="w", linewidths=0.3)
    ax.axhline(tb * 1e3, color="c", lw=0.6, ls="--")
    ax.set_xlabel("x [mm] (flow from left to right)")
    ax.set_ylabel("y [mm] above the base bottom")
    ax.set_title("Temperature [C] on the mid-channel plane z = W/2 (vertical scale stretched; dashed: channel bottom)",
                 fontsize=9)
    fig.colorbar(c, ax=ax, shrink=0.85, label="T [C]")
    # cross-section: the cell layer nearest x = L/2
    ax = fig.add_subplot(grid[0, 1])
    allC = np.vstack([C for _, C, _ in parts])
    allT = np.concatenate([T for _, _, T in parts])
    xs = np.unique(np.round(allC[:, 0] * 1e10)) / 1e10
    xn = xs[np.argmin(np.abs(xs - xm))]
    sel = np.abs(allC[:, 0] - xn) < 1e-10
    tri = Triangulation(allC[sel, 2] * 1e6, (allC[sel, 1] + tb) * 1e6)
    c = ax.tricontourf(tri, allT[sel], levels=24, cmap="inferno")
    for zz in (mc.RIB, mc.RIB + mc.CHAN_W):
        ax.plot([zz * 1e6, zz * 1e6], [tb * 1e6, (tb + mc.CHAN_H) * 1e6], "c-", lw=0.8)
    ax.plot([mc.RIB * 1e6, (mc.RIB + mc.CHAN_W) * 1e6], [tb * 1e6, tb * 1e6], "c-", lw=0.8)
    equal = s["base"] == "trunc"          # the full base is 14 widths tall: stretch z instead
    if equal:
        ax.set_aspect("equal")
    ax.set_xlim(0.0, mc.WIDTH * 1e6)
    ax.set_xlabel("z [um]" + ("" if equal else " (horizontal scale stretched)"))
    ax.set_ylabel("y [um] above the base bottom")
    ax.set_title(f"Cross-section x = {xn * 1e3:.2f} mm\n(cyan: channel walls)", fontsize=9)
    fig.colorbar(c, ax=ax, shrink=0.85, label="T [C]")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def series_main(args) -> None:
    summaries = [json.loads(p.read_text()) for p in args.summaries]
    args.out.mkdir(parents=True, exist_ok=True)
    out, lines = {"label": LABEL}, []
    groups = {}
    for s in summaries:
        groups.setdefault("flow" if s["kind"] == "flow" else f"cht-{s['base']}", {})[s["level"]] = s
    for name, group in sorted(groups.items()):
        levels = sorted(group)
        keys = ["dp_pa"] if name == "flow" else \
            [k for k, v in flat(group[levels[-1]]).items()
             if k.startswith(("bulk_rise_k", "outlet_bulk_c", "bottom_", "trunc_plane", "tc_plane"))
             and isinstance(v, float)]
        entry = {"levels": levels}
        lines.append(f"{name} ({LABEL}); levels {levels}")
        for k in keys:
            vals = [flat(group[l])[k] for l in levels]
            if len(levels) == 3:
                r = richardson(*vals)
            else:
                r = {"values": vals, "richardson_p2": vals[-1] + (vals[-1] - vals[-2]) / 3.0 if len(vals) > 1 else None}
            entry[k] = r
            order = (f"{r['order']:.2f}" if r.get("order") is not None else "nonmon") if len(levels) == 3 else "-"
            rich = f"{r['richardson']:.5f}" if r.get("richardson") is not None else "-"
            r2 = f"{r['richardson_p2']:.5f}" if r.get("richardson_p2") is not None else "-"
            lines.append(f"  {k:26s} " + " ".join(f"{v:12.5f}" for v in vals) + f" {order:>7s} {rich:>12s} {r2:>12s}")
        if name != "flow":
            pic = f"coldplate_{name}_L{levels[-1]}.png"
            picture(group[levels[-1]], args.out / pic)
            entry["picture"] = pic
        out[name] = entry
    (args.out / "coldplate_series.json").write_text(json.dumps(out, indent=1) + "\n")
    (args.out / "coldplate_series.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("case")
    a.add_argument("case", type=Path)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("series")
    b.add_argument("summaries", type=Path, nargs="+")
    b.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "case":
        case_main(args)
    else:
        series_main(args)


if __name__ == "__main__":
    main()
