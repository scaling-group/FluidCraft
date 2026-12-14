#!/usr/bin/env python3
"""Summaries (JSON) and the mesh series of the H5 OpenFOAM runs built by make_case.py (our OpenFOAM computation).

``case`` on a flow case: pressure on the inlet face (mean) and the volume flux of each outlet. On a cht case:
the outlet bulk (flux-weighted) temperature of each channel and of all, the energy balance; the base-bottom
temperatures (face values): the hot-spot mean and maximum, the mean of the rest, the mean of the whole bottom
(area weighted), the peak and its place, and the bottom temperature along z = 3.0 mm and x = 5.0 mm (face centres
of the row nearest to the line); the pressure of the frozen flow per x column of fluid cells, the volume-weighted
mean over every fluid cell and over the cells at least ``d`` from the walls of their channel (d = three fluidcraft
cells at 16 and 32 cells across a channel); every temperature also on the previous written time (the change).

``series``: the three levels, observed order and Richardson value of every scalar.

Usage: post_hotspot.py case <case directory> --out <dir>
       post_hotspot.py series <summary JSON files> --out <dir>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coldplate"))
import post as cpost  # noqa: E402

_spec = importlib.util.spec_from_file_location("hs_case", HERE / "make_case.py")
hs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hs)

LABEL = cpost.LABEL
C0 = 273.15
A_HOT = (hs.HOT_X[1] - hs.HOT_X[0]) * (hs.HOT_Z[1] - hs.HOT_Z[0])
A_ALL = hs.LENGTH * hs.WIDTH
CORE_UM = (3 * 500.0 / 16, 3 * 500.0 / 32)


def summarize_flow(case: Path) -> dict:
    info = cpost.case_info(case)
    p = cpost.fo_table(case, "inletP")
    res = cpost.residuals(case / "log.solver")
    fluxes = [float(cpost.fo_table(case, f"flux{c}")[-1, 1]) for c in range(1, hs.N_CH + 1)]
    dp = hs.RHO * p[-1, 1]
    k = np.searchsorted(p[:, 0], p[-1, 0] - 500)
    return {"label": LABEL, "kind": "flow", "level": int(info["level"]), "case_dir": str(case.resolve()),
            "mesh": cpost.mesh_ok(case / "log.checkMesh"), **res, "dp_inlet_face_pa": float(dp),
            "dp_change_last_500": float(abs(dp - hs.RHO * p[k, 1]) / abs(dp)), "outlet_flux": fluxes,
            "outlet_flux_exact": hs.U_IN * hs.CHAN_W * hs.CHAN_H, "u_in": hs.U_IN, "d_h": hs.D_H}


def bottom_values(case: Path, tdir: Path) -> dict:
    """Face values of T and face centres of the two bottom patches."""
    cdir = cpost.times(case, "solid/C")[-1]
    out = {}
    for patch in ("bottom", "bottomHot"):
        t = cpost.patch_value(tdir / "solid" / "T", patch, 1)
        c = cpost.patch_value(cdir / "solid" / "C", patch, 3)
        out[patch] = (c, t)
    return out


def line_profile(c: np.ndarray, t: np.ndarray, axis: int, fixed_axis: int, value: float) -> tuple[list, list]:
    """The face values of the row of faces whose centre is nearest to ``value`` along ``fixed_axis``, sorted along
    ``axis``."""
    d = np.abs(c[:, fixed_axis] - value)
    sel = d <= d.min() * (1.0 + 1e-9) + 1e-12
    order = np.argsort(c[sel, axis])
    return (c[sel, axis][order] * 1e3).tolist(), (t[sel][order] - C0).tolist()


def bottom_map(case: Path, tdir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Face centres (m) and temperatures (K) of the whole base bottom."""
    vals = bottom_values(case, tdir)
    return (np.vstack([vals["bottom"][0], vals["bottomHot"][0]]),
            np.concatenate([vals["bottom"][1], vals["bottomHot"][1]]))


def temperatures(case: Path, tdir: Path) -> dict:
    c, t = bottom_map(case, tdir)
    i = int(np.argmax(t))
    xs, tx = line_profile(c, t, 0, 2, 3.0e-3)
    zs, tz = line_profile(c, t, 2, 0, 5.0e-3)
    return {"T_base_max": float(t[i] - C0), "x_max_mm": float(c[i, 0] * 1e3), "z_max_mm": float(c[i, 2] * 1e3),
            "line_z3_x_mm": xs, "line_z3_T": tx, "line_x5_z_mm": zs, "line_x5_T": tz}


def pressure_columns(case: Path, flow_dir: Path) -> dict:
    tdir = cpost.times(flow_dir, "p")[-1]
    p = cpost.internal(tdir / "p", 1)
    cdir = cpost.times(case, "fluid/C")[-1] / "fluid"
    c = cpost.internal(cdir / "C", 3)
    v = cpost.internal(cdir / "V", 1)
    assert len(c) == len(p) == len(v), (len(c), len(p), len(v))
    key = np.round(c[:, 0] * 1e9).astype(np.int64)
    cols, inv = np.unique(key, return_inverse=True)
    out = {"x_mm": (cols * 1e-6).tolist(),
           "p_all_pa": (np.bincount(inv, weights=v * p) / np.bincount(inv, weights=v) * hs.RHO).tolist()}
    y = c[:, 1]
    z = c[:, 2]
    zw = np.full(len(z), np.inf)
    for k in hs.CHAN_K:
        a, b = hs.ZS[k], hs.ZS[k + 1]
        inside = (z > a) & (z < b)
        zw = np.where(inside, np.minimum(z - a, b - z), zw)
    wall = np.minimum.reduce([y - hs.BASE, hs.BASE + hs.CHAN_H - y, zw])
    for d_um in CORE_UM:
        w = v * (wall >= d_um * 1e-6)
        out[f"p_core{d_um:g}_pa"] = (np.bincount(inv, weights=w * p) / np.bincount(inv, weights=w) * hs.RHO).tolist()
    out["flow_time"] = tdir.name
    return out


def summarize_cht(case: Path) -> dict:
    info = cpost.case_info(case)
    level = int(info["level"])
    written = cpost.times(case, "solid/T")
    bulk = [cpost.fo_table(case, f"outletBulk{c}")[-1, 1] - C0 for c in range(1, hs.N_CH + 1)]
    hot_mean = cpost.fo_table(case, "hotMean")[-1, 1] - C0
    hot_max = cpost.fo_table(case, "hotMax")[-1, 1] - C0
    bg_mean = cpost.fo_table(case, "bgMean")[-1, 1] - C0
    bg_max = cpost.fo_table(case, "bgMax")[-1, 1] - C0
    q_total = hs.Q_BG * (A_ALL - A_HOT) + hs.Q_HOT * A_HOT
    mdot_cp = hs.RHO * hs.CP * hs.U_IN * hs.CHAN_W * hs.CHAN_H * hs.N_CH
    out = {"label": LABEL, "kind": "cht", "level": level, "case_dir": str(case.resolve()),
           "mesh_fluid": cpost.mesh_ok(case / "log.checkMesh.fluid"),
           "mesh_solid": cpost.mesh_ok(case / "log.checkMesh.solid"),
           **cpost.residuals(case / "log.solver"), "time": written[-1].name,
           "T_out_channels": [float(b) for b in bulk], "T_out_bulk_rise": float(np.mean(bulk) - (hs.T_IN - C0)),
           "T_out_balance_rise": q_total / mdot_cp, "heat_w": q_total,
           "T_hot_mean": float(hot_mean), "T_hot_max": float(hot_max), "T_bg_mean": float(bg_mean),
           "T_bg_max": float(bg_max),
           "T_base_mean": float((hot_mean * A_HOT + bg_mean * (A_ALL - A_HOT)) / A_ALL)}
    out.update(temperatures(case, written[-1]))
    flow_from = info.get("flow_from")
    if flow_from:
        out["pressure"] = pressure_columns(case, Path(flow_from))
    if len(written) >= 2:
        prev = temperatures(case, written[-2])
        out["previous_time"] = written[-2].name
        out["max_abs_change_k"] = max(abs(a - b) for a, b in zip(out["line_z3_T"] + out["line_x5_T"],
                                                                 prev["line_z3_T"] + prev["line_x5_T"]))
    return out


SCALARS = ("T_base_max", "T_hot_mean", "T_hot_max", "T_bg_mean", "T_base_mean", "T_out_bulk_rise",
           "T_out_channels[0]", "T_out_channels[1]", "T_out_channels[2]", "T_out_channels[3]")


def case_main(args) -> None:
    info = cpost.case_info(args.case)
    s = summarize_flow(args.case) if info["kind"] == "flow" else summarize_cht(args.case)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"hotspot_{args.case.name}"
    (args.out / f"{name}.json").write_text(json.dumps(s, indent=1) + "\n")
    if s["kind"] == "cht":            # the base-bottom map for the pictures (x, z in mm, T in C)
        c, t = bottom_map(args.case, cpost.times(args.case, "solid/T")[-1])
        np.savez(args.out / f"{name}_bottom.npz", x_mm=c[:, 0] * 1e3, z_mm=c[:, 2] * 1e3, T=t - C0)
    if s["kind"] == "flow":
        print(f"{name}: iters={s['iterations']} res={s['max_initial_residual_last']:.1e} "
              f"dp(inlet face)={s['dp_inlet_face_pa']:.3f} Pa flux={s['outlet_flux']}")
    else:
        print(f"{name}: iters={s['iterations']} res={s['max_initial_residual_last']:.1e} max={s['T_base_max']:.4f} C "
              f"at ({s['x_max_mm']:.3f}, {s['z_max_mm']:.3f}) mm hot mean={s['T_hot_mean']:.4f} base mean="
              f"{s['T_base_mean']:.4f} bulk rise={s['T_out_bulk_rise']:.5f} (balance {s['T_out_balance_rise']:.5f}) "
              f"change={s.get('max_abs_change_k', float('nan')):.1e}")


def series_main(args) -> None:
    summaries = [json.loads(p.read_text()) for p in args.summaries]
    group = {s["level"]: s for s in summaries if s["kind"] == "cht"}
    levels = sorted(group)
    out, lines = {"label": LABEL, "levels": levels}, [f"H5 cht ({LABEL}); levels {levels}"]
    for k in SCALARS:
        vals = [cpost.flat(group[lv])[k] for lv in levels]
        r = cpost.richardson(*vals) if len(vals) == 3 else {"values": vals}
        out[k] = r
        order = f"{r['order']:.2f}" if r.get("order") is not None else "-"
        rich = f"{r['richardson']:.5f}" if r.get("richardson") is not None else "-"
        lines.append(f"  {k:20s} " + " ".join(f"{v:12.5f}" for v in vals) + f" {order:>7s} {rich:>12s}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "hotspot_series.json").write_text(json.dumps(out, indent=1) + "\n")
    (args.out / "hotspot_series.txt").write_text("\n".join(lines) + "\n")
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
