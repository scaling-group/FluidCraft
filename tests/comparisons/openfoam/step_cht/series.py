#!/usr/bin/env python3
"""Mesh series, comparison with the printed tables and pictures of the step over a conducting slab.

    series.py --summary <dir> [<dir> ...] --out <dir> [--div linear|linearUpwind] [--no-figures]

reads the ``<case>.json`` and ``<case>.npz`` files written by ``post.py case`` (several
directories may be given; a later one wins for a case of the same name) and writes

* ``xstep_series.json``: every reported quantity on the three meshes, observed order,
  extrapolated value and grid-convergence index, the differences from the tables of
  Ramsak (2015), the checks of the interface condition;
* ``xstep_tables.txt``: the same as plain tables;
* the pictures ``xstep_*.png``.

Grid-convergence index (Celik et al. 2008, refinement ratio 2, f1 fine, f2 medium, f3 coarse):
p = ln((f3 - f2) / (f2 - f1)) / ln 2, extrapolated f1 + (f1 - f2) / (2^p - 1),
GCI = 1.25 |f1 - f2| / |f1| / (2^p - 1). When the three values are not monotone or p <= 0, no
order is given and GCI = 3 |f1 - f2| / |f1| / 3 (p = 2 with factor 3).
Differences from the tables: relative for Nusselt numbers and positions; temperatures as
differences (the scale T_w - T_in is 1). Classes: below 1 %, 1 to 5 %, above 5 %.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RANGES = {"x1": (12.10, 12.20), "x2": (9.63, 9.72), "x3": (20.94, 20.98)}
RAMSAK_BEM = {"n": [40, 80, 120],
              "x0": [0.171, 0.174, 0.173], "x1": [12.315, 12.222, 12.201],
              "x2": [9.880, 9.748, 9.720], "x3": [20.846, 20.956, 20.969],
              "nu_mean": {"1": [0.42450, 0.42474, 0.42463], "10": [1.79125, 1.79231, 1.79259],
                          "100": [2.59976, 2.60153, 2.60206], "1000": [2.71880, 2.72083, 2.72126],
                          "inf": [2.73266, 2.73476, 2.73529]}}
KANNA_RE100 = {"nu_mean": 0.97, "nu_max": 3.05, "nu_max_x_over_h": 2.71, "x1": 2.55}
COLORS = {"1": "#0072B2", "10": "#E69F00", "100": "#009E73", "1000": "#D55E00", "inf": "#000000"}


def load(dirs: list) -> dict:
    cases = {}
    for d in dirs:
        for path in sorted(Path(d).glob("*.json")):
            data = json.loads(path.read_text())
            if isinstance(data, dict) and data.get("kind") in ("flow", "cht", "layer"):
                data["_npz"] = str(path.with_suffix(".npz"))
                data["_dir"] = Path(d).resolve().parent.name      # the run folder
                cases[data["case"]] = data
    return cases


def gci(values: dict) -> dict:
    """``values``: n -> value for the three meshes (or fewer)."""
    ns = sorted(values)
    out = {"n": ns, "values": [values[n] for n in ns]}
    if len(ns) != 3 or any(values[n] is None for n in ns) or ns[1] != 2 * ns[0] or ns[2] != 2 * ns[1]:
        return out
    f3, f2, f1 = (values[n] for n in ns)
    e21, e32 = f2 - f1, f3 - f2
    out["fine_minus_medium"] = f1 - f2
    if e21 == 0.0:
        out.update({"monotone": True, "gci_fine_percent": 0.0})
        return out
    ratio = e32 / e21
    if ratio > 1.0:
        p = math.log(ratio) / math.log(2.0)
        out.update({"monotone": True, "order": p, "extrapolated": f1 + (f1 - f2) / (2.0 ** p - 1.0),
                    "gci_fine_percent": 100.0 * 1.25 * abs(e21 / f1) / (2.0 ** p - 1.0)})
    else:
        out.update({"monotone": ratio > 0.0, "order": None,
                    "note": "differences do not shrink" if ratio > 0.0 else "not monotone",
                    "gci_fine_percent": 100.0 * 3.0 * abs(e21 / f1) / 3.0})
    return out


def klass(fraction: float) -> str:
    a = abs(fraction)
    return "below 1 %" if a < 0.01 else ("1 to 5 %" if a <= 0.05 else "above 5 %")


def converged(c: dict) -> bool:
    """The iterative criterion: last initial residuals and the change between the last two writes at most 1e-6."""
    if c["kind"] == "flow":
        res = [v for v in c["initial_residuals_last"].values() if v is not None]
    else:
        res = [c["initial_residual_h_last"]]
    change = [v for v in c["relative_change_between_writes"].values() if v is not None]
    return bool(res) and max(res) <= 1e-6 and bool(change) and max(change) <= 1e-6


def group(cases: dict, kind: str) -> dict:
    """(re, div[, k]) -> {n: summary}, of the runs that meet the iterative criterion."""
    out = {}
    for c in cases.values():
        if c["kind"] != kind or not converged(c):
            continue
        key = (c["re"], c["div"]) + ((c["k"],) if kind == "cht" else ())
        out.setdefault(key, {})[c["n"]] = c
    return out


def build(cases: dict) -> dict:
    ref = json.loads((HERE / "ramsak2015_tables.json").read_text(encoding="utf-8"))
    result = {"flow": [], "energy": [], "layer": [], "limit": [], "not_converged": [], "reference": ref["source"]}
    for c in sorted(cases.values(), key=lambda c: c["case"]):
        if c["kind"] == "flow" and not converged(c):
            result["not_converged"].append({
                "case": c["case"], "dir": c["_dir"], "re": c["re"], "n": c["n"], "div": c["div"], "relax": c["relax"],
                "iterations": c["iterations"], "initial_residuals_last": c["initial_residuals_last"],
                "relative_change_between_writes": c["relative_change_between_writes"]})
        elif c["kind"] == "cht" and not converged(c):
            result["not_converged"].append({
                "case": c["case"], "dir": c["_dir"], "iterations": c["iterations"],
                "initial_residual_h_last": c["initial_residual_h_last"],
                "relative_change_between_writes": c["relative_change_between_writes"]})

    for (re_, div), runs in sorted(group(cases, "flow").items()):
        entry = {"re": re_, "div": div, "cases": {n: runs[n]["case"] for n in sorted(runs)},
                 "dirs": {n: runs[n]["_dir"] for n in sorted(runs)},
                 "iterative": {n: {"initial_residuals_last": runs[n]["initial_residuals_last"],
                                   "relative_change_between_writes": runs[n]["relative_change_between_writes"],
                                   "iterations": runs[n]["iterations"]} for n in sorted(runs)}}
        for key in ("x0", "x1", "x2", "x3"):
            entry[key + "_over_h"] = gci({n: runs[n]["lengths_over_h"][key] for n in runs})
            entry[key + "_over_h_quadratic"] = gci({n: runs[n]["lengths_over_h"][key + "_quadratic"] for n in runs})
        if re_ == 800.0:
            fine = max(runs)
            ticket = {"n": fine}
            for key, (lo, hi) in RANGES.items():
                v = runs[fine]["lengths_over_h"][key]
                ticket[key] = {"value": v, "range": [lo, hi], "inside": bool(lo <= v <= hi),
                               "within_1_percent": bool(0.99 * lo <= v <= 1.01 * hi),
                               "from_ramsak_percent": 100.0 * (v / ref["table2_lengths_over_h"][key] - 1.0)}
            ticket["passed"] = all(ticket[key]["within_1_percent"] for key in RANGES)
            entry["entry_ticket"] = ticket
        result["flow"].append(entry)

    kcol = {"1": 1, "10": 2, "100": 3, "1000": 4}
    t3 = dict(zip(("1", "10", "100", "1000"), ref["table3_mean_nusselt"]["benchmark"]))
    t3["inf"] = ref["table3_mean_nusselt"]["non_conjugate"]
    t4 = ref["table4_extremes"]
    for (re_, div, k), runs in sorted(group(cases, "cht").items(), key=lambda kv: (kv[0][0], kv[0][1], float(kv[0][2]))):
        fine = max(runs)
        entry = {"re": re_, "div": div, "k": k, "cases": {n: runs[n]["case"] for n in sorted(runs)},
                 "dirs": {n: runs[n]["_dir"] for n in sorted(runs)},
                 "iterative": {n: {"initial_residual_h_last": runs[n]["initial_residual_h_last"],
                                   "relative_change_between_writes": runs[n]["relative_change_between_writes"],
                                   "heat_balance_relative": runs[n]["heat_balance_relative"],
                                   "interface_flux_mismatch_relative": runs[n].get("interface_flux_mismatch_relative")}
                               for n in sorted(runs)}}
        for key in ("nu_mean", "nu_max", "nu_max_x_over_h", "theta_min", "theta_min_x_over_h"):
            if key in runs[fine]:
                entry[key] = gci({n: runs[n][key] for n in runs})
        if re_ == 800.0 and k in t3:
            f = runs[fine]
            against = {"n": fine}

            def one(name, ours, printed, relative=True):
                d = (ours / printed - 1.0) if relative else (ours - printed)
                against[name] = {"ours": ours, "ramsak": printed, "difference_percent": 100.0 * d, "class": klass(d)}

            one("nu_mean", f["nu_mean"], t3[k])
            if k == "inf":
                one("nu_max", f["nu_max"], t4["non_conjugate_nusselt_max"])
                one("nu_max_x_over_h", f["nu_max_x_over_h"], t4["non_conjugate_nusselt_max_x_over_h"])
            else:
                i = t4["k"].index(int(k))
                one("nu_max", f["nu_max"], t4["nusselt_max"][i])
                one("nu_max_x_over_h", f["nu_max_x_over_h"], t4["nusselt_max_x_over_h"][i])
                one("theta_min", f["theta_min"], t4["theta_min"][i], relative=False)
                one("theta_min_x_over_h", f["theta_min_x_over_h"], t4["theta_min_x_over_h"][i])
                col = kcol[k]
                medium = runs.get(fine // 2)

                def table(name, ours, rows, relative, ours_medium=None):
                    printed = np.array([r[col] for r in rows])
                    ours = np.array(ours)
                    d = (ours / printed - 1.0) if relative else (ours - printed)
                    worst = int(np.argmax(np.abs(d)))
                    counts = {c: int(sum(klass(v) == c for v in d)) for c in ("below 1 %", "1 to 5 %", "above 5 %")}
                    against[name] = {"points": len(d), "max_difference_percent": 100.0 * float(np.abs(d).max()),
                                     "at": rows[worst][0], "ours_there": float(ours[worst]),
                                     "ramsak_there": float(printed[worst]), "class": klass(float(np.abs(d).max())),
                                     "counts": counts, "ours": ours.tolist(), "ramsak": printed.tolist()}
                    if ours_medium is not None:
                        against[name]["fine_minus_medium_max"] = float(np.abs(ours - np.array(ours_medium)).max())

                table("table5_theta_w", f["theta_w_stations"], ref["table5_interface_temperature"]["rows"], False,
                      medium["theta_w_stations"] if medium else None)
                table("table6_nu", f["nu_stations"], ref["table6_local_nusselt"]["rows"], True,
                      medium["nu_stations"] if medium else None)
                for name, tab, key in (("table7_profile", "table7_profile_x6h", "x_over_h_6"),
                                       ("table8_profile", "table8_profile_x14h", "x_over_h_14"),
                                       ("table9_profile", "table9_profile_x30h", "x_over_h_30")):
                    table(name, f["profiles"][key]["theta"], ref[tab]["rows"], False,
                          medium["profiles"][key]["theta"] if medium else None)
            entry["against_ramsak"] = against
        result["energy"].append(entry)

    for c in sorted((c for c in cases.values() if c["kind"] == "layer"), key=lambda c: c["k"]):
        if c["initial_residual_h_last"] is None or c["initial_residual_h_last"] > 1e-6:
            # an unconverged run of the check says nothing about the interface condition
            result["not_converged"].append({
                "case": c["case"], "dir": c["_dir"], "iterations": c["iterations"],
                "initial_residual_h_last": c["initial_residual_h_last"],
                "relative_change_between_writes": {"theta_w_error": c["theta_w_error"]}})
            continue
        result["layer"].append({key: c.get(key) for key in ("case", "k", "flow", "iterations", "theta_w_exact", "theta_w_error", "cell_error_max",
                                                         "initial_residual_h_last", "mesh")} | {"dir": c["_dir"]})
    energy = group(cases, "cht")
    for (re_, div, k), runs in sorted(energy.items()):
        if k == "inf" or float(k) < 1e5:
            continue
        for n in sorted(runs):
            other = energy.get((re_, div, "inf"), {}).get(n)
            if other:
                result["limit"].append({"re": re_, "div": div, "k": k, "n": n,
                                        "cases": [runs[n]["case"], other["case"]],
                                        "nu_mean": [runs[n]["nu_mean"], other["nu_mean"]],
                                        "nu_max": [runs[n]["nu_max"], other["nu_max"]],
                                        "nu_mean_difference_percent": 100.0 * (runs[n]["nu_mean"] / other["nu_mean"] - 1.0),
                                        "nu_max_difference_percent": 100.0 * (runs[n]["nu_max"] / other["nu_max"] - 1.0)})
    return result


# ---------------------------------------------------------------- plain tables

def fmt(v, digits=4):
    return "-" if v is None else f"{v:.{digits}f}"


def gci_row(name: str, g: dict, digits=4) -> str:
    cells = [name] + [fmt(v, digits) for v in g["values"]]
    cells += [fmt(g.get("order"), 2), fmt(g.get("extrapolated"), digits),
              fmt(g.get("gci_fine_percent"), 3) + (" %" if g.get("gci_fine_percent") is not None else ""),
              g.get("note", "")]
    return " | ".join(cells)


def tables(result: dict) -> str:
    lines = []
    for e in result["flow"]:
        lines.append(f"FLOW Re {e['re']:g}, {e['div']}; meshes N = {e['x1_over_h']['n']}; cases {list(e['cases'].values())}")
        lines.append("quantity | " + " | ".join(f"N={n}" for n in e["x1_over_h"]["n"]) + " | order | extrapolated | GCI fine | note")
        for key in ("x0", "x1", "x2", "x3"):
            lines.append(gci_row(key + "/h", e[key + "_over_h"]))
        for key in ("x1", "x2", "x3"):
            lines.append(gci_row(key + "/h (quadratic wall slope)", e[key + "_over_h_quadratic"]))
        for n, it in e["iterative"].items():
            lines.append(f"  N={n}: iterations {it['iterations']}, last initial residuals {it['initial_residuals_last']}, "
                         f"change between writes {it['relative_change_between_writes']}")
        if "entry_ticket" in e:
            t = e["entry_ticket"]
            for key in RANGES:
                lines.append(f"  ticket {key}/h = {t[key]['value']:.4f}, range {t[key]['range']}, inside {t[key]['inside']}, "
                             f"within 1 % {t[key]['within_1_percent']}, from Ramsak {t[key]['from_ramsak_percent']:+.3f} %")
            lines.append(f"  ticket passed: {t['passed']}")
        lines.append("")
    for e in result["energy"]:
        lines.append(f"ENERGY Re {e['re']:g}, {e['div']}, k = {e['k']}; cases {list(e['cases'].values())}")
        lines.append("quantity | " + " | ".join(f"N={n}" for n in e["nu_mean"]["n"]) + " | order | extrapolated | GCI fine | note")
        for key in ("nu_mean", "nu_max", "nu_max_x_over_h", "theta_min", "theta_min_x_over_h"):
            if key in e:
                lines.append(gci_row(key, e[key]))
        for n, it in e["iterative"].items():
            lines.append(f"  N={n}: residual h {it['initial_residual_h_last']}, change {it['relative_change_between_writes']}, "
                         f"heat balance {it['heat_balance_relative']:.2e}, flux mismatch {it['interface_flux_mismatch_relative']}")
        a = e.get("against_ramsak")
        if a:
            lines.append(f"  against Ramsak (N = {a['n']}):")
            for key, v in a.items():
                if key == "n":
                    continue
                if "ours" in v and not isinstance(v["ours"], list):
                    lines.append(f"    {key}: ours {v['ours']:.4f}, printed {v['ramsak']}, {v['difference_percent']:+.3f} % [{v['class']}]")
                else:
                    lines.append(f"    {key}: {v['points']} points, largest {v['max_difference_percent']:.3f} % at {v['at']} "
                                 f"(ours {v['ours_there']:.4f}, printed {v['ramsak_there']}) [{v['class']}], counts {v['counts']}, "
                                 f"fine - medium max {v.get('fine_minus_medium_max')}")
        lines.append("")
    for e in result["not_converged"]:
        lines.append(f"NOT CONVERGED {e['case']} ({e['dir']}): iterations {e['iterations']}, residuals "
                     f"{e.get('initial_residuals_last', e.get('initial_residual_h_last'))}, change "
                     f"{e['relative_change_between_writes']}")
    for e in result["layer"]:
        lines.append(f"LAYER {e['flow']} k = {e['k']:g} ({e['iterations']} iterations): theta_w exact {e['theta_w_exact']:.12f}, error {e['theta_w_error']:.3e}, "
                     f"cells {e['cell_error_max']:.3e}, residual {e['initial_residual_h_last']}")
    for e in result["limit"]:
        lines.append(f"LIMIT Re {e['re']:g} {e['div']} N={e['n']} k={e['k']} against non-conjugate: mean Nu {e['nu_mean']} "
                     f"({e['nu_mean_difference_percent']:+.4f} %), peak Nu {e['nu_max']} ({e['nu_max_difference_percent']:+.4f} %)")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- pictures

def figures(cases: dict, result: dict, out: Path, DIV: str) -> list:
    """Pictures of the series computed with the convection scheme ``DIV``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = json.loads((HERE / "ramsak2015_tables.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "savefig.dpi": 200})
    written = []
    flows, energy = group(cases, "flow"), group(cases, "cht")

    def save(fig, name):
        fig.savefig(out / name, bbox_inches="tight")
        plt.close(fig)
        written.append(name)

    def stream(ax, npz, xmax):
        x, psi = 2.0 * npz["x"], npz["psi"]
        yn = np.linspace(-1.0, 1.0, psi.shape[0])
        sel = x <= xmax
        ax.contour(x[sel], yn, psi[:, sel], levels=np.arange(0.05, 0.5, 0.05), colors="k", linewidths=0.5)
        ax.contour(x[sel], yn, psi[:, sel], levels=[0.0, 0.5], colors="k", linewidths=0.9)
        low = [v for v in (-0.03, -0.025, -0.02, -0.015, -0.01, -0.005) if v > psi.min()]
        if low:
            ax.contour(x[sel], yn, psi[:, sel], levels=low, colors="#0072B2", linewidths=0.5, linestyles="solid")
        high = [v for v in (0.501, 0.502, 0.504, 0.506) if v < psi.max()]
        if high:
            ax.contour(x[sel], yn, psi[:, sel], levels=high, colors="#D55E00", linewidths=0.5)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-1, 1)
        ax.set_ylabel("y/h")

    # 1. stream function with the three wall positions, and the wall shear near each of them
    runs = flows.get((800.0, DIV))
    if runs:
        fine = max(runs)
        fig = plt.figure(figsize=(7.2, 4.2))
        ax = fig.add_axes([0.07, 0.62, 0.9, 0.3])
        stream(ax, np.load(runs[fine]["_npz"]), 60.0)
        lengths = runs[fine]["lengths_over_h"]
        ax.plot([lengths["x1"]], [-1], "^", color="#0072B2", ms=6, clip_on=False, zorder=5)
        ax.plot([lengths["x2"], lengths["x3"]], [1, 1], "v", color="#D55E00", ms=6, clip_on=False, zorder=5)
        ax.annotate("x1", (lengths["x1"], -1), (lengths["x1"], -0.72), ha="center")
        ax.annotate("x2", (lengths["x2"], 1), (lengths["x2"], 0.62), ha="center")
        ax.annotate("x3", (lengths["x3"], 1), (lengths["x3"], 0.62), ha="center")
        ax.set_xlabel("x/h")
        ax.set_title(f"Our OpenFOAM run ({DIV}), Re 800, N = {fine} cells per channel height: stream function "
                     "(black 0 to 0.5 in steps of 0.05; blue below 0; red above 0.5)", fontsize=7.5)
        published = [("Gartling 1990", ref["table2_lengths_over_h"]["others"]["Gartling 1990"], "s"),
                     ("Gresho et al. 1993", ref["table2_lengths_over_h"]["others"]["Gresho et al. 1993"], "D"),
                     ("Grigoriev & Dargush 1999", ref["table2_lengths_over_h"]["others"]["Grigoriev & Dargush 1999"], "o"),
                     ("Ramsak 2015, BEM extrapolated", [ref["table2_lengths_over_h"][k] for k in ("x1", "x2", "x3")], "*"),
                     ("Ramsak 2015, CFX", ref["table2_lengths_over_h"]["others"]["CFX (same paper)"], "P")]
        shades = {min(runs): "#bbbbbb", sorted(runs)[len(runs) // 2]: "#777777", fine: "#000000"}
        for j, (key, wall, title) in enumerate((("x1", "shear_lower", "lower wall, reattachment x1"),
                                                ("x2", "shear_upper", "upper wall, separation x2"),
                                                ("x3", "shear_upper", "upper wall, reattachment x3"))):
            ax = fig.add_axes([0.07 + 0.315 * j, 0.1, 0.26, 0.36])
            centre = 0.5 * sum(RANGES[key])
            for n in sorted(runs):
                d = np.load(runs[n]["_npz"])
                x = 2.0 * d["x"]
                sel = np.abs(x - centre) < 0.6
                ax.plot(x[sel], d[wall][sel], color=shades.get(n, "k"), label=f"our run, N = {n}")
                ax.plot([runs[n]["lengths_over_h"][key]], [0], "|", color=shades.get(n, "k"), ms=9)
            for (label, values, marker) in published:
                ax.plot([values[j]], [0], marker, mfc="none", color="#D55E00", ms=5, label=label, ls="none")
            ax.axhline(0, color="k", lw=0.4)
            ax.axvspan(*RANGES[key], color="#E69F00", alpha=0.18, lw=0)
            ax.set_xlim(centre - 0.5, centre + 0.5)
            lim = np.abs(ax.get_ylim()).max()
            ax.set_title(title, fontsize=7.5)
            ax.set_xlabel("x/h")
            if j == 0:
                ax.set_ylabel("wall shear du/dy")
                handles, labels = ax.get_legend_handles_labels()
                fig.legend(handles, labels, fontsize=6.5, frameon=False, loc="lower center", ncol=4,
                           bbox_to_anchor=(0.5, -0.13))
        save(fig, "xstep_streamlines.png")

    def crossing_points(rows, col, levels, along_first=True):
        """Where a printed table column crosses the contour levels (linear between printed rows)."""
        pts = []
        for a, b in zip(rows[:-1], rows[1:]):
            for level in levels:
                if (a[col] - level) * (b[col] - level) < 0:
                    t = (level - a[col]) / (b[col] - a[col])
                    pts.append(a[0] + t * (b[0] - a[0]))
        return pts

    def isotherms(ax, npz, xmax, col=None):
        x = 2.0 * npz["x"]
        y = 2.0 * np.concatenate((npz["y_solid"], npz["y"]))
        theta = np.vstack((npz["theta_solid"], npz["theta_fluid"]))
        sel = x <= xmax
        levels = np.arange(0.1, 0.95, 0.1)
        cs = ax.contour(x[sel], y, theta[:, sel], levels=levels, colors="k", linewidths=0.6)
        ax.clabel(cs, fmt="%.1f", fontsize=5.5, inline_spacing=2)
        ax.axhline(-1, color="#777777", lw=0.6)
        if col is not None:
            pts = crossing_points(ref["table5_interface_temperature"]["rows"], col, levels)
            ax.plot(pts, [-1] * len(pts), "o", mfc="none", color="#D55E00", ms=3.5, ls="none")
            for xs, tab in ((6, "table7_profile_x6h"), (14, "table8_profile_x14h"), (30, "table9_profile_x30h")):
                pts = crossing_points(ref[tab]["rows"], col, levels)
                ax.plot([xs] * len(pts), pts, "o", mfc="none", color="#D55E00", ms=3.5, ls="none")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-5, 1)
        ax.set_ylabel("y/h")

    # 2. isotherms through fluid and slab, k = 10 and 1000
    panels = [(k, energy.get((800.0, DIV, k))) for k in ("10", "1000")]
    panels = [(k, r) for k, r in panels if r]
    if panels:
        fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 1.9 * len(panels) + 0.4), sharex=True, squeeze=False)
        for ax, (k, runs) in zip(axes[:, 0], panels):
            fine = max(runs)
            isotherms(ax, np.load(runs[fine]["_npz"]), 60.0, {"1": 1, "10": 2, "100": 3, "1000": 4}[k])
            ax.set_title(f"k = {k}: isotherms 0.1 to 0.9 of our OpenFOAM run (N = {fine}); circles: where the printed "
                         "Tables 5, 7, 8, 9 of Ramsak (2015) cross these levels", fontsize=7)
        axes[-1, 0].set_xlabel("x/h")
        fig.tight_layout()
        save(fig, "xstep_isotherms.png")

    # 3. interface temperature and local Nusselt number with the printed points
    ks = [k for k in ("1", "10", "100", "1000") if (800.0, DIV, k) in energy]
    if ks:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
        for k in ks:
            runs = energy[(800.0, DIV, k)]
            fine = max(runs)
            d = np.load(runs[fine]["_npz"])
            col = {"1": 1, "10": 2, "100": 3, "1000": 4}[k]
            axes[0].plot(2.0 * d["x"], d["theta_w"], color=COLORS[k], label=f"k = {k}")
            rows = ref["table5_interface_temperature"]["rows"]
            axes[0].plot([r[0] for r in rows], [r[col] for r in rows], "o", mfc="none", color=COLORS[k], ms=3.5, ls="none")
            axes[1].plot(2.0 * d["x"], d["nu"], color=COLORS[k], label=f"k = {k}")
            rows = ref["table6_local_nusselt"]["rows"]
            axes[1].plot([r[0] for r in rows], [r[col] for r in rows], "o", mfc="none", color=COLORS[k], ms=3.5, ls="none")
            i = ref["table4_extremes"]["k"].index(int(k))
            axes[1].plot([ref["table4_extremes"]["nusselt_max_x_over_h"][i]], [ref["table4_extremes"]["nusselt_max"][i]],
                         "x", color=COLORS[k], ms=5)
            axes[0].plot([ref["table4_extremes"]["theta_min_x_over_h"][i]], [ref["table4_extremes"]["theta_min"][i]],
                         "x", color=COLORS[k], ms=5)
        runs = energy.get((800.0, DIV, "inf"))
        if runs:
            d = np.load(runs[max(runs)]["_npz"])
            axes[1].plot(2.0 * d["x"], d["nu"], color="k", lw=0.7, ls="--", label="non-conjugate")
            axes[1].plot([ref["table4_extremes"]["non_conjugate_nusselt_max_x_over_h"]],
                         [ref["table4_extremes"]["non_conjugate_nusselt_max"]], "x", color="k", ms=5)
        axes[0].set_xlabel("x/h")
        axes[0].set_ylabel("interface temperature")
        axes[1].set_xlabel("x/h")
        axes[1].set_ylabel("local Nusselt number")
        axes[0].set_xlim(0, 60)
        axes[1].set_xlim(0, 60)
        axes[0].set_ylim(0, 1.02)
        axes[1].set_ylim(bottom=0)
        axes[0].legend(frameon=False, fontsize=7, ncol=2, loc="center right")
        axes[1].legend(frameon=False, fontsize=7)
        fig.suptitle(f"Lines: our OpenFOAM run ({DIV}, finest mesh). Circles: Tables 5 and 6 of Ramsak (2015); "
                     "crosses: his Table 4 (extremes)", fontsize=7.5, y=0.99)
        fig.tight_layout()
        save(fig, "xstep_interface.png")

        # 4. temperature profiles at x / h = 6, 14, 30
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.4), sharey=True)
        for ax, (xs, tab) in zip(axes, ((6, "table7_profile_x6h"), (14, "table8_profile_x14h"), (30, "table9_profile_x30h"))):
            for k in ks:
                runs = energy[(800.0, DIV, k)]
                fine = max(runs)
                d = np.load(runs[fine]["_npz"])
                n = runs[fine]["n"]
                i = int(round(0.5 * xs * n))
                col = 0.5 * (np.concatenate((d["theta_solid"][:, i - 1], d["theta_fluid"][:, i - 1]))
                             + np.concatenate((d["theta_solid"][:, i], d["theta_fluid"][:, i])))
                ax.plot(col, 2.0 * np.concatenate((d["y_solid"], d["y"])), color=COLORS[k], label=f"k = {k}")
                c = {"1": 1, "10": 2, "100": 3, "1000": 4}[k]
                ax.plot([r[c] for r in ref[tab]["rows"]], [r[0] for r in ref[tab]["rows"]], "o", mfc="none",
                        color=COLORS[k], ms=3, ls="none")
            ax.axhline(-1, color="#777777", lw=0.5)
            ax.set_title(f"x/h = {xs}", fontsize=8)
            ax.set_xlabel("temperature")
            ax.set_ylim(-5, 1)
            ax.set_xlim(-0.02, 1.02)
        axes[0].set_ylabel("y/h")
        axes[0].legend(frameon=False, fontsize=7, loc="upper right")
        fig.suptitle(f"Lines: our OpenFOAM run ({DIV}, finest mesh). Circles: Tables 7 to 9 of Ramsak (2015)", fontsize=7.5, y=0.99)
        fig.tight_layout()
        save(fig, "xstep_profiles.png")

    # 5. the three meshes: lengths and mean Nusselt number against 1 / N
    if flows.get((800.0, DIV)):
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5))
        for ax, key in zip(axes[:3], ("x1", "x2", "x3")):
            for div, style in (("linear", "o-"), ("linearUpwind", "s--")):
                runs = flows.get((800.0, div))
                if runs:
                    ns = sorted(runs)
                    ax.plot([1.0 / n for n in ns], [runs[n]["lengths_over_h"][key] for n in ns], style, color="k",
                            mfc="w" if div != "linear" else "k", ms=3.5, lw=0.8, label=f"our run, {div}")
            ax.plot([1.0 / n for n in RAMSAK_BEM["n"]], RAMSAK_BEM[key], "^:", color="#0072B2", ms=3.5, lw=0.8,
                    label="Ramsak 2015, BEM meshes")
            ax.plot([0], [ref["table2_lengths_over_h"][key]], "*", color="#0072B2", ms=6, clip_on=False,
                    label="Ramsak 2015, extrapolated")
            ax.axhspan(*RANGES[key], color="#E69F00", alpha=0.25, lw=0, label="published range")
            ax.set_title(key + "/h", fontsize=8)
            ax.set_xlabel("1/N")
            ax.set_xlim(0, 0.027)
        axes[0].legend(frameon=False, fontsize=5.2)
        ax = axes[3]
        for div, style in (("linear", "o-"), ("linearUpwind", "s--")):
            runs = energy.get((800.0, div, "10"))
            if runs:
                ns = sorted(runs)
                ax.plot([1.0 / n for n in ns], [runs[n]["nu_mean"] for n in ns], style, color="k",
                        mfc="w" if div != "linear" else "k", ms=3.5, lw=0.8)
        ax.plot([1.0 / n for n in RAMSAK_BEM["n"]], RAMSAK_BEM["nu_mean"]["10"], "^:", color="#0072B2", ms=3.5, lw=0.8)
        ax.plot([0], [1.793], "*", color="#0072B2", ms=6, clip_on=False)
        ax.set_title("mean Nu, k = 10", fontsize=8)
        ax.set_xlabel("1/N")
        ax.set_xlim(0, 0.027)
        fig.tight_layout()
        save(fig, "xstep_meshes.png")

    # 6. Re 100, k = 10
    runs_f, runs_e = flows.get((100.0, DIV)), energy.get((100.0, DIV, "10"))
    if runs_f and runs_e:
        fine = max(runs_e)
        fig = plt.figure(figsize=(7.2, 6.0))
        ax = fig.add_axes([0.08, 0.80, 0.88, 0.14])
        stream(ax, np.load(runs_f[max(runs_f)]["_npz"]), 20.0)
        x1 = runs_f[max(runs_f)]["lengths_over_h"]["x1"]
        ax.plot([x1], [-1], "^", color="#0072B2", ms=6, clip_on=False, zorder=5, label=f"our run, x1/h = {x1:.2f}")
        ax.plot([KANNA_RE100["x1"]], [-1], "s", mfc="none", color="#D55E00", ms=6, clip_on=False, zorder=5,
                label="Kanna & Das 2006, x1/h = 2.55")
        ax.legend(frameon=False, fontsize=6.5, loc="upper right")
        ax.set_title(f"Our OpenFOAM run ({DIV}), Re 100, k = 10, N = {fine}: stream function", fontsize=7.5)
        ax = fig.add_axes([0.08, 0.44, 0.88, 0.28])
        d = np.load(runs_e[fine]["_npz"])
        isotherms(ax, d, 20.0)
        ax.set_xlabel("x/h")
        ax.set_title("isotherms 0.1 to 0.9 through fluid and slab", fontsize=7.5)
        ax1 = fig.add_axes([0.08, 0.07, 0.38, 0.28])
        ax2 = fig.add_axes([0.58, 0.07, 0.38, 0.28])
        ax1.plot(2.0 * d["x"], d["theta_w"], color="k")
        ax1.set_xlabel("x/h")
        ax1.set_ylabel("interface temperature")
        ax1.set_xlim(0, 60)
        ax1.set_ylim(0, 1.05)
        ax1.axhline(0.95, color="#D55E00", lw=0.6, ls=":")
        ax1.annotate("Seddiq et al. 2014: slab everywhere above 0.95", (2, 0.965), fontsize=6.5, color="#D55E00")
        ax2.plot(2.0 * d["x"], d["nu"], color="k", label="our run")
        ax2.plot([KANNA_RE100["nu_max_x_over_h"]], [KANNA_RE100["nu_max"]], "s", mfc="none", color="#D55E00", ms=5,
                 ls="none", label="Kanna & Das 2006, printed peak")
        ax2.axhline(KANNA_RE100["nu_mean"], color="#D55E00", lw=0.6, ls=":", label="Kanna & Das 2006, printed mean 0.97")
        ax2.axhline(runs_e[fine]["nu_mean"], color="k", lw=0.6, ls=":", label=f"our run, mean {runs_e[fine]['nu_mean']:.3f}")
        ax2.set_xlabel("x/h")
        ax2.set_ylabel("local Nusselt number")
        ax2.set_xlim(0, 60)
        ax2.set_ylim(bottom=0)
        ax2.legend(frameon=False, fontsize=6.5)
        save(fig, "xstep_re100.png")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--summary", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--div", default="linear", help="convection scheme of the runs in the pictures")
    args = parser.parse_args()
    cases = load(args.summary)
    result = build(cases)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "xstep_series.json").write_text(json.dumps(result, indent=1))
    text = tables(result)
    (args.out / "xstep_tables.txt").write_text(text)
    print(text)
    if not args.no_figures:
        print("pictures:", figures(cases, result, args.out, args.div))


if __name__ == "__main__":
    main()
