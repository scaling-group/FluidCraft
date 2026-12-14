#!/usr/bin/env python
"""Summary of the fish showcase swims (examples/showcases/README.md): fluidcraft.cases.bodies.eel_3d rows against the
step3dm rows of the same case, the three-grid GCI (Celik et al. 2008) and the literature bands.

    python examples/showcases/fish/table_eel.py --swv SWV.json ... [--k4v K4V.json ...] [--out summary.json] [--plot speeds.png]

Rows are matched by gait, cells per length and the following window's label; every number printed comes from the
files given (the files and keys are written into the output). Standard library and numpy; matplotlib for --plot.
"""

from __future__ import annotations

import argparse
import json
import math

GAITS = ("carling", "kern_fast")
NAMES = {"carling": "Carling gait", "kern_fast": "Kern fast gait"}
RECORDED = {"B9a": "carling", "B9b": "kern_fast"}                   # recorded runs carry the old gait labels
BANDS = {"carling": (0.38, 0.435), "kern_fast": (0.45, 0.535)}     # comparison bands of the showcase
SOURCES = {"carling": {"Kern 2006": 0.40, "Dorschner 2017": 0.415},
           "kern_fast": {"Kern 2006": 0.47, "Bhalla 2014 (figure)": 0.455, "Bergmann & Iollo 2016": 0.51}}
ANCHOR = {128: 5e-4, 64: 1.5e-3}                                    # Swim against step3dm, by cells per length


def load_rows(paths, kind):
    out = []
    for p in paths:
        with open(p) as fh:
            rep = json.load(fh)
        for i, r in enumerate(rep.get("rows", [])):
            fr = r.get("fringe")
            label = fr.get("label") if isinstance(fr, dict) else fr
            res = r.get("res") or r.get("near_res") or r.get("res_near")
            out.append({"kind": kind, "file": p, "row": i, "gait": RECORDED.get(r.get("gait"), r.get("gait")), "res": res,
                        "fringe": label, "conv": r.get("convection") or r.get("conv"), "midline": r.get("midline"),
                        "influence": r.get("influence"), "tol": r.get("tol"), "cycle": r.get("cycle"),
                        "complete": r.get("complete", True), "U": r.get("mean_forward_speed"),
                        "periods": r.get("speed_periods"), "ms_per_step": r.get("ms_per_step"),
                        "cg_per_step": r.get("cg_per_step"), "spec": r.get("spec"), "steps": r.get("steps")})
    return out


def celik(f1, f2, f3, r=2.0):
    """Celik et al. 2008 with a constant refinement ratio: f1 the finest."""
    e21, e32 = f2 - f1, f3 - f2
    out = {"f1": f1, "f2": f2, "f3": f3, "r": r, "e21": e21, "e32": e32}
    if e32 == 0.0 or e21 == 0.0:
        out["monotone"] = False
        return out
    R = e21 / e32
    out["R"] = R
    out["monotone"] = 0.0 < R < 1.0
    p = math.log(abs(e32 / e21)) / math.log(r)
    rp = r ** p
    ext = (rp * f1 - f2) / (rp - 1.0)
    ea = abs((f1 - f2) / f1)
    out.update(p=p, extrapolated=ext, e_a=ea, gci_fine=1.25 * ea / (rp - 1.0),
               e_ext=abs((ext - f1) / ext))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--swv", nargs="+", required=True)
    ap.add_argument("--k4v", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args(argv)
    swv = load_rows(a.swv, "swim")
    k4v = load_rows(a.k4v, "step3dm")
    out = {"anchor": [], "convergence": {}, "literature": {}}
    for r in swv:
        if r["tol"] not in (None, 1e-6):
            continue
        for ref in k4v:
            if (ref["gait"], ref["res"], ref["fringe"], ref["conv"]) == (r["gait"], r["res"], r["fringe"], r["conv"]) \
                    and ref["tol"] == r["tol"] and ref["influence"] == r["influence"]:
                d = (r["U"] - ref["U"]) / ref["U"]
                per = [x - y for x, y in zip(r["periods"], ref["periods"])]
                thr = ANCHOR.get(r["res"])
                row = {"gait": r["gait"], "res": r["res"], "swim": r["U"], "step3dm": ref["U"], "rel": d,
                       "threshold": thr, "met": None if thr is None else abs(d) <= thr,
                       "period_diff_max_abs": max(abs(x) for x in per), "swim_file": r["file"],
                       "swim_row": r["row"], "step3dm_file": ref["file"], "step3dm_row": ref["row"],
                       "ms_per_step": [r["ms_per_step"], ref["ms_per_step"]],
                       "cg_per_step": [r["cg_per_step"], ref["cg_per_step"]]}
                out["anchor"].append(row)
                print(f"anchor {r['gait']} L/h={r['res']}: Swim {r['U']:.6f} step3dm {ref['U']:.6f} rel {d:+.2e} "
                      f"(threshold {thr}) per-period max {row['period_diff_max_abs']:.2e}")
    for gait in GAITS:
        seq = {r["res"]: r for r in swv if r["gait"] == gait and r["tol"] == 1e-6 and r["complete"]}
        if all(n in seq for n in (64, 128, 256)):
            c = celik(seq[256]["U"], seq[128]["U"], seq[64]["U"])
            c["files"] = {n: [seq[n]["file"], seq[n]["row"]] for n in (64, 128, 256)}
            out["convergence"][gait] = c
            print(f"GCI {gait}: U 64/128/256 = {c['f3']:.6f} {c['f2']:.6f} {c['f1']:.6f} R={c.get('R')} "
                  f"p={c.get('p')} ext={c.get('extrapolated')} GCI_fine={c.get('gci_fine')}")
        fine = seq.get(256) or seq.get(128)
        if fine:
            lo, hi = BANDS[gait]
            lit = {"res": fine["res"], "U": fine["U"], "band": [lo, hi], "inside": lo <= fine["U"] <= hi,
                   "deviation": {k: (fine["U"] - v) / v for k, v in SOURCES[gait].items()}}
            c = out["convergence"].get(gait)
            if c and "extrapolated" in c:
                lit["extrapolated_inside"] = lo <= c["extrapolated"] <= hi
            out["literature"][gait] = lit
            print(f"literature {gait} L/h={fine['res']}: {fine['U']:.6f} band {lo}-{hi} inside={lit['inside']} "
                  + " ".join(f"{k} {v:+.1%}" for k, v in lit["deviation"].items()))
    tol = [r for r in swv if r["tol"] not in (None, 1e-6)]
    for r in tol:
        base = [b for b in swv if (b["gait"], b["res"], b["tol"]) == (r["gait"], r["res"], 1e-6)]
        if base:
            d = (r["U"] - base[0]["U"]) / base[0]["U"]
            out.setdefault("tolerance", []).append({"gait": r["gait"], "res": r["res"], "tol": r["tol"], "U": r["U"],
                                                    "U_1e-6": base[0]["U"], "rel": d})
            print(f"tolerance {r['gait']} L/h={r['res']}: tol {r['tol']:g} {r['U']:.6f} vs 1e-6 {base[0]['U']:.6f} "
                  f"rel {d:+.2e}")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.0), constrained_layout=True)
        colours = {64: "#9ecae1", 128: "#4292c6", 256: "#08306b"}
        for ax, gait in zip(axes, GAITS):
            for r in sorted((r for r in swv if r["gait"] == gait and r["tol"] == 1e-6), key=lambda r: r["res"]):
                t = [k + 1 for k in range(len(r["periods"]))]
                ax.plot(t, r["periods"], "-o", ms=2.5, lw=1.0, color=colours.get(r["res"], "k"),
                        label=f"Swim, L/h = {r['res']}")
            used = {(x["step3dm_file"], x["step3dm_row"]) for x in out["anchor"] if x["gait"] == gait}
            for r in (r for r in k4v if (r["file"], r["row"]) in used):
                t = [k + 1 for k in range(len(r["periods"]))]
                ax.plot(t, r["periods"], "x", ms=3.5, color=colours.get(r["res"], "k"), lw=0,
                        label=f"step3dm, L/h = {r['res']}")
            lo, hi = BANDS[gait]
            ax.axhspan(lo, hi, color="0.9", zorder=0, label=f"comparison band {lo}-{hi}")
            for (k, v), ls in zip(SOURCES[gait].items(), ("--", ":", "-.")):
                ax.axhline(v, color="0.35", lw=0.7, ls=ls, label=f"{k}: {v}")
            ax.set_title(NAMES[gait], fontsize=9)
            ax.set_xlabel("period (t / T)")
            ax.set_ylabel("U / (L/T)")
            ax.set_xlim(0, 16.5)
            ax.legend(fontsize=5.5, loc="lower right")
        fig.suptitle("3D eel, forward speed per period: core3d Swim and cuda/step3dm, QUICK, following window "
                     "4L x 2L x 1L, Re = 7143", fontsize=8)
        fig.savefig(a.plot, dpi=200)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
