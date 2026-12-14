#!/usr/bin/env python
"""Pictures and a table of the tandem pair (examples/showcases/README.md) from fluidcraft.cases.bodies.eel_school_3d tandem_pair
reports: per-period forward speed of each fish against the single fish of the same grid, and the follower's gap and
lateral offset from the leader over time.

    python examples/showcases/fish/table_tandem.py MBP.json ... --out figure.png [--table table.json]

The figure needs matplotlib; without it the table is still printed and written.
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def load(paths):
    runs = []
    for p in paths:
        with open(p) as fh:
            rep = json.load(fh)
        for r in rep["runs"]:
            r["_file"] = p
            runs.append(r)
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", default=None)
    a = ap.parse_args(argv)
    runs = load(a.reports)
    singles = {r["res"]: r for r in runs if r["arrangement"].startswith("single")}
    pairs = [r for r in runs if r["arrangement"].startswith("tandem2")]
    table = []
    for r in pairs:
        s = singles.get(r["res"])
        h = r["history"]
        xc = np.asarray(h["xc"])                      # (samples, bodies, 3)
        gap = xc[:, 1, 0] - xc[:, 0, 0]
        dy = xc[:, 1, 1] - xc[:, 0, 1]
        row = {"name": r["name"], "res": r["res"], "phases": r["phases"], "file": r["_file"],
               "speeds": r["mean_forward_speed"], "power": r["mean_power"], "cot": r["cost_of_transport"],
               "gap_end": float(gap[-1]), "lateral_offset_end": float(dy[-1]),
               "lateral_offset_abs_max": float(np.max(np.abs(dy))),
               "t_lateral_offset_exceeds_0.1L": next((float(t) for t, v in zip(h["t"], dy) if abs(v) > 0.1), None)}
        # the in-wake window: the last two whole periods before |y_f - y_l| first exceeds 0.1 L,
        # not earlier than [8 T, 10 T]; speeds from the per-period speeds, power from the stored power samples
        t1 = row["t_lateral_offset_exceeds_0.1L"]
        t_end = len(r["speed_periods"])
        w1 = min(t_end, max(10, int(np.floor(t1)))) if t1 is not None else t_end
        w0 = w1 - 2
        th = np.asarray(h["t"])
        sel = (th > w0) & (th <= w1)
        sp = np.asarray(r["speed_periods"])[w0:w1]
        pw = np.asarray(h["power"])[sel]
        wake = {"window": [w0, w1], "speeds": sp.mean(axis=0).tolist(), "power_samples": int(sel.sum()),
                "power": pw.mean(axis=0).tolist()}
        if s is not None:
            hs = s["history"]
            ths = np.asarray(hs["t"])
            ss = (ths > w0) & (ths <= w1)
            us = float(np.asarray(s["speed_periods"])[w0:w1, 0].mean())
            ps = float(np.asarray(hs["power"])[ss][:, 0].mean())
            wake.update(single_speed=us, single_power=ps,
                        speed_change=[(v - us) / us for v in wake["speeds"]],
                        power_change=[(v - ps) / ps for v in wake["power"]],
                        cot_change=[((p / u) - (ps / us)) / (ps / us) for p, u in zip(wake["power"], wake["speeds"])])
        row["in_wake"] = wake
        if s is not None:
            u0, p0, c0 = s["mean_forward_speed"][0], s["mean_power"][0], s["cost_of_transport"][0]
            row.update(single=u0, speed_change=[(v - u0) / u0 for v in r["mean_forward_speed"]],
                       power_change=[(v - p0) / p0 for v in r["mean_power"]],
                       cot_change=[(v - c0) / c0 for v in r["cost_of_transport"]])
        table.append(row)
        print(json.dumps(row))
    if a.table:
        with open(a.table, "w") as fh:
            json.dump(table, fh, indent=1)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: the table is written, the figure is not")
        return 0

    grids = sorted({r["res"] for r in pairs})
    fig, axes = plt.subplots(len(grids), 3, figsize=(7.09, 2.5 * len(grids)), constrained_layout=True, squeeze=False)
    styles = {(0.0, 0.0): ("#08306b", "in phase"), (0.0, -0.5): ("#b2182b", "follower 0.5T behind")}
    for row_ax, res in zip(axes, grids):
        s = singles.get(res)
        ax = row_ax[0]
        if s is not None:
            t = np.arange(1, len(s["speed_periods"]) + 1)
            ax.plot(t, [v[0] for v in s["speed_periods"]], color="0.5", lw=1.2, label="single fish")
        for r in (r for r in pairs if r["res"] == res):
            col, lab = styles.get(tuple(r["phases"]), ("k", str(r["phases"])))
            t = np.arange(1, len(r["speed_periods"]) + 1)
            sp = np.asarray(r["speed_periods"])
            ax.plot(t, sp[:, 0], color=col, lw=1.0, ls="--", label=f"leader, {lab}")
            ax.plot(t, sp[:, 1], color=col, lw=1.0, marker="o", ms=2, label=f"follower, {lab}")
        ax.set_xlabel("period (t / T)")
        ax.set_ylabel("U / (L/T)")
        ax.set_title(f"speed per period, L/h = {res}", fontsize=8)
        ax.legend(fontsize=5)
        for k, (key, ylab, title) in enumerate((("gap", "x_f - x_l (L)", "gap"),
                                                 ("dy", "y_f - y_l (L)", "lateral offset"))):
            ax = row_ax[1 + k]
            for r in (r for r in pairs if r["res"] == res):
                col, lab = styles.get(tuple(r["phases"]), ("k", str(r["phases"])))
                xc = np.asarray(r["history"]["xc"])
                v = xc[:, 1, 0] - xc[:, 0, 0] if key == "gap" else xc[:, 1, 1] - xc[:, 0, 1]
                ax.plot(r["history"]["t"], v, color=col, lw=1.0, label=lab)
            ax.set_xlabel("t / T")
            ax.set_ylabel(ylab)
            ax.set_title(f"{title}, L/h = {res}", fontsize=8)
            ax.legend(fontsize=5)
    follow = any(r.get("follow_body") == 0 for r in pairs)
    window = ("window follows the leader, damping zones in x and y" if follow
              else "x damping zone, periodic in y (2 L)")
    fig.suptitle(f"Two eels with the Kern fast gait in line (centres 1.5 L apart at the start), 3D core, QUICK, Re = 7143; {window}",
                 fontsize=7)
    fig.savefig(a.out, dpi=200)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
