#!/usr/bin/env python
"""S2-C of the heart showcase (examples/showcases/README.md): phase averages over the cycles of one or
two runs of fluidcraft.cases.bodies.left_heart_3d, the repeatability check S2-P, the grid comparison S2-C and the numbers that are compared
with the sources (S2-R). Reads ``<run>/series.json`` and ``<run>/lv2_<level>.json``; numpy only (matplotlib for the
figure when it is there).

    python examples/showcases/heart/table.py --runs <lv2 folder of G1> [<lv2 folder of G2>] --out <folder> [--mri <MRI folder>]
                           [--skip 2]

The first ``--skip`` cycles are the start-up. Per run: every later cycle's curves (cavity kinetic energy, the two
valve-disk speeds) are put on one phase grid (100 points; linear in the phase) and averaged.

* S2-P: the average over the first half of the kept cycles against the second half, the cavity kinetic energy's
  largest difference outside the valves' ramps over the average's peak; the bar is 5 %.
* S2-C (two runs): the two disk peak speeds, the two VTIs, E/A and the cycle-mean cavity kinetic energy of the phase
  averages, each relative difference; the bar is 5 %. The E-wave peak of the kinetic energy is reported only.
* S2-R: the same numbers beside the data's 4D-flow MRI and the paper's PM-FSI (report only).
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

NPH = 100
MRI = {"v_mitral_peak_mps": 0.554, "v_aortic_peak_mps": 1.354, "VTI_sys_cm": 22.96, "VTI_dia_cm": 14.09, "E_over_A": 1.67}
PMFSI = {"VTI_sys_cm": 20.37, "VTI_dia_cm": 14.98, "E_over_A": 2.11}


def load(run):
    """The summary and the series of a run; ``dirA+dirB`` joins the segments of one run that was continued from a
    checkpoint in a new directory (the series by time, the later segment wins where they overlap; the summary is the
    last segment's, with every segment's own CG and balance numbers under ``segments``)."""
    parts = run.split("+")
    series, segs, s = [], [], None
    for part in parts:
        summ = sorted(glob.glob(os.path.join(part, "lv2_G*.json")) + glob.glob(os.path.join(part, "lv2_dev.json")))
        s = json.load(open(summ[-1]))
        ser = json.load(open(os.path.join(part, "series.json")))
        if series and ser:
            series = [r for r in series if r["t"] < ser[0]["t"] - 1e-9]
        series += ser
        cg = s.get("cg", {})
        segs.append({"dir": part, "status": s.get("status"), "step": s.get("step"), "seconds": s.get("seconds"),
                     "excess_rel_max": s.get("excess_rel_max"), "iters_median": s.get("iters_median"),
                     "iters_max": s.get("iters_max"), "maxiter_hits": s.get("maxiter_hits"),
                     "wall_flux_dev_max": s.get("wall_flux_dev_max"), "ns_per_cell_step": s.get("ns_per_cell_step"),
                     "cg_accept": cg.get("accept"), "cg_layer2_count": cg.get("layer2_count"),
                     "cg_layer2_worst": cg.get("layer2_worst"), "cg_layer3": bool(cg.get("layer3")),
                     "cg_events_above_1e-5": [[e["step"], e["solve"], e["best_relres"]] for e in cg.get("events", [])
                                              if e.get("best_relres", 0.0) > 1e-5]})
    s["segments"] = segs
    return s, series


def e_over_a(phase, v, es, ed):
    span = (ed - es) % 1.0
    rel = ((phase - es) % 1.0) / span
    first, second = v[rel < 0.5], v[rel >= 0.5]
    if not len(first) or not len(second) or second.max() <= 0.0:
        return None
    return float(first.max() / second.max())


def analyse(run, skip):
    s, series = load(run)
    case = s["case"]
    period, u_mps, d_m, period_s = case["T"], case["U_mps"], case["D_m"], case["period_s"]
    t = np.asarray([r["t"] for r in series])
    x = t / period
    x0 = x[0] - 0.01                                   # the run's start
    cyc = np.floor(x - x0 + 1e-9).astype(int)
    grid = (np.arange(NPH) + 0.5) / NPH                 # fraction of a cycle since the start
    keys = ("ke_cavity", "v_mitral", "v_aortic", "ke")
    per = {k: [] for k in keys}
    full = [c for c in range(cyc.max() + 1) if (cyc == c).sum() >= NPH - 2]
    for c in full:
        m = cyc == c
        xr = x[m] - x0 - c
        for k in keys:
            y = np.asarray([r[k] for r in series])[m]
            per[k].append(np.interp(grid, xr, y))
    per = {k: np.asarray(v) for k, v in per.items()}
    kept = [i for i, c in enumerate(full) if c >= skip]
    phase = (grid + x0) % 1.0                           # the cardiac phase of the grid points
    sched = case.get("schedule")
    op = np.asarray([r["opening"] for r in series])[cyc == full[-1]]
    xo = x[cyc == full[-1]] - x0 - full[-1]
    op_m, op_a = np.interp(grid, xo, op[:, 0]), np.interp(grid, xo, op[:, 1])
    steady = ((op_m < 1e-6) | (op_m > 1 - 1e-6)) & ((op_a < 1e-6) | (op_a > 1 - 1e-6))
    avg = {k: per[k][kept].mean(axis=0) for k in keys}
    out = {"run": run, "level": s["level"], "Re": case.get("Re"), "cells": int(np.prod(s["layout"]["stored"])),
           "cycles_full": len(full), "cycles_kept": [full[i] + 1 for i in kept], "status": s.get("status"),
           "ns_per_cell_step": s.get("ns_per_cell_step"), "seconds": s.get("seconds"), "steps": s.get("step"),
           "excess_rel_max": s.get("excess_rel_max"), "iters_median": s.get("iters_median"),
           "iters_max": s.get("iters_max"), "maxiter_hits": s.get("maxiter_hits"),
           "wall_flux_dev_max": s.get("wall_flux_dev_max"), "segments": s.get("segments")}
    if len(kept) >= 2:
        h = len(kept) // 2
        a = per["ke_cavity"][kept[:h]].mean(axis=0)
        b = per["ke_cavity"][kept[h:]].mean(axis=0)
        out["S2-P"] = {"halves": [[full[i] + 1 for i in kept[:h]], [full[i] + 1 for i in kept[h:]]],
                       "linf_rel_outside_ramps": float(np.max(np.abs(a - b)[steady]) / avg["ke_cavity"].max()),
                       "linf_rel_all": float(np.max(np.abs(a - b)) / avg["ke_cavity"].max()),
                       "cycle_to_cycle_rms_rel": float(np.sqrt(np.mean(per["ke_cavity"][kept].std(axis=0) ** 2))
                                                       / avg["ke_cavity"].max())}
    dts = period_s / NPH
    vm, va = avg["v_mitral"] * u_mps, avg["v_aortic"] * u_mps
    sys_, dia_ = op_a > 0.5, op_m > 0.5
    out["numbers"] = {"v_mitral_peak_mps": float(vm[dia_].max()), "v_aortic_peak_mps": float(va[sys_].max()),
                      "VTI_sys_cm": float(np.sum(va[sys_]) * dts * 100.0), "VTI_dia_cm": float(np.sum(vm[dia_]) * dts * 100.0),
                      "E_over_A": e_over_a(phase[dia_], vm[dia_], case["es_phase"], case["ed_phase"]),
                      "ke_cavity_mean": float(avg["ke_cavity"].mean()),
                      "ke_cavity_peak_sys": float(avg["ke_cavity"][sys_].max()),
                      "ke_cavity_peak_E": float(avg["ke_cavity"][dia_].max()),
                      "t_aortic_peak_ms": float(phase[sys_][np.argmax(va[sys_])] * period_s * 1e3),
                      "t_mitral_peak_ms": float(phase[dia_][np.argmax(vm[dia_])] * period_s * 1e3)}
    # per-cycle numbers (the spread behind the averages)
    out["per_cycle"] = [{"cycle": full[i] + 1, "v_mitral_peak_mps": float((per["v_mitral"][i] * u_mps)[dia_].max()),
                         "v_aortic_peak_mps": float((per["v_aortic"][i] * u_mps)[sys_].max()),
                         "ke_cavity_mean": float(per["ke_cavity"][i].mean())} for i in range(len(full))]
    curves = {"phase": phase, "t_ms": phase * period_s * 1e3, "ke_cavity": avg["ke_cavity"], "v_mitral_mps": vm,
              "v_aortic_mps": va, "steady": steady, "per_ke": per["ke_cavity"], "kept": kept, "sched": sched}
    return out, curves


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mri", default=None)
    ap.add_argument("--skip", type=int, default=2)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res, cur = [], []
    for run in a.runs:
        o, c = analyse(run, a.skip)
        res.append(o)
        cur.append(c)
    out = {"runs": res, "sources": {"4D-flow MRI": MRI, "PM-FSI (MRI)": PMFSI}}
    if len(res) == 2:
        na, nb = res[0]["numbers"], res[1]["numbers"]
        out["S2-C"] = {k: {"a": na[k], "b": nb[k], "rel": float(abs(na[k] - nb[k]) / max(abs(nb[k]), 1e-300))}
                       for k in ("v_mitral_peak_mps", "v_aortic_peak_mps", "VTI_sys_cm", "VTI_dia_cm", "E_over_A",
                                 "ke_cavity_mean", "ke_cavity_peak_E", "ke_cavity_peak_sys")}
    json.dump(out, open(os.path.join(a.out, "lv2_s2c.json"), "w"), indent=1)
    for o in res:
        print(json.dumps({k: o[k] for k in ("level", "Re", "cycles_kept", "S2-P", "numbers") if k in o}))
    if "S2-C" in out:
        print(json.dumps(out["S2-C"]))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return 0
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    cols = ("#1f6f8b", "#c8553d")
    for o, c, col in zip(res, cur, cols):
        order = np.argsort(c["t_ms"])
        for i in c["kept"]:
            ax[0].plot(c["t_ms"][order], c["per_ke"][i][order], color=col, lw=0.5, alpha=0.35)
        ax[0].plot(c["t_ms"][order], c["ke_cavity"][order], color=col, lw=1.8, label=f"{o['level']} (cycles {o['cycles_kept'][0]}-{o['cycles_kept'][-1]})")
        ax[1].plot(c["t_ms"][order], c["v_mitral_mps"][order], color=col, lw=1.6, label=o["level"])
        ax[2].plot(c["t_ms"][order], c["v_aortic_mps"][order], color=col, lw=1.6, label=o["level"])
    if a.mri:
        v = np.loadtxt(os.path.join(a.mri, "valve-velocities", "velocities.csv"), delimiter=";", skiprows=1,
                       encoding="utf-8-sig", ndmin=2)
        tm = v[:, 0] / 800.0 * 810.0
        ax[1].plot(tm, v[:, 1] / 100.0, "o", color="k", ms=3.5, label="4D-flow MRI")
        ax[2].plot(tm, v[:, 2] / 100.0, "o", color="k", ms=3.5, label="4D-flow MRI")
    ax[0].set_ylabel("cavity kinetic energy (rho D^3 U^2); thin: single cycles")
    ax[1].set_ylabel("mitral disk speed (m/s)")
    ax[2].set_ylabel("aortic disk speed (m/s)")
    for b in ax:
        b.set_xlabel("time in the cardiac cycle (ms)")
        b.legend(frameon=False, fontsize=8)
        b.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "lv2_s2c.png"), dpi=140)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
