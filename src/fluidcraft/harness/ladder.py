"""The staged ladder: a first look on the coarsest grid, then finer grids started from the last state, each stage
the user's choice (``fluidcraft refine``, the tool ``refine``).

* S0 setup preview (:mod:`fluidcraft.harness.preview`), S1 first look (:mod:`fluidcraft.harness.look`), which may
  be extended; S2 refine: a finer grid from S1's final state (``FLUIDCRAFT_INIT_FROM``) for a short time the user
  picks; S3 the certified ladder (``certify``); S4 long statistics on a chosen grid. Every one after S0 is offered
  with its cells, memory and time, and the user picks.
* The numbers are data only: :func:`stats` gives the mean and the amplitude of the force coefficients over the
  last few periods of the lift, the Strouhal number from those periods and the change from one period to the
  next; :func:`compare` the difference between two stages, which is the estimate of the coarser one's error. No
  threshold and no verdict: the user reads them and decides.

A bench module offers the stages through ``STAGED = {case: {"refine": function(spec, d, duration, init_from,
stage), "grid": function(values, d) -> {cells, dt}, "check": function(values) -> [problems], "look_knob",
"time_knob", "ladder_knob", "unit", "period"}}`` beside ``LOOK``.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from .. import case_registry

PERIODS = 3                 # the statistics are over the last three periods of the lift
QUIET_CL = 1e-4             # a lift swing below this is reported as not oscillating (a fact, not a verdict)
SCHEMA = "fluidcraft-stage/1"


# ------------------------------------------------------------------------------------------------- numbers

def _up_crossings(t, y):
    """Times where ``y`` crosses zero upwards (linear between samples)."""
    s = np.signbit(y)
    k = np.nonzero(s[:-1] & ~s[1:])[0]
    return t[k] - y[k] * (t[k + 1] - t[k]) / (y[k + 1] - y[k])


def _rel(a, b):
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b) or b == 0:
        return None
    return float((a - b) / abs(b))


def stats(t, cd, cl) -> dict:
    """The force history in numbers: over the last :data:`PERIODS` full periods of C_L (upward crossings of its
    mean over the second half), the mean and the amplitude of C_D and C_L, the period and the Strouhal number
    ``1 / period`` (time in units of the reference length over the reference speed); per period the same, and the
    change from each period to the next. Data only."""
    periods = PERIODS
    t, cd, cl = (np.asarray(x, dtype=float) for x in (t, cd, cl))
    ok = np.isfinite(t) & np.isfinite(cd) & np.isfinite(cl)
    t, cd, cl = t[ok], cd[ok], cl[ok]
    out = {"t_start": float(t[0]) if t.size else None, "t_end": float(t[-1]) if t.size else None,
           "samples": int(t.size), "cycles": 0}
    if t.size < 8:
        return out
    tail = t >= t[-1] - 0.1 * (t[-1] - t[0])
    out.update(cd_last=float(np.mean(cd[tail])), cl_last=float(np.mean(cl[tail])))
    half = t >= t[0] + 0.5 * (t[-1] - t[0])
    swing = float(np.max(cl[half]) - np.min(cl[half]))
    out["cl_swing"] = swing
    if swing < QUIET_CL:
        out["note"] = f"C_L swings by less than {QUIET_CL:g} over the second half: no period to measure"
        return out
    fp = fft_period(t[half], cl[half])
    if fp is not None:
        out["fft_period"] = fp
    tc = _up_crossings(t, cl - np.mean(cl[half]))
    cycles = []
    for a, b in zip(tc[:-1], tc[1:]):
        m = (t >= a) & (t < b)
        if m.sum() < 4:
            continue
        cycles.append({"t0": float(a), "t1": float(b), "period": float(b - a),
                       "cd_mean": float(np.mean(cd[m])), "cd_amp": float(0.5 * (np.max(cd[m]) - np.min(cd[m]))),
                       "cl_amp": float(0.5 * (np.max(cl[m]) - np.min(cl[m]))),
                       "cl_rms": float(np.sqrt(np.mean((cl[m] - np.mean(cl[m])) ** 2)))})
    out["cycles"] = len(cycles)
    if not cycles:
        out["note"] = "no full period of C_L yet"
        return out
    last = cycles[-periods:]
    a, b = last[0]["t0"], last[-1]["t1"]
    m = (t >= a) & (t < b)
    period = (b - a) / len(last)
    out.update(window=[a, b], periods_used=len(last), period=period, st=1.0 / period,
               cd_mean=float(np.mean(cd[m])), cd_amp=float(np.mean([c["cd_amp"] for c in last])),
               cl_amp=float(np.mean([c["cl_amp"] for c in last])),
               cl_rms=float(np.sqrt(np.mean((cl[m] - np.mean(cl[m])) ** 2))))
    shown = cycles[-(periods + 1):]
    out["per_cycle"] = shown
    out["change"] = [{"t1": c["t1"], **{k: _rel(c[k], p[k]) for k in ("period", "cd_mean", "cl_amp")}}
                     for p, c in zip(shown[:-1], shown[1:])]
    return out


def fft_period(t, y) -> float | None:
    """The period of the strongest non-zero frequency of ``y`` (resampled evenly), or None when there are fewer
    than two of its periods in the record."""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    if t.size < 16 or t[-1] <= t[0]:
        return None
    n = int(2 ** math.ceil(math.log2(t.size)))
    tu = np.linspace(t[0], t[-1], n)
    yu = np.interp(tu, t, y)
    spec = np.abs(np.fft.rfft((yu - yu.mean()) * np.hanning(n)))
    f = np.fft.rfftfreq(n, tu[1] - tu[0])
    k = 1 + int(np.argmax(spec[1:]))
    if f[k] <= 0 or f[k] * (t[-1] - t[0]) < 2.0:
        return None
    if 1 <= k < spec.size - 1:                     # parabola through the peak and its neighbours
        a, b, c = spec[k - 1], spec[k], spec[k + 1]
        den = a - 2 * b + c
        shift = 0.5 * (a - c) / den if den != 0 else 0.0
        fk = f[k] + shift * (f[1] - f[0])
    else:
        fk = f[k]
    return float(1.0 / fk)


# ------------------------------------------------------------------------------------------------- output intervals

OUTPUT = {          # the user's output intervals, in the case's time units: flag, variable, default, what
    "history_dt": ("--history-dt", "FLUIDCRAFT_HISTORY_DT", 0.05, "force history sample"),
    "frame_dt": ("--frame-dt", "FLUIDCRAFT_FRAME_DT", None, "frames"),
    "state_every": ("--state-every", "FLUIDCRAFT_STATE_EVERY", None, "checkpoint"),
}
SUGGEST_SAMPLES = (20, 50)      # samples per period of the suggested history interval (a suggestion only)
HISTORY_BYTES = 30              # bytes of history.json per sample (t, C_D, C_L as JSON numbers)


def output_check(raw: dict) -> tuple[dict, dict]:
    """``(values, errors)`` of output intervals from a form or a tool call: each a positive number up to 1000 or
    empty (the run's own pacing)."""
    vals, errors = {}, {}
    for k in OUTPUT:
        if k not in raw:
            continue
        v = raw[k]
        if v in (None, ""):
            vals[k] = None
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            errors[k] = "a number"
            continue
        if not (math.isfinite(x) and 0 < x <= 1000):
            errors[k] = "between 0 and 1000"
            continue
        vals[k] = x
    return vals, errors


def output_settings(workdir) -> dict:
    """The output intervals the next stage uses (``session/output.json``), with the defaults filled in."""
    out = {k: v[2] for k, v in OUTPUT.items()}
    try:
        saved = json.loads((Path(workdir) / "session" / "output.json").read_text(encoding="utf-8"))
        vals, _ = output_check(saved if isinstance(saved, dict) else {})
        out.update(vals)
    except (OSError, ValueError):
        pass
    return out


def save_output(workdir, vals: dict) -> dict:
    cur = output_settings(workdir)
    cur.update(vals)
    d = Path(workdir) / "session"
    d.mkdir(parents=True, exist_ok=True)
    (d / "output.json").write_text(json.dumps(cur), encoding="utf-8")
    return cur


def output_flags(vals: dict) -> list:
    words = []
    for k, (flag, _, _, _) in OUTPUT.items():
        if vals.get(k) is not None:
            words += [flag, repr(float(vals[k]))]
    return words


def apply_output(history_dt=None, frame_dt=None, state_every=None) -> None:
    """Set the output variables of this process from the command's flags."""
    for k, v in (("history_dt", history_dt), ("frame_dt", frame_dt), ("state_every", state_every)):
        if v is not None:
            os.environ[OUTPUT[k][1]] = f"{float(v):g}"


def output_advice(numbers: dict | None, used: dict, duration: float | None = None,
                  frame_bytes: float | None = None) -> dict:
    """What the output intervals give, for the user to choose (data and a labelled suggestion, no verdict): the
    dominant period of C_L (zero crossings, else the FFT), samples per period at the interval used, a suggested
    history interval for 20 to 50 samples per period, and for a run of ``duration`` the history's size and the
    number of frames (and their size from ``frame_bytes`` per frame)."""
    n = numbers or {}
    period = n.get("period") or n.get("fft_period")
    out = {"period": period, "period_from": "zero crossings of C_L" if n.get("period") else
           ("FFT of C_L" if n.get("fft_period") else None), "used": used}
    if period:
        if used.get("history_dt"):
            out["samples_per_period"] = round(period / used["history_dt"], 1)
        if used.get("dt_out"):
            out["samples_per_period_used"] = round(period / used["dt_out"], 1)
        if used.get("frame_dt"):
            out["frames_per_period"] = round(period / used["frame_dt"], 1)
        lo, hi = SUGGEST_SAMPLES
        out["suggestion"] = {"history_dt": [round(period / hi, 4), round(period / lo, 4)],
                             "what": f"{lo} to {hi} samples per period of C_L (a suggestion: the choice is yours)"}
    if duration:
        rows = []
        for dt in sorted({x for x in [used.get("history_dt")] + list((out.get("suggestion") or {}).get(
                "history_dt") or []) if x}):
            rows.append({"history_dt": dt, "samples": int(duration / dt), "history_kb": round(
                duration / dt * HISTORY_BYTES / 1024, 1)})
        out["history_size"] = rows
        if used.get("frame_dt"):
            nf = int(duration / used["frame_dt"])
            out["frames"] = {"count": nf, "mb": None if not frame_bytes else round(nf * frame_bytes / 2 ** 20, 1)}
    return out


KEYS = (("st", "St"), ("cd_mean", "mean C_D"), ("cl_amp", "C_L amplitude"), ("cd_amp", "C_D amplitude"))


def compare(prev: dict | None, now: dict | None) -> list:
    """The difference between two stages' numbers (``now - prev``, and relative to ``now``): the estimate of the
    error of the coarser one. Rows only where both have the number."""
    rows = []
    for key, label in KEYS:
        a, b = (prev or {}).get(key), (now or {}).get(key)
        if a is None or b is None:
            continue
        rows.append({"key": key, "label": label, "prev": a, "now": b, "diff": b - a,
                     "rel": None if b == 0 else (b - a) / abs(b)})
    return rows


# ------------------------------------------------------------------------------------------------- the case

def staged(bench: str) -> dict | None:
    """The bench module's ``STAGED`` entry of ``bench`` (``cylinder_re100_2d.run``), or None."""
    module, case = bench.split(".", 1)
    return (getattr(case_registry.module(module), "STAGED", None) or {}).get(case)


def values(bench: str, spec: dict | None) -> dict:
    from . import knobs as knobs_mod

    module, case = bench.split(".", 1)
    mod = case_registry.module(module)
    return knobs_mod.values(knobs_mod.declaration(mod, case), spec, False)


def estimate(cells: int, steps: int, measured: list) -> dict | None:
    """Wall time and memory of a run of ``cells`` cells and ``steps`` steps, from this machine's measured stages
    (``measured``: reports with cells, ns_per_cell_step, startup_s (or compile_s), peak_bytes): the nanoseconds per
    cell-step of the measured run nearest in cells, plus its start-up (compiling, and for a restart the
    interpolation and the first projection); memory scaled by cells. None before any measurement."""
    rows = [m for m in measured if m.get("ns_per_cell_step") and m.get("cells")]
    if not rows:
        return None
    near = min(rows, key=lambda m: abs(math.log(cells / m["cells"])))
    start = near.get("startup_s") if near.get("startup_s") is not None else near.get("compile_s")
    wall = near["ns_per_cell_step"] * cells * steps * 1e-9 + float(start or 0.0)
    mem = [m["peak_bytes"] / m["cells"] for m in rows if m.get("peak_bytes")]
    out = {"estimate_s": round(wall, 1), "range_s": [round(0.7 * wall, 1), round(1.5 * wall, 1)],
           "basis": f"the {near.get('stage', 'run')} on D/h {near.get('d')} here: "
                    f"{near['ns_per_cell_step']:.3g} ns per cell-step"}
    if mem:
        out["memory_gb"] = round(max(mem) * cells / 2 ** 30, 2)
    return out


def options(bench: str, spec: dict | None, last: dict | None, measured: list, certify: dict | None = None) -> list:
    """The next stages after ``last`` (the newest finished stage's report; None before the first look), each with
    its cells, memory and time: the first look (or extending it), a finer grid of the ladder from the last state,
    the certified ladder and long statistics. Offered; the user picks."""
    info = staged(bench)
    if info is None:
        return []
    vals = values(bench, spec)
    unit = info.get("unit", "")
    period = (last or {}).get("stats", {}).get("period") or info.get("period") or 1.0
    few = round(max(1.0, math.ceil(2 * 3 * period) / 2), 1)          # three periods, to half a unit
    look_d = int(vals[info["look_knob"]])
    out = []

    def row(kind, d, duration, title, **extra):
        g = info["grid"](vals, d)
        steps = int(math.ceil(duration / g["dt"] - 1e-9))
        est = estimate(g["cells"], steps, measured)
        out.append({"kind": kind, "d": d, "duration": duration, "unit": unit, "cells": g["cells"],
                    "shape": g.get("shape"), "steps": steps, "title": title,
                    "estimate_s": est and est["estimate_s"], "range_s": est and est["range_s"],
                    "basis": est["basis"] if est else "measured by the first look on this machine",
                    "memory_gb": est.get("memory_gb") if est else None, **extra})

    if last is None:
        t = float(vals[info["time_knob"]])
        row("look", look_d, t, f"Start first look (D/h {look_d}, {t:g} {unit})")
    else:
        d_now = int(last.get("d") or look_d)
        row("extend", look_d, few, f"Extend first look by {few:g} {unit}", editable=True)
        for d in sorted(int(x) for x in vals[info["ladder_knob"]]):
            if d > d_now:
                row("refine", d, few, f"Refine to D/h {d}", editable=True)
        if certify is not None:
            out.append(dict(certify, kind="certify", title="Certified ladder", available=True))
        else:
            out.append({"kind": "certify", "title": "Certified ladder", "available": False, "estimate_s": None,
                        "note": "this case has no certified grid ladder in the harness (no PLAN): its certificate "
                                "is a short smoke run"})
        finest = max([d_now] + [int(x) for x in vals[info["ladder_knob"]]])
        row("long", d_now, round(20 * period, 1), f"Long statistics on D/h {d_now} (20 periods)", editable=True,
            note=f"D/h {finest} is the finest grid of the case's ladder")
        out.append({"kind": "stop", "title": "Stop here", "estimate_s": 0})
    return out


STAGE_NAMES = ("first_look", "extend", "refine", "long")


def measured(workdir) -> list:
    """The stage reports of the finished jobs in ``workdir`` (first look, extensions, refinements), oldest first:
    what this machine measured, for the estimates of the next stages."""
    if workdir is None or not Path(workdir).is_dir():
        return []
    out = []
    from ..agent.jobs import read_end, read_report

    for d in sorted(Path(workdir).glob("job-*"), key=lambda d: d.name):
        if not (read_end(d) or {}).get("exit_code") == 0:
            continue
        doc = read_report(d)
        if isinstance(doc, dict) and doc.get("stage") in STAGE_NAMES and doc.get("cells"):
            out.append(dict(doc, job=d.name))
    return out


def plan_choices(bench: str, spec: dict | None, measured_runs: list, certify: dict | None = None) -> list:
    """The plan's rows S2 to S4 as choices (nothing chosen): each finer grid of the ladder from the last state
    for a few periods, the certified ladder, long statistics; with cells, time and memory where known."""
    info = staged(bench)
    if info is None:
        return []
    last = measured_runs[-1] if measured_runs else {"d": int(values(bench, spec)[info["look_knob"]])}
    rows = [r for r in options(bench, spec, last, measured_runs, certify) if r["kind"] in ("refine", "certify",
                                                                                          "long")]
    stage = {"refine": "S2", "certify": "S3", "long": "S4"}
    return [dict(r, stage=stage[r["kind"]], choice=True) for r in rows]


def read_series(folder: Path) -> list:
    """The force series of a job's frames (``frames/history.json``), or []."""
    try:
        doc = json.loads((Path(folder) / "frames" / "history.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for s in doc.get("series") or []:
        if isinstance(s, dict) and isinstance(s.get("t"), list):
            out.append({"group": str(s.get("group") or ""), "label": str(s.get("label") or ""),
                        "dt_out": s.get("dt_out") if isinstance(s.get("dt_out"), (int, float)) else None,
                        "t": s["t"], "C_D": s.get("C_D") or [], "C_L": s.get("C_L") or []})
    return out


def series_stats(series: dict) -> dict:
    n = min(len(series["t"]), len(series["C_D"]), len(series["C_L"]))
    f = lambda xs: [np.nan if x is None else x for x in xs[:n]]          # noqa: E731
    return stats(f(series["t"]), f(series["C_D"]), f(series["C_L"]))


# ------------------------------------------------------------------------------------------------- the command

def wait_for_state(path: Path, poll: float = 2.0, grace: float = 30.0) -> None:
    """The state of a job folder is read only once that job has ended (its ``exit.json``): an extension asked for
    while its stage runs waits for the end, then starts from the final state. Raises when that job ended badly
    (failed, stopped, not finite) or is gone (stopped, lost, its process ended without recording an end)."""
    import time

    job = path.parent
    if not (job / "job.json").exists():
        return
    if not (job / "exit.json").exists():
        print(f"waiting for {job.name} to end; the run starts from its final state", file=sys.stderr, flush=True)
    gone = None
    while not (job / "exit.json").exists():
        try:
            rec = json.loads((job / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rec = {}
        pid = rec.get("wrapper_pid")
        dead = rec.get("status") in ("cancelled", "lost") or (pid is not None and not _alive(pid))
        if dead:
            gone = gone or time.monotonic()
            if time.monotonic() - gone > grace:        # the end is never going to be recorded
                raise ValueError(f"{job.name} ended without recording its end; no state to start from")
        time.sleep(poll)
    from ..agent.jobs import read_end, read_report

    end, rep = read_end(job) or {}, read_report(job) or {}
    if end.get("exit_code") != 0 or end.get("cancelled") or not (isinstance(rep, dict) and rep.get("passed")):
        raise ValueError(f"{job.name} did not end well (exit {end.get('exit_code')}, cancelled "
                         f"{bool(end.get('cancelled'))}, passed {rep.get('passed') if isinstance(rep, dict) else None}"
                         "); its state is not a start")


def _alive(pid) -> bool:
    try:
        from ..agent.jobs import _alive as alive

        return alive(int(pid))
    except Exception:  # noqa: BLE001 - unknown: treat as alive
        return True


def refine(target: str, d: int, duration: float, init_from, root=".", stage: str | None = None) -> dict:
    from .look import _target

    root = Path(root).resolve()
    bench, spec = _target(target, root)
    info = staged(bench)
    if info is None:
        raise ValueError(f"{bench} has no staged ladder yet (no STAGED); run its certificate instead")
    vals = values(bench, spec)
    if d not in [int(x) for x in vals[info["ladder_knob"]]] + [int(vals[info["look_knob"]])]:
        raise ValueError(f"D/h {d} is not a grid of this case: {info['look_knob']} = {vals[info['look_knob']]}, "
                         f"{info['ladder_knob']} = {list(vals[info['ladder_knob']])}")
    if not duration > 0:
        raise ValueError("duration must be positive")
    if init_from is not None:
        wait_for_state(Path(init_from))                # a checkpoint of a running job is never the start
    if init_from is None or not Path(init_from).is_file():
        raise ValueError(f"no saved state to start from: {init_from}")
    if stage is None:
        stage = "extend" if d == int(vals[info["look_knob"]]) else "refine"
    if stage not in ("extend", "refine", "long"):
        raise ValueError(f"stage {stage!r}: extend, refine or long")
    os.environ.setdefault("FLUIDCRAFT_FRAME_EVERY", "0.05")
    os.environ.setdefault("FLUIDCRAFT_FRAME_SECONDS", "2")
    rep = info["refine"](spec, d, duration, str(init_from), stage)
    rep.update(schema=SCHEMA, target=str(target),
               says="a stage of the ladder: numbers for the user to read, not a certificate")
    return rep


def add_output_flags(ap) -> None:
    ap.add_argument("--history-dt", type=float, default=None, help="force history sample interval (case units; "
                    "FLUIDCRAFT_HISTORY_DT, default 0.05)")
    ap.add_argument("--frame-dt", type=float, default=None, help="interval of the frames (FLUIDCRAFT_FRAME_DT)")
    ap.add_argument("--state-every", type=float, default=None, help="checkpoint interval (FLUIDCRAFT_STATE_EVERY)")


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="fluidcraft refine", description="a finer grid (or the first look's own, "
                                 "continued) started from a saved state, for a short time: one stage of the ladder")
    ap.add_argument("target", help="a catalogue id or a case.toml")
    ap.add_argument("--resolution", type=int, required=True, help="cells per length of the grid")
    ap.add_argument("--duration", type=float, required=True, help="time to run, in the case's units")
    ap.add_argument("--from", dest="init_from", type=Path, required=True, help="the saved state (state.npz)")
    add_output_flags(ap)
    ap.add_argument("--stage", choices=("extend", "refine", "long"), default=None,
                    help="what the run is (default: extend on the first look's grid, refine on a finer one)")
    ap.add_argument("--root", type=Path, default=Path("."))
    a = ap.parse_args(argv)
    if a.init_from is not None:
        wait_for_state(Path(a.init_from))              # before anything touches the GPU: the stage it waits for
    import jax                                         # has it until it ends

    jax.config.update("jax_enable_x64", True)
    apply_output(a.history_dt, a.frame_dt, a.state_every)
    rep = refine(a.target, a.resolution, a.duration, a.init_from, a.root, a.stage)
    print(json.dumps(rep, indent=1, default=str))
    return 0 if rep.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())
