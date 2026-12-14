"""The experiment design's resolution (``fluidcraft design``, the agent tools ``design`` and ``run_design``, the
Design panel of the run page).

The experiment is the user's: the agent writes the case from what the user wants (body, physics, box, the
quantities wanted) and shows its set-up. What a new simulation cannot have is a reference to check against. So the
case names a validation case (``anchors.json``): a case of the same main physics, at numbers within a factor of
about 3 of the user's, run with the same solver on a grid ladder and compared with published results. Its ladder
gives the recommended resolution, the coarsest grid on which the validation case lies within ``ACCURATE`` of the
published range (else its most accurate grid), and, for every grid of the ladder, the accuracy to expect there and
the time the user's own case would take on this machine. The user can change the resolution (and anything else);
nothing is judged.

The validated numerical settings of the validation case (``numerics``: the wall treatment, the convection scheme)
go into the user's case when it runs, since its accuracy was shown with them. The box stays the user's: where it
differs from the validation case's, the design says so, since the validation then holds less well.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ANCHORS = Path(__file__).with_name("anchors.json")
BOX = ("lu", "ld", "height")      # the box knobs of a staged case, compared with the validation case's
PHYSICS = ("re",)                 # the physics knobs compared with the validation case's
ACCURATE = 0.01                   # within 1% of the published range counts as accurate (the project's bar)
FACTOR = 3.0                      # physics within this factor of the validation case's (as in advise)
STARTUP_S = 30.0                  # start-up of a stage (compiling) when nothing ran here yet
FEW_PERIODS = 3                   # the chosen grid runs this many shedding periods from the first look's state


def anchors() -> dict:
    return json.loads(ANCHORS.read_text(encoding="utf-8"))["anchors"]


def bench_of(key: str, anc: dict) -> str:
    """The bench case of an anchor (its ``bench`` field; older entries are keyed by it)."""
    return anc.get("bench") or key


def by_catalogue() -> dict:
    """``{catalogue id: anchor key}``."""
    return {a.get("catalogue"): k for k, a in anchors().items()}


def anchor(bench: str | None, vals: dict | None = None) -> dict | None:
    """The validation case of ``bench``; of several (one bench run at different Re), the one whose physics
    (``physics`` knobs, default Re) is nearest the case's values ``vals``."""
    if not bench:
        return None
    cands = [a for k, a in anchors().items() if bench_of(k, a) == bench]
    if len(cands) <= 1 or not vals:
        return cands[0] if cands else None

    def distance(a):
        out = 0.0
        for k in a.get("physics") or PHYSICS:
            v, w = vals.get(k), a["settings"].get(k)
            if isinstance(v, (int, float)) and isinstance(w, (int, float)) and v > 0 and w > 0:
                out += abs(math.log(v / w))
        return out

    return min(cands, key=distance)


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
    norm = (lambda x: [str(y) for y in x] if isinstance(x, (list, tuple)) else str(x))
    return norm(a) == norm(b)


def fmt(v) -> str:
    """A knob value as the case file and the user read it."""
    if isinstance(v, (list, tuple)):
        return ", ".join(fmt(x) for x in v)
    return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def deviation(value: float, lo: float, hi: float) -> float:
    """Relative distance of ``value`` from the published range [lo, hi]: 0 inside, else the distance to the nearer
    end over that end's magnitude (negative below). A point reference is the range [v, v]."""
    if value < lo:
        return (value - lo) / abs(lo)
    if value > hi:
        return (value - hi) / abs(hi)
    return 0.0


def accuracy(anc: dict, row: dict) -> dict:
    """The validation case's numbers on one grid against the published ranges."""
    out, worst = [], 0.0
    for key, q in anc["quantities"].items():
        if row.get(key) is None:
            continue
        lo, hi = q["range"]
        dev = deviation(float(row[key]), lo, hi)
        worst = max(worst, abs(dev))
        out.append({"key": key, "label": q["label"], "value": row[key], "range": [lo, hi], "deviation": dev,
                    "inside": dev == 0.0})
    words = "all inside the published ranges" if out and worst == 0.0 else ", ".join(
        f"{x['label']} {_pct(x['deviation'])} {'below' if x['deviation'] < 0 else 'above'} its range"
        for x in out if not x["inside"])
    return {"quantities": out, "worst": worst, "inside_all": bool(out) and worst == 0.0, "words": words}


def result_of(anc: dict, report) -> dict:
    """The validation quantities in a run's report, at the paths the anchor names (``result``: ``{key:
    "rows.0.steady.c_d"}``); missing ones are left out."""
    out = {}
    for key, path in (anc.get("result") or {}).items():
        x = report
        for part in path.split("."):
            if isinstance(x, list) and part.isdigit() and int(part) < len(x):
                x = x[int(part)]
            elif isinstance(x, dict) and part in x:
                x = x[part]
            else:
                x = None
                break
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            out[key] = float(x)
    return out


def _pct(dev: float) -> str:
    p = abs(dev) * 100
    return "less than 0.1%" if p < 0.05 else f"{p:.1f}%"


def _pseudo_measure(bench: str, spec: dict | None, look_estimate_s: float | None, anc: dict) -> tuple[list, str]:
    """A stand-in for this machine's measurement before anything ran here: the first look's estimate spread over
    its cell-steps, else the validation runs' own H200 step times scaled to this machine (``plan.machine_factor``).
    Returns the rows and their basis."""
    from . import ladder

    if look_estimate_s:
        info = ladder.staged(bench)
        vals = ladder.values(bench, spec)
        g = info["grid"](vals, int(vals[info["look_knob"]]))
        steps = math.ceil(float(vals[info["time_knob"]]) / g["dt"] - 1e-9)
        start = 0.2 * look_estimate_s
        return [{"cells": g["cells"], "d": g["d"], "stage": "first-look estimate", "startup_s": start,
                 "ns_per_cell_step": (look_estimate_s - start) / (g["cells"] * steps) * 1e9}], (
            "rough: from the first look's estimate, before anything ran here")
    timed = [r for r in anc["ladder"] if r.get("ms_per_step") and r.get("cells")]
    if not timed:
        return [], "unknown until the first look"
    from . import plan as plan_mod

    f, why = plan_mod.machine_factor()
    if f is None:
        return [], "unknown until the first look (" + why + ")"
    return [{"cells": r["cells"], "d": r["d"], "stage": "validation run on an H200", "startup_s": STARTUP_S,
             "ns_per_cell_step": r["ms_per_step"] * 1e6 / r["cells"] * f} for r in timed], (
        f"rough: the validation runs' H200 step times, scaled to this machine ({why})")


def _box_note(vals: dict, anc: dict, keys) -> dict:
    """The box knobs where the user's case differs from the validation case's: ``{knob: [case, validation]}``."""
    box = anc.get("box") or {k: anc["settings"][k] for k in keys if k in anc["settings"]}
    return {k: [vals[k], v] for k, v in box.items() if k in vals and not _same(vals[k], v)}


def _physics_note(vals: dict, anc: dict) -> tuple[dict, bool]:
    """``({knob: [case, validation]}, within)``: the physics knobs that differ, and whether every numeric one is within
    ``FACTOR`` of the validation case's."""
    out, within = {}, True
    for k in anc.get("physics") or PHYSICS:
        if k in vals and k in anc["settings"] and not _same(vals[k], anc["settings"][k]):
            out[k] = [vals[k], anc["settings"][k]]
            a, b = vals[k], anc["settings"][k]
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a > 0 and b > 0:
                within = within and max(a / b, b / a) <= FACTOR + 1e-9
            else:
                within = False
    return out, within


def _recommend(rows: list) -> dict | None:
    """The coarsest grid within ``ACCURATE`` of every published range, else the most accurate grid."""
    ok = [r for r in rows if r["accuracy"]["worst"] <= ACCURATE]
    if ok:
        r = min(ok, key=lambda r: r["d"])
        why = (f"the coarsest grid on which the validation case lies within {ACCURATE * 100:g}% of the published "
               "results")
    elif rows:
        r = min(rows, key=lambda r: (r["accuracy"]["worst"], -r["d"]))
        why = (f"no grid of the validation case lies within {ACCURATE * 100:g}% of the published results; this is "
               "its most accurate grid")
    else:
        return None
    return {"d": r["d"], "why": why}


def design(bench: str, spec: dict | None, measured: list, look_estimate_s: float | None = None,
           period: float | None = None, runs_here: list | None = None) -> dict | None:
    """The resolution of the user's case ``bench`` with ``spec``: the validation case, the recommended grid and,
    for every grid of its ladder, the expected accuracy and this machine's time for the user's own case.
    ``measured``: this machine's finished stage reports (``ladder.measured``); ``look_estimate_s``: the estimate of
    the first look before any measurement; ``runs_here``: finished one-go runs of this case (``session.chosen_runs``).
    None when the case has no validation case with a ladder."""
    from . import ladder

    try:
        vals = ladder.values(bench, spec)
    except Exception:  # noqa: BLE001 - a bench without knobs has no design
        return None
    anc = anchor(bench, vals)
    if anc is None:
        return None
    if anc.get("plan") == "run":
        rows, basis, rough, kind = _rows_run(anc, runs_here or [])
        current = _current(vals, anc, rows)
        box = _box_note(vals, anc, ())
        extra = {"first_look_done": None, "period": None}
    else:
        info = ladder.staged(bench)
        if info is None:
            return None
        rows, basis, rough, extra = _rows_staged(bench, spec, vals, anc, info, measured, look_estimate_s, period)
        kind = "staged"
        grids = [int(x) for x in vals[info["ladder_knob"]]]
        current = grids[0] if len(grids) == 1 else None
        box = _box_note(vals, anc, BOX)
    physics, within = _physics_note(vals, anc)
    rec = _recommend(rows)
    for r in rows:
        r["recommended"] = rec is not None and r["d"] == rec["d"]
        r["current"] = current is not None and r["d"] == current
    return {"case": bench, "plan_kind": kind,
            "anchor": {k: anc[k] for k in ("catalogue", "title", "settings", "unit", "quantities", "note", "machine")
                       if k in anc},
            "resolutions": rows, "recommended": rec, "current": current, "rough": rough, "basis": basis,
            "box_differs": box, "physics_differs": physics, "physics_within": within,
            "numerics": anc.get("numerics") or {}, "few_periods": FEW_PERIODS, **extra,
            "how": "The experiment is the case as written; the validation case gives the resolution and the "
                   "accuracy to expect. The user can change the resolution or anything else before it runs."}


def _current(vals: dict, anc: dict, rows: list) -> int | None:
    """The ladder grid the case is set to, when its grid knobs equal one row's ``set``."""
    for r in rows:
        if r["set"] and all(k in vals and _same(vals[k], v) for k, v in r["set"].items()):
            return r["d"]
    return None


def _rows_staged(bench, spec, vals, anc, info, measured, look_estimate_s, period):
    from . import ladder

    look_d = int(vals[info["look_knob"]])
    look_t = float(vals[info["time_knob"]])
    look_cells = info["grid"](vals, look_d)["cells"]
    done_look = any(m.get("stage") in ("first_look", "extend") and m.get("cells") == look_cells for m in measured)
    period = period or next((m.get("stats", {}).get("period") for m in reversed(measured)
                             if (m.get("stats") or {}).get("period")), None) or info.get("period") or 1.0
    basis_runs, basis = ((measured, "measured here by the first look") if measured
                         else _pseudo_measure(bench, spec, look_estimate_s, anc))
    few = round(max(1.0, math.ceil(2 * FEW_PERIODS * period) / 2), 1)

    def cost(d: int, duration: float) -> dict:
        g = info["grid"](vals, d)                     # the user's own box
        steps = int(math.ceil(duration / g["dt"] - 1e-9))
        est = ladder.estimate(g["cells"], steps, basis_runs) or {}
        return {"cells": g["cells"], "shape": g.get("shape"), "dt": g["dt"], "steps": steps,
                "estimate_s": est.get("estimate_s"), "memory_gb": est.get("memory_gb")}

    look = cost(look_d, look_t)
    rows = []
    for r in sorted(anc["ladder"], key=lambda x: x["d"]):
        d = int(r["d"])
        if d < look_d:
            continue
        plan, total = [], 0.0
        if not done_look:
            plan.append({"stage": "first look", "d": look_d, "duration": look_t, **look})
            total += look["estimate_s"] or 0.0
        c = cost(d, few)
        plan.append({"stage": "refine" if d > look_d else "extend", "d": d, "duration": few,
                     "from": "the first look's state", **c})
        total += c["estimate_s"] or 0.0
        known = all(p.get("estimate_s") is not None for p in plan)
        rows.append({"d": d, "set": {info["ladder_knob"]: [d]}, "plan": plan,
                     "estimate_s": round(total, 1) if known else None,
                     "range_s": [round(0.7 * total, 1), round(1.5 * total, 1)] if known else None,
                     "memory_gb": c.get("memory_gb") or look.get("memory_gb"), "accuracy": accuracy(anc, r)})
    return rows, basis, not measured, {"first_look_done": done_look, "period": period}


def machine_ratio(anc: dict) -> tuple[float | None, str]:
    """``(ratio, device)``: how much slower than one H200 the machine of the validation runs was. The ladder's times
    are an H200's unless the anchor names its ``machine`` (``{"device", "ns_per_cell_step"}``: that GPU's
    ``fluidcraft cost calibrate`` step, compared with the same step on one H200, ``cost.calibration_h200``)."""
    m = anc.get("machine")
    if not m:
        return 1.0, "H200"
    from . import cost

    base = cost.calibration_h200() or {}
    if m.get("ns_per_cell_step") and base.get("ns_per_cell_step"):
        return float(m["ns_per_cell_step"]) / float(base["ns_per_cell_step"]), str(m.get("device") or "GPU")
    return None, str(m.get("device") or "GPU")


def _rows_run(anc: dict, runs_here: list):
    """The rows of a validation case run in one go per grid: times from its record (an H200's, or those of the
    anchor's ``machine`` brought to an H200 by the calibration step) scaled to this machine (rough), or from a run
    of this case here."""
    from . import plan as plan_mod

    def recorded(r):
        if r.get("seconds") is not None:
            return float(r["seconds"])
        return r["steps"] * r["ms_per_step"] / 1000.0 if r.get("steps") and r.get("ms_per_step") else None

    unit = anc.get("unit") or "D/h"
    f, why = plan_mod.machine_factor()
    ratio, device = machine_ratio(anc)
    if f is not None:
        f = None if ratio is None else f / ratio
    rough, done = True, {int(x["d"]) for x in runs_here if x.get("d") is not None}
    by_d = {int(r["d"]): r for r in anc["ladder"]}
    here = [x for x in runs_here if x.get("d") is not None and int(x["d"]) in by_d and recorded(by_d[int(x["d"])])]
    if here:
        last = here[-1]
        f = max(float(last["seconds"]) - STARTUP_S, 1.0) / recorded(by_d[int(last["d"])])
        why = f"the run of {unit} {last['d']} here took {float(last['seconds']):.0f} s"
        rough = False
    elif f is None and ratio is None:
        why = f"the {device} of the validation runs has no calibration step"
    rows = []
    for r in sorted(anc["ladder"], key=lambda x: x["d"]):
        rec_s = recorded(r)
        est = None if (f is None or rec_s is None) else STARTUP_S + rec_s * f
        rows.append({"d": r["d"], "set": dict(r.get("set") or {}),
                     "plan": [{"stage": "run", "d": r["d"], "cells": r.get("cells"), "steps": r.get("steps"),
                               "estimate_s": None if est is None else round(est, 1)}],
                     "estimate_s": None if est is None else round(est, 1),
                     "range_s": None if est is None else [round(0.7 * est, 1), round(1.5 * est, 1)],
                     "memory_gb": None, "accuracy": accuracy(anc, r), "done": int(r["d"]) in done})
    basis = (("unknown on this machine (" + why + ")") if f is None else
             (f"rough: the validation runs' {device} times, scaled to this machine ({why})" if rough else
              f"scaled from this machine: {why}"))
    return rows, basis, rough, "run"


def words(d: dict) -> str:
    """The design's resolution in a few plain lines (for an agent's reply)."""
    if not d:
        return "this case has no validation case with a grid ladder yet"
    rows = {r["d"]: r for r in d["resolutions"]}
    unit = d["anchor"].get("unit") or "D/h"
    lines = [f"Validation case: {d['anchor']['title']}."]
    rec = d["recommended"]
    if rec:
        r = rows[rec["d"]]
        t = "time unknown" if r["estimate_s"] is None else f"about {_dur(r['estimate_s'])} here"
        lines.append(f"Recommended resolution: {unit} {rec['d']} ({rec['why']}; there it is "
                     f"{r['accuracy']['words']}); {t}.")
    if d["current"] is not None and (not rec or d["current"] != rec["d"]):
        r = rows[d["current"]]
        lines.append(f"The case is set to {unit} {d['current']}: {r['accuracy']['words']}.")
    lines.append("Other resolutions: " + "; ".join(
        f"{unit} {r['d']}: {'time unknown' if r['estimate_s'] is None else _dur(r['estimate_s'])}, "
        f"{r['accuracy']['words']}" for r in d["resolutions"] if not r["recommended"]) + f". Times {d['basis']}.")
    if d["box_differs"]:
        lines.append("The box differs from the validation case's, so its accuracy holds less well: " + ", ".join(
            f"{k} {fmt(a)} (validation {fmt(b)})" for k, (a, b) in d["box_differs"].items()))
    if d["physics_differs"]:
        lines.append(("The physics is within a factor of 3 of the validation case's: " if d["physics_within"] else
                      "The physics is more than a factor of 3 from the validation case's, so its accuracy is a guide "
                      "only: ") + ", ".join(f"{k} {fmt(a)} (validation {fmt(b)})"
                                            for k, (a, b) in d["physics_differs"].items()))
    return "\n".join(lines)


def _dur(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else (f"{s / 60:.1f} min" if s < 5400 else f"{s / 3600:.1f} h")
