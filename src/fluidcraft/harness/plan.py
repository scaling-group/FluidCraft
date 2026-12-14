"""How long a change takes: the stages a level needs and the expected wall time of each (``fluidcraft plan``,
the tool ``plan``). Read only; nothing runs unless a coarse probe is asked for.

Long runs are normal in CFD; what a user needs is the expected duration before starting. Every stage carries
``estimate_s`` (the median, or the model's value), ``range_s`` and ``basis``, one of:

* ``measured N runs here``: the stage history of this machine (``stage_history.jsonl`` in the session's job
  folder, one line per finished job; see :func:`record`);
* ``recorded N runs on H200``: the table of stage timings shipped with the harness (``stage_timings.json``);
* ``cost model``: for a certificate whose case lists its simulations (``PLAN`` in the bench module), the cells
  and steps of every simulation from the case.toml's knobs, priced with the nanoseconds per cell-step and the
  start-up time interpolated from recorded H200 runs;
* ``coarse probe``: the cost model rescaled by a quick run on this machine (``probe``).

A range from recorded runs spans 0.85 times the fastest to 1.25 times the slowest (0.7 to 1.5 times a single
run); a cost-model range spans 0.85 to 1.35 times the estimate (a run that shares the GPU with another job took
up to 1.3 times as long in the agent trial). The total adds the stages in order, with the session of the agent
itself (reading, writing, answering) as one more line.
"""

from __future__ import annotations

import importlib
import json
import math
import statistics
import time
from pathlib import Path
from .. import case_registry

TABLE_PATH = Path(__file__).with_name("stage_timings.json")
HISTORY_FILE = "stage_history.jsonl"
SESSION = {"estimate_s": 300.0, "range_s": [120.0, 600.0],
           "basis": "the agent sessions of the agent trial (reading docs, writing files, answering)"}

STAGES = {
    0: ["first_look", "certify_quick"],
    1: ["geometry_check", "first_look", "certify_quick", "certify_full", "gate_l1"],
    2: ["compose_check", "compose_gate_regress", "gate_l2"],
    3: ["operator_gate", "full_suite", "gate_l3"],
}
TITLES = {
    "geometry_check": "geometry check", "certify_quick": "quick certificate", "certify_full": "full certificate "
    "(the grid ladder)", "gate_l1": "gate --scope spec", "compose_check": "compose check",
    "compose_gate": "compose gate", "compose_gate_regress": "compose gate with --regress", "gate_l2": "gate --scope compose",
    "operator_gate": "operator gate (every stage but the full suite)", "gate_l3": "gate --scope operator (with the suite run)",
    "first_look": "first look (coarsest grid, short time, frames)",
    "extend": "first look, extended", "refine": "refine (a finer grid from the last state)",
    "long_statistics": "long statistics",
    "full_suite": "full test suite with the option off (operator gate, run_suite)", "score_quick": "quick run",
}


def table() -> dict:
    return json.loads(TABLE_PATH.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------- history

def stage_of(tool: str, words: list, result=None) -> str | None:
    """The stage a finished tool job was, from its tool, its command words and its result (or None)."""
    w = [str(x) for x in words]
    if tool == "geometry_check":
        return "geometry_check"
    if tool == "look":
        return "first_look"
    if tool == "refine":
        st = result.get("stage") if isinstance(result, dict) else None
        if st is None and "--stage" in w:
            st = w[w.index("--stage") + 1]
        return {"extend": "extend", "long": "long_statistics"}.get(st, "refine")
    if tool == "certify":
        if "--report" in w:
            return None
        mode = (result or {}).get("mode") if isinstance(result, dict) else None
        if mode is None:
            mode = "quick" if "--quick" in w else None
        return {"quick": "certify_quick", "full": "certify_full"}.get(mode)
    if tool == "score":
        return "score_quick" if "--quick" in w else None
    if tool == "gate":
        scope = w[w.index("--scope") + 1] if "--scope" in w and w.index("--scope") + 1 < len(w) else None
        lv = {"spec": "1", "compose": "2", "operator": "3"}.get(scope)
        if lv is None and "--level" in w and w.index("--level") + 1 < len(w):
            lv = w[w.index("--level") + 1]      # rows of stage_history.jsonl recorded before --scope
        return f"gate_l{lv}" if lv in ("1", "2", "3") else None
    if tool == "compose_check":
        return "compose_check"
    if tool == "compose_gate":
        return "compose_gate_regress" if "--regress" in w else "compose_gate"
    if tool == "operator_gate":
        stages = w[w.index("--stages") + 1] if "--stages" in w else None
        return "operator_gate" if stages is None else None      # a subset of stages is not the whole gate
    return None


def record(workdir, tool: str, words: list, seconds: float, exit_code, result=None) -> dict | None:
    """Append a finished job to the stage history of ``workdir`` (one JSON line); returns the line or None."""
    stage = stage_of(tool, words, result)
    if stage is None or seconds is None or seconds <= 0:
        return None
    row = {"stage": stage, "seconds": round(float(seconds), 1), "exit_code": exit_code,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    case = _case_of(words, result)
    if case:
        row["case"] = case
    try:
        with open(Path(workdir) / HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        return None
    return row


def record_suite(workdir, summary: dict, exit_code=None) -> dict | None:
    """Append a full-suite run (``summary.json`` of :mod:`fluidcraft.harness.operators.suite`) to the stage history: its
    seconds, its GPUs and every shard's seconds and files, so the next plan scales by GPU count."""
    try:
        seconds = float(summary["seconds"])
    except (KeyError, TypeError, ValueError):
        return None
    if seconds <= 0 or summary.get("timed_out"):
        return None
    row = {"stage": "full_suite", "seconds": round(seconds, 1), "exit_code": exit_code,
           "gpus": max(1, len(summary.get("gpus") or [])),
           "shards": [{"seconds": x.get("seconds"), "files": len(x.get("files") or [])}
                      for x in summary.get("shards") or []],
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        with open(Path(workdir) / HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except OSError:
        return None
    return row


def _case_of(words, result) -> str | None:
    if isinstance(result, dict):
        subj = result.get("subject") or {}
        case = subj.get("bench") or result.get("case")
        if isinstance(case, str):
            return case
    return None


def history(workdir) -> list:
    p = Path(workdir) / HISTORY_FILE if workdir is not None else None
    if p is None or not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


# ------------------------------------------------------------------------------------------------- estimates

def _from_samples(samples: list, basis: str) -> dict:
    est = statistics.median(samples)
    if len(samples) == 1:
        lo, hi = 0.7 * samples[0], 1.5 * samples[0]
    else:
        lo, hi = 0.85 * min(samples), 1.25 * max(samples)
    return {"estimate_s": round(est, 1), "range_s": [round(lo, 1), round(hi, 1)], "basis": basis,
            "samples": len(samples)}


def estimate(stage: str, case: str | None = None, hist: list | None = None):
    """The estimate of one stage from this machine's history, else the recorded table (None when neither has
    it). A full certificate is never estimated from local history."""
    local = [h["seconds"] for h in hist or [] if h.get("stage") == stage and (case is None or h.get("case") in
                                                                              (None, case))
             and stage != "certify_full"]
    if local:
        return _from_samples(local, f"measured {len(local)} run{'s' if len(local) > 1 else ''} here")
    t = table()["stages"].get(stage)
    if not t:
        return None
    by_case = (t.get("by_case") or {}).get(case) if case else None
    samples = by_case or t.get("seconds")
    if not samples:
        return None
    which = f" of {case}" if by_case else ""
    basis = t.get("basis") if not by_case else None      # a stage whose numbers are not plain measured runs
    return _from_samples(samples, basis or f"recorded {len(samples)} run{'s' if len(samples) > 1 else ''}{which} "
                                           f"on H200")


def _interp(points: list, cells: float, key: str) -> float:
    pts = sorted(points, key=lambda p: p["cells"])
    xs = [math.log(p["cells"]) for p in pts]
    x = math.log(cells)
    if x <= xs[0]:
        return pts[0][key]
    if x >= xs[-1]:
        return pts[-1][key]
    for (x0, p0), (x1, p1) in zip(zip(xs, pts), zip(xs[1:], pts[1:])):
        if x0 <= x <= x1:
            if x1 == x0:
                return 0.5 * (p0[key] + p1[key])
            w = (x - x0) / (x1 - x0)
            return (1 - w) * p0[key] + w * p1[key]
    return pts[-1][key]


def runs_of(case_spec, quick: bool) -> tuple[list | None, str | None]:
    """The simulations a certificate of ``case_spec`` makes (from the bench module's ``PLAN``), or (None, why)."""
    from . import knobs as knobs_mod
    from . import spec as spec_mod

    module_name, case = case_spec.bench.split(".", 1)
    module = case_registry.module(module_name)
    planner = (getattr(module, "PLAN", None) or {}).get(case)
    if planner is None:
        return None, f"{case_spec.bench} does not list its simulations (no PLAN)"
    res = spec_mod.validate(case_spec, knobs_mod.declaration(module, case), quick)
    if res.problems:
        return None, "; ".join(res.problems)
    return planner(res.values, quick=quick), None


def look_factor(case_spec, case, hist) -> tuple[float, str] | None:
    """How much slower than one H200 this machine ran the case's own first look (its measured time against the
    cost model's H200 estimate of the same simulation): a better scale for the case's other stages than the
    calibration step, which times another kernel."""
    rows = [h["seconds"] for h in hist or [] if h.get("stage") == "first_look" and h.get("exit_code") in (0, None)]
    if not rows or case_spec is None:
        return None
    runs = look_runs_of(case_spec)
    model = model_estimate(case, runs) if runs else None
    if not model or not model["estimate_s"]:
        return None
    f = statistics.median(rows) / model["estimate_s"]
    return f, f"this machine's first look took x{f:.2g} its H200 estimate"


def look_runs_of(case_spec) -> list | None:
    """The first look's simulation of ``case_spec`` (the bench module's ``LOOK_PLAN``), or None without one."""
    from . import knobs as knobs_mod
    from . import spec as spec_mod

    module_name, case = case_spec.bench.split(".", 1)
    module = case_registry.module(module_name)
    planner = (getattr(module, "LOOK_PLAN", None) or {}).get(case)
    if planner is None:
        return None
    res = spec_mod.validate(case_spec, knobs_mod.declaration(module, case), True)
    return None if res.problems else planner(res.values)


def model_estimate(bench: str, runs: list, factor: float = 1.0, probe_basis: str | None = None):
    """The cost model's estimate of a certificate made of ``runs`` (None without cost points for ``bench``)."""
    cm = table().get("cost_model", {}).get(bench)
    if not cm:
        return None
    rows, total = [], float(cm.get("process_s", 0.0))
    for r in runs:
        ns = _interp(cm["points"], r["cells"], "ns") * factor
        start = _interp(cm["points"], r["cells"], "startup_s")
        wall = ns * r["cells"] * r["steps"] * 1e-9 + start
        rows.append(dict(r, ns_per_cell_step=round(ns, 2), startup_s=round(start, 1), wall_s=round(wall, 1)))
        total += wall
    basis = (f"cost model: {len(runs)} simulation{'s' if len(runs) != 1 else ''} from the case's knobs, ns per "
             f"cell-step and start-up from {len(cm['points'])} recorded H200 runs")
    if probe_basis:
        basis = f"coarse probe: {probe_basis}; " + basis
    return {"estimate_s": round(total, 1), "range_s": [round(0.85 * total, 1), round(1.35 * total, 1)],
            "basis": basis, "runs": rows}


def probe_factor(bench: str, report: dict) -> tuple[float | None, str]:
    """The ratio of the nanoseconds per cell-step of a quick run here (its report) to the recorded quick run on one
    H200 at the same cell count (None when the report or the table cannot give it)."""
    ref = (table().get("cost_model", {}).get(bench) or {}).get("probe")
    rows = [r for r in (report or {}).get("rows", []) if isinstance(r, dict) and r.get("ns_per_cell_step")]
    if not ref or not rows:
        return None, "no probe reference on record for this case, or the quick run reports no ns per cell-step"
    near = min(rows, key=lambda r: abs(math.log(max(r.get("cell_count") or r.get("cells") or 1, 1) / ref["cells"])))
    f = float(near["ns_per_cell_step"]) / float(ref["ns"])
    return f, f"a quick run here took {near['ns_per_cell_step']:.1f} ns per cell-step against {ref['ns']:.1f} on " \
              f"one H200 (x{f:.2f})"


# ------------------------------------------------------------------------------------------------- the plan

def _minutes(s: float) -> str:
    return f"{s / 60:.0f}" if s >= 600 else f"{s / 60:.1f}"


def suite_estimate(hist: list, gpus: int) -> dict | None:
    """The full suite on ``gpus`` GPUs: the runs of this machine, else the recorded single-GPU runs, as one GPU's
    seconds, over ``gpus`` with 15% for the uneven shards."""
    gpus = max(1, int(gpus))
    def one_gpu(h):                                   # a sharded run as the seconds of one GPU
        n = max(1, int(h.get("gpus") or 1))
        return h["seconds"] * (1.0 if n == 1 else n / 1.15)

    local = [one_gpu(h) for h in hist or [] if h.get("stage") == "full_suite"]
    base = _from_samples(local, f"measured {len(local)} run{'s' if len(local) > 1 else ''} here") if local else \
        estimate("full_suite", None, [])
    if base is None:
        return None
    f = 1.0 if gpus == 1 else 1.15 / gpus
    return {"estimate_s": round(base["estimate_s"] * f, 1), "range_s": [round(x * f, 1) for x in base["range_s"]],
            "basis": base["basis"] + (f", split over {gpus} GPUs (15% for uneven shards)" if gpus > 1 else ""),
            "gpus": gpus}


def machine_factor(tier: dict | None = None) -> tuple[float | None, str]:
    """How much slower than one H200 this machine is, for estimates that come from the H200 record: 1 on tier A;
    on tiers B and C the reference-layer calibration step here against the same step on one H200
    (``fluidcraft cost calibrate``), or None when this machine has no calibration yet."""
    from . import cost
    from . import tier as tier_mod

    t = tier or tier_mod.detect()
    if t["tier"] == "A":
        return 1.0, "tier A (an H200-class GPU with the CUDA layer)"
    here, base = cost.calibration_here(), cost.calibration_h200()
    if here and base and here.get("ns_per_cell_step") and base.get("ns_per_cell_step"):
        f = float(here["ns_per_cell_step"]) / float(base["ns_per_cell_step"])
        return f, f"tier {t['tier']} ({t['device']}): the calibration step here took x{f:.2g} its H200 time"
    return None, (f"tier {t['tier']} ({t['device']}): no calibration on this machine yet; run `fluidcraft cost "
                  f"calibrate` once (or plan with --probe) to scale the H200 record to it")


def memory_fit(cells: int, stage: str | None = None) -> dict | None:
    """Whether a run of ``cells`` cells fits this machine's memory: the CUDA layer's own estimate when the build
    has one (``fluidcraft._status.memory_fit(cells, stage)`` returning ``{fits, needs_gb, have_gb}``), else None
    (nothing said). A plan never refuses a stage: it says what it needs."""
    try:
        from .. import _status
    except Exception:  # noqa: BLE001
        return None
    fn = getattr(_status, "memory_fit", None)
    if fn is None:
        return None
    try:
        out = fn(int(cells), stage)
    except Exception:  # noqa: BLE001 - an estimate that fails says nothing
        return None
    return dict(out) if isinstance(out, dict) else None


def _scaled(est: dict, f: float, why: str) -> dict:
    return dict(est, estimate_s=round(est["estimate_s"] * f, 1), range_s=[round(x * f, 1) for x in est["range_s"]],
                basis=f"{est['basis']}, scaled to this machine ({why})")


LONG_S = 3600.0          # above this total the plan also lists cheaper choices (it never refuses a long one)


def cheaper_choices(rows: list, case_spec, case, mfactor, mwhy, probe) -> list:
    """Two or three cheaper ways to a first answer, each with its own estimate: the quick certificate alone, the
    grid ladder's two coarsest levels, the same plan on a server GPU (the H200 record). Offered, never imposed."""
    out = []
    by = {r["stage"]: r for r in rows if r.get("estimate_s") is not None}
    first = [by[k] for k in ("geometry_check", "certify_quick") if k in by]
    if "certify_quick" in by and len(by) > len(first):
        e = sum(r["estimate_s"] for r in first)
        out.append({"what": "the quick certificate only (a health check on a coarse grid, no accuracy claim)",
                    "estimate_s": round(e, 1), "range_s": [round(sum(r["range_s"][0] for r in first), 1),
                                                           round(sum(r["range_s"][1] for r in first), 1)],
                    "how": "certify with quick = true; the full ladder can follow later"})
    if case_spec is not None and "certify_full" in by:
        try:
            runs, _ = runs_of(case_spec, False)
            levels = []
            for r in runs or []:
                lv = str(r.get("label", "")).split(",")[0]
                if lv not in levels:
                    levels.append(lv)
            keep = levels[:2]
            if len(levels) > 2:
                part = [r for r in runs if str(r.get("label", "")).split(",")[0] in keep]
                m = model_estimate(case, part, probe or 1.0)
                if m is not None and mfactor not in (None, 1.0):
                    m = _scaled(m, mfactor, mwhy)
                if m is not None:
                    e = sum(r["estimate_s"] for k, r in by.items() if k != "certify_full") + m["estimate_s"]
                    out.append({"what": f"the ladder's two coarsest grids only ({' and '.join(keep)})",
                                "estimate_s": round(e, 1), "range_s": [round(0.85 * e, 1), round(1.35 * e, 1)],
                                "how": "d = [" + ", ".join(k.split()[-1] for k in keep) + "] in [knobs]; an order "
                                       "from two grids, no Richardson limit"})
        except Exception:  # noqa: BLE001 - a choice that cannot be priced is left out
            pass
    if mfactor is not None and mfactor > 1.5:          # a server GPU only when it is clearly faster
        e = sum(r["estimate_s"] / mfactor for k, r in by.items() if k != "session" and "scaled" in str(r.get("basis")))
        e += sum(r["estimate_s"] for k, r in by.items() if k == "session" or "scaled" not in str(r.get("basis")))
        out.append({"what": "the same plan on a server GPU (one H200, as recorded)", "estimate_s": round(e, 1),
                    "range_s": [round(0.85 * e, 1), round(1.35 * e, 1)],
                    "how": "run it where an H200 is (docs/install.md); this machine's estimate is scaled by its "
                           "calibration"})
    return out[:3]


def plan(level: int, spec_path=None, compose=None, operator=None, workdir=None, probe_report: dict | None = None,
         session: bool = True, gpus: int | None = None, tier: dict | None = None) -> dict:
    """The stages of a change at ``level``, each with its estimate, and the total. Estimates come from this
    machine's own runs first, then from the H200 record scaled by this machine's calibration (tiers B and C)."""
    from . import spec as spec_mod
    from . import tier as tier_mod

    tier = tier or tier_mod.detect()
    mfactor, mwhy = machine_factor(tier)
    hist = history(workdir)
    looked = None
    case_spec, case, notes = None, None, []
    if spec_path is not None:
        case_spec = spec_mod.load(spec_path)
        case = case_spec.bench
        looked = look_factor(case_spec, case, hist)
        if looked is not None:                        # the case's own first look ran here: scale by it
            mfactor, mwhy = looked
    stages = list(STAGES[int(level)])
    if int(level) == 1 and case_spec is not None and not case_spec.geometry:
        stages.remove("geometry_check")
    if "first_look" in stages and (case_spec is None or look_runs_of(case_spec) is None):
        stages.remove("first_look")
    rows = []
    factor, probe_basis = None, None
    if probe_report is not None and case is not None:
        factor, probe_basis = probe_factor(case, probe_report)
        if factor is None:
            notes.append(f"probe: {probe_basis}")
    for st in stages:
        row = {"stage": st, "title": TITLES.get(st, st)}
        est = None
        if st in ("certify_quick", "certify_full") and case_spec is not None:
            quick = st == "certify_quick"
            est = estimate(st, case, hist)
            if st == "certify_full" or (quick and case_spec.knobs.get("d") is not None):
                runs, why = runs_of(case_spec, quick)
                model = model_estimate(case, runs, factor or 1.0, probe_basis if factor else None) if runs else None
                if model is not None:
                    est = model
                elif st == "certify_full":
                    notes.append(f"full certificate: {why or 'no cost model on record for ' + case}")
        elif st == "first_look":
            est = estimate(st, case, [h for h in hist if h.get("stage") == "first_look"])
            if est is not None and not str(est.get("basis", "")).startswith("measured"):
                est = None
            if est is None and case_spec is not None:
                runs = look_runs_of(case_spec)
                est = model_estimate(case, runs, factor or 1.0) if runs else None
                if est is not None:
                    est = dict(est, basis=est["basis"].replace("from the case's knobs", "of the first look"))
        elif st == "full_suite":
            if gpus is None:
                from .operators import suite as suite_mod

                gpus = len(suite_mod.gpu_ids()) or 1
            est = suite_estimate(hist, gpus)
        else:
            est = estimate(st, case, hist)
        # the H200 record scaled to this machine, except what was measured here or rescaled by a probe that ran
        if est is not None and not str(est.get("basis", "")).startswith("measured") \
                and "coarse probe" not in str(est.get("basis", "")):
            if mfactor is not None and mfactor != 1.0:
                est = _scaled(est, mfactor, mwhy)
        if est is None:
            row.update(estimate_s=None, range_s=None, basis="nothing on record")
        else:
            row.update(est)
        cells = max((r.get("cells") or 0 for r in (est or {}).get("runs") or []), default=0)
        if cells:
            fit = memory_fit(cells, st)
            if fit is not None:
                row["memory"] = fit
                if fit.get("fits") is False:
                    notes.append(f"{row['title']}: needs about {fit.get('needs_gb')} GB of GPU memory, this machine "
                                 f"has {fit.get('have_gb')} GB; it runs on a larger GPU (the stage is not refused)")
        rows.append(row)
    if int(level) == 1 and case_spec is not None and case_spec.quick:
        notes.append("the case.toml says [run] quick = true: certify with that spec runs the quick mode; set "
                     "quick = false (or leave it unset) for the full certificate")
    if int(level) == 3:
        notes.append("the full test suite (option.off) runs inside the operator gate with run_suite=true, sharded "
                     "over the GPUs present; gate level 3 reads that run (suite_run) instead of running it again")
        if operator:
            notes.append(f"operator: {operator}")
    if compose is not None:
        notes.append(f"composition: {compose}")
    known = [r for r in rows if r.get("estimate_s") is not None]
    if session:
        rows.append(dict(stage="session", title="the agent's own work", **SESSION))
        known.append(rows[-1])
    total = sum(r["estimate_s"] for r in known)
    lo = sum(r["range_s"][0] for r in known)
    hi = sum(r["range_s"][1] for r in known)
    missing = [r["title"] for r in rows if r.get("estimate_s") is None]
    parts = ", ".join(f"{r['title']} ~{_minutes(r['estimate_s'])} min" for r in rows if r.get("estimate_s"))
    here = any("here" in str(r.get("basis", "")) or "this machine" in str(r.get("basis", "")) for r in rows)
    where = "here (runs measured on this machine where there are any, else the H200 record)" if here else "on one H200"
    if tier["tier"] != "A" and mfactor is None:
        notes.append(mwhy)
        where = f"on one H200 (this machine is tier {tier['tier']}, not scaled yet: expect longer)"
    n_suite = max([int(r.get("gpus") or 1) for r in rows if r["stage"] == "full_suite"] or [1])
    if n_suite > 1:
        where += f", the full suite on {n_suite} GPUs"
    message = (f"expected {_minutes(lo)}-{_minutes(hi)} min (about {_minutes(total)} min) {where}, the stages "
               f"one after another: {parts}" + (f"; not on record: {', '.join(missing)}" if missing else ""))
    cheaper = cheaper_choices(rows, case_spec, case, mfactor, mwhy, factor) if total > LONG_S else []
    if cheaper:
        message += "; cheaper choices: " + "; ".join(f"{c['what']} ~{_minutes(c['estimate_s'])} min" for c in cheaper)
    choices = []
    if case_spec is not None:
        try:
            from . import ladder

            certify_row = next(({k: r.get(k) for k in ("estimate_s", "range_s", "basis")} for r in rows
                                if r["stage"] == "certify_full" and r.get("estimate_s") is not None), None)
            choices = ladder.plan_choices(case, case_spec.spec(), ladder.measured(workdir), certify_row)
        except Exception as ex:  # noqa: BLE001 - the plan stands without them
            notes.append(f"stage choices: {type(ex).__name__}: {ex}")
    return {"schema": "fluidcraft-plan/1", "level": int(level), "case": case, "choices": choices,
            "tier": {k: tier.get(k) for k in ("tier", "device", "backend", "device_layer")},
            "spec": str(spec_path) if spec_path else None, "compose": str(compose) if compose else None,
            "operator": operator, "stages": rows,
            "total": {"estimate_s": round(total, 1), "range_s": [round(lo, 1), round(hi, 1)]},
            "message": message, "notes": notes, "probe_factor": factor, "cheaper": cheaper}
