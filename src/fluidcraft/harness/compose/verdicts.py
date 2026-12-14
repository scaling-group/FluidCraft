"""The L2 gates as check rows: verdicts from the raw evidence of :mod:`fluidcraft.harness.compose.evidence` and the
judge-side table (``fluidcraft/harness/gates/compose.json``). No candidate code runs here.

Gates: ``compose.manifest``, ``compose.recipe``, ``compose.lockstep``, ``compose.repeat``, ``compose.invariants``,
``compose.isolation``, ``regress.affected``. Each returns one row (``registry.check``); a gate without the evidence
it needs is ``n/a``, and a required gate that is ``n/a`` makes the whole verdict ``incomplete``.
"""

from __future__ import annotations

import fnmatch

from . import manifest as mf
from .gate_registry import check

SRC = "fluidcraft/harness/gates/compose.json"


def _na(name, why, evidence="E1"):
    return check(name, None, None, "n/a", gate="L2", evidence=evidence, note=why)


def _na_device(name, ev, evidence):
    """n/a for a stage only the CUDA layer can run: on a machine without it (tier C) the row says so and where it
    runs; otherwise the device error as before."""
    from .. import tier

    if ev.get("no_device_layer") and tier.reference_only_here():
        return tier.device_only_na(_na(name, tier.NO_DEVICE, evidence))
    return _na(name, ev.get("device_error") or "no lockstep run", evidence)


def gate_manifest(ev: dict, tab: dict) -> dict:
    m = ev.get("manifest")
    if m is None:
        return _na("compose.manifest", ev.get("manifest_error") or "no manifest", "E1")
    probs = m["problems"]
    return check("compose.manifest", {"problems": probs, "modules": m["modules"], "invariants": m["invariants"]},
                 "no problem: known classes, points allowed and required, couplings with their points",
                 "pass" if not probs else "fail", gate="L2", evidence="E1", threshold_source=SRC + " modules")


def gate_recipe(ev: dict, tab: dict) -> dict:
    r = ev.get("recipe_check")
    if r is None:
        if ev.get("no_device_layer"):
            return _na_device("compose.recipe", ev, "E2")
        return _na("compose.recipe", ev.get("device_error") or "no device recipe (CUDA layer not available)", "E2")
    return check("compose.recipe", {"problems": r["problems"], "observed": r["observed"], "lines": r["lines"]},
                 "the recipe's points of every module equal the declared ones; no undeclared module; step order",
                 "pass" if not r["problems"] else "fail", gate="L2", evidence="E2", threshold_source=SRC + " points")


def lockstep_rule(ev: dict, tab: dict) -> str | None:
    """The named lock-step rule of the composition's module classes (``lockstep_rule`` in the class table), if
    any declares one; ``None``: the per-field limits."""
    classes = tab.get("modules", {})
    names = {classes.get(c, {}).get("lockstep_rule") for c in ((ev.get("manifest") or {}).get("modules") or {})}
    names.discard(None)
    return sorted(names)[0] if names else None


def _flip_rule(ls: dict, rule: dict) -> tuple[list, dict]:
    """The swimmer rule (``lockstep.rules.flip``), three parts.

    * Single steps: from the same start state (several seeds), every field differs by at most ``round_off`` with
      equal CG iterations; a step above it (the twins' own stage states can differ in the last bits inside the
      step) passes only when the reference started one unit in the last place away moves at least as far from
      itself in that step, within ``factor``.
    * The run: every field below ``round_off`` for at least ``min_steps`` steps before the first step in which one
      reaches it, the CG iterations equal before that step, every field below ``bound`` in every step.
    * The reference's own sensitivity: when the run leaves round-off, the reference started one unit in the last
      place away (both directions) leaves it too, and the run's largest difference is at most ``factor`` times the
      reference's largest difference from itself: the twins differ by no more than the reference differs from
      itself under a round-off change of its input."""
    rows, r = ls["rows"], rule
    worst = [max((v for v in row["rel"].values() if v is not None), default=0.0) for row in rows]
    first = next((k for k, v in enumerate(worst) if not v < r["round_off"]), len(rows))
    fails = []
    singles = list(ls.get("single_steps") or [])
    single_worst = [max(row["rel"].values(), default=0.0) for row in singles]
    if len(singles) < int(r.get("single_seeds", 0)):
        fails.append(f"{len(singles)} single steps, the rule needs {r.get('single_seeds')}")
    single_self = []
    for row, v in zip(singles, single_worst):
        if v <= r["round_off"]:
            if row["iters"] != row["ref_iters"]:
                fails.append(f"CG iterations differ in the single step of seed {row['seed']}")
            continue
        own = max((max((x for x in rr.values() if x is not None), default=0.0)
                   for d in row.get("self") or [] for rr in d["rows"]), default=0.0)
        single_self.append({"seed": row["seed"], "rel": v, "reference_self": own})
        if not own >= r["round_off"]:
            fails.append(f"the single step of seed {row['seed']} differs by {v} but the reference stays within {own} "
                         f"of itself")
        elif not v <= r["factor"] * own:
            fails.append(f"the single step of seed {row['seed']} differs by {v}, above {r['factor']} times the "
                         f"reference's own {own}")
    if first < len(rows) and first < r["min_steps"]:
        fails.append(f"a field reaches {r['round_off']} at step {first + 1}, before step {r['min_steps'] + 1}")
    if not all(row["iters"] == row["ref_iters"] for row in rows[:first]):
        fails.append("CG iterations differ before the first step above round-off")
    top = max(worst, default=0.0)
    if not top < r["bound"]:
        fails.append(f"largest difference {top} not below {r['bound']}")
    selves = ls.get("self_sensitivity")
    self_top = None
    if selves is None:
        fails.append("no self-sensitivity run of the reference")
    else:
        self_top = max((max((v for v in row.values() if v is not None), default=0.0) for d in selves for row in d["rows"]),
                       default=0.0)
        if first < len(rows):
            if not self_top >= r["round_off"]:
                fails.append(f"the run leaves round-off ({top}) but the reference stays within {self_top} of itself")
            elif not top <= r["factor"] * self_top:
                fails.append(f"largest difference {top} above {r['factor']} times the reference's own {self_top}")
    value = {"rule": "flip", "single_steps_max": max(single_worst, default=None), "single_steps": len(singles),
             "single_steps_above_round_off": single_self,
             "steps_at_round_off": first, "first_step_above_round_off": first + 1 if first < len(rows) else None,
             "max_rel": dict(ls["max_rel"]), "reference_self_max": self_top,
             "iterations_equal_before": all(row["iters"] == row["ref_iters"] for row in rows[:first])}
    return fails, value


def gate_lockstep(ev: dict, tab: dict) -> dict:
    ls = ev.get("lockstep")
    if ls is None:
        return _na_device("compose.lockstep", ev, "E2")
    lim = tab["lockstep"]
    named = lockstep_rule(ev, tab)
    fails, value = [], {}
    if named is not None:
        rule = lim["rules"][named]
        fails, value = _flip_rule(ls, rule)
    else:
        for name, kind in ls["kinds"].items():
            worst = ls["max_rel"].get(name)
            cap = lim["fields"][kind]["max_rel"]
            value[name] = worst
            if worst is None or not worst <= cap:
                fails.append(f"{name} ({kind}): {worst} > {cap}")
    missing = [n for r in ls["rows"] for n, v in r["rel"].items() if v is None]
    if missing:
        fails.append(f"fields the device does not give: {sorted(set(missing))}")
    if named is None and lim["iterations"] == "equal" and not ls["iterations_equal"]:
        fails.append("CG iterations differ")
    if ls["steps"] < lim["steps"]:
        fails.append(f"{ls['steps']} steps, the gate needs {lim['steps']}")
    if not ls["start"]["start_depends_on_seed"]:
        fails.append("the start state does not depend on the judge's seed")
    value.update({"iterations_equal": ls["iterations_equal"], "steps": ls["steps"], "seed": ls["start"]["seed"]})
    if named is not None:
        thr = {k: v for k, v in lim["rules"][named].items() if k != "source"}
        thr.update({"rule": named, "steps": lim["steps"]})
        src = SRC + f" lockstep.rules.{named}"
    else:
        thr = {k: v["max_rel"] for k, v in lim["fields"].items()}
        thr.update({"iterations": lim["iterations"], "steps": lim["steps"]})
        src = SRC + " lockstep"
    return check("compose.lockstep", value, thr, "fail" if fails else "pass", gate="L2", evidence="E2",
                 threshold_source=src, heldout=True, note="; ".join(fails) or None)


def gate_repeat(ev: dict, tab: dict) -> dict:
    ls = ev.get("lockstep")
    if ls is None:
        return _na_device("compose.repeat", ev, "E1")
    return check("compose.repeat", {"hash": ls["hash"], "again": ls["hash_again"]}, "bit for bit",
                 "pass" if ls["repeat_bitwise"] else "fail", gate="L2", evidence="E1")


def gate_invariants(ev: dict, tab: dict) -> dict:
    ls = ev.get("lockstep")
    m = ev.get("manifest")
    twin = "device"
    if ls is None and m is not None and ev.get("no_device_layer"):
        if ev.get("reference_error"):
            return check("compose.invariants", None, None, "fail", gate="L2", evidence="E3",
                         note=f"the reference twin did not run: {ev['reference_error']}")
        ls, twin = ev.get("reference_run"), "reference"          # tier C: the reference twin's own fields
    if ls is None or m is None:
        return _na("compose.invariants", ev.get("device_error") or "no lockstep run", "E3")
    value, fails, notes = {}, [], []
    for name in m["invariants"]:
        cap = tab["invariants"][name]["max"]
        vals = [r["invariants"].get(name, {}) for r in ls["rows"]]
        errs = [v["error"] for v in vals if "error" in v]
        nas = [v["na"] for v in vals if v.get("value") is None and "na" in v]
        nums = [v["value"] for v in vals if v.get("value") is not None]
        if errs:
            fails.append(f"{name}: {errs[0]}")
            value[name] = None
        elif nas and not nums:
            notes.append(f"{name} n/a: {nas[0]}")
            value[name] = "n/a"
        else:
            worst = max(nums)
            value[name] = worst
            if not worst <= cap:
                fails.append(f"{name}: {worst} > {cap}")
    applied = [k for k, v in value.items() if v not in (None, "n/a")]
    if not fails and not applied:
        return check("compose.invariants", value, {k: tab["invariants"][k]["max"] for k in m["invariants"]}, "n/a",
                     gate="L2", evidence="E3", threshold_source=SRC + " invariants", note="; ".join(notes))
    if twin == "reference":
        notes.append("on the reference twin's fields (no CUDA device layer on this machine)")
    return check("compose.invariants", value, {k: tab["invariants"][k]["max"] for k in m["invariants"]},
                 "fail" if fails else "pass", gate="L2", evidence="E3", threshold_source=SRC + " invariants",
                 note="; ".join(fails + notes) or None)


def gate_isolation(ev: dict, tab: dict) -> dict:
    """No existing path changed: the protected trees (the CUDA layer, the reference layer, the device classes,
    the harness, the tests) and no existing bench module modified, so every composition that does not use the new
    module runs byte-identical code (added files only). ``ev["files"]``: ``[(path, change)]`` against the judge
    commit, ``change`` "A" (added), "M", "D" or "R"."""
    files = ev.get("files")
    if files is None:
        return _na("compose.isolation", "no list of changed files (give the judge commit)", "E3")
    bad = []
    for path, change in files:
        if any(path.startswith(p) for p in tab["protected"]):
            bad.append(f"{change} {path} (protected)")
        elif fnmatch.fnmatch(path, "src/fluidcraft/cases/*/*.py") and change != "A":
            bad.append(f"{change} {path} (an existing bench module)")
    return check("compose.isolation", {"changed": [f"{c} {p}" for p, c in files], "offending": bad},
                 "added files only outside the protected paths", "fail" if bad else "pass", gate="L2", evidence="E3",
                 threshold_source=SRC + " protected")


def affected(comp_dict: dict, tab: dict) -> dict:
    """The catalogue entries and tests a composition affects: those of its step and of every module."""
    cat, tests = [], []
    step = tab["steps"].get(comp_dict["step"], {})
    cat += step.get("catalogue", [])
    tests += step.get("tests", [])
    for m in comp_dict["modules"]:
        info = tab["modules"].get(m["cls"], {})
        cat += info.get("catalogue", [])
        tests += info.get("tests", [])
    return {"catalogue": list(dict.fromkeys(cat)), "tests": list(dict.fromkeys(tests))}


def gate_regress(ev: dict, tab: dict) -> dict:
    plan = ev.get("affected")
    reg = ev.get("regress")
    if plan is None:
        return _na("regress.affected", "no composition", "E3")
    if reg is None:
        return check("regress.affected", {"plan": plan}, "every affected test passes, every runnable affected "
                     "catalogue entry certifies", "n/a", gate="L2", evidence="E3", note="not run (--regress)")
    from .. import tier

    deferred, fails = [], []
    have_here = None
    for r in reg:
        st = r["status"]
        if st == "pass" or st.startswith("not runnable"):
            continue
        if st == "deferred: memory":
            # honoured only when this process confirms it by the builders' own rule: its own estimate of the
            # case (the capacity model) above 0.9 x the total memory of the largest GPU of this machine (never the
            # free memory, which moves)
            if have_here is None:
                have_here = tier.gpu_memory_gb()
            case = r["what"].removeprefix("catalogue ")
            mine = tier.case_needs_gb(case)
            claimed = r.get("needs_gb")
            if mine is not None and have_here is not None and mine > tier.FIT_FRACTION * have_here:
                deferred.append({"case": case, "needs_gb": round(mine, 1), "total_gb": round(have_here, 1),
                                 "claimed_needs_gb": claimed})
                continue
            why = ("this build has no capacity model to check it" if mine is None else
                   "no GPU seen here" if have_here is None else
                   f"the estimate here is {mine:.1f} GB, within 0.9 x this GPU's {have_here:.1f} GB")
            fails.append(f"{r['what']}: a memory refusal the judge does not confirm ({why})")
            continue
        fails.append(f"{r['what']}: {st}")
    notes = fails + [f"{d['case']} " + tier.MEMORY_DEFERRED.format(needs=d["needs_gb"], have=d["total_gb"])
                     for d in deferred]
    row = check("regress.affected", {"plan": plan, "runs": reg},
                "every affected test passes; every affected catalogue entry with a quick mode certifies pass",
                "fail" if fails else "pass", gate="L2", evidence="E3", note="; ".join(notes) or None)
    if deferred and not fails:
        row["memory_deferred"] = deferred
    return row


GATES = [("compose.manifest", gate_manifest), ("compose.recipe", gate_recipe), ("compose.lockstep", gate_lockstep),
         ("compose.repeat", gate_repeat), ("compose.invariants", gate_invariants),
         ("compose.isolation", gate_isolation), ("regress.affected", gate_regress)]


def rows(ev: dict, tab: dict | None = None, only: list | None = None) -> list:
    tab = tab or mf.table()
    out = []
    for name, fn in GATES:
        if only is not None and name not in only:
            continue
        try:
            out.append(fn(ev, tab))
        except Exception as ex:  # a gate that raises is a failed check
            out.append(check(name, None, None, "fail", gate="L2", note=f"{type(ex).__name__}: {ex}"))
    return out


def verdict(checks: list, required: list) -> str:
    """fail, incomplete, pass, or (on a machine without the CUDA layer, when only the device stages are missing)
    ``pass (reference layer)``."""
    from .. import tier

    checks = tier.honoured(checks)
    by = {c["name"]: c for c in checks}
    if any(c["verdict"] == "fail" for c in checks):
        return "fail"
    missing = [r for r in required if by.get(r, {}).get("verdict", "n/a") == "n/a"]
    if missing and all(r in by and tier.is_device_only(by[r]) for r in missing):
        return tier.REFERENCE_PASS
    if missing:
        return "incomplete"
    deferred = [d for c in checks if c["verdict"] == "pass" for d in c.get("memory_deferred") or []]
    return tier.deferred_verdict(len(deferred)) if deferred else "pass"
