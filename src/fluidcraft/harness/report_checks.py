"""``fluidcraft certify <case> [--quick]``: run a case (or read its stored report) and return a certificate of
checks, each with its value, threshold and verdict (docs/harness.md, "certify").

Checks: ``ran``; ``finite`` (the quick rule of :mod:`fluidcraft.cases.common.quick_run`); ``case_checks`` (the case's own
checks); per catalogue entry ``metrics`` (conservation, divergence read from the report) and ``quick_reference``
(a number of the quick run against a reference that holds on the quick grid). A check that cannot be observed
in the report is ``n/a`` with the reason. The certificate says the run is healthy by these checks; validation
is the catalogue entry with its sources.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time

from . import catalogue

FINITE_KEYS = ("final_states_finite", "results_finite", "finiteness_observed")


def lookup(report, path: str) -> list:
    """Values at a dotted ``path`` (``a.b[-1]``, ``rows[*].x``); an empty list when absent."""
    cur = [report]
    for part in path.split("."):
        m = re.fullmatch(r"([A-Za-z0-9_\-]+)((?:\[(?:-?\d+|\*)\])*)", part)
        if not m:
            raise ValueError(f"bad path part {part!r}")
        nxt = []
        for c in cur:
            if isinstance(c, dict) and m.group(1) in c:
                nxt.append(c[m.group(1)])
        for idx in re.findall(r"\[(-?\d+|\*)\]", m.group(2)):
            stepped = []
            for c in nxt:
                if not isinstance(c, (list, tuple)):
                    continue
                if idx == "*":
                    stepped.extend(c)
                elif -len(c) <= int(idx) < len(c):
                    stepped.append(c[int(idx)])
            nxt = stepped
        cur = nxt
    return cur


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _check(name, value, threshold, verdict, note=None) -> dict:
    out = {"name": name, "value": value, "threshold": threshold, "verdict": verdict}
    if note:
        out["note"] = note
    return out


def checks_of(report: dict, entry: dict | None, quick: bool) -> list[dict]:
    """The checks of one report (``entry`` is its catalogue entry or ``None``)."""
    out = [_check("ran", True, "the case returned a report", "pass")]
    own = report.get("checks", {}) or {}
    # the quick rule's flags, and the case's own checks named for finiteness or stability (fluidcraft.cases.common.quick_run.FINITE)
    fin = {k: bool(v) for k, v in own.items() if k in FINITE_KEYS or re.search(r"finite|stable", k)}
    seen = {k: v for k, v in fin.items() if k != "finiteness_observed"}
    if seen:        # the quick rule saw a state, or the case checked finiteness itself
        out.append(_check("finite", {"source": "the case's checks and the quick rule", "flags": seen},
                          "every final state and listed result finite", "pass" if all(seen.values()) else "fail"))
    else:           # nothing seen (device cases keep no JAX state): decide from the report itself
        out.append(_finite_from_report(report))
    rest = {k: bool(v) for k, v in own.items() if k not in fin and k != "ran"}
    if rest:
        failed = sorted(k for k, v in rest.items() if not v)
        out.append(_check("case_checks", rest, "all true (the case's own thresholds)",
                          "fail" if failed else "pass", f"failed: {', '.join(failed)}" if failed else None))
    elif "passed" in report and not own:
        out.append(_check("case_checks", report["passed"], "the case's passed flag is true",
                          "pass" if report["passed"] else "fail"))
    bad = sorted({e for e in errors_in(report) if not MISSING_DEVICE.search(e)})
    if bad:         # a run of the case caught an error of its own and wrote it into the report
        out.append(_check("errors", bad[:5], "no error written in the report", "fail"))
    cert = (entry or {}).get("certify", {})
    for m in cert.get("metrics", []):
        out.append(_metric(report, m))
    refs = cert.get("quick_reference", [])
    if quick:
        for r in refs:
            vals = [v for v in lookup(report, r["path"]) if _number(v)]
            if not vals:
                out.append(_check("quick_reference:" + r["name"], None, [r["min"], r["max"]], "n/a",
                                  f"{r['path']} not in the report"))
                continue
            ok = all(math.isfinite(v) and r["min"] <= v <= r["max"] for v in vals)
            out.append(_check("quick_reference:" + r["name"], vals if len(vals) > 1 else vals[0],
                              [r["min"], r["max"]], "pass" if ok else "fail", r.get("reference")))
    if quick and not refs:
        out.append(_check("quick_reference", None, None, "n/a", "no quick-grid reference on record for this case"))
    if not any(c["verdict"] in ("pass", "fail") for c in out[1:]):
        # as fluidcraft.cases.common.quick_run's finiteness_observed: a certificate that read nothing must not pass unseen
        out.append(_check("observed", False, "at least one check readable in the report", "fail",
                          "the report holds no check, finiteness flag or catalogue metric that this certificate reads"))
    return out


# keys of a report that are not results of the run
NOT_RESULTS = ("environment", "quick_states", "full_size_checks", "checks", "traceback")


def numbers_in(report, skip_variants=(), path="") -> list[tuple[str, float]]:
    """Every number of the report with its path (booleans excluded; the keys of NOT_RESULTS and variants named in
    ``skip_variants`` left out)."""
    out = []
    if isinstance(report, dict):
        if report.get("variant") in skip_variants:
            return out
        for k, v in report.items():
            if k not in NOT_RESULTS:
                out.extend(numbers_in(v, skip_variants, f"{path}.{k}" if path else str(k)))
    elif isinstance(report, (list, tuple)):
        for i, v in enumerate(report):
            out.extend(numbers_in(v, skip_variants, f"{path}[{i}]"))
    elif _number(report):
        out.append((path, float(report)))
    return out


def finite_flags_in(report, path="") -> list[tuple[str, bool]]:
    """The report's own boolean fields named ``finite`` or ``*_finite`` (outside NOT_RESULTS)."""
    out = []
    if isinstance(report, dict):
        for k, v in report.items():
            if k in NOT_RESULTS:
                continue
            p = f"{path}.{k}" if path else str(k)
            if isinstance(v, bool) and re.fullmatch(r"(.*_)?finite", k):
                out.append((p, v))
            else:
                out.extend(finite_flags_in(v, p))
    elif isinstance(report, (list, tuple)):
        for i, v in enumerate(report):
            out.extend(finite_flags_in(v, f"{path}[{i}]"))
    return out


def _finite_from_report(report: dict) -> dict:
    """The finite check when no state was observed: every number of the report finite and every finite flag of the
    case true; with nothing numeric in the report the check fails."""
    from fluidcraft.cases.common import quick_run as quick_rule

    skip = tuple(quick_rule.EXCLUDED.get(str(report.get("case")), {}))
    nums = numbers_in(report, skip)
    flags = finite_flags_in(report)
    bad = [p for p, v in nums if not math.isfinite(v)] + [p for p, v in flags if not v]
    value = {"source": "the report's numbers and finite flags (no state observed)", "numbers": len(nums),
             "finite_flags": len(flags), "not_finite": bad[:10]}
    threshold = "every number of the report finite and every finite flag true"
    if not nums and not flags:
        return _check("finite", value, threshold, "fail", "nothing observed and nothing numeric in the report")
    return _check("finite", value, threshold, "fail" if bad else "pass",
                  f"not finite: {', '.join(bad[:10])}" if bad else None)


def _metric(report: dict, m: dict) -> dict:
    vals = [v for v in lookup(report, m["path"]) if _number(v)]
    if m.get("kind") == "relative_difference":
        other = [v for v in lookup(report, m["against"]) if _number(v)]
        if not vals or len(vals) != len(other):
            return _check(m["name"], None, m["max"], "n/a",
                          m.get("absent") or f"{m['path']} / {m['against']} not in the report")
        vals = [abs(a / b - 1.0) if b else math.inf for a, b in zip(vals, other)]
    if not vals:
        return _check(m["name"], None, m["max"], "n/a", m.get("absent") or f"{m['path']} not in the report")
    worst = max(abs(v) if math.isfinite(v) else math.inf for v in vals)
    return _check(m["name"], worst, m["max"], "pass" if worst <= m["max"] else "fail", m.get("why"))


def verdict_of(checks: list[dict]) -> str:
    return "fail" if any(c["verdict"] == "fail" for c in checks) else "pass"


SAYS = {"pass": "the run is healthy by these checks; validation is the catalogue entry with its sources",
        "fail": "the run failed at least one check (see checks)",
        "unavailable": "the case could not start here (the CUDA layer is built for sm_90 and tested on H200)"}


# The two messages the solver gives when its CUDA layer cannot start (fluidcraft.cuda.*.unavailable_reason): the
# extension module is not built, or there is no CUDA device. Nothing else counts: a CUDA runtime error (out of memory,
# illegal address, a failed launch) is a failure of the run.
MISSING_DEVICE = re.compile(r"\bCUDA extension _fluidcraft_\w+(?: with \w+)? is not built\b|\bno CUDA device\b")


def errors_in(report) -> list[str]:
    """Every string stored under an ``error`` key anywhere in the report."""
    out = []
    if isinstance(report, dict):
        for k, v in report.items():
            if k == "error" and isinstance(v, str):
                out.append(v)
            else:
                out.extend(errors_in(v))
    elif isinstance(report, (list, tuple)):
        for v in report:
            out.extend(errors_in(v))
    return out


def _nothing_observed(check: dict) -> bool:
    """A failed check that only says nothing was observed (no finiteness seen, no readable check)."""
    if check["name"] == "observed":
        return True
    return check["name"] == "finite" and check.get("note") == "nothing observed and nothing numeric in the report"


def certificate(report: dict, case: str, quick: bool, entry: dict | None, seconds=None) -> dict:
    checks = checks_of(report, entry, quick)
    verdict = verdict_of(checks)
    missing = sorted({e for e in errors_in(report) if MISSING_DEVICE.search(e)})
    if missing:     # the case caught the missing CUDA layer itself
        checks.insert(0, _check("device", False, "the solver path of the case can start here", "n/a",
                                "; ".join(missing) + " (the CUDA layer is built for sm_90 and tested on H200)"))
        # unavailable only when nothing was observed to fail: a failed check that saw a number wins
        if all(_nothing_observed(c) for c in checks if c["verdict"] == "fail"):
            verdict = "unavailable"
    text = json.dumps(report, sort_keys=True, default=str)
    own = {"convection": report["convection"]} if isinstance(report.get("convection"), str) else {}
    return {**own, "certificate": "fluidcraft-certificate/1", "case": case,
            "catalogue_id": entry["id"] if entry else None,
            "catalogue_status": entry["status"] if entry else None,
            "mode": "quick" if quick else "full", "source": "run", "checks": checks,
            "verdict": verdict, "convection_default": report.get("convection_default"),
            "environment": report.get("environment"), "seconds": seconds,
            "report_sha256": hashlib.sha256(text.encode()).hexdigest(), "says": SAYS[verdict]}


def unavailable(case: str, quick: bool, entry: dict | None, reason: str,
                says: str = SAYS["unavailable"]) -> dict:
    return {"certificate": "fluidcraft-certificate/1", "case": case,
            "catalogue_id": entry["id"] if entry else None, "mode": "quick" if quick else "full",
            "source": "run", "checks": [_check("ran", False, "the case returned a report", "n/a", reason)],
            "verdict": "unavailable", "report_sha256": None, "says": says}


def no_case(case: str, quick: bool, entry: dict) -> dict:
    """An entry whose case is run by its module's own command, not by this entry point."""
    return unavailable(case, quick, entry, f"no runnable case of this entry point; run it as: {entry['entry']}, then "
                       "certify its report with --report", says="no runnable case here; use --report")


def failed(case: str, quick: bool, entry: dict | None, ex: Exception) -> dict:
    return {"certificate": "fluidcraft-certificate/1", "case": case,
            "catalogue_id": entry["id"] if entry else None, "mode": "quick" if quick else "full", "source": "run",
            "checks": [_check("ran", False, "the case returned a report", "fail", f"{type(ex).__name__}: {ex}")],
            "verdict": "fail", "report_sha256": None, "says": "the case raised an error: " + SAYS["fail"]}


def run_case(run, key: str, quick: bool, entry: dict | None) -> dict:
    """Run ``run`` (a CASES function) as ``fluidcraft score`` does and certify its report."""
    from fluidcraft.cases.common import quick_run as quick_rule

    from fluidcraft.cases.common import convection_scheme

    start = time.perf_counter()
    try:
        if quick:
            with quick_rule.watch() as states:
                report = run(quick=True)
            report = quick_rule.verdict(report, states, key)
        else:
            report = run(quick=False)
    except Exception as ex:  # a crash of the case is a failed certificate, not a crash of the harness
        if MISSING_DEVICE.search(str(ex)):
            return unavailable(key, quick, entry, f"{type(ex).__name__}: {ex}")
        return failed(key, quick, entry, ex)
    convection_scheme.stamp(report)
    return certificate(report, key, quick, entry, seconds=time.perf_counter() - start)

