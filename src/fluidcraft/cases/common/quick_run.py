"""The verdict of a quick run (``fluidcraft score <case> --quick``): it runs and stays finite.

Quick runs are coarse and short; the rule is that they only have to be stable. A case's own
checks are written for its full size, so in a quick run they are kept in the report under
``full_size_checks`` (with ``full_size_passed``) and the verdict is made of

* ``ran``: the case returned a report;
* ``final_states_finite``: every final state the case hands to :func:`fluidcraft.cases.common.field_snapshots.save` during the
  run has finite velocity (and pressure, if given); :func:`watch` records them, whether or not snapshots
  are written;
* the case's own checks whose names say they test finiteness, stability, determinism, exactness to
  round-off or conservation (``KEEP``): cheap checks that hold on any grid.

A case must observe finiteness one way or the other: through a recorded final state, through a kept
check named for finiteness or stability (``FINITE``), or through the result keys listed for it in
``FINITE_KEYS`` (every number stored under one of those keys anywhere in the report must be finite:
``results_finite``). A case that does none of these fails with ``finiteness_observed = False``, so that a
missing check shows instead of passing unseen. Variants listed in ``EXCLUDED`` are left out of
``results_finite`` with the reason written into the report (``quick_excluded``); they still run.
``FINITE_KEYS``, ``NO_STATE`` and ``EXCLUDED`` are keyed by the case id ``<module>.<entry>`` (the key
``fluidcraft score`` passes), since entry names such as ``run`` repeat across modules.
"""

from __future__ import annotations

import contextlib
import re

import numpy as np

KEEP = re.compile(r"finite|stable|bitwise|repeat|same_bits|identical|round_off|conserv|momentum|divergence")
FINITE = re.compile(r"finite|stable")

# Cases that neither save a final state in their quick run nor check finiteness themselves: the result
# keys whose values must all be finite (the errors, forces or drifts each case measures on its states).
FINITE_KEYS = {
    "taylor_green_abc.run": ("l2_u", "l2_p"),
    # the solver checks of tests/checks
    "taylor_couette_2d_wall_shift.wall_shift": ("l2_u", "torque"),
    "schaefer_turek_2d_wall_shift.wall_shift": ("c_d", "c_l"),
    "eel_2d_lockstep.run": ("max_abs",), "eel_2d_added_mass.run": ("jacobian", "mass"),
    "eel_2d_geometry_timing.run": ("mass", "correction"),
}
# Cases without a state of their own: nothing can become non-finite (the reason goes into the report).
NO_STATE: dict = {}

# Variants left out of the quick verdict, with the reason; they still run and stay in the report
# (``quick_excluded`` names them), so their failure stays visible.
EXCLUDED: dict = {}

_records: list | None = None


def finite_under(obj, keys, skip_variants=()) -> tuple[bool, int]:
    """``(all finite, count)`` over the numbers stored under ``keys`` anywhere in ``obj`` (lists included);
    a dict whose ``"variant"`` is one of ``skip_variants`` is passed over with everything in it."""
    found, ok = 0, True

    def numbers(x):
        if isinstance(x, (list, tuple)):
            for v in x:
                yield from numbers(v)
        elif isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool):
            yield float(x)

    def walk(x):
        nonlocal found, ok
        if isinstance(x, dict):
            if x.get("variant") in skip_variants:
                return
            for k, v in x.items():
                if k in keys:
                    for value in numbers(v):
                        found += 1
                        ok = ok and bool(np.isfinite(value))
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(obj)
    return ok, found


def record(case: str, name: str, u, p=None) -> None:
    """Called by :func:`fluidcraft.cases.common.field_snapshots.save`: note whether a final state is finite (inside :func:`watch`)."""
    if _records is None:
        return
    ok = all(bool(np.all(np.isfinite(np.asarray(c)))) for c in u)
    if p is not None:
        ok = ok and bool(np.all(np.isfinite(np.asarray(p))))
    _records.append({"case": case, "name": name, "finite": ok})


def watching() -> bool:
    return _records is not None


@contextlib.contextmanager
def watch():
    """Record the final states handed to ``field_snapshots.save`` while the block runs; yields the list of records."""
    global _records
    previous, _records = _records, []
    try:
        yield _records
    finally:
        _records = previous


def verdict(report: dict, states: list, case: str | None = None) -> dict:
    """The report of a quick run with the quick verdict; the case's own checks move to ``full_size_checks``."""
    own = dict(report.get("checks", {}))
    kept = {k: bool(v) for k, v in own.items() if KEEP.search(k)}
    checks = {"ran": True}
    if states:
        checks["final_states_finite"] = all(s["finite"] for s in states)
    checks.update(kept)
    name = case or report.get("case")
    keys = FINITE_KEYS.get(name, ())
    excluded = EXCLUDED.get(name, {})
    found = 0
    if keys:
        checks["results_finite"], found = finite_under(report, keys, tuple(excluded))
    observed = bool(states) or any(FINITE.search(k) for k in kept) or found > 0
    if name in NO_STATE:
        observed = True
    if not observed:
        checks["finiteness_observed"] = False
    out = dict(report)
    out["full_size_checks"] = own
    out["full_size_passed"] = report.get("passed")
    out["quick_rule"] = ("ran, final states finite, and the case's own checks of finiteness, stability, "
                         "determinism, round-off exactness and conservation (fluidcraft.cases.common.quick_run)")
    out["quick_states"] = states
    if excluded:
        out["quick_excluded"] = excluded
    if name in NO_STATE:
        out["quick_no_state"] = NO_STATE[name]
    out["checks"] = checks
    out["passed"] = all(checks.values())
    return out
