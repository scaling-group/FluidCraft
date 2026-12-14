"""Gates of the judge itself. The path check, the protected-tree hash and the static scan run as fixed steps of
:func:`fluidcraft.harness.gate_pipeline.run` before any gate; this module adds the private regression set.

``heldout.regression``: with ``fluidcraft gate --heldout <folder>``, every entry of ``<folder>/regression.json``
runs on the patched checkout and must reproduce its recorded values. The file is kept by the judge's owner and is
not part of the public tree; the certificate names each entry and its relative difference, never the recorded
value. Format::

    {"schema": "fluidcraft-heldout/1",
     "entries": [{"name": "...", "levels": [2, 3], "code": "<Python that prints one JSON object of numbers>",
                  "values": {"<key>": <number>, ...}, "rtol": 1e-9, "atol": 1e-12}]}
"""

from __future__ import annotations

import json
import math

from . import check, register


def _compare(got: dict, want: dict, rtol: float, atol: float) -> tuple[float, list[str]]:
    worst, bad = 0.0, []
    for key, ref in want.items():
        val = got.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            bad.append(f"{key}: not a finite number")
            continue
        diff = abs(val - ref)
        rel = diff / abs(ref) if ref else diff
        worst = max(worst, rel)
        if diff > atol + rtol * abs(ref):
            bad.append(key)
    return worst, bad


@register("heldout.regression", evidence="E3", owner="judge")
def regression(ctx):
    if ctx.heldout_dir is None:
        r = check("heldout.regression", None, None, "n/a", heldout=True, evidence="E3",
                  note="no private regression set given (--heldout)")
        r["applies"] = False
        return r
    doc = json.loads((ctx.heldout_dir / "regression.json").read_text(encoding="utf-8"))
    if doc.get("schema") != "fluidcraft-heldout/1":
        raise ValueError(f"unknown held-out schema {doc.get('schema')!r}")
    limit = ctx.threshold("heldout.regression")
    rows = []
    for e in doc["entries"]:
        if ctx.level not in e.get("levels", [1, 2, 3]):
            continue
        name = f"heldout.regression/{e['name']}"
        rtol, atol = e.get("rtol", limit["rtol"]), e.get("atol", limit["atol"])
        proc = ctx.python(e["code"])
        if proc.returncode != 0:
            tail = (proc.stderr or "").strip().splitlines()[-1:] or ["no output"]
            rows.append(check(name, f"exit {proc.returncode}: {tail[0][:200]}", {"rtol": rtol, "atol": atol},
                              "fail", evidence="E3", heldout=True))
            continue
        try:
            got = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            rows.append(check(name, "no JSON object on the last output line", {"rtol": rtol, "atol": atol}, "fail",
                              evidence="E3", heldout=True))
            continue
        worst, bad = _compare(got, e["values"], rtol, atol)
        rows.append(check(name, {"max_relative_difference": worst, "quantities": len(e["values"]),
                                 "outside": bad}, {"rtol": rtol, "atol": atol}, "fail" if bad else "pass",
                          evidence="E3", heldout=True))
    for r in rows:
        r["gate_name"] = "heldout.regression"
    return rows
