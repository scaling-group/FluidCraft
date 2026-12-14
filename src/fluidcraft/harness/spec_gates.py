"""The level-1 spec gates of ``fluidcraft gate``: ``spec.schema``, ``spec.layout``, ``env.declared``,
``run.health`` and ``run.reference``, for every ``case.toml`` a candidate adds or changes.

The gate pipeline runs candidate code only in a fresh interpreter rooted at the patched checkout
(``Context.python``); :func:`rows_for` is what runs there: it loads the case.toml, resolves its knobs against the
case's ``KNOBS``, checks the layout rules of the case (``LAYOUT`` beside ``KNOBS``, where the case has one) and,
with ``run``, certifies the quick run and hands back the certificate's health and reference checks. :func:`via`
is the judge side: it runs that code once per case.toml and returns the rows of one gate.
"""

from __future__ import annotations

import json

from . import certificate, knobs as knobs_mod
from .. import case_registry

HEALTH = ("ran", "finite", "errors", "observed", "device")
MARK = "SPEC-GATE-ROWS "


def layout_problems(module, case: str, values: dict) -> list[str]:
    """The case's own layout rules (``LAYOUT = {case: fn(values) -> [problem]}`` in its module), checked before
    anything is built."""
    table = getattr(module, "LAYOUT", None)
    fn = table.get(case) if isinstance(table, dict) else None
    if fn is None:
        return []
    try:
        return list(fn(values) or [])
    except Exception as ex:  # noqa: BLE001 - a rule that raises is a layout problem, not a crash of the gate
        return [f"layout rule raised {type(ex).__name__}: {ex}"]


def rows_for(path: str, run: bool = False) -> list[dict]:
    """Every spec-gate row for one case.toml (run inside the candidate's interpreter)."""
    import importlib

    from . import catalogue, certify, spec as spec_mod

    try:
        cs = spec_mod.load(path)
    except (OSError, spec_mod.SpecError) as ex:
        return [certificate.check("spec.schema", {"file": path, "problems": getattr(ex, "problems", [str(ex)])},
                                  "a case.toml that follows the schema", "fail", gate="spec.schema",
                                  note=str(ex))]
    module_name, case = cs.bench.split(".", 1)
    module = case_registry.module(module_name)
    declared = list(knobs_mod.declaration(module, case) or ())
    quick = True if cs.quick is None else cs.quick
    res = certify.resolve(declared, cs, quick, environ={})
    rows = [certificate.check("spec.schema", {"file": path, "knobs": len(declared), "problems": res.problems},
                              "every knob declared by the case, every value of its kind and choices",
                              "fail" if res.problems else "pass", gate="spec.schema",
                              threshold_source="fluidcraft.harness.knobs (the case's KNOBS)",
                              note="; ".join(res.problems) or None)]
    lay = layout_problems(module, case, res.values) if not res.problems else []
    rows.append(certificate.check("spec.layout", {"file": path, "problems": lay},
                                  "the case's layout rules (LAYOUT beside KNOBS)", "fail" if lay else "pass",
                                  gate="spec.layout",
                                  note="; ".join(lay) or (None if getattr(module, "LAYOUT", None) else
                                                          "the case declares no layout rules")))
    if run and not res.problems and not lay:
        entry = catalogue.find(cs.anchor)
        cert = certify.run_case(module.CASES[case], cs.bench, quick, entry, declared, case_spec=cs, environ={})
        for c in cert["checks"]:
            if c["name"] in HEALTH:
                rows.append(dict(c, name="run.health", note=f"{c['name']}: {c.get('note') or c['verdict']}"))
            elif c["gate"] == "run.reference":
                rows.append(dict(c, name="run.reference", note=f"{c['name']}: {c.get('note') or c['verdict']}"))
        rows.append(certificate.check("trust.distance", cert["trust"]["envelope"], "recorded only", "pass",
                                      gate="trust.distance", evidence="E1", counts=False,
                                      note=cert["trust"]["claim"]))
    return rows


def code(path: str, run: bool) -> str:
    """The code :func:`via` runs in the candidate's interpreter."""
    return ("import json, jax\njax.config.update('jax_enable_x64', True)\n"
            "from fluidcraft.harness import spec_gates\n"
            f"print({MARK!r} + json.dumps(spec_gates.rows_for({path!r}, run={run!r}), default=str))\n")


_CACHE: dict = {}


def via(ctx, name: str) -> list[dict]:
    """The rows of gate ``name`` for every case.toml the candidate touches (judge side; one run per file)."""
    key = id(ctx)
    if key not in _CACHE:
        rows = []
        for path in ctx.touched("cases/*/case.toml"):
            proc = ctx.python(code(str(ctx.root / path), run=True))
            line = next((x for x in proc.stdout.splitlines() if x.startswith(MARK)), None)
            if line is None:
                rows.append(certificate.check("spec.schema", {"file": path}, "the case.toml could be read", "fail",
                                              gate="spec.schema",
                                              note=(proc.stderr or proc.stdout or "no output")[-500:]))
                continue
            for r in json.loads(line[len(MARK):]):
                r["value"] = r["value"] if isinstance(r["value"], dict) else {"value": r["value"]}
                r["value"]["file"] = path
                rows.append(r)
        _CACHE[key] = rows
    return [r for r in _CACHE[key] if r["name"] == name]
