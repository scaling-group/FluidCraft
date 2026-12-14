"""``fluidcraft certify`` writing certificate version 2 (:mod:`.certificate`).

:func:`run_case` resolves the case's knobs (``case.toml`` through ``--spec``, the declared environment variables,
the defaults: :mod:`.knobs`), refuses to run when the spec does not validate or an undeclared ``FLUIDCRAFT_*``
variable is set, runs the case with the resolved values, and certifies the report; :func:`from_report` certifies
a stored report. The checks of version 1 (:mod:`.report_checks`) are kept and each gets its evidence level and the
source of its threshold; ``spec.schema``, ``env.declared`` and ``errors`` are always present.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import time
from pathlib import Path

from . import catalogue, certificate, envelope as envelope_mod, knobs as knobs_mod, report_checks

JUDGE_FLAGS = ("final_states_finite", "results_finite")
OPERATOR_KNOBS = ("conv", "convection")     # measured on the operators axis, not the knobs axis


def catalogue_sha256() -> str | None:
    return certificate.file_sha256(catalogue.PATH)


def _threshold_source(entry, kind: str) -> str | None:
    if entry is None:
        return None
    sha = catalogue_sha256()
    return f"catalogue.json#{entry['id']}.certify.{kind}" + (f"@{sha[:12]}" if sha else "")


def checks_v2(report: dict, entry: dict | None, quick: bool) -> list[dict]:
    """The version 1 checks of a report with evidence levels (and ``errors`` always present)."""
    out = []
    metric_names = {m["name"] for m in (entry or {}).get("certify", {}).get("metrics", [])}
    for c in report_checks.checks_of(report, entry, quick):
        name, note = c["name"], c.get("note")
        kw = {"note": note}
        if name in ("ran", "observed"):
            row = certificate.check(name, c["value"], c["threshold"], c["verdict"], gate="run.health", **kw)
        elif name == "finite":
            row = _finite(report, c)
        elif name == "case_checks":
            row = certificate.check(name, c["value"], c["threshold"], c["verdict"], evidence="E0", source="case",
                                    threshold_source="the case's own thresholds", **kw)
        elif name == "errors":
            row = certificate.check(name, c["value"], c["threshold"], c["verdict"], gate="run.health", **kw)
        elif name in metric_names:
            row = certificate.check(name, c["value"], c["threshold"], c["verdict"], gate="run.reference",
                                    evidence="E3", threshold_source=_threshold_source(entry, "metrics"), **kw)
        elif name.startswith("quick_reference"):
            row = certificate.check(name, c["value"], c["threshold"], c["verdict"], gate="run.reference",
                                    evidence="E3", threshold_source=_threshold_source(entry, "quick_reference"),
                                    **kw)
        else:
            row = certificate.check(name, c["value"], c["threshold"], c["verdict"], **kw)
        out.append(row)
    if not any(r["name"] == "errors" for r in out):
        out.append(certificate.check("errors", [], "no error written in the report", "pass", gate="run.health"))
    return out


def _finite(report: dict, c: dict) -> dict:
    """The finite check. When it rests only on flags the case wrote itself, the judge also reads every number
    of the report (the version 1 rule for device cases), and both must hold."""
    value, verdict, note = c["value"], c["verdict"], c.get("note")
    flags = (value or {}).get("flags") if isinstance(value, dict) else None
    if flags is not None and not any(k in JUDGE_FLAGS for k in flags):
        scan = report_checks._finite_from_report(report)
        value = dict(value, report_scan=scan["value"])
        if scan["verdict"] == "fail":
            verdict = "fail"
            note = "the case's own flags say finite, the judge's reading of the report does not: " + (
                scan.get("note") or "")
        else:
            value["source"] = "the case's finiteness flags and the judge's reading of every number of the report"
    return certificate.check("finite", value, c["threshold"], verdict, gate="run.health", note=note)


def required_for(entry: dict | None, quick: bool) -> tuple:
    req = list(certificate.REQUIRED)
    cert = (entry or {}).get("certify", {})
    for m in cert.get("metrics", []):
        if not (quick and m.get("absent")):
            req.append(m["name"])
    if quick:
        req += ["quick_reference:" + r["name"] for r in cert.get("quick_reference", [])]
    return tuple(req)


def _geometry(block: dict | None, case: str | None = None, strict: bool = False):
    """The geometry block as the certificate records it (``fluidcraft.geometry.describe`` where it exists). A
    block that does not read raises with ``strict``; otherwise the error is recorded in the block."""
    if not block:
        return None
    try:
        from ..geometry import describe       # the geometry reader
    except ImportError:
        describe = None
    if describe is not None:
        try:
            return describe(block, case=case)
        except (ValueError, FileNotFoundError) as ex:
            if strict:
                raise
            return {"program": block.get("program"), "error": f"{type(ex).__name__}: {ex}"}
    else:
        program = block.get("program")
        sha = certificate.file_sha256(program) if isinstance(program, str) and os.path.isfile(program) else None
        return {"program": program, "sha256": sha, "params": knobs_mod._plain(block.get("params", {})),
                "differentiable": block.get("differentiable", []), "note": "geometry gates not run here"}


def _hashed_extra(res) -> dict:
    """The reserved blocks and the anchor's settings: part of the variant's hash."""
    out = dict(res.extra)
    if res.anchor:
        out["anchor"] = dict(res.anchor)
    return out


def anchor_settings(entry: dict | None, declared, res, quick: bool, convection_set: bool,
                    core: str | None = None) -> str | None:
    """Run a catalogue case with the settings its validation recorded where the user set nothing else: the
    convection scheme (a ``conv`` knob, or the default scheme of the run) and the numerical knobs the catalogue
    records with one value. Each such value is recorded with the source "catalogue anchor". Returns the scheme to
    run under when the case has no scheme knob (``None``: the default)."""
    if entry is None or (core or catalogue.DEFAULT_CORE) != catalogue.DEFAULT_CORE:
        return None
    env = entry.get("envelope") or envelope_mod.of_entry(entry, declared)
    recorded = [s for s in env.get("operators", {}).get("convection") or [] if s in _scheme_names()]
    user_set = ("spec",)
    scheme = None
    knob_names = {k.name for k in declared}
    conv_knobs = [k for k in declared if k.name in OPERATOR_KNOBS]
    if recorded and not convection_set:
        for k in conv_knobs:
            if not res.sources.get(k.name, "").startswith(("spec", "env")) and res.values.get(k.name) not in recorded \
                    and (k.choices is None or recorded[0] in k.choices):
                res.values[k.name] = recorded[0]
                res.sources[k.name] = "catalogue anchor"
        if not conv_knobs:
            from ..ref import ops

            if ops.convection_name(None) not in recorded:
                scheme = recorded[0]
                res.anchor["convection"] = scheme
    for k in declared:
        if k.role != "numerics" or k.name in OPERATOR_KNOBS or k.recorded is None or len(k.recorded) != 1:
            continue
        if res.sources.get(k.name, "").startswith(user_set + ("env",)):
            continue
        if quick and k.quick is not knobs_mod._MISSING:
            continue                    # the case's own quick-mode value
        value = k.recorded[0]
        if value != res.values.get(k.name) and k.name in knob_names:
            res.values[k.name] = value
            res.sources[k.name] = "catalogue anchor"
    return scheme


def _scheme_names() -> tuple:
    try:
        from ..ref import ops
        return tuple(ops.CONVECTION)
    except ImportError:
        return ("central", "central_flux", "quick", "quick_limited", "upwind1")


def _operators(declared, values: dict, report: dict | None) -> dict:
    conv = None
    for name in ("conv", "convection"):
        if values.get(name):
            conv = values[name]
    if conv is None and report is not None:
        conv = report.get("convection") if isinstance(report.get("convection"), str) else \
            report.get("convection_default")
    return {"convection": conv}


def _at_quick_default(k, res, quick: bool) -> bool:
    """A knob a quick run left at the case's own quick-mode value (the anchor's quick mode, not a change)."""
    return (quick and k.quick is not knobs_mod._MISSING and res.sources.get(k.name) == "quick default")


def _variant(declared, res, core, operators, geometry, quick: bool = False, key: str | None = None) -> dict:
    ratio = body_length_ratio(geometry, key) if geometry else None
    regime, by_knob, scaled = knobs_mod.regime_at_length(declared, res.values, ratio)
    knobs = {k.name: knobs_mod._plain(res.values[k.name]) for k in declared
             if k.role in ("physics", "numerics") and k.regime is None and k.name not in OPERATOR_KNOBS
             and not _at_quick_default(k, res, quick)}
    ladder = [k for k in declared if k.role == "resolution"]
    out = {"regime": regime, "regime_by_knob": by_knob, "knobs": knobs,
           "core": core, "operators": operators,
           "resolution": knobs_mod._plain(ladder[0].resolution_of(res.values[ladder[0].name])) if ladder else None}
    if ladder and _at_quick_default(ladder[0], res, quick):
        out["quick_grid"] = True
    if geometry:
        out["geometry"] = geometry_change(geometry, key)
    if scaled:
        out["regime_from_length"] = scaled
    return out


def body_length_ratio(desc: dict | None, case: str | None) -> float | None:
    """The reference length (``LENGTH``) of a run's body over that of the case's own library program at the
    case's frame; ``None`` when either program declares no ``LENGTH`` or the block does not read."""
    if not desc or desc.get("error") or not case or "params" not in desc:
        return None
    try:
        from ..geometry import describe, load
        from ..geometry.case_geometry import find
    except ImportError:
        return None
    try:
        anchor = find(case)
        base = describe({"program": anchor.program}, case=case)
        ref_prog, prog = load(anchor.program), load(str(desc["program"]))
        if getattr(ref_prog.module, "LENGTH", None) is None or getattr(prog.module, "LENGTH", None) is None:
            return None
        ref, own = ref_prog.length(base["params"]), prog.length(desc["params"])
    except Exception:  # noqa: BLE001 - a length that cannot be read scales nothing
        return None
    if not ref or not math.isfinite(own / ref):
        return None
    return own / ref


def geometry_change(desc: dict, case: str | None) -> dict:
    """The geometry axis of a run with a ``[geometry]`` table. When its program is the anchor's own library shape
    (same program, same file hash: :mod:`fluidcraft.geometry.case_geometry`), the relative change of every parameter
    against the anchor's own values: numbers relative to the anchor's value, each coordinate of a point relative
    to the anchor's reference length (``LENGTH``); a changed choice counts as 100%. Otherwise the program is named
    as a different program."""
    different = {"different_program": desc.get("program")}
    if not desc or desc.get("error") or not desc.get("library") or not case:
        return different
    try:
        from ..geometry import describe, load
        from ..geometry.case_geometry import find
    except ImportError:
        return different
    try:
        anchor = find(case)
        base = describe({"program": anchor.program}, case=case)
        prog = load(anchor.program)
    except (KeyError, ValueError, FileNotFoundError):
        return different
    if Path(str(desc["program"])).stem != anchor.program or desc.get("sha256") != base.get("sha256"):
        return different
    ref = getattr(prog.module, "LENGTH", None)
    try:
        length = ref(base["params"]) if callable(ref) else base["params"].get(ref) if ref else None
    except Exception:  # noqa: BLE001 - no reference length: points are compared component by component
        length = None
    change = {}
    for name, value in desc.get("params", {}).items():
        old = base["params"].get(name)
        if isinstance(value, (list, tuple)) and isinstance(old, (list, tuple)) and len(value) == len(old):
            for i, (v, o) in enumerate(zip(value, old)):
                scale = abs(length) if length else (abs(o) or 1.0)
                change[f"{name}[{i}]"] = round((v - o) / scale, 12)
        elif isinstance(value, (int, float)) and isinstance(old, (int, float)) and not isinstance(value, bool):
            scale = abs(old) if old else (abs(length) if length else 1.0)
            change[name] = round((value - old) / scale, 12)
        elif value != old:
            change[name] = 1.0
    return {"program": anchor.program, "anchor_params": base["params"], "relative_change": change}


def _subject(key, core, declared, res, entry, case_spec, report, geometry) -> dict:
    vals = dict(knobs_mod._plain(res.values), **knobs_mod._plain(res.anchor))
    ladder = [k for k in declared if k.role == "resolution"]
    src = {"knobs": dict(res.sources, **{n: "catalogue anchor" for n in res.anchor}), "env": res.env_used, "env_ignored": res.env_ignored,
           "fluidcraft_env": certificate.fluidcraft_env()}
    if case_spec is not None:
        src["case_toml"] = case_spec.path
        src["case_toml_sha256"] = case_spec.sha256
    out = {"bench": key, "core": core, "knobs_declared": bool(declared), "spec": vals,
           "parameters": knobs_mod.parameters(declared, res.values),
           "spec_sha256": knobs_mod.parameters_sha256(key, declared, res.values, _hashed_extra(res)),
           "spec_source": src, "regime": knobs_mod.regime_of(declared, res.values), "geometry": geometry,
           "composition": {"core": core, "path": (entry or {}).get("solver_path"), "modules": []},
           "operators": _operators(declared, res.values, report),
           "resolution": {"knob": ladder[0].name, "value": vals[ladder[0].name],
                          "measure": knobs_mod._plain(ladder[0].resolution_of(res.values[ladder[0].name]))}
           if ladder else None}
    if not declared:
        out["note"] = "the case declares no knobs: its parameters are those of its code at this commit"
    return out


def _anchor(entry):
    if entry is None:
        return None
    return {"catalogue_id": entry["id"], "status": entry["status"], "catalogue_sha256": catalogue_sha256(),
            "note": "the status of the catalogue entry this run starts from, not of this run"}


def _trust(entry, declared, variant):
    if entry is None:
        return envelope_mod.trust(None, None, variant)
    if entry.get("core", catalogue.DEFAULT_CORE) != catalogue.DEFAULT_CORE or not entry.get("envelope"):
        env = envelope_mod.of_entry(entry, declared)      # a core's own records (the stored one is the default core's)
    else:
        env = entry["envelope"]
    return envelope_mod.trust(entry, env, variant)


def _level(case_spec, res) -> int:
    if case_spec is not None:
        return case_spec.level
    return 1 if any(s.startswith("env") or s == "spec" for s in res.sources.values()) else 0


def build(report: dict | None, key: str, quick: bool, entry: dict | None, declared, res, *, case_spec=None,
          core=None, seconds=None, source="run", environment=None, undeclared=(), pre_checks=None,
          env_unknown=False) -> dict:
    """A version 2 certificate of ``report`` (``None`` when the case did not run)."""
    declared = list(declared or ())
    core = core or catalogue.DEFAULT_CORE
    geometry = _geometry(res.extra.get("geometry"), key)
    checks = [certificate.check("spec.schema", {"knobs": len(declared), "problems": res.problems},
                                "every knob declared by the case, every value of its kind and choices",
                                "fail" if res.problems else "pass", gate="spec.schema",
                                threshold_source="fluidcraft.harness.knobs (the case's KNOBS)",
                                note="; ".join(res.problems) or None),
              certificate.check("env.declared", None if env_unknown else list(undeclared),
                                "no FLUIDCRAFT_* variable that the case's KNOBS or PROCESS_ENV do not declare",
                                "n/a" if env_unknown else ("fail" if undeclared else "pass"), gate="spec.schema",
                                threshold_source="fluidcraft.harness.knobs.PROCESS_ENV",
                                note="the report does not record the environment of its run" if env_unknown else
                                (("undeclared: " + ", ".join(undeclared)) if undeclared else None))]
    checks += pre_checks or []
    unavailable = False
    if report is not None:
        checks += checks_v2(report, entry, quick)
        missing = sorted({e for e in report_checks.errors_in(report) if report_checks.MISSING_DEVICE.search(e)})
        if missing:
            checks.insert(2, certificate.check("device", False, "the solver path of the case can start here", "n/a",
                                               gate="run.health", note="; ".join(missing)))
            fails = [c for c in checks if c["verdict"] == "fail"]
            unavailable = all(c["name"] == "observed" or (c["name"] == "finite" and "nothing" in (c.get("note") or ""))
                              for c in fails)
            if unavailable:
                checks = [c if c["verdict"] != "fail" else dict(c, verdict="n/a", counts=False) for c in checks]
    operators = _operators(declared, res.values, report)
    variant = _variant(declared, res, core, operators, geometry, quick, key)
    trust = _trust(entry, declared, variant)
    if quick:       # a quick run is coarse and short: its envelope class is recorded, it gives no coverage evidence
        trust["claim"] = "a quick run (a health check, no coverage evidence); " + trust["claim"]
    inside = trust["envelope"] == "inside" and report is not None and not quick
    checks.append(certificate.check(
        "envelope", trust["envelope"], "inside the anchor's recorded envelope (knobs, regime, operators, resolution)",
        "pass" if inside else "n/a", gate="trust.distance", evidence="E4", counts=inside,
        threshold_source=f"fluidcraft.harness.envelope (adjacent: {envelope_mod.ADJACENT_DECADES} decades, "
                         f"{envelope_mod.ADJACENT_GEOMETRY:.0%} geometry)",
        note=None if inside else ("a quick run gives no coverage evidence" if quick and trust["envelope"] == "inside"
                                  else "; ".join(trust.get("reasons") or []) or None)))
    text = json.dumps(report, sort_keys=True, default=str) if report is not None else None
    hw = certificate.hardware_of(environment or (report or {}).get("environment"), _device_kind())
    gpu = (hw.get("backend") == "gpu")
    run = {"mode": "quick" if quick else "full", "seconds": seconds,
           "gpu_hours": (seconds / 3600.0 if gpu and seconds else 0.0),
           "report_sha256": hashlib.sha256(text.encode()).hexdigest() if text is not None else None,
           "convection_default": (report or {}).get("convection_default")}
    return certificate.assemble(
        level=_level(case_spec, res), subject=_subject(key, core, declared, res, entry, case_spec, report, geometry),
        anchor=_anchor(entry), trust=trust, provenance=certificate.provenance_here(),
        hardware=hw, run=run, checks=checks, required=required_for(entry, quick), mode=run["mode"], case=key,
        source=source, unavailable=unavailable, extra={"core": core} if core != catalogue.DEFAULT_CORE else None)


def _device_kind() -> dict:
    """The device the reference layer runs on (``jax`` is imported only when it is already loaded)."""
    import sys

    jax = sys.modules.get("jax")
    if jax is None:
        return {}
    try:
        dev = jax.devices()[0]
        out = {"device_kind": getattr(dev, "device_kind", None)}
        cc = getattr(dev, "compute_capability", None)
        if cc:
            out["compute_capability"] = str(cc)
        from .tier import detect                    # the hardware tier (A, B or C) and whether the CUDA layer ran

        t = detect()
        out.update(tier=t["tier"], device_layer=t["device_layer"], kernels=t.get("kernels"))
        return out
    except Exception:  # noqa: BLE001 - no device information is not an error of the run
        return {}


def accepts_spec(run) -> bool:
    try:
        return "spec" in inspect.signature(run).parameters
    except (TypeError, ValueError):
        return False


def call(run, quick: bool, declared, res):
    """Run a case with its resolved values (``spec`` only for cases that take one)."""
    if accepts_spec(run) and (declared or res.extra):
        return run(quick=quick, spec=res.as_spec() if declared else dict(res.extra))
    return run(quick=quick)


def resolve(declared, case_spec, quick: bool, environ=None):
    declared = list(declared or ())
    spec = case_spec.spec() if case_spec is not None else None
    res = knobs_mod.resolve(declared, spec, quick, environ)
    if case_spec is not None and case_spec.knobs and not declared:
        res.problems.insert(0, f"{case_spec.bench} declares no KNOBS; it takes no knobs")
    return res


def run_case(run, key: str, quick: bool, entry: dict | None, declared=None, *, case_spec=None, core=None,
             environ=None, environment_fn=None, convection_set: bool = True, report_out=None) -> dict:
    """Resolve, check, run and certify (version 2). Nothing runs when the spec does not validate or an
    undeclared ``FLUIDCRAFT_*`` variable is set. ``report_out`` (a path) also keeps the case's report, the
    results the certificate checks (its ``run.report_sha256`` is the hash of that report)."""
    declared = list(declared or ())
    res = resolve(declared, case_spec, quick, environ)
    undeclared = knobs_mod.undeclared_env(declared, environ)
    if res.extra and not accepts_spec(run):
        res.problems.append(f"{key} takes no spec, so its [geometry] block cannot be used")
    if res.extra.get("geometry"):
        try:
            _geometry(res.extra["geometry"], key, strict=True)
        except (ValueError, FileNotFoundError) as ex:
            res.problems.append(f"[geometry]: {type(ex).__name__}: {ex}")
    scheme = None
    if not res.problems:
        scheme = anchor_settings(entry, declared, res, quick, convection_set, core)
    env = environment_fn() if environment_fn else None
    if res.problems or undeclared:
        ran = certificate.check("ran", False, "the case returned a report", "n/a", gate="run.health",
                                note="not run: the spec or the environment did not validate")
        return build(None, key, quick, entry, declared, res, case_spec=case_spec, core=core,
                     environment=env, undeclared=undeclared, pre_checks=[ran])
    import contextlib

    from fluidcraft.cases.common import convection_scheme as conv
    from fluidcraft.cases.common import quick_run as quick_rule
    from ..ref import ops

    scope = ops.default_convection(scheme) if scheme else contextlib.nullcontext()
    with scope:
        return _run_and_build(run, key, quick, entry, declared, res, case_spec, core, env, undeclared, conv,
                              quick_rule, report_out)


def _run_and_build(run, key, quick, entry, declared, res, case_spec, core, env, undeclared, conv, quick_rule,
                   report_out=None):
    start = time.perf_counter()
    try:
        if quick:
            with quick_rule.watch() as states:
                report = call(run, True, declared, res)
            report = quick_rule.verdict(report, states, key)
        else:
            report = call(run, False, declared, res)
    except Exception as ex:  # a crash of the case is a failed certificate, not a crash of the harness
        message = f"{type(ex).__name__}: {ex}"
        unavailable = bool(report_checks.MISSING_DEVICE.search(str(ex)))
        ran = certificate.check("ran", False, "the case returned a report", "n/a" if unavailable else "fail",
                                gate="run.health", note=message)
        cert = build(None, key, quick, entry, declared, res, case_spec=case_spec, core=core, environment=env,
                     undeclared=undeclared, pre_checks=[ran], seconds=time.perf_counter() - start)
        if unavailable:
            cert = certificate.assemble(**{k: cert[k] for k in ("level", "subject", "anchor", "trust", "provenance",
                                                                 "hardware", "run", "checks", "required", "mode",
                                                                 "case", "source")}, unavailable=True,
                                        extra={"core": cert["core"]} if "core" in cert else None)
        return cert
    seconds = time.perf_counter() - start
    conv.stamp(report)
    if report.get("environment") is None and env is not None:
        report["environment"] = env
    cert = build(report, key, quick, entry, declared, res, case_spec=case_spec, core=core, seconds=seconds,
                 environment=env, undeclared=undeclared)
    if report_out is not None:
        from pathlib import Path

        Path(report_out).parent.mkdir(parents=True, exist_ok=True)
        Path(report_out).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return cert


def from_report(report: dict, key: str, quick: bool, entry: dict | None, declared=None, *, source: str,
                core=None) -> dict:
    """Certify a stored report. Its knob values are the ones ``fluidcraft score`` wrote into ``report["knobs"]``;
    a report without them records no parameters (``spec.schema`` is then ``n/a`` and the certificate
    ``incomplete``)."""
    declared = list(declared or ())
    stored = report.get("knobs") if isinstance(report.get("knobs"), dict) else None
    quick = bool(quick or (stored or {}).get("quick"))
    pre = []
    if stored is None:
        res = knobs_mod.ResolvedKnobs({}, {}, [], {}, {}, {})
        cert = build(report, key, quick, entry, [], res, source=source, core=core, env_unknown=True)
        if not declared:
            return cert
        rows = [c for c in cert["checks"] if c["name"] != "spec.schema"]
        rows.insert(0, certificate.check("spec.schema", None, "the knob values the case ran with", "n/a",
                                         gate="spec.schema", note="the report does not record its knob values "
                                                                  "(written before certificate version 2)"))
        return certificate.assemble(**{k: cert[k] for k in ("level", "subject", "anchor", "trust", "provenance",
                                                             "hardware", "run", "required", "mode", "case",
                                                             "source")}, checks=rows,
                                    extra={"core": cert["core"]} if "core" in cert else None)
    spec = dict(stored.get("values") or {})
    env_only = {k.name: k for k in declared if k.env_only}
    kept = {n: spec.pop(n) for n in list(spec) if n in env_only}     # read from the environment at run time
    res = knobs_mod.resolve(declared, spec, quick, environ={})
    for n, v in kept.items():
        try:
            res.values[n] = knobs_mod.coerce(env_only[n], v)
        except ValueError as ex:
            res.problems.append(str(ex))
    res.sources = {k: "report" for k in res.values}
    env_at_run = (stored or {}).get("fluidcraft_env") or {}
    undeclared = knobs_mod.undeclared_env(declared, env_at_run)
    return build(report, key, quick, entry, declared, res, source=source, core=core, undeclared=undeclared,
                 pre_checks=pre)


def knobs_block(declared, res, key: str, quick: bool | None = None) -> dict:
    """What ``fluidcraft score`` writes into a report: the values, where each came from, their hash, the mode and
    the FLUIDCRAFT_* environment of the run (also for a case without knobs: then the values are empty)."""
    return {"values": knobs_mod._plain(res.values), "sources": res.sources, "quick": quick,
            "spec_sha256": knobs_mod.parameters_sha256(key, declared, res.values, res.extra),
            "fluidcraft_env": certificate.fluidcraft_env()}
