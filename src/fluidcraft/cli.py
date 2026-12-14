"""Command line entry point: ``fluidcraft [--convection <name>] [--core <name>] {list,score,info,advise,certify} ...``
(``fluidcraft`` is the same entry point under its earlier name).

``fluidcraft list`` prints every discovered case; ``fluidcraft score <case>`` runs one and prints its JSON
report. ``--convection <name>`` runs the whole invocation with that default convection scheme
(``fluidcraft.ref.ops.default_convection``); without it the default of the reference layer applies
(``"quick"``). Every report records the default that produced it in ``convection_default``.

``--core <name>`` picks the solver core (:mod:`fluidcraft.core`): ``projection`` (the default, every case as it
is) or another registered core. With another core, ``score``, ``info`` and ``certify`` take a case through its
catalogue entry's block for that core (refused when the entry has none) and ``list`` prints the cases that the
core runs.

The harness (``fluidcraft.harness``): ``fluidcraft info <case>`` prints a case's catalogue entry and docstring;
``fluidcraft advise "<description>"`` (or ``--spec spec.json``) names the nearest validated cases with a grid and a
cost quote; ``fluidcraft certify <case> [--quick]`` runs a case (or reads ``--report``) and prints a certificate
of checks.

Cases are discovered: every module of the case packages (:mod:`fluidcraft.case_registry`: ``fluidcraft.cases``, and in a
repository checkout run from its root folder ``tests.checks`` and ``tests.benchmarks``) may define a mapping
``CASES = {"run": run, ...}``, so adding a case never touches this file. Each case is registered as
``<module>.<name>`` (for example ``rigid3d_lockstep.V1``) and also under its bare name when no other module uses that name. A module name alone stands for its ``run``
entry (``fluidcraft score sphere_3d`` runs ``sphere_3d.run``), and a catalogue id for its catalogue entry's case.
Modules whose ``CASES`` is a list or a tuple (sub-run tables of studies such as ``left_heart_3d`` or ``multigpu_poisson3d``) are not
cases of this entry point; they are run as ``python -m <package>.<module>``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import jax


def _environment() -> dict:
    import jax.numpy as jnp

    return {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
        "x64": jnp.zeros(()).dtype.name == "float64",
        "python": platform.python_version(),
        "host": platform.node(),
    }


def discover_tables() -> dict:
    """``{module: CASES}`` for every case module (:mod:`fluidcraft.case_registry`) whose ``CASES`` is a mapping, in
    module-name order."""
    from . import case_registry

    tables = {}
    for package, name in case_registry.modules():
        module = importlib.import_module(f"{package}.{name}")
        cases = getattr(module, "CASES", None)
        if isinstance(cases, Mapping):
            tables[name] = cases
    return tables


def discover_cases() -> dict:
    """``{case id: run}``: every case as ``<module>.<name>``, and under its bare name when that name is unique."""
    tables = discover_tables()
    registry = {f"{mod}.{case}": run for mod, cases in tables.items() for case, run in cases.items()}
    for case, mods in ambiguous_names(tables, every=True).items():
        if len(mods) == 1 and case not in registry:
            registry[case] = tables[mods[0]][case]
    return registry


def ambiguous_names(tables: dict, every: bool = False) -> dict:
    """``{bare name: [modules]}`` for names defined in more than one module (every name with ``every``)."""
    owners = {}
    for mod, cases in tables.items():
        for case in cases:
            owners.setdefault(case, []).append(mod)
    return owners if every else {k: v for k, v in owners.items() if len(v) > 1}


def resolve(registry: dict, case: str, tables: dict | None = None) -> str:
    """The registry key for ``case``: a bare name or ``<module>.<name>`` (``<module>:<name>`` is accepted too), a
    module name alone (its ``run`` entry) or a catalogue id (its catalogue entry's bench case)."""
    key = case.replace(":", ".", 1) if ":" in case else case
    if key in registry:
        return key
    owners = ambiguous_names(tables or {}).get(case)
    if owners:
        raise KeyError(f"case {case} is defined in several modules; name one of: "
                       + ", ".join(f"{m}.{case}" for m in owners))
    if f"{key}.run" in registry:
        return f"{key}.run"
    from fluidcraft.harness import catalogue

    entry = catalogue.find(case)
    if entry is not None and entry.get("bench_case") and entry["bench_case"] != case:
        return resolve(registry, entry["bench_case"], tables)
    raise KeyError(f"unknown case {case}; 'fluidcraft list' prints the cases")


def _harness_case(case: str, tables: dict, registry: dict):
    """``(registry key or None, catalogue entry or None)`` for a case id, a bare name or a catalogue id."""
    from fluidcraft.harness import catalogue

    entry = catalogue.find(case)
    key = None
    try:
        key = resolve(registry, case, tables)
    except KeyError:
        if entry is None:
            raise
        if entry["bench_case"]:
            key = resolve(registry, entry["bench_case"], tables)
    if entry is None and key is not None:
        entry = catalogue.find(key) or catalogue.find(key.rsplit(".", 1)[-1])
    return key, entry


def _docstrings(run) -> dict:
    import inspect

    module = inspect.getmodule(run)
    return {"module": getattr(module, "__name__", None), "module_doc": inspect.getdoc(module),
            "function": getattr(run, "__name__", None), "function_doc": inspect.getdoc(run)}


def _declared(run):
    """The ``KNOBS`` declaration of a case function (``None`` when its module declares none for it)."""
    import inspect

    from fluidcraft.harness import knobs

    module = inspect.getmodule(run)
    table = getattr(module, "CASES", {}) or {}
    names = [n for n, f in table.items() if f is run] if isinstance(table, Mapping) else []
    for name in names:
        found = knobs.declaration(module, name)
        if found is not None:
            return found
    return None


def _load_spec(parser, path):
    from fluidcraft.harness import spec as spec_mod

    try:
        return spec_mod.load(path)
    except (OSError, spec_mod.SpecError) as ex:
        parser.error(f"--spec {path}: {ex}")


def _write(text: str, out) -> None:
    print(text)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


def _certify_v2(args, parser, key, entry, registry, core=None) -> int:
    """``certify`` with certificate version 2 (fluidcraft.harness.certify)."""
    from fluidcraft.harness import certificate, certify, report_checks
    from fluidcraft.ref import ops
    from fluidcraft.cases.common import convection_scheme

    case_spec = getattr(args, "case_spec", None)
    if args.report is not None:
        doc = json.loads(args.report.read_text(encoding="utf-8"))
        if certificate.is_certificate(doc):         # a stored certificate: read it under the rules of its version
            got = certificate.read(doc)
            _write(json.dumps({k: v for k, v in got.items() if k != "certificate"} | {"certificate": doc},
                              indent=1, default=str), args.out)
            return certificate.EXIT.get(got["verdict"], 1)
        if case_spec is not None:
            parser.error("--report certifies a stored report as it is; --spec cannot be combined with it")
        quick = bool(args.quick or doc.get("quick") or "quick_rule" in doc)
        declared = _declared(registry[key]) if key else None
        result = certify.from_report(doc, key or args.case, quick, entry, declared, source=str(args.report.name),
                                      core=core)
    elif key is None:
        old = report_checks.no_case(args.case, args.quick, entry)
        ran = certificate.check("ran", False, "the case returned a report", "n/a", gate="run.health",
                                note=old["checks"][0]["note"])
        result = certificate.assemble(level=0, subject={"bench": None, "catalogue_entry": entry["entry"]},
                                      anchor={"catalogue_id": entry["id"], "status": entry["status"]}, trust=None,
                                      provenance=certificate.provenance_here(), hardware=certificate.hardware_of(None),
                                      run={"mode": "quick" if args.quick else "full"}, checks=[ran], required=(),
                                      mode="quick" if args.quick else "full", case=args.case, unavailable=True,
                                      extra={"says": old["says"]})
    else:
        quick = bool(args.quick or (case_spec is not None and case_spec.quick))
        with ops.default_convection(convection_scheme.name(args.convection)):
            result = certify.run_case(registry[key], key, quick, entry, _declared(registry[key]),
                                       case_spec=case_spec, core=core, environment_fn=_environment,
                                       convection_set=args.convection is not None,
                                       report_out=getattr(args, "report_out", None))
    _write(json.dumps(result, indent=1, default=str), args.out)
    return certificate.EXIT[result["verdict"]]


def _spec_case(args, parser, tables, registry):
    """With ``--spec``: the case.toml, and the case argument checked against its bench case."""
    path = getattr(args, "spec", None)
    if path is None:
        if getattr(args, "case", None) is None:
            parser.error(f"{args.command} needs a case or --spec case.toml")
        return None
    case_spec = _load_spec(parser, path)
    if args.case is not None:
        try:
            mine = resolve(registry, args.case, tables)
        except KeyError:
            mine = None
        from fluidcraft.harness import catalogue

        entry = catalogue.find(args.case)
        if mine != resolve(registry, case_spec.bench, tables) and (entry is None or entry["id"] != case_spec.anchor):
            parser.error(f"{args.case} is not the case of {path} ({case_spec.anchor}, {case_spec.bench})")
    args.case = case_spec.anchor if args.command == "certify" else case_spec.bench
    if case_spec.core != "projection" and args.core in (None, "projection"):
        args.core = case_spec.core
    return case_spec


def _envelope(args, parser, tables, registry) -> int:
    """``fluidcraft envelope``: the knob values a run would use, its distance vector and envelope class."""
    from fluidcraft.harness import catalogue, certify
    from fluidcraft.cases.common import convection_scheme

    core = args.core or "projection"
    try:
        if core != "projection":
            key, entry = _core_case(args.case, core, tables, registry)
        else:
            key, entry = _harness_case(args.case, tables, registry)
    except KeyError as ex:
        parser.error(ex.args[0])
    if key is None:
        parser.error(f"{args.case} has no runnable case here")
    declared = list(_declared(registry[key]) or ())
    quick = bool(args.quick or (args.case_spec is not None and args.case_spec.quick))
    res = certify.resolve(declared, args.case_spec, quick)
    scheme = None if res.problems else certify.anchor_settings(entry, declared, res, quick,
                                                                 args.convection is not None, core)
    ops = certify._operators(declared, res.values, {"convection_default": scheme or convection_scheme.name(args.convection)})
    geometry = certify._geometry(res.extra.get("geometry"), key)
    variant = certify._variant(declared, res, core, ops, geometry, quick, key)
    trust = certify._trust(entry, declared, variant)
    from fluidcraft.harness import knobs

    out = {"case": key, "catalogue_id": entry["id"] if entry else None, "mode": "quick" if quick else "full",
           "spec": dict(knobs._plain(res.values), **res.anchor),
           "sources": dict(res.sources, **{n: "catalogue anchor" for n in res.anchor}), "problems": res.problems,
           "undeclared_env": knobs.undeclared_env(declared), "variant": variant, "trust": trust,
           "envelope_of_entry": (entry or {}).get("envelope") or (
               __import__("fluidcraft.harness.envelope", fromlist=["of_entry"]).of_entry(entry, declared)
               if entry else None)}
    print(json.dumps(out, indent=1, default=str))
    return 1 if res.problems else 0


def _core_case(case: str, core: str, tables: dict, registry: dict):
    """``(registry key, entry seen through core)`` for a catalogue id, a bench case or a core's own case."""
    from fluidcraft.harness import catalogue

    entry = catalogue.find_for_core(case, core)
    if entry is None:
        try:
            key = resolve(registry, case, tables)
        except KeyError:
            raise KeyError(f"unknown case {case}; 'fluidcraft --core {core} list' prints the cases of this core")
        entry = catalogue.find(key) or catalogue.find(key.rsplit(".", 1)[-1])
        if entry is None:
            raise KeyError(f"{case} is not in the catalogue, so no core is recorded for it; run it without --core")
    view = catalogue.with_core(entry, core)
    return resolve(registry, view["bench_case"], tables), view


def _with_core(args, parser, tables: dict, registry: dict) -> int:
    """``list``, ``score``, ``info`` and ``certify`` with a core other than the default (``advise`` is the same
    for every core)."""
    from fluidcraft.harness import catalogue

    core = args.core
    if args.convection is not None:
        parser.error(f"--convection chooses a scheme of the projection core; the {core} core has none")
    if args.command == "list":
        rows = [{"id": e["cores"][core]["bench_case"], "catalogue_id": e["id"], "core": core,
                 "status": e["cores"][core]["status"]}
                for e in catalogue.cases() if core in e.get("cores", {})]
        if args.json:
            print(json.dumps(rows, indent=1))
        else:
            for r in rows:
                print(f"{r['id']}  ({r['catalogue_id']}, {r['status']})")
        return 0
    try:
        key, entry = _core_case(args.case, core, tables, registry)
    except KeyError as ex:
        parser.error(ex.args[0])
    if args.command == "info":
        out = {"case": key, "core": core, "catalogue": entry, "docstrings": _docstrings(registry[key])}
        if args.json:
            print(json.dumps(out, indent=1))
        else:
            print(json.dumps(entry, indent=1))
            d = out["docstrings"]
            print(f"\n== {d['module']}.{d['function']} ==\n{d['module_doc'] or ''}\n\n{d['function_doc'] or ''}")
        return 0
    if args.command == "certify":
        return _certify_v2(args, parser, key, entry, registry, core=core)
    report = _score(args, parser, key, registry)
    report["convection_default"] = None             # the scheme of the projection core; not used here
    report["core"] = core
    report["environment"] = _environment()
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


def _score(args, parser, key: str, registry: dict) -> dict:
    """Run a case as ``fluidcraft score`` does: with ``--spec``, through its knobs (refused when the spec does not
    validate). A case that declares knobs gets their resolved values and sources in ``report["knobs"]``."""
    import sys as _sys

    from fluidcraft.harness import certify, knobs
    from fluidcraft.ref import ops
    from fluidcraft.cases.common import convection_scheme

    run = registry[key]
    declared = _declared(run)
    case_spec = getattr(args, "case_spec", None)
    quick = bool(args.quick or (case_spec is not None and case_spec.quick))
    res = certify.resolve(declared, case_spec, quick)
    if case_spec is not None:
        if res.problems:
            parser.error(f"--spec {args.spec}: " + "; ".join(res.problems))
        if res.extra and not certify.accepts_spec(run):
            parser.error(f"--spec {args.spec}: {key} takes no spec, so its [geometry] block cannot be used")
    if not key.split(".")[0].lower() in ("b22", "b18"):  # the cases with a restart (fluidcraft.restart)
        from fluidcraft import restart

        try:
            restart.refuse_unsupported(key)
        except RuntimeError as e:
            parser.error(str(e))
    undeclared = knobs.undeclared_env(declared or ())
    if undeclared:
        print(f"note: FLUIDCRAFT_* variables that {key} does not declare: {', '.join(undeclared)} "
              "(a certificate of this run would fail)", file=_sys.stderr)

    def go(q):
        if case_spec is not None:
            return certify.call(run, q, declared, res)
        return run(quick=q)

    with ops.default_convection(convection_scheme.name(args.convection)):
        if quick:      # quick runs only have to be stable (fluidcraft.cases.common.quick_run)
            from fluidcraft.cases.common import quick_run as quick_rule

            with quick_rule.watch() as states:
                report = go(True)
            report = quick_rule.verdict(report, states, key)
        else:
            report = go(False)
        convection_scheme.stamp(report)
    report["knobs"] = certify.knobs_block(declared or (), res, key, quick)
    return report


def main(argv=None) -> int:
    jax.config.update("jax_enable_x64", True)

    raw = sys.argv[1:] if argv is None else list(argv)
    if raw[:1] == ["operator"]:     # its own parser, so that 'fluidcraft operator --help' reaches it
        from fluidcraft.harness.operators import gates as operator

        return operator.main(raw[1:])
    if raw[:1] == ["session"]:      # the same: their own parsers take every option
        from fluidcraft.agent import run_page

        return run_page.main(raw[1:])
    if raw[:1] == ["call"]:
        from fluidcraft.agent import call as call_mod

        return call_mod.main(raw[1:])

    from fluidcraft import core as core_registry
    from fluidcraft.cases.common import convection_scheme

    parser = argparse.ArgumentParser(prog="fluidcraft", description="fluidcraft: verification cases and the agent "
                                                                    "harness (list, score, info, advise, certify, "
                                                                    "envelope, case, cost, gate, geometry, compose, "
                                                                    "operator)")
    parser.add_argument("--core", choices=core_registry.NAMES, default=None,
                        help="solver core (default projection); another core runs a case's variant for that core "
                             "where its catalogue entry has one")
    parser.add_argument("--convection", choices=convection_scheme.NAMES, default=None,
                        help="default convection scheme of this invocation (without it: the default of the "
                             "reference layer, quick); 'central' reproduces results recorded before QUICK became "
                             "the default")
    sub = parser.add_subparsers(dest="command", required=True)
    lister = sub.add_parser("list", help="print every case as <module>.<name>")
    lister.add_argument("--json", action="store_true", help="print a JSON list of {id, module, name, bare}")
    score = sub.add_parser("score", help="run one case and print a JSON report")
    score.add_argument("case", nargs="?", help="a case id from 'list': <module>.<name>, or the bare name when it is "
                                               "unique (optional with --spec)")
    score.add_argument("--spec", type=Path, help="a case.toml: the anchor case run with the knob values it sets")
    score.add_argument("--impl", default="ref", choices=["ref"], help="implementation to score")
    score.add_argument("--quick", action="store_true",
                       help="smaller grids, for smoke tests: passes when the run is stable (fluidcraft.cases.common.quick_run)")
    score.add_argument("--out", type=Path, help="also write the report to this file")
    info = sub.add_parser("info", help="print a case's catalogue entry and its docstring")
    info.add_argument("case", help="a catalogue id (for example schaefer-turek-3d-1z) or a case id from 'list'")
    info.add_argument("--json", action="store_true", help="print JSON")
    adv = sub.add_parser("advise", help="nearest validated cases, grid and cost for a problem")
    adv.add_argument("description", nargs="*", help="a short description, for example '3D cylinder Re 300 shedding'")
    adv.add_argument("--spec", type=Path, help="a JSON spec {geometry, dim, Re, body, heat, steady, target_error, "
                                                "cells, steps}")
    adv.add_argument("--top", type=int, default=3)
    adv.add_argument("--json", action="store_true", help="print JSON")
    cert = sub.add_parser("certify", help="run a case (or read a report) and print a certificate of checks")
    cert.add_argument("case", nargs="?", help="a catalogue id or a case id from 'list' (optional with --spec)")
    cert.add_argument("--spec", type=Path, help="a case.toml: certify the anchor case with the knob values it sets")
    cert.add_argument("--quick", action="store_true", help="the case's quick mode (coarse and short)")
    cert.add_argument("--report", type=Path, help="certify this stored report instead of running the case (a stored "
                                                  "certificate of version 1 or 2 is read and checked instead)")
    cert.add_argument("--out", type=Path, help="also write the certificate to this file")
    cert.add_argument("--report-out", type=Path, help="also write the case's report (the results the certificate "
                                                      "checks) to this file")
    env_p = sub.add_parser("envelope", help="distance of a case or a case.toml from its catalogue entry's envelope "
                                            "(nothing runs)")
    env_p.add_argument("case", nargs="?", help="a catalogue id or a case id (optional with --spec)")
    env_p.add_argument("--spec", type=Path, help="a case.toml")
    env_p.add_argument("--quick", action="store_true", help="the knob values of the quick mode")
    case_p = sub.add_parser("case", help="write a new case.toml for a catalogue case ('case new <anchor> <file>')")
    case_sub = case_p.add_subparsers(dest="case_command", required=True)
    cnew = case_sub.add_parser("new", help="a case.toml with every knob of the anchor's case commented at its default")
    cnew.add_argument("anchor", help="a catalogue id")
    cnew.add_argument("file", type=Path, help="the case.toml to write (refused when it exists)")
    lk = sub.add_parser("look", help="the first look: the case's coarsest grid for a short time, with frames and a "
                                      "film (seconds to minutes; not a certificate)")
    lk.add_argument("target", help="a catalogue id or a case.toml")
    lk.add_argument("--root", type=Path, default=Path("."))
    from fluidcraft.harness.ladder import add_output_flags

    add_output_flags(lk)
    rf = sub.add_parser("refine", help="one stage of the ladder: a finer grid (or the first look's own, continued) "
                                        "started from a saved state, for a short time")
    rf.add_argument("target", help="a catalogue id or a case.toml")
    rf.add_argument("--resolution", type=int, required=True, help="cells per length of the grid")
    rf.add_argument("--duration", type=float, required=True)
    rf.add_argument("--from", dest="init_from", type=Path, required=True)
    rf.add_argument("--stage", choices=("extend", "refine", "long"), default=None)
    add_output_flags(rf)
    rf.add_argument("--root", type=Path, default=Path("."))
    op = sub.add_parser("design", help="the experiment's resolution: its validation case, the recommended grid with "
                                        "the accuracy to expect and the time here, and the other grids")
    op.add_argument("target", help="a catalogue id or a case.toml")
    op.add_argument("--workdir", type=Path, default=None, help="the job folder whose runs give the times")
    op.add_argument("--json", action="store_true")
    op.add_argument("--root", type=Path, default=Path("."))
    pv = sub.add_parser("preview", help="the setup of a case before anything is computed: box, body, boundaries, "
                                         "grids, memory and time (seconds, on the CPU)")
    pv.add_argument("target", help="a catalogue id, a case.toml or a compose.toml")
    pv.add_argument("--out", type=Path, default=Path("preview"))
    pv.add_argument("--root", type=Path, default=Path("."))
    sess = sub.add_parser("session", help="the job runner and the run page with its buttons; `call` goes through it",
                          add_help=False)
    sess.add_argument("rest", nargs=argparse.REMAINDER)
    call_p = sub.add_parser("call", help="call one agent tool by name (design, run_design, preview, session_events, ...)",
                            add_help=False)
    call_p.add_argument("rest", nargs=argparse.REMAINDER)
    runs_p = sub.add_parser("runs", help="the run page of a job folder (runs serve)")
    runs_p.add_argument("runs_command", choices=["serve"])
    runs_p.add_argument("--port", type=int, default=8765)
    runs_p.add_argument("--workdir", type=Path, default=None)
    runs_p.add_argument("--root", type=Path, default=Path("."))
    from fluidcraft.harness.gate_pipeline import SCOPES

    plan_p = sub.add_parser("plan", help="the stages a change of a level needs and the expected time of each "
                                         "(nothing runs unless --probe)")
    plan_p.add_argument("--scope", choices=SCOPES, default=None,
                        help="default: from what the change brings (--operator: operator, --compose: compose, "
                             "--spec: spec, none: catalogue)")
    plan_p.add_argument("--spec", type=Path, help="a case.toml (levels 0 and 1)")
    plan_p.add_argument("--compose", type=Path, help="a compose.toml (level 2)")
    plan_p.add_argument("--operator", help="the operator change's name (level 3)")
    plan_p.add_argument("--history", type=Path, help="a folder holding stage_history.jsonl (the session's job "
                                                     "folder) to prefer the runs measured there")
    plan_p.add_argument("--probe", action="store_true", help="run the case's quick mode here first and rescale the "
                                                             "cost model by its nanoseconds per cell-step")
    plan_p.add_argument("--gpus", type=int, help="GPUs the full suite is sharded over (level 3; default: every GPU "
                                                 "this process sees)")
    plan_p.add_argument("--json", action="store_true", help="the plan as JSON (default: the message and a table)")
    cost_p = sub.add_parser("cost", help="cost quotes from the recorded H200 runs; 'calibrate' times this machine")
    cost_sub = cost_p.add_subparsers(dest="cost_command", required=True)
    cal = cost_sub.add_parser("calibrate", help="time the reference layer's periodic step here (measured here)")
    cal.add_argument("--cells-per-side", type=int, default=128)
    cal.add_argument("--dim", type=int, choices=(2, 3), default=3)
    cal.add_argument("--steps", type=int, default=20)
    cal.add_argument("--file", type=Path, default=None, help="where to keep it (default ~/.fluidcraft/calibration.json)")
    cq = cost_sub.add_parser("quote", help="quick, finest-grid and three-grid prices for a catalogue case")
    cq.add_argument("case", help="a catalogue id")
    for flag, kind in (("--cells", float), ("--cells-per-length", float), ("--T", float), ("--Re", float),
                       ("--steps", float), ("--ratio", float), ("--cfl", float)):
        cq.add_argument(flag, type=kind, default=None)
    cq.add_argument("--json", action="store_true")

    from fluidcraft.harness import gate_pipeline

    gate_pipeline.add_parser(sub)

    from fluidcraft.geometry import cli as geometry_cli

    geometry_cli.add_parser(sub)

    from fluidcraft.harness.compose import cli as compose_cli

    compose_cli.add_parser(sub)

    oper = sub.add_parser("operator", add_help=False, help="level 3: slots, frozen criteria and the gate pipeline "
                                                           "of a new operator option ('fluidcraft operator --help')")
    oper.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    if args.command == "operator":
        from fluidcraft.harness.operators import gates as operator

        return operator.main(args.rest)

    if args.command == "compose":
        return compose_cli.main(args)

    if args.command == "geometry":
        return geometry_cli.run(args)

    if args.command == "gate":
        return gate_pipeline.main(args)

    if args.command == "look":
        from fluidcraft.harness import look as look_mod

        from fluidcraft.harness.ladder import output_flags

        return look_mod.main([str(args.target), "--root", str(args.root)] + output_flags(vars(args)))
    if args.command == "refine":
        from fluidcraft.harness import ladder as ladder_mod

        return ladder_mod.main([str(args.target), "--resolution", str(args.resolution), "--duration", str(args.duration), "--from",
                                str(args.init_from), "--root", str(args.root)]
                               + (["--stage", args.stage] if args.stage else []) + ladder_mod.output_flags(vars(args)))
    if args.command == "design":
        from fluidcraft.harness import ladder as ladder_mod
        from fluidcraft.harness import menu as menu_mod
        from fluidcraft.harness.look import _target

        bench, spec = _target(str(args.target), args.root.resolve())
        m = menu_mod.design(bench, spec, ladder_mod.measured(args.workdir))
        if args.json:
            print(json.dumps(m, indent=1, default=str))
        else:
            print(menu_mod.words(m))
        return 0 if m else 1
    if args.command == "preview":
        from fluidcraft.harness import preview as preview_mod

        return preview_mod.main([str(args.target), "--out", str(args.out), "--root", str(args.root)])
    if args.command == "runs":
        from fluidcraft.agent import run_page

        return run_page.main(["--port", str(args.port), "--root", str(args.root)] +
                            (["--workdir", str(args.workdir)] if args.workdir else []))
    if args.command == "plan":
        from fluidcraft.harness import plan as plan_mod

        report = None
        if args.probe and args.spec is not None:
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "probe.json"
                subprocess.run([sys.executable, "-m", "fluidcraft.cli", "score", "--quick", "--spec",
                                str(args.spec), "--out", str(out)], capture_output=True, text=True)
                if out.exists():
                    report = json.loads(out.read_text(encoding="utf-8"))
        if args.scope is None:
            args.scope = ("operator" if args.operator else "compose" if args.compose else "spec" if args.spec
                          else "catalogue")
        result = plan_mod.plan(SCOPES.index(args.scope), spec_path=args.spec, compose=args.compose, operator=args.operator,
                               workdir=args.history, probe_report=report, gpus=args.gpus)
        if args.json:
            print(json.dumps(result, indent=1, default=str))
        else:
            print(result["message"])
            for r in result["stages"]:
                rng = r.get("range_s")
                print(f"  {r['title']:<46} " + (f"{r['estimate_s'] / 60:7.1f} min  ({rng[0] / 60:.1f}-{rng[1] / 60:.1f})"
                                                if r.get("estimate_s") is not None else "      -") + f"  {r['basis']}")
            for n in result["notes"]:
                print(f"  note: {n}")
        return 0

    if args.command == "cost":
        from fluidcraft.harness import catalogue, cost

        if args.cost_command == "calibrate":
            result = cost.calibrate(args.cells_per_side, args.dim, args.steps)
            path = args.file or cost.CALIBRATION_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
            print(json.dumps(dict(result, file=str(path)), indent=1))
            return 0
        entry = catalogue.find(args.case)
        if entry is None:
            parser.error(f"{args.case} is not a catalogue id")
        q = {k: getattr(args, k) for k in ("cells", "cells_per_length", "T", "Re", "steps", "ratio", "cfl")
             if getattr(args, k) is not None}
        result = cost.quote(q, entry, cost.calibration_here())
        print(json.dumps(result, indent=1) if args.json else "\n".join(
            [f"{entry['id']}: {entry['title']}"] + [line.strip() for line in cost.render(result)]))
        return 0

    if args.command == "advise":
        from fluidcraft.harness import advise

        if args.spec is not None:
            query = json.loads(args.spec.read_text(encoding="utf-8"))
        elif args.description:
            query = " ".join(args.description)
        else:
            parser.error("advise needs a description or --spec")
        result = advise.advise(query, top=args.top)
        print(json.dumps(result, indent=1) if args.json else advise.render(result))
        return 0

    tables = discover_tables()  # after x64 is enabled
    registry = discover_cases()
    if args.command == "case":
        from fluidcraft.harness import spec as spec_mod

        try:
            key, _ = _harness_case(args.anchor, tables, registry)
            text = spec_mod.scaffold(args.anchor, _declared(registry[key]) if key else None)
        except (KeyError, spec_mod.SpecError) as ex:
            parser.error(str(ex))
        if args.file.exists():
            parser.error(f"{args.file} exists")
        args.file.parent.mkdir(parents=True, exist_ok=True)
        args.file.write_text(text, encoding="utf-8")
        print(text)
        return 0
    if args.command in ("score", "certify", "envelope"):
        args.case_spec = _spec_case(args, parser, tables, registry)
    if args.command == "envelope":
        return _envelope(args, parser, tables, registry)

    if args.core not in (None, "projection"):
        return _with_core(args, parser, tables, registry)

    if args.command == "list":
        rows = []
        dup = ambiguous_names(tables)
        for mod, cases in tables.items():
            for case in cases:
                rows.append({"id": f"{mod}.{case}", "module": mod, "name": case, "bare": case not in dup})
        if args.json:
            print(json.dumps(rows, indent=1))
        else:
            for r in rows:
                print(r["id"] if not r["bare"] else f"{r['id']}  ({r['name']})")
        return 0

    if args.command in ("info", "certify"):
        try:
            key, entry = _harness_case(args.case, tables, registry)
        except KeyError as ex:
            parser.error(ex.args[0])
        if args.command == "info":
            out = {"case": key, "catalogue": entry,
                   "docstrings": _docstrings(registry[key]) if key else None,
                   "note": None if entry else "not in the catalogue of validated cases"}
            declared = _declared(registry[key]) if key else None
            if declared:
                from fluidcraft.harness import knobs

                out["knobs"] = knobs.describe(declared)
            if args.json:
                print(json.dumps(out, indent=1))
            else:
                print(json.dumps(entry, indent=1) if entry else "(not in the catalogue of validated cases)")
                if key:
                    d = out["docstrings"]
                    print(f"\n== {d['module']}.{d['function']} ==\n{d['module_doc'] or ''}\n\n{d['function_doc'] or ''}")
                    if declared:
                        print("\n== knobs (case.toml [knobs]; fluidcraft.harness.knobs) ==")
                        for k in out["knobs"]:
                            print("  " + json.dumps(k))
                else:
                    print(f"\nrun: {entry['entry']}")
            return 0
        return _certify_v2(args, parser, key, entry, registry)

    try:
        key = resolve(registry, args.case, tables)
    except KeyError as ex:
        parser.error(ex.args[0])
    report = _score(args, parser, key, registry)
    report["environment"] = _environment()
    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
