"""``fluidcraft gate [--scope <scope>] [--judge <rev>] [<candidate>]``: run a candidate change through the gates of its
harness level on a checkout of the judge commit (docs/harness.md, "gate"). Without ``--scope`` the level is the lowest
one whose allowed paths hold every path the change touches.

1. The judge commit (default ``main``) is checked out in a temporary worktree, and the rest of the command runs in
   a fresh interpreter whose ``fluidcraft`` is that checkout: the gate code, the tables and the thresholds are
   the judge's, whatever the candidate changed in the caller's tree.
2. The candidate (a commit or branch: its diff from the merge base with the judge; a patch file; or, with no
   argument, the working tree) becomes one patch. Every path it names is checked against the allowed paths of
   the level (``gates/levels.json``); a path out of bounds fails before anything is applied or run.
3. The patch is applied to the judge tree; the protected files must hash the same as the judge's; the static scan
   (:mod:`.scan`) must be clean. Only then is the checkout moved to the applied tree and the level's gates run
   (:mod:`.gates`), with thresholds read from the judge's tables only.
4. The certificate records ``judge_commit``, ``judge_tree_sha256`` (protected paths), ``gates_sha256``,
   ``candidate_diff_sha256``, ``files_touched``, the nonce of the held-out draws and every check.

Exit codes: 0 pass, 1 fail, 4 incomplete (a required gate is not built or could not be read), 2 a usage or git
error. The certificate is printed as one JSON object on standard output; progress goes to standard error.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from .hostid import host_id

# The scope names of the command line and the agent tools; the index is the internal harness level (0 to 3).
SCOPES = ("catalogue", "spec", "compose", "operator")

EXIT = {"pass": 0, "fail": 1, "incomplete": 4, "error": 2, "pass (reference layer)": 0}
SCHEMA = "fluidcraft-certificate/2"


def add_parser(sub) -> None:
    """The ``gate`` subcommand of the ``fluidcraft`` entry point."""
    p = sub.add_parser("gate", help="run a candidate change through the gates of a level on the judge commit")
    p.add_argument("candidate", nargs="?", default=None,
                   help="a commit, a branch or a patch file (default: the working tree, untracked files included)")
    p.add_argument("--scope", choices=SCOPES, default=None,
                   help="scope of the change (catalogue, spec, compose or operator; default: inferred from the paths "
                        "the change touches)")
    p.add_argument("--judge", default=None, help="judge commit or branch (default: main)")
    p.add_argument("--repo", type=Path, default=None, help="repository (default: the one of the current folder)")
    p.add_argument("--seed", type=int, default=None, help="nonce of the held-out draws (default: a fresh one)")
    p.add_argument("--heldout", type=Path, default=None, help="folder of a private fixed regression set")
    p.add_argument("--out", type=Path, default=None, help="also write the certificate to this file")
    p.add_argument("--keep", action="store_true", help="keep the temporary checkout (its path goes to stderr)")
    p.add_argument("--timeout", type=float, default=6 * 3600.0, help="seconds allowed per gate subprocess")
    p.add_argument("--suite-run", type=Path, default=None, help="level 3: the run directory of a full-suite run of "
                   "the same code (operator gate --run-suite), read by option.off")


def _say(msg: str) -> None:
    print(f"gate: {msg}", file=sys.stderr, flush=True)


def _terminated(signum, frame):
    raise SystemExit(128 + signum)


def main(args) -> int:
    """Outer step: check out the judge and hand over to :func:`judge_main` running from that checkout."""
    from . import git as J

    try:
        repo = J.toplevel(args.repo or Path.cwd())
        ref = args.judge or "main"
        judge_commit = J.commit_of(repo, ref)
    except J.GateError as ex:
        _say(f"error: {ex}")
        return EXIT["error"]
    cand = args.candidate
    if cand is not None and Path(cand).is_file():
        cand = str(Path(cand).resolve())
    for stale in J.prune_stale(repo):
        _say(f"removed the checkout of an interrupted run: {stale}")
    tmp = Path(tempfile.mkdtemp(prefix="fluidcraft-gate-"))
    J.mark_owner(tmp)
    work = tmp / "checkout"
    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _terminated)      # a terminated run still removes its checkout
    try:
        J.add_worktree(repo, work, judge_commit)
        entry = work / "src" / "fluidcraft" / "harness" / "gate_pipeline.py"
        if not entry.is_file():
            _say(f"error: the judge commit {judge_commit[:12]} has no gate pipeline")
            return EXIT["error"]
        level = None if args.scope is None else SCOPES.index(args.scope)
        params = {"level": level, "repo": str(repo), "judge_ref": ref, "judge": judge_commit,
                  "worktree": str(work), "candidate": cand, "nonce": args.seed,
                  "heldout": None if args.heldout is None else str(Path(args.heldout).resolve()),
                  "out": None if args.out is None else str(Path(args.out).resolve()), "timeout": args.timeout}
        if getattr(args, "suite_run", None) is not None:
            params["suite_run"] = str(Path(args.suite_run).resolve())
        (tmp / "params.json").write_text(json.dumps(params), encoding="utf-8")
        src = str(work / "src")
        boot = ("import sys\n"
                f"sys.path.insert(0, {src!r})\n"
                "from fluidcraft.harness import gate_pipeline as gate\n"
                f"assert gate.__file__.startswith({src!r}), gate.__file__\n"
                "sys.exit(gate.judge_main(sys.argv[1]))\n")
        _say(f"judge {ref} = {judge_commit[:12]}, checkout {work}")
        return subprocess.run([sys.executable, "-E", "-s", "-c", boot, str(tmp / "params.json")],
                              cwd=repo).returncode
    except J.GateError as ex:
        _say(f"error: {ex}")
        return EXIT["error"]
    finally:
        signal.signal(signal.SIGTERM, previous)
        if args.keep:
            _say(f"kept {work}")
        else:
            J.remove_worktree(repo, work)
            shutil.rmtree(tmp, ignore_errors=True)


# ---- the judge process ----------------------------------------------------------------------------------------

def judge_main(params_path: str) -> int:
    params = json.loads(Path(params_path).read_text(encoding="utf-8"))
    try:
        cert = run(**params)
    except Exception as ex:      # a git or setup failure: no verdict on the candidate
        _say(f"error: {type(ex).__name__}: {ex}")
        traceback.print_exc(file=sys.stderr)
        return EXIT["error"]
    text = json.dumps(cert, indent=1, default=str)
    print(text)
    if params.get("out"):
        Path(params["out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(params["out"]).write_text(text + "\n", encoding="utf-8")
    s = cert["summary"]
    _say(f"verdict {cert['verdict']}: {s['pass']} pass, {s['fail']} fail, {s['na']} n/a"
         + (f"; required and missing: {', '.join(s['required_missing'])}" if s["required_missing"] else ""))
    from .tier import is_pass

    return 0 if is_pass(cert["verdict"]) else EXIT.get(cert["verdict"], EXIT["error"])


def _row(name, value, threshold, verdict, ctx_tables, *, evidence="E1", note=None, heldout=False, level=None):
    from .gates import check

    spec = ctx_tables["gates"].get(name, {})
    lv = level if level is not None else min(spec.get("levels") or [0])
    return check(name, value, threshold, verdict, gate=f"L{lv}", evidence=evidence,
                 threshold_source=spec.get("threshold_source", spec.get("source")), heldout=heldout, note=note)


def infer_level(touched, judge_files, table) -> int:
    """The level of a change: the lowest level (0 to 3) whose allowed paths (``gates/levels.json``) hold every
    path in ``touched`` (``[(path, binary)]``); a path no level allows gives 3, where the path check then fails."""
    from . import allowed_paths as P

    for level in (0, 1, 2, 3):
        if all(P.check_change(path, "M" if path in judge_files else "A", level, table, binary=binary).ok
               for path, binary in touched):
            return level
    return 3


def run(level: int | None, repo: str, judge: str, worktree: str, candidate: str | None = None, nonce: int | None = None,
        heldout: str | None = None, judge_ref: str = "main", out: str | None = None, timeout: float = 3600.0,
        suite_run: str | None = None) -> dict:
    """Steps 2 to 4 (see the module docstring) on an existing checkout of ``judge`` at ``worktree``; returns the
    certificate."""
    from . import git as J
    from . import allowed_paths as P
    from . import scan as S
    from .gates import Context, FileChange, discover, load_tables, tables_sha256
    from .nonce import new_nonce

    t0 = time.time()
    repo, work = Path(repo), Path(worktree)
    tables = load_tables()
    table = tables["levels"]
    nonce = new_nonce() if nonce is None else int(nonce)
    cand = J.candidate(repo, judge, candidate)
    inferred = level is None
    if inferred:
        try:
            touched = J.patch_paths(repo, cand.patch)
        except J.GateError:
            touched = []
        level = infer_level(touched, {p for _, _, p in J.files_in(repo, judge)}, table)
        _say(f"level {level}: the lowest level whose allowed paths hold the {len(touched)} touched path(s)")
    judge_tree, n_protected = J.tree_sha256(repo, judge, table)
    prov = {"judge_ref": judge_ref, "judge_commit": judge, "judge_tree_sha256": judge_tree,
            "protected_files": n_protected, "gates_sha256": tables_sha256(tables),
            "levels_schema": f"{table.get('schema')} v{table.get('version')}",
            "candidate": {"kind": cand.kind, "ref": cand.ref, "base": cand.base},
            "candidate_diff_sha256": cand.sha256, "files_touched": [], "allowed_paths": None, "nonce": nonce,
            "level": level, "level_inferred": inferred,
            "draws": [], "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment_withheld": sorted(k for k in os.environ if k.startswith("FLUIDCRAFT_"))}
    rows: list[dict] = []
    level_gates = {n: g for n, g in tables["gates"].items() if any(lv <= level for lv in g.get("levels", []))}

    def finish(stage: str, files=()):
        return _assemble(level, cand, prov, rows, level_gates, files, stage, t0)

    # 2. paths named by the patch, before anything is applied
    try:
        named = J.patch_paths(repo, cand.patch)
    except J.GateError as ex:
        rows.append(_row("judge.paths", str(ex), "a readable patch", "fail", tables))
        prov["allowed_paths"] = f"level {level}: unreadable patch"
        return finish("paths")
    judge_files = {p for _, _, p in J.files_in(repo, judge)}
    bad = []
    for path, binary in named:
        v = P.check_change(path, "M" if path in judge_files else "A", level, table, binary=binary)
        if not v.ok:
            bad.append(f"{path}: {v.reason}")
    if bad:
        prov["files_touched"] = sorted({p for p, _ in named})
        prov["allowed_paths"] = f"level {level}: {len(bad)} out of bounds"
        rows.append(_row("judge.paths", sorted(set(bad)), f"allowed paths of level {level}", "fail", tables))
        return finish("paths")
    try:
        applied = J.apply_to_tree(repo, judge, cand.patch)
    except J.GateError as ex:
        rows.append(_row("judge.paths", str(ex), "the patch applies to the judge commit", "fail", tables))
        prov["files_touched"] = sorted({p for p, _ in named})
        return finish("apply")
    prov["applied_tree"] = applied
    binary_of = dict(named)
    changes = J.changes(repo, judge, applied)
    files, bad = [], []
    for c in changes:
        post = J.blob(repo, c.new_blob)
        pre = J.blob(repo, c.old_blob)
        v = P.check_change(c.path, c.status, level, table, old_mode=c.old_mode, new_mode=c.new_mode,
                           binary=binary_of.get(c.path, False) or (post is not None and b"\0" in post),
                           size=0 if post is None else len(post))
        if not v.ok:
            bad.append(f"{c.path}: {v.reason}")
            continue
        content = v.rule.get("check")
        if content:
            why = S.CONTENT_CHECKS[content](pre, post) if c.status == "M" else None
            if why:
                bad.append(f"{c.path}: {content}: {why}")
                continue
        files.append(FileChange(c.path, c.status, pre, post, c.old_mode, c.new_mode))
    prov["files_touched"] = sorted(c.path for c in changes)
    if bad:
        prov["allowed_paths"] = f"level {level}: {len(bad)} out of bounds"
        rows.append(_row("judge.paths", sorted(bad), f"allowed paths of level {level}", "fail", tables))
        return finish("paths", files)
    prov["allowed_paths"] = f"level {level}: ok"
    rows.append(_row("judge.paths", prov["files_touched"], f"allowed paths of level {level}", "pass", tables))

    # 3. protected tree unchanged, static scan
    protected_list = [p for _, _, p in J.files_in(repo, judge) if P.protected(p, table)]
    after, _ = J.tree_sha256(repo, applied, table, only=protected_list)
    rows.append(_row("judge.tree", after, judge_tree, "pass" if after == judge_tree else "fail", tables))
    env_bad = S.scan_env(files, J.env_names(repo, judge), _declared_env(repo, applied))
    rows.append(_row("scan.env", env_bad, "no undeclared FLUIDCRAFT_* name", "fail" if env_bad else "pass", tables))
    py_bad = []
    for f in files:
        rule = P.rule_for(f.path, f.change, level, table) or {}
        if f.path.endswith(".py") and rule.get("python"):
            py_bad += S.scan_python(f.path, f.pre, f.post, rule["python"])
    rows.append(_row("scan.python", py_bad, "no network, process, environment or judge access",
                     "fail" if py_bad else "pass", tables))
    if level >= 2:
        cu = [f for f in files if f.path.startswith("cuda/")]
        cu_bad = S.scan_cuda(cu)
        rows.append(_row("scan.cuda", cu_bad if cu else "no CUDA, C++ or CMake file in the candidate",
                         "no atomics, fast math, other architectures or calls into Python",
                         ("fail" if cu_bad else "pass") if cu else "n/a", tables))
        if not cu:
            rows[-1]["applies"] = rows[-1]["counts"] = False
    if level >= 3:
        pin_bad = S.scan_pinned(files, table.get("pinned", []))
        rows.append(_row("scan.defaults", pin_bad, "pinned definitions unchanged", "fail" if pin_bad else "pass",
                         tables))
    if any(r["verdict"] == "fail" for r in rows):
        return finish("scan", files)

    # 4. the level's gates on the applied tree
    J.checkout(work, J.commit_tree(repo, applied, judge))
    on_disk = J.disk_sha256(work, protected_list, freeze=True)   # protected files read-only while gates run
    ctx = Context(level=level, root=work, judge_commit=judge, files=files, tables=tables, nonce=nonce,
                  heldout_dir=None if heldout is None else Path(heldout), timeout=timeout, repo=repo,
                  candidate={"kind": cand.kind, "ref": cand.ref, "base": cand.base, "tip": cand.tip},
                  suite_run=suite_run)
    registry = discover()
    fixed = {"judge.paths", "judge.tree", "scan.env", "scan.python", "scan.cuda", "scan.defaults"}
    for name in sorted(level_gates, key=lambda n: (min(level_gates[n]["levels"]), n)):
        if name in fixed:
            continue
        spec = level_gates[name]
        when = spec.get("when")
        if when and not ctx.touched(when):
            r = _row(name, None, None, "n/a", tables,
                     note=f"does not apply: no candidate file matches {' or '.join(P.globs(when))}")
            r["applies"] = r["counts"] = False
            rows.append(r)
            continue
        gate = registry.get(name)
        if gate is None:
            rows.append(_row(name, None, spec.get("threshold"), "n/a", tables,
                             note=f"not registered in the judge (owner {spec.get('owner', '-')})"))
            continue
        _say(f"gate {name}")
        try:
            got = gate.fn(ctx)
            got = [got] if isinstance(got, dict) else list(got)
        except Exception as ex:
            got = [_row(name, f"{type(ex).__name__}: {ex}", spec.get("threshold"), "fail", tables,
                        evidence=gate.evidence, note="the gate raised")]
        for r in got:
            r.setdefault("gate", f"L{min(spec['levels'])}")
            if r.get("gate") in (None, "-"):
                r["gate"] = f"L{min(spec['levels'])}"
            r.setdefault("evidence", gate.evidence)
            if r.get("threshold_source") is None and r.get("source", "judge") == "judge":
                r["threshold_source"] = ctx.threshold_source(name)
            r.setdefault("gate_name", name)
            if r.get("applies") is False:        # "does not apply" is not a result: it decides nothing
                r["counts"] = False
            rows.append(r)
        if J.disk_sha256(work, protected_list) != on_disk:     # a child process wrote into a judge file
            rows.append(_row("judge.tree", f"protected files on disk changed while gate {name} ran", on_disk,
                             "fail", tables))
            break
    prov["draws"] = ctx.draws
    return finish("gates", files)


def _declared_env(repo, tree: str) -> set[str]:
    """Knob-declared environment names of an applied tree (read from git objects of ``src/fluidcraft``)."""
    from . import git as J
    from .scan import declared_env

    with tempfile.TemporaryDirectory(prefix="fluidcraft-gate-knobs-") as tmp:
        root = Path(tmp)
        for mode, sha, path in J.files_in(repo, tree):
            if path.startswith("src/fluidcraft/") and path.endswith(".py"):
                data = J.blob(repo, sha)
                if b"Knob" in data or b"PROCESS_ENV" in data:
                    dest = root / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
        return declared_env(root)


def _required(level_gates: dict, rows: list[dict], files) -> list[str]:
    """Names of the required gates (their ``when``, one glob or a list, matched) that have no row other than
    ``n/a``; a gate whose every row says it does not apply (``applies`` false) is not missing."""
    from .allowed_paths import match_any

    missing = []
    for name, spec in level_gates.items():
        if not spec.get("required"):
            continue
        when = spec.get("when")
        if when and not any(match_any(when, f.path) for f in files):
            continue
        mine = [r for r in rows if r.get("gate_name", r["name"]) == name or r["name"] == name]
        if mine and all(r.get("applies") is False for r in mine):
            continue
        if mine and all(r.get("device_only") and r["verdict"] == "n/a" for r in mine):
            continue                  # tier C: deferred to a machine with the CUDA layer (see _deferred)
        if not mine or all(r["verdict"] == "n/a" for r in mine):
            missing.append(name)
    return sorted(missing)


def _deferred(rows: list[dict]) -> list[str]:
    """The device-only checks that did not run on this machine (no CUDA layer, tier C)."""
    return sorted({r["name"] for r in rows if r.get("device_only") and r["verdict"] == "n/a"})


def _assemble(level, cand, prov, rows, level_gates, files, stage, t0) -> dict:
    from .tier import honoured

    rows = honoured(rows)       # device_only from a candidate's run counts only on a machine without a GPU
    counted = [r for r in rows if r.get("counts", True)]
    summary = {"pass": sum(r["verdict"] == "pass" for r in counted),
               "fail": sum(r["verdict"] == "fail" for r in counted),
               "na": sum(r["verdict"] == "n/a" for r in counted),
               "required_missing": [] if stage != "gates" else _required(level_gates, rows, files)}
    deferred = _deferred(rows) if stage == "gates" else []
    if summary["fail"]:
        verdict = "fail"
    elif stage != "gates" or summary["required_missing"]:
        verdict = "incomplete"
    else:
        from .tier import REFERENCE_PASS

        verdict = REFERENCE_PASS if deferred else "pass"
    heldout_failed = any(r.get("heldout") and r["verdict"] == "fail" for r in counted)
    public_failed = any(not r.get("heldout") and r["verdict"] == "fail" for r in counted)
    signoff = ["a held-out check failed while every public check passed: a person must look"] \
        if heldout_failed and not public_failed else []
    prov["signoff_needed"] = signoff
    subject = {"candidate": cand.ref, "kind": cand.kind, "files_touched": prov["files_touched"],
               "stopped_after": stage}
    says = {"pass": f"the candidate stays inside level {level} and passes every gate of the level on the judge "
                    f"commit",
            "fail": f"the candidate fails level {level} (stopped after: {stage})",
            "incomplete": f"no failure, but required gates of level {level} did not run: "
                          + ", ".join(summary["required_missing"]),
            "pass (reference layer)": f"the candidate stays inside level {level} and passes every gate of the "
                                      f"level that runs on the reference layer; the device stages did not run on "
                                      f"this machine (see device_lockstep)"}[verdict]
    from .tier import detect

    hardware = {"python": platform.python_version(), "platform": platform.platform(terse=True),
                "host_hash": host_id(), **{k: v for k, v in detect().items() if k != "why"}}
    run_block = {"mode": "gate", "level": level, "seconds": round(time.time() - t0, 3)}
    try:
        from . import certificate as c2  # the certificate v2 writer, where the judge has one
    except ImportError:
        c2 = None
    if c2 is not None and hasattr(c2, "assemble"):
        required = [n for n, s in level_gates.items() if s.get("required")]
        cert = c2.assemble(level=level, subject=subject, anchor=None, trust=None, provenance=prov,
                           hardware=hardware, run=run_block, checks=rows, required=summary["required_missing"]
                           if stage == "gates" else required, mode="gate", case=None, source="gate",
                           device_deferred=deferred,
                           regression_deferred=[d for r in rows if r.get("verdict") == "pass"
                                                for d in r.get("memory_deferred") or []])
        return cert
    body = {"certificate": SCHEMA, "level": level, "subject": subject, "anchor": None, "trust": None,
            "provenance": prov, "hardware": hardware, "run": run_block, "checks": rows, "summary": summary,
            "verdict": verdict, "signoff_needed": signoff, "says": says,
            **({"device_lockstep": {"run": False, "why": "no CUDA device layer on this machine",
                                    "not_run": deferred}} if verdict != "pass" and deferred else {}),
            "does_not_say": "not validated: a gate certificate states which checks a change passed on the judge "
                            "commit; validation is a catalogue entry with its sources and a person's sign-off"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode()
    return {"certificate": SCHEMA, "id": hashlib.sha256(canon).hexdigest(), **body}
