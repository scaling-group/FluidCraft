"""Level 3 of the harness: a new option of a core operator slot, judged by frozen criteria and a gate pipeline.

``fluidcraft operator <command>`` (docs/harness.md, "Level 3: core operators"):

* ``slots`` prints the slot table (:file:`operator_slots.json`): for each slot (convection, immerse, closure, corrector,
  precond) the reference-layer parameter, the registry of named options, the contract, the CUDA points and
  kernels, the tests and the catalogue entries it affects;
* ``init <name> --slot <slot> --option <option> [--draft]`` writes ``cases/<name>/criteria.json`` (from the slot's
  template) and ``cases/<name>/criteria.md``, and freezes them unless ``--draft``;
* ``freeze <name>`` hashes the two files into ``cases/<name>/criteria.lock.json`` and makes them read-only; the
  freeze is complete when the three files are committed alone, before the code of the option;
* ``refreeze <name> --reason <text> --signer <role>`` adds a signed revision to the lock after the criteria were
  changed: it chains the previous revision's hashes, records the reason, the signer's role (``owner`` or ``lead``)
  and the normative fields that changed, and commits the criteria folder alone. A change of a normative field
  (anything in criteria.json but its explanatory texts) needs the role ``owner``, the project owner;
* ``gate <name> [--stages ...] [--nonce N] [--suite-run DIR] [--regress-report CASE=FILE ...] [--out FILE]`` runs
  the gates in the order of ``operator_slots.json["pipeline"]`` and prints a gate report;
* ``merge <report> ... [--out FILE]`` joins partial reports of one commit and one criteria hash (CPU stages on one
  machine, CUDA stages on a GPU, the suite in its own job).

A gate report holds one row per check, in the row form of certificate v2 (name, gate, evidence, source, value,
threshold, threshold_source, verdict, heldout, counts, note). The verdict is ``fail`` when a check fails,
``incomplete`` when a required gate has no counted row that passed or failed (``n/a`` never stands in for
``pass``), else ``pass``. Thresholds come from the frozen criteria, bounded by the slot's floors in
:data:`FLOORS`; the held-out checks are drawn at run time from the nonce, which the report records.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import re
import secrets
import stat
import subprocess
import sys
import time
from pathlib import Path

from ..hostid import host_id

HERE = Path(__file__).resolve().parent.parent          # the harness folder: operator_slots.json, gates/, stage_timings.json
SLOTS_FILE = HERE / "operator_slots.json"
CRITERIA_SCHEMA = "fluidcraft-operator-criteria/1"
LOCK_SCHEMA = "fluidcraft-operator-lock/2"
LOCK_FILE = "criteria.lock.json"
# Roles that sign a revision of frozen criteria (never a person's name). Only the project owner signs a change of a
# normative field; the project lead may sign a revision whose normative fields are unchanged (wording only).
SIGNERS = ("owner", "lead")
NORMATIVE_SIGNER = "owner"
# Keys of criteria.json that explain rather than judge: their text is not normative. Every other field (orders,
# windows, tolerances, device paths, cases, run lines, baselines) is.
EXPLANATORY = frozenset({"description", "why", "what", "source", "baseline_source", "about", "note"})
REPORT_SCHEMA = "fluidcraft-operator-gate/1"
CRITERIA_FILES = ("criteria.json", "criteria.md")
NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
EXIT = {"pass": 0, "fail": 1, "incomplete": 2, "pass (reference layer)": 0}

# The judge's floors (gates/operators.json): criteria may be stricter, never looser. An order window may not reach below
# ``order_low``; a tolerance may not exceed its floor.
FLOORS = json.loads((HERE / "gates" / "operators.json").read_text(encoding="utf-8"))["floors"]


# ------------------------------------------------------------------------------------------- files

def load_slots() -> dict:
    return json.loads(SLOTS_FILE.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_root(start: Path | None = None) -> Path:
    """The repository root: the nearest folder upwards with ``pyproject.toml`` and ``src/fluidcraft``."""
    here = Path(start or os.getcwd()).resolve()
    for p in (here, *here.parents):
        if (p / "pyproject.toml").is_file() and (p / "src" / "fluidcraft").is_dir():
            return p
    return here


def case_dir(root: Path, name: str) -> Path:
    if not NAME.match(name):
        raise ValueError(f"operator name must match {NAME.pattern}, got {name!r}")
    return Path(root) / "cases" / name


def _git(root: Path, *args) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _git_bytes(root: Path, *args) -> bytes | None:
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def normative(obj):
    """``obj`` without its explanatory texts (keys in :data:`EXPLANATORY` or ending in ``_why``), recursively."""
    if isinstance(obj, dict):
        return {k: normative(v) for k, v in obj.items() if k not in EXPLANATORY and not k.endswith("_why")}
    if isinstance(obj, list):
        return [normative(v) for v in obj]
    return obj


def normative_diff(old, new, path: str = "") -> list[str]:
    """The paths (``order.operator.window``, ``regression.full[0].run``) of the normative fields that differ."""
    old, new = normative(old), normative(new)
    out = []

    def walk(a, b, at):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                walk(a.get(k, _MISSING), b.get(k, _MISSING), f"{at}.{k}" if at else k)
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{at}[{i}]")
        elif a != b:
            out.append(at or "(root)")

    walk(old, new, path)
    return out


_MISSING = object()


def revisions(lock: dict | None) -> list[dict]:
    """The revisions of a lock, the first freeze first. A lock written before revisions existed is one revision,
    its first freeze (``previous`` when it has one: a later unsigned re-freeze is not a revision)."""
    if not lock:
        return []
    if "revisions" in lock:
        return list(lock["revisions"])
    base = lock.get("previous") or lock
    return [{"revision": 0, "sha256": base["sha256"], "frozen_utc": base.get("frozen_utc"),
             "head_at_freeze": base.get("head_at_freeze"), "signer": None, "reason": "first freeze"}]


def _committed_with(root: Path, path: str, sha: str, head: str = "HEAD") -> str | None:
    """The newest commit reachable from ``head`` whose ``path`` has the SHA-256 ``sha``, or None."""
    for c in (_git(root, "log", "--format=%H", head, "--", path) or "").split():
        data = _git_bytes(root, "show", f"{c}:{path}")
        if data is not None and hashlib.sha256(data).hexdigest() == sha:
            return c
    return None


CRITERIA_MD = """# Criteria of the operator option `{option}` (slot `{slot}`)

Written and frozen before the code of the option (`fluidcraft operator freeze {name}`); the gate refuses a
changed file. `criteria.json` holds the numbers; this file says why.

## What the option is

## Expected order of accuracy, and where it is measured

## Device paths, kernels and tolerances

## What must not change when the option is off

## Affected catalogue entries and what counts as a regression
"""


def init(root: Path, name: str, slot: str, option: str, draft: bool = False) -> dict:
    """Write ``cases/<name>/criteria.json`` and ``criteria.md`` from the slot's template; freeze unless ``draft``."""
    slots = load_slots()["slots"]
    if slot not in slots:
        raise ValueError(f"unknown slot {slot!r}; slots: {', '.join(slots)}")
    template = slots[slot].get("criteria_template")
    if template is None:
        raise ValueError(f"slot {slot!r} has no criteria template yet; write criteria.json by hand")
    folder = case_dir(root, name)
    if (folder / "criteria.lock.json").exists():
        raise FileExistsError(f"{folder / 'criteria.lock.json'} exists: the criteria of {name} are frozen")
    folder.mkdir(parents=True, exist_ok=True)
    body = {"schema": CRITERIA_SCHEMA, "name": name, "slot": slot, "option": option, "description": "",
            **json.loads(json.dumps(template))}
    (folder / "criteria.json").write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    (folder / "criteria.md").write_text(CRITERIA_MD.format(option=option, slot=slot, name=name), encoding="utf-8")
    out = {"name": name, "path": str(folder), "frozen": False}
    if not draft:
        out.update(freeze(root, name))
    return out


def freeze(root: Path, name: str) -> dict:
    """Hash the criteria files into ``criteria.lock.json`` and make them read-only."""
    folder = case_dir(root, name)
    crit = json.loads((folder / "criteria.json").read_text(encoding="utf-8"))
    if crit.get("schema") != CRITERIA_SCHEMA:
        raise ValueError(f"{folder / 'criteria.json'}: schema must be {CRITERIA_SCHEMA}")
    if (folder / "criteria.lock.json").exists():
        raise FileExistsError(f"{name} is frozen already; a change of criteria is a new freeze signed by a person")
    hashes = {f: file_sha256(folder / f) for f in CRITERIA_FILES}
    first = {"revision": 0, "sha256": hashes, "frozen_utc": _now_utc(), "head_at_freeze": _git(root, "rev-parse", "HEAD"),
             "signer": None, "reason": "first freeze"}
    lock = {"schema": LOCK_SCHEMA, "name": name, "slot": crit.get("slot"), "option": crit.get("option"),
            "sha256": hashes, "revisions": [first]}
    (folder / LOCK_FILE).write_text(json.dumps(lock, indent=1) + "\n", encoding="utf-8")
    _read_only(folder)
    return {"frozen": True, "sha256": hashes, "lock": str(folder / LOCK_FILE),
            "next": f"commit cases/{name}/ alone, before the code of the option"}


def _read_only(folder: Path) -> None:
    for f in CRITERIA_FILES:
        mode = os.stat(folder / f).st_mode
        os.chmod(folder / f, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def refreeze(root: Path, name: str, reason: str, signer: str, commit: bool = True) -> dict:
    """A signed revision of frozen criteria that were changed since their last revision.

    The new revision chains the previous one (its hashes, and the hash of the lock file it replaces), records
    ``reason``, the ``signer`` role (one of :data:`SIGNERS`) and the normative fields that changed against the
    previous revision's committed criteria.json (:func:`normative_diff`); a non-empty change needs the role
    ``owner``. With ``commit`` the criteria folder is committed alone (``git commit -- cases/<name>``).
    """
    if signer not in SIGNERS:
        raise ValueError(f"signer must be a role, one of {', '.join(SIGNERS)}; got {signer!r}")
    if not str(reason).strip():
        raise ValueError("a revision needs a reason")
    folder = case_dir(root, name)
    lock_path = folder / LOCK_FILE
    if not lock_path.exists():
        raise FileNotFoundError(f"{lock_path} does not exist: freeze the criteria first")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    revs = revisions(lock)
    prev = revs[-1]
    now = {f: file_sha256(folder / f) for f in CRITERIA_FILES}
    if now == prev["sha256"]:
        raise ValueError(f"the criteria of {name} equal their revision {prev['revision']}: nothing to re-freeze")
    rel = f"cases/{name}"
    at = _committed_with(root, f"{rel}/criteria.json", prev["sha256"]["criteria.json"])
    if at is None:
        raise ValueError(f"revision {prev['revision']} of {name} is not in this repository's history: the change "
                         "cannot be compared with it")
    old = json.loads(_git_bytes(root, "show", f"{at}:{rel}/criteria.json").decode("utf-8"))
    new = json.loads((folder / "criteria.json").read_text(encoding="utf-8"))
    changed = normative_diff(old, new)
    if changed and signer != NORMATIVE_SIGNER:
        raise ValueError(f"normative fields changed ({', '.join(changed)}): the project owner signs this revision "
                         f"(--signer {NORMATIVE_SIGNER})")
    rev = {"revision": int(prev["revision"]) + 1, "sha256": now, "previous_sha256": prev["sha256"],
           "previous_lock_sha256": file_sha256(lock_path), "signer": signer, "reason": str(reason).strip(),
           "normative_changes": changed, "frozen_utc": _now_utc(), "head_at_freeze": _git(root, "rev-parse", "HEAD")}
    out_lock = {"schema": LOCK_SCHEMA, "name": name, "slot": new.get("slot"), "option": new.get("option"),
                "sha256": now, "revisions": [*revs, rev]}
    os.chmod(lock_path, os.stat(lock_path).st_mode | stat.S_IWUSR)
    lock_path.write_text(json.dumps(out_lock, indent=1) + "\n", encoding="utf-8")
    _read_only(folder)
    out = {"name": name, "revision": rev["revision"], "signer": signer, "normative_changes": changed,
           "sha256": now, "committed": False}
    if commit:
        msg = f"Criteria of {name}: revision {rev['revision']}, signed by the {signer} role ({rev['reason']})"
        _git(root, "add", "--", rel)
        done = _git(root, "commit", "-q", "-m", msg, "--", rel)
        out["committed"] = done is not None
        out["commit"] = _git(root, "rev-parse", "HEAD") if done is not None else None
    return out


def load_criteria(root: Path, name: str) -> tuple[dict, dict | None]:
    folder = case_dir(root, name)
    crit = json.loads((folder / "criteria.json").read_text(encoding="utf-8"))
    lock_path = folder / "criteria.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else None
    return crit, lock


# ------------------------------------------------------------------------------------------- rows

def row(name, value, threshold, verdict, *, gate="-", evidence="E1", source="judge", threshold_source=None,
        heldout=False, counts=None, note=None) -> dict:
    """One check, in the row form of certificate v2 (the signature of the judge's ``check``)."""
    if verdict not in ("pass", "fail", "n/a"):
        raise ValueError(f"verdict must be pass, fail or n/a, got {verdict!r}")
    out = {"name": name, "gate": gate, "evidence": evidence, "source": source, "value": value,
           "threshold": threshold, "threshold_source": threshold_source, "verdict": verdict, "heldout": bool(heldout),
           "counts": (verdict != "n/a") if counts is None else bool(counts)}
    if note:
        out["note"] = note
    return out


def _within(value, window) -> bool:
    return value is not None and window[0] <= value <= window[1]


def _window(spec: dict, key: str) -> list:
    """The order window of ``key`` in an order block: ``windows[key]`` or ``window``, lower end at the floor."""
    w = list((spec.get("windows") or {}).get(key, spec["window"]))
    return [max(float(w[0]), FLOORS["order_low"]), float(w[1])]


def _tol(crit: dict, block: str, key: str) -> float:
    return min(float(crit[block][key]), FLOORS[f"{block}.{key}"])


class Context:
    """What a gate sees: the repository root, the criteria (and their hash), the nonce, options, a cache."""

    def __init__(self, root: Path, name: str, nonce: int, suite_run=None, regress_reports=None,
                 baseline_passed=None, judge_commit=None, regress: str = "all", history: dict | None = None,
                 run_suite: bool = False, suite_dir=None, suite_gpus=None):
        self.root = Path(root)
        # where criteria.frozen reads the history of the criteria: None is ``root`` at HEAD with its working tree;
        # ``fluidcraft gate`` passes the candidate's repository and commit ({"root", "head", "working_tree"}),
        # or {"none": <why>} for a patch file, which has no commits
        self.history = history
        self.name = name
        self.criteria, self.lock = load_criteria(root, name)
        self.criteria_sha256 = file_sha256(case_dir(root, name) / "criteria.json")
        self.option = self.criteria["option"]
        self.slot = self.criteria["slot"]
        self.nonce = int(nonce)
        self.suite_run = None if suite_run is None else Path(suite_run)
        self.regress_reports = dict(regress_reports or {})
        self.baseline_passed = baseline_passed
        self.regress = regress
        self.judge_commit = judge_commit
        # option.off: run the full suite here (sharded over suite_gpus, default every GPU present) into suite_dir
        self.run_suite = bool(run_suite)
        self.suite_dir = None if suite_dir is None else Path(suite_dir)
        self.suite_gpus = suite_gpus
        self.cache = {}

    @property
    def source(self) -> str:
        return f"cases/{self.name}/criteria.json@{self.criteria_sha256[:12]}"

    def rng(self, label: str):
        import numpy as np

        digest = hashlib.sha256(f"{self.nonce}:{label}".encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "little"))


# ------------------------------------------------------------------------------------------- the gates

def gate_criteria_frozen(ctx: Context) -> list:
    """The criteria are those of their latest signed revision, and the revisions form an unbroken chain.

    ``criteria.frozen.hash``: the files hash to the latest revision. ``criteria.frozen.chain`` (when there is more
    than one revision): every revision names the previous one's hashes, is signed by a role of :data:`SIGNERS`,
    and a change of a normative field (recomputed here from the committed criteria.json of both revisions) is
    signed by the project owner. ``criteria.frozen.history``: the first freeze and every revision were committed
    alone, and no commit after the latest revision nor any local edit touches the criteria folder.
    """
    g, out = "criteria.frozen", []
    folder = case_dir(ctx.root, ctx.name)
    if ctx.lock is None:
        return [row("criteria.frozen.lock", None, "criteria.lock.json exists", "fail", gate=g, evidence="E3",
                    note="the criteria are not frozen: run 'fluidcraft operator freeze' and commit them first")]
    revs = revisions(ctx.lock)
    latest = revs[-1]
    src = f"cases/{ctx.name}/{LOCK_FILE}"
    now = {f: file_sha256(folder / f) for f in CRITERIA_FILES}
    same = now == latest["sha256"] and ctx.lock.get("sha256") == latest["sha256"]
    out.append(row("criteria.frozen.hash", {"now": now, "frozen": latest["sha256"], "revision": latest["revision"]},
                   "equal to the latest revision", "pass" if same else "fail", gate=g, evidence="E3",
                   threshold_source=src,
                   note=None if same else "the criteria changed after their latest revision; a change is a new "
                                          "revision ('fluidcraft operator refreeze'), signed"))
    rel = f"cases/{ctx.name}"
    hist = ctx.history or {}
    if hist.get("none"):
        out.append(row("criteria.frozen.history", None, "the first freeze and every revision committed alone",
                       "fail", gate=g, evidence="E3",
                       note=f"{hist['none']}: the order of the freeze and the code is read from commits; gate the "
                            "commit or branch"))
        return out
    hroot, head = Path(hist.get("root", ctx.root)), hist.get("head", "HEAD")
    in_git = _git(hroot, "rev-parse", "--is-inside-work-tree") == "true"
    if len(revs) > 1:
        problems, links = [], []
        for k in range(1, len(revs)):
            a, b = revs[k - 1], revs[k]
            if b.get("previous_sha256") != a["sha256"]:
                problems.append(f"revision {k} does not name revision {k - 1}'s hashes")
            if b.get("signer") not in SIGNERS:
                problems.append(f"revision {k} is not signed by a role of {SIGNERS}")
            changed = None
            if in_git:
                ca = _committed_with(hroot, f"{rel}/criteria.json", a["sha256"]["criteria.json"], head)
                cb = _committed_with(hroot, f"{rel}/criteria.json", b["sha256"]["criteria.json"], head)
                if ca is None or cb is None:
                    problems.append(f"revision {k - 1 if ca is None else k} is not in the history")
                else:
                    changed = normative_diff(
                        json.loads(_git_bytes(hroot, "show", f"{ca}:{rel}/criteria.json").decode("utf-8")),
                        json.loads(_git_bytes(hroot, "show", f"{cb}:{rel}/criteria.json").decode("utf-8")))
                    if changed and b.get("signer") != NORMATIVE_SIGNER:
                        problems.append(f"revision {k} changes normative fields ({', '.join(changed)}) and is "
                                        f"signed by the {b.get('signer')} role, not by the project owner")
                if b.get("previous_lock_sha256") and \
                        _committed_with(hroot, f"{rel}/{LOCK_FILE}", b["previous_lock_sha256"], head) is None:
                    problems.append(f"the lock revision {k} replaced is not in the history")
            links.append({"revision": k, "signer": b.get("signer"), "reason": b.get("reason"),
                          "normative_changes": changed if changed is not None else b.get("normative_changes")})
        out.append(row("criteria.frozen.chain", {"revisions": len(revs), "links": links, "problems": problems},
                       "every revision chains the previous one; normative changes signed by the project owner",
                       "fail" if problems else "pass", gate=g, evidence="E3", threshold_source=src,
                       note="; ".join(problems) or None))
    if not in_git:
        out.append(row("criteria.frozen.history", None, "the latest revision's commit precedes every later change",
                       "n/a", gate=g, evidence="E3", note="not a git checkout"))
        return out
    paths = [f"{rel}/{f}" for f in (*CRITERIA_FILES, LOCK_FILE)]
    touching = (_git(hroot, "log", "--format=%H", head, "--", *paths) or "").split()
    added = (_git(hroot, "log", "--diff-filter=A", "--format=%H", head, "--", f"{rel}/{LOCK_FILE}") or "").split()
    if not touching or not added:
        out.append(row("criteria.frozen.history", None, "criteria.lock.json committed", "fail", gate=g,
                       evidence="E3", note="the freeze is not committed"))
        return out
    first, last = added[-1], touching[0]

    def files_of(c):
        return (_git(hroot, "show", "--name-only", "--format=", c) or "").split()

    rev_commits = [c for c in touching if _lock_revision_count(hroot, c, rel) is not None]
    signed = [c for c in rev_commits if c != first and
              _lock_revision_count(hroot, c, rel) != _lock_revision_count(hroot, f"{c}^", rel)]
    alone = {c: all(f.startswith(rel + "/") for f in files_of(c)) for c in {first, last, *signed}}
    last_is_revision = _lock_revision_count(hroot, last, rel) == len(revs) and (
        last == first or last in signed)
    first_ok = _committed_with(hroot, f"{rel}/criteria.json", revs[0]["sha256"]["criteria.json"],
                               head) is not None
    # local edits count where the candidate is a working tree; a commit has none
    status = (_git(hroot, "status", "--porcelain", "--", rel) or "").strip() \
        if hist.get("working_tree", True) else ""
    ok = all(alone.values()) and last_is_revision and first_ok and not status
    out.append(row("criteria.frozen.history",
                   {"freeze_commit": first, "latest_revision_commit": last if last_is_revision else None,
                    "revision_commits": signed, "commits_not_alone": sorted(c for c, a in alone.items() if not a),
                    "latest_commit_touching": last, "working_tree": status or (
                        "clean" if hist.get("working_tree", True) else "not read (a commit)"),
                    **({"history_of": head} if hist else {})},
                   "the first freeze and every revision committed alone; nothing touches the criteria after the "
                   "latest revision", "pass" if ok else "fail", gate=g, evidence="E3",
                   note=None if ok else "criteria committed with other files, or changed after their latest revision"))
    return out


def _lock_revision_count(root: Path, commit: str, rel: str) -> int | None:
    """The number of revisions of the lock committed at ``commit`` (None when it has no lock there)."""
    data = _git_bytes(root, "show", f"{commit}:{rel}/{LOCK_FILE}")
    if data is None:
        return None
    try:
        return len(revisions(json.loads(data.decode("utf-8"))))
    except (ValueError, KeyError):
        return None


def _order_rows(g, label, orders: dict, spec: dict, src, heldout=False, keys=None) -> list:
    out = []
    for key in keys or orders:
        seq = orders.get(key) or []
        value = seq[-1] if seq else None
        w = _window(spec, key)
        out.append(row(f"{label}.{key}", {"finest_pair": value, "all_pairs": seq}, w,
                       "pass" if _within(value, w) else "fail", gate=g, evidence="E3", threshold_source=src,
                       heldout=heldout))
    return out


def gate_ref_order(ctx: Context) -> list:
    from . import measure as om

    g, crit, out = "ref.order", ctx.criteria["order"], []
    spec = crit["operator"]
    for ndim, levels in ((2, range(5)), (3, range(3))):
        r = om.operator_order(ctx.option, ndim, levels)
        ctx.cache[f"operator_{ndim}d"] = r
        out += _order_rows(g, f"ref.order.operator.{ndim}d", r["orders"], spec, ctx.source, keys=spec["norms"])
    steps = om.step_order(ctx.option)
    ctx.cache["step_order"] = steps
    for block in ("step_space", "step_time"):
        spec = crit[block]
        for part, keys in spec["keys"].items():
            out += _order_rows(g, f"ref.order.{part}", steps[part]["orders"], spec, ctx.source, keys=keys)
    return out


def heldout_verdict(orders: list, window) -> str:
    """The held-out rule for one dimension and norm, over the finest-pair orders of its draws: every draw at or
    above the window's low end (a scheme less accurate than its criteria fails on every field), and the lowest
    draw, the one nearest the asymptotic range, at or below the high end. A random field steep for its coarse
    grids can show a finest pair above the window (weno3's Linf up to 2.8 on correct code: 9% of 200 gate runs
    failed one draw, quick_minmod 1%, quick none; none of the 600 under this rule)."""
    vals = [v for v in orders if v is not None]
    if len(vals) != len(orders) or not vals:
        return "fail"
    return "pass" if min(vals) >= window[0] and min(vals) <= window[1] else "fail"


def gate_ref_order_heldout(ctx: Context) -> list:
    from . import measure as om

    g, spec, out = "ref.order.heldout", ctx.criteria["order"]["heldout"], []
    rng = ctx.rng("ref.order.heldout")
    grids = spec.get("levels") or {}                 # grids per dimension (criteria may name more; default 4 and 3)
    for ndim, levels in ((2, range(int(grids.get("2d", 4)))), (3, range(int(grids.get("3d", 3))))):
        by_norm = {key: [] for key in spec["norms"]}
        for k in range(int(spec.get("draws", 2))):
            r = om.heldout_order(ctx.option, rng, ndim, levels)
            for row_ in _order_rows(g, f"ref.order.heldout.{ndim}d.{k}", r["orders"], spec, ctx.source,
                                    heldout=True, keys=spec["norms"]):
                row_["note"] = f"field {r['field']}, errors {[(x['l2'], x['linf']) for x in r['rows']]}"
                row_["counts"] = False            # one draw: shown; the rule below judges the draws together
                out.append(row_)
                by_norm[row_["name"].rsplit(".", 1)[1]].append(row_["value"]["finest_pair"])
        for key, orders in by_norm.items():
            w = _window(spec, key)
            out.append(row(f"ref.order.heldout.{ndim}d.{key}", {"draws": orders, "lowest": min(
                [v for v in orders if v is not None], default=None)}, w, heldout_verdict(orders, w), gate=g,
                evidence="E3", threshold_source=ctx.source, heldout=True,
                note="every draw at or above the low end; the lowest draw at or below the high end"))
    return out


def gate_ref_triad(ctx: Context) -> list:
    from . import measure as om

    g = "ref.triad"
    r = om.triad(ctx.option, ctx.rng("ref.triad"))
    tj, td = _tol(ctx.criteria, "triad", "jvp_fd_rel"), _tol(ctx.criteria, "triad", "dot_rel")
    return [row("ref.triad.jvp_fd", r["jvp_fd_rel"], tj, "pass" if r["jvp_fd_rel"] <= tj else "fail", gate=g,
                evidence="E2", threshold_source=ctx.source, heldout=True, note=f"by step size {r['jvp_fd_by_eps']}"),
            row("ref.triad.vjp_dot", r["dot_rel"], td, "pass" if r["dot_rel"] <= td else "fail", gate=g,
                evidence="E2", threshold_source=ctx.source, heldout=True,
                note=f"<J v, w> = {r['dot_lhs']!r}, <v, J^T w> = {r['dot_rhs']!r}")]


def _device_paths(ctx) -> list:
    return list(ctx.criteria.get("device", {}).get("paths") or [])


def gate_cuda_lockstep(ctx: Context) -> list:
    from . import measure as om

    g, dev, out = "cuda.lockstep", ctx.criteria.get("device", {}), []
    paths = _device_paths(ctx)
    if not paths:
        return [{**row("cuda.lockstep", None, "criteria name no device path", "n/a", gate=g, evidence="E2",
                       note="the option is a reference-layer option only; devices refuse its name", counts=False),
                 "applies": False}]
    unknown = [p for p in paths if p != "core3d"]
    if unknown:
        out.append(row("cuda.lockstep.paths", unknown, "core3d", "fail", gate=g, evidence="E2",
                       note="the pipeline locksteps the 3D core (fluidcraft.harness.operators.device_check3d); other paths need their own"))
    ok, why = om.device_available()
    if not ok:
        from ..tier import device_only_na

        return out + [device_only_na(row("cuda.lockstep", None, "a CUDA device with the 3D core", "n/a", gate=g,
                                         evidence="E2", note=f"unavailable here: {why}"))]
    rr, tu, tp = _tol(ctx.criteria, "device", "rhs_rel"), _tol(ctx.criteria, "device", "u_rel"), \
        _tol(ctx.criteria, "device", "phi_rel")
    steps = int(dev.get("steps", 6))
    reps = []
    for box in dev.get("boxes", ["channel", "periodic0"]):
        r = om.device_rhs(ctx.option, box)
        out.append(row(f"cuda.lockstep.rhs.{box}", r["rel"], rr, "pass" if r["rel"] <= rr else "fail", gate=g,
                       evidence="E2", threshold_source=ctx.source))
        for seed, held in ((None, False), (ctx.rng(f"lockstep.{box}").integers(2**31), True)):
            r = om.device_lockstep(ctx.option, box, steps, None if seed is None else int(seed))
            reps.append(r["repeat_bitwise"])
            good = r["u_rel_max"] <= tu and r["phi_rel_max"] <= tp and r["iterations_equal"]
            out.append(row(f"cuda.lockstep.step.{box}" + (".heldout" if held else ""),
                           {"u_rel_max": r["u_rel_max"], "phi_rel_max": r["phi_rel_max"],
                            "iterations_equal": r["iterations_equal"], "steps": steps,
                            **({"seed": r["seed"]} if held else {})},
                           {"u_rel": tu, "phi_rel": tp, "iterations": "equal"}, "pass" if good else "fail",
                           gate=g, evidence="E2", threshold_source=ctx.source, heldout=held))
    ctx.cache["device_repeat"] = reps
    return out


def gate_cuda_triad(ctx: Context) -> list:
    g = "cuda.triad"
    if not ctx.criteria.get("kernel"):
        kernels = load_slots()["slots"][ctx.slot].get("kernels", {})
        return [{**row("cuda.triad", None, "a differentiable kernel of the option", "n/a", gate=g, evidence="E2",
                       counts=False, threshold_source=ctx.source,
                       note=f"the option adds no differentiable kernel (criteria kernel false; the slot's kernels: "
                            f"{kernels or 'none'}); the reference operator's tangent and adjoint are ref.triad"),
                 "applies": False}]
    r = row("cuda.triad", None, "tests/suite/test_cuda_kernels.py pattern for the new kernel", "n/a", gate=g, evidence="E2",
            note="a new differentiable kernel is checked by its own test file in the suite (option.off)")
    from ..tier import device_only_na, reference_only_here

    return [device_only_na(r) if reference_only_here() else r]     # a kernel needs the CUDA layer to be checked


def gate_cuda_determinism(ctx: Context) -> list:
    from . import measure as om

    g, want = "cuda.determinism", ctx.criteria.get("determinism", {})
    r = om.determinism(ctx.option, ctx.rng("determinism"))
    out = [row("cuda.determinism.ref_repeat", r["repeat_bitwise"], "bitwise", "pass" if r["repeat_bitwise"] else
               "fail", gate=g, evidence="E1", threshold_source=ctx.source, heldout=True)]
    if want.get("vmap", "bitwise") == "bitwise":
        out.append(row("cuda.determinism.ref_vmap", {"bitwise": r["vmap_bitwise"], "max_abs": r["vmap_max_abs"]},
                       "bitwise", "pass" if r["vmap_bitwise"] else "fail", gate=g, evidence="E2",
                       threshold_source=ctx.source, heldout=True))
    else:
        tol = float(want["vmap"])
        out.append(row("cuda.determinism.ref_vmap", r["vmap_rel"], tol, "pass" if r["vmap_rel"] <= tol else "fail",
                       gate=g, evidence="E2", threshold_source=ctx.source, heldout=True))
    if _device_paths(ctx):
        reps = ctx.cache.get("device_repeat")
        if reps is None:
            r = row("cuda.determinism.device_repeat", None, "bitwise", "n/a", gate=g, evidence="E1",
                    note="cuda.lockstep did not run in this report (its runs are repeated bit for bit)")
            from . import measure as om2
            from ..tier import device_only_na

            out.append(r if om2.device_available()[0] else device_only_na(r))
        else:
            out.append(row("cuda.determinism.device_repeat", reps, "bitwise", "pass" if all(reps) else "fail",
                           gate=g, evidence="E1", threshold_source=ctx.source))
    return out


SKIP = re.compile(r"^SKIPPED \[(\d+)\] ([^:]+):(\d+): (.*)$")


def gate_option_off(ctx: Context) -> list:
    """The full test suite with the option off: no failure, every test of the judge present, only new test files
    adding tests, the baseline's skips. The suite is a run directory given with ``--suite-run`` (an earlier run of
    the same code, checked by its code tree), or, with ``--run-suite``, run here in shards over the GPUs
    (:mod:`fluidcraft.harness.operators.suite`)."""
    from . import suite

    g = "option.off"
    out = []
    if ctx.suite_run is None and ctx.run_suite:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        run_dir = ctx.suite_dir or (ctx.root / ".fluidcraft-suite" / stamp)
        weights = None
        try:
            weights = json.loads((HERE / "stage_timings.json").read_text(
                encoding="utf-8")).get("suite_files")
        except (OSError, ValueError):
            weights = None
        gpus = None if ctx.suite_gpus is None else [str(x) for x in ctx.suite_gpus]
        summ = suite.run(ctx.root, run_dir, gpus=gpus, weights=weights,
                         code_tree=content_tree(ctx.root, ctx.name))
        out.append(row("option.off.run", {"run_dir": str(run_dir), "seconds": summ["seconds"],
                                          "shards": [{"files": len(x["files"]), "seconds": x["seconds"]}
                                                     for x in summ["shards"]], "gpus": summ["gpus"]},
                       "the full suite ran here", "pass" if not summ["timed_out"] else "fail", gate=g,
                       evidence="E3", counts=False))
        ctx.suite_run = Path(run_dir)
    if ctx.suite_run is None:
        return [row("option.off", None, "a full-suite run directory (--suite-run) or --run-suite", "n/a", gate=g,
                    evidence="E3", note="run the full suite here with --run-suite (operator_gate run_suite=true), "
                                        "or pass the run directory of an earlier full-suite run of this code")]
    run = ctx.suite_run
    summ_file = run / "summary.json"
    if summ_file.exists():
        recorded = json.loads(summ_file.read_text(encoding="utf-8")).get("code_tree")
        here = content_tree(ctx.root, ctx.name)
        if recorded and here and recorded != here:
            out.append(row("option.off.code", {"suite": recorded, "here": here}, "the suite ran on these files",
                           "fail", gate=g, evidence="E3", note="the suite ran on other files of src, cuda or tests"))
    text = (run / "pytest.txt").read_text(encoding="utf-8", errors="replace") if (run / "pytest.txt").exists() else ""
    last = [ln for ln in text.splitlines() if re.search(r"\b(passed|failed)", ln) and " in " in ln]
    counts = {w: int(n) for n, w in re.findall(r"(\d+) (passed|failed|skipped|errors?)", last[-1] if last else "")}
    new_files = list(ctx.criteria.get("option_off", {}).get("new_test_files") or [])
    new_tests = _junit_count(run, new_files)
    off = ctx.criteria.get("option_off", {})
    out.append(row("option.off.failed", {"failed": counts.get("failed", 0), "errors": counts.get("error", 0) +
                                         counts.get("errors", 0), "summary": last[-1].strip("= ") if last else None},
                   0, "pass" if last and not counts.get("failed") and not (counts.get("error") or counts.get("errors"))
                   else "fail", gate=g, evidence="E3", note=None if last else "no pytest summary in the run directory"))
    # the judge's own collection: every test of the judge present, by file
    judge_ids, why = (None, "not a git repository")
    if _git(ctx.root, "rev-parse", "--is-inside-work-tree") == "true":
        judge_ids, why = suite.collect_judge(ctx.root, ctx.judge_commit or "main")
    cand = suite.junit_ids(run)
    judge_passed = None
    if judge_ids is None:
        out.append(row("option.off.present", None, "every test of the judge in the run", "fail", gate=g,
                       evidence="E3", note=f"the judge's tests could not be collected: {why}"))
    elif cand:
        # every test id of the judge in the run (test ids, not counts per file)
        missing = sorted(set(judge_ids) - set(cand))
        out.append(row("option.off.present", {"judge_tests": len(judge_ids), "run_tests": len(cand),
                                              "missing": len(missing), "missing_first": missing[:20]},
                       "every test of the judge in the run", "pass" if not missing else "fail", gate=g,
                       evidence="E3", threshold_source=f"pytest --collect-only at {ctx.judge_commit or 'main'}"))
        new_set = {f for f in new_files}
        judge_files = {i.split("::", 1)[0] for i in judge_ids}
        judge_passed = sum(1 for i, o in cand.items() if o == "passed" and i.split("::", 1)[0] in judge_files
                           and i.split("::", 1)[0] not in new_set)
    if ctx.baseline_passed is not None:
        base, base_src = ctx.baseline_passed, "--baseline-passed (the judge)"
    elif off.get("baseline_passed") is not None:
        base, base_src = off.get("baseline_passed"), off.get("baseline_source", "criteria.json")
    else:
        base, base_src = judge_passed, "the judge's tests that passed in this run (by the judge's collection)"
    if base is None or new_tests is None:
        out.append(row("option.off.passed", counts.get("passed"), "baseline passed + new tests", "n/a", gate=g,
                       evidence="E3", note=f"baseline count or junit.xml missing ({why or 'no junit.xml'})"))
    else:
        want = int(base) + new_tests
        out.append(row("option.off.passed", counts.get("passed"), want,
                       "pass" if counts.get("passed") == want else "fail", gate=g, evidence="E3",
                       threshold_source=f"baseline {base} ({base_src}) + {new_tests} passed tests in {new_files}"))
    skips = sorted((m.group(2), m.group(4), int(m.group(1))) for m in
                   (SKIP.match(ln.strip()) for ln in text.splitlines()) if m)
    want_skip = int(ctx.criteria.get("option_off", {}).get("baseline_skipped", 8))
    n_skip = sum(s[2] for s in skips)
    out.append(row("option.off.skipped", {"count": counts.get("skipped", 0), "reasons": skips}, want_skip,
                   "pass" if counts.get("skipped", 0) == want_skip == n_skip else "fail", gate=g, evidence="E3",
                   note="the skip count of the baseline (criteria option_off.baseline_skipped)"))
    # a skip the change itself causes: a skip in a test file the change touches, or a reason that names the
    # option (as a word) or a file the change touches (by its path)
    judge = ctx.judge_commit or "main"
    changed = set((_git(ctx.root, "diff", "--name-only", judge, "--") or "").split())
    changed |= set((_git(ctx.root, "ls-files", "-o", "--exclude-standard") or "").split())
    changed = {c for c in changed if c.endswith(".py")}
    opt = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(ctx.option)}(?![A-Za-z0-9_])")
    caused = [s_ for s_ in skips if s_[0].replace("\\", "/") in changed or opt.search(s_[1])
              or any(c in s_[1] for c in changed)]
    out.append(row("option.off.skip_reasons", {"skips_naming_the_change": caused, "changed_files": len(changed)},
                   "no skip in a changed test file, none whose reason names the option or a changed file",
                   "pass" if not caused else "fail", gate=g, evidence="E3"))
    check = run / "check_suite.txt"
    if check.exists():
        ct = check.read_text(encoding="utf-8", errors="replace")
        fails = [ln.strip() for ln in ct.splitlines() if ln.strip().startswith("FAIL")]
        other = [f for f in fails if "passed" not in f]
        out.append(row("option.off.check_suite", {"fail_lines": fails}, "no FAIL other than the passed count "
                       "(which grows by the new tests)", "pass" if not other else "fail", gate=g, evidence="E3"))
    return out


def _junit_count(run: Path, files) -> int | None:
    """Tests of ``files`` in ``junit.xml`` of a run directory (``src/junit.xml`` or ``junit.xml``)."""
    import xml.etree.ElementTree as ET

    for p in (run / "src" / "junit.xml", run / "junit.xml"):
        if p.exists():
            root = ET.parse(p).getroot()
            mods = {f.replace("/", ".").removesuffix(".py") for f in files}
            n = 0
            for tc in root.iter("testcase"):
                if tc.get("classname", "").split("::")[0] in mods or any(
                        tc.get("classname", "").startswith(m) for m in mods):
                    if tc.find("skipped") is None and tc.find("failure") is None and tc.find("error") is None:
                        n += 1
            return n
    return None


class _RecordingRegistry(dict):
    """A copy of a scheme registry that records every name looked up (first use first)."""

    def __init__(self, base, seen: list):
        super().__init__(base)
        self.seen = seen

    def __getitem__(self, key):
        if key not in self.seen:
            self.seen.append(key)
        return super().__getitem__(key)


@contextlib.contextmanager
def schemes_built(ops):
    """Record every convection operator the code inside the block takes from the reference layer's registry
    (``ops.CONVECTION``, read by ``ops.convection`` and ``boundary.convection_for`` when a step is built); yields
    the list of scheme names. Naming the default in a report does not count: only an operator taken counts."""
    seen, original = [], ops.CONVECTION
    ops.CONVECTION = _RecordingRegistry(original, seen)
    try:
        yield seen
    finally:
        ops.CONVECTION = original


def gate_regress_catalogue(ctx: Context) -> list:
    """Quick runs of the affected cases with the option on and off (``certify --quick``); full-size reports
    read from ``--regress-report`` and judged against the catalogue's source range.

    Each quick run is made under a scheme set explicitly (``ops.default_convection``): the default scheme for
    "off", the option for "on"; the catalogue anchor of ``fluidcraft certify`` (the scheme a validation recorded)
    is not applied. The row records, per run, that scheme, the scheme the report states, and every scheme the run
    built (:func:`schemes_built`); an "on" run that never built the option, or an "off" run that did, fails."""
    g, reg, out = "regress.catalogue", ctx.criteria.get("regression", {}), []
    quick, full = reg.get("quick") or [], reg.get("full") or []
    if ctx.regress in ("quick", "full"):          # one half only (the other in another part of the report)
        quick, full = (quick, []) if ctx.regress == "quick" else ([], full)
    if not quick and not full:
        return [row("regress.catalogue", None, "criteria name the affected cases", "fail", gate=g, evidence="E4",
                    note="criteria list no regression case; operator_slots.json names the affected entries")]
    if quick:
        from ... import cli
        from ...ref import ops
        from .. import report_checks

        tables = cli.discover_tables()
        registry = cli.discover_cases()
        default = ops.convection_name()
        for case in quick:
            key, entry = cli._harness_case(case, tables, registry)
            res, wrong = {}, []
            for label, scheme in (("off", default), ("on", ctx.option)):
                with ops.default_convection(scheme), schemes_built(ops) as seen:
                    cert = report_checks.run_case(registry[key], key, True, entry)
                own = cert.get("convection") if isinstance(cert.get("convection"), str) else None
                res[label] = {"verdict": cert["verdict"],
                              "failed": [c["name"] for c in cert["checks"] if c["verdict"] == "fail"],
                              "report_sha256": cert.get("report_sha256"),
                              "scheme": scheme, "scheme_source": "set by the gate (no catalogue anchor)",
                              "report_convection_default": cert.get("convection_default"),
                              "report_convection": own, "schemes_built": list(seen)}
            # Whether the option was exercised. A run that took no operator from the reference registry (a device
            # path, a step built and cached earlier in this process) or a case that states a scheme of its own (a
            # scheme knob) cannot show it either way: recorded, not failed. A run that built another operator
            # while the option was set, or an off run that built the option, is wrong.
            on, off = res["on"], res["off"]
            exercised = None
            if on["report_convection"] is not None and on["report_convection"] != ctx.option:
                exercised = False
                wrong_note = f"the case states its own scheme ({on['report_convection']}); not exercised"
            elif not on["schemes_built"]:
                exercised = False
                wrong_note = ("the on run took no convection operator from the reference registry (a device path "
                              "or a step built earlier); not exercised")
            else:
                exercised = ctx.option in on["schemes_built"]
                wrong_note = None
                if not exercised:
                    wrong.append(f"the on run built {on['schemes_built']}")
            if ctx.option in off["schemes_built"] and ctx.option != default:
                wrong.append(f"the off run built {off['schemes_built']}")
            res["option_exercised"] = exercised
            good = off["verdict"] == "pass" and on["verdict"] == "pass" and not wrong
            note = "; ".join(wrong) or wrong_note
            out.append(row(f"regress.catalogue.quick.{case}", res, "certify --quick passes with the option on and "
                           "off; the on run uses the option (where the run shows it), the off run does not",
                           "pass" if good else "fail", gate=g, evidence="E1",
                           threshold_source="fluidcraft.harness.report_checks", note=note))
    for item in full:
        case, path, lo_hi = item["case"], item["path"], item.get("range")
        rep = ctx.regress_reports.get(case)
        if rep is None:
            out.append(row(f"regress.catalogue.full.{case}", None, lo_hi, "n/a", gate=g, evidence="E4",
                           note="no stored full-size report (--regress-report CASE=FILE)"))
            continue
        from ..report_checks import lookup

        report = json.loads(Path(rep).read_text(encoding="utf-8"))
        # the report must be the run the criteria name: its spec among the run line's words, the option its scheme
        words = str(item.get("run", "")).split()
        spec_ok = "spec" not in report or not words or report["spec"] in words
        # the scheme the run used: its own "convection" (a case with a scheme knob), else the default it ran under;
        # a report that states neither is not taken as the option's run
        used = report.get("convection") if isinstance(report.get("convection"), str) else \
            report.get("convection_default")
        scheme_ok = used == ctx.option
        if not (spec_ok and scheme_ok):
            out.append(row(f"regress.catalogue.full.{case}", {"spec": report.get("spec"), "convection": used,
                                                              "convection_default": report.get("convection_default")},
                           {"run": item.get("run"), "option": ctx.option}, "fail", gate=g, evidence="E4",
                           threshold_source=ctx.source,
                           note="the report is not the run the criteria name: " + "; ".join(
                               ([] if spec_ok else ["its spec is not in the criteria's run line"])
                               + ([] if scheme_ok else [
                                   "it states no scheme (neither convection nor convection_default), so it is not "
                                   "taken as the option's run" if used is None else
                                   f"its scheme is {used}, not {ctx.option}"]))))
            continue
        values = [v for v in lookup(report, path) if isinstance(v, (int, float))]
        inside = bool(values) and all(lo_hi[0] <= v <= lo_hi[1] for v in values)
        out.append(row(f"regress.catalogue.full.{case}", {"path": path, "values": values, "spec": report.get("spec"),
                                                          "report_sha256": file_sha256(Path(rep))},
                       lo_hi, "pass" if inside else "fail", gate=g, evidence="E4",
                       threshold_source=item.get("source", "catalogue"),
                       note=None if inside else "a validated quantity outside its sources' range is a miss; the gate "
                                                "stays failed until a person signs it"))
    return out


def gate_perf_step(ctx: Context) -> list:
    from . import measure as om
    from ...ref import ops

    g, out = "perf.step", []
    base = ops.convection_name()
    for shape in ((256, 256), (64, 64, 64)):
        new, old = om.operator_cost(ctx.option, shape), om.operator_cost(base, shape)
        out.append(row(f"perf.step.ref_operator.{len(shape)}d",
                       {"option_s": new["seconds_per_call"], base + "_s": old["seconds_per_call"],
                        "ratio": new["seconds_per_call"] / old["seconds_per_call"], "backend": new["backend"],
                        "shape": list(shape)},
                       "recorded", "pass", gate=g, evidence="E1", counts=False,
                       note="record only; median of three"))
    if _device_paths(ctx):
        ok, why = om.device_available()
        if not ok:
            out.append(row("perf.step.device", None, "recorded", "n/a", gate=g, evidence="E1",
                           note=f"unavailable here: {why}"))
        else:
            try:
                new, old = om.device_step_cost(ctx.option), om.device_step_cost(base)
            except Exception as ex:  # record-only: a timing that cannot run is n/a with the error
                out.append(row("perf.step.device.core3d", None, "recorded", "n/a", gate=g, evidence="E1",
                               note=f"{type(ex).__name__}: {ex}"))
                return out
            out.append(row("perf.step.device.core3d",
                           {"option_ns_per_cell_step": new["ns_per_cell_step"],
                            base + "_ns_per_cell_step": old["ns_per_cell_step"],
                            "ratio": new["ns_per_cell_step"] / old["ns_per_cell_step"], "cells": new["cells"],
                            "steps": new["steps"], "seconds": {"option": new["seconds"], base: old["seconds"]}},
                           "recorded", "pass", gate=g, evidence="E1", counts=False,
                           note="record only; median of three launches, periodic Taylor-Green box, one device"))
    return out


GATES = {
    "criteria.frozen": gate_criteria_frozen,
    "ref.order": gate_ref_order,
    "ref.order.heldout": gate_ref_order_heldout,
    "cuda.lockstep": gate_cuda_lockstep,
    "ref.triad": gate_ref_triad,
    "cuda.triad": gate_cuda_triad,
    "cuda.determinism": gate_cuda_determinism,
    "option.off": gate_option_off,
    "regress.catalogue": gate_regress_catalogue,
    "perf.step": gate_perf_step,
}


def required(criteria: dict) -> list:
    """The gates whose rows must include a counted pass or fail for a ``pass`` verdict."""
    out = ["criteria.frozen", "ref.order", "ref.order.heldout", "ref.triad", "cuda.determinism", "option.off",
           "regress.catalogue", "perf.step"]
    if (criteria.get("device") or {}).get("paths"):
        out.append("cuda.lockstep")
    if criteria.get("kernel"):
        out.append("cuda.triad")
    return out


def summarize(checks: list, criteria: dict) -> tuple[dict, str]:
    from ..tier import honoured

    checks = honoured(checks)
    counted = [c for c in checks if c.get("counts", True)]
    fails = [c["name"] for c in counted if c["verdict"] == "fail"]
    gates_seen = {c["gate"] for c in checks if c["verdict"] in ("pass", "fail") and
                  (c.get("counts", True) or c["gate"] == "perf.step")}
    missing = [g for g in required(criteria) if g not in gates_seen]
    # tier C: a required gate whose rows only the CUDA layer can fill is deferred, not missing
    deferred = [g for g in missing if [c for c in checks if c["gate"] == g]
                and all(c.get("device_only") and c["verdict"] == "n/a" for c in checks if c["gate"] == g)]
    missing = [g for g in missing if g not in deferred]
    summary = {"pass": sum(c["verdict"] == "pass" for c in counted), "fail": len(fails),
               "na": sum(c["verdict"] == "n/a" for c in checks), "failed": fails, "required_missing": missing,
               "device_deferred": deferred}
    from ..tier import REFERENCE_PASS

    verdict = "fail" if fails else ("incomplete" if missing else (REFERENCE_PASS if deferred else "pass"))
    return summary, verdict


def _environment() -> dict:
    env = {"python": platform.python_version(),
           "host_hash": host_id()}
    try:
        import jax
        import jax.numpy as jnp

        env.update({"jax": jax.__version__, "backend": jax.default_backend(),
                    "devices": [d.device_kind for d in jax.devices()], "x64": jnp.zeros(()).dtype.name == "float64"})
    except Exception as ex:  # pragma: no cover
        env["jax"] = f"unavailable: {ex}"
    from ..tier import detect

    t = detect()
    env.update(tier=t["tier"], device=t["device"], device_layer=t["device_layer"], kernels=t.get("kernels"))
    return env


def code_tree(root: Path, name: str) -> str | None:
    """SHA-256 over the git tree ids of the product code (``src``, ``cuda``, ``tests``) and of ``cases/<name>``
    at HEAD: equal for two commits that differ only outside them (documents, records), so their partial reports
    may be merged. None outside git."""
    ids = [_git(root, "rev-parse", f"HEAD:{p}") for p in ("src", "cuda", "tests", f"cases/{name}")]
    if any(i is None for i in ids):
        return None
    return hashlib.sha256(" ".join(ids).encode()).hexdigest()


def content_tree(root: Path, name: str) -> str | None:
    """SHA-256 over the files as they are on disk (tracked and untracked, ``.gitignore`` respected) of ``src``,
    ``cuda`` and ``tests``: the code a test run saw, committed or not. Equal in the candidate's working tree and in
    the judge checkout with the candidate applied; reports or notes written into ``cases/<name>`` afterwards do not
    change it (the criteria there are held by criteria.frozen). None outside git."""
    listing = _git_bytes(root, "ls-files", "-z", "-co", "--exclude-standard", "--", "src", "cuda", "tests")
    if listing is None:
        return None
    h = hashlib.sha256()
    for rel in sorted({p for p in listing.decode("utf-8", errors="surrogateescape").split("\0") if p}):
        try:
            data = (Path(root) / rel).read_bytes()
        except OSError:                                   # listed but gone (a deleted tracked file)
            continue
        h.update(rel.encode("utf-8", errors="surrogateescape") + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()


def run_gate(root: Path, name: str, stages=None, nonce=None, keep_going: bool = False, **kw) -> dict:
    """Run the gates of ``operator_slots.json["pipeline"]`` (or ``stages``, kept in pipeline order) and return the report.

    Without ``keep_going`` the pipeline stops after the first stage with a failed check; the stages after it
    are listed as not run.
    """
    import jax

    jax.config.update("jax_enable_x64", True)
    order = load_slots()["pipeline"]
    chosen = order if not stages else [s for s in order if s in set(stages)]
    unknown = sorted(set(stages or ()) - set(order))
    if unknown:
        raise ValueError(f"unknown stages {unknown}; stages: {', '.join(order)}")
    nonce = secrets.randbits(63) if nonce is None else int(nonce)
    ctx = Context(root, name, nonce, **kw)
    t0 = time.time()
    checks, timing, stopped = [], {}, None
    for stage in chosen:
        if stopped:
            break
        t = time.time()
        try:
            rows = GATES[stage](ctx)
        except Exception as ex:  # a crashing gate is a failed gate, with the error
            rows = [row(stage, None, "the gate runs", "fail", gate=stage, note=f"{type(ex).__name__}: {ex}")]
        timing[stage] = round(time.time() - t, 2)
        checks.extend(rows)
        if not keep_going and any(r["verdict"] == "fail" and r.get("counts", True) for r in rows):
            stopped = stage
    summary, verdict = summarize(checks, ctx.criteria)
    if verdict in ("pass", "pass (reference layer)") and set(chosen) != set(order):
        verdict = "incomplete"
    return {"schema": REPORT_SCHEMA, "name": name, "slot": ctx.slot, "option": ctx.option,
            "criteria_sha256": ctx.criteria_sha256, "commit": _git(root, "rev-parse", "HEAD"),
            "code_tree": code_tree(root, name),
            "dirty": bool((_git(root, "status", "--porcelain", "--", "src", "cuda", "tests") or "").strip()),
            "nonce": nonce, "stages": chosen, "stopped_after": stopped,
            "not_run": [s for s in chosen if s not in timing], "seconds": timing,
            "checks": checks, "summary": summary, "verdict": verdict, "environment": _environment(),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "total_seconds": round(time.time() - t0, 1),
            "says": SAYS[verdict]}


SAYS = {
    "pass": "every required gate of level 3 passed against the frozen criteria; the option may be proposed, "
            "a person decides whether it merges and whether it ever becomes a default",
    "fail": "a gate failed against the frozen criteria (see summary.failed)",
    "incomplete": "a required gate has not run or could not be observed here (see summary.required_missing)",
    "pass (reference layer)": "every required gate that runs on the reference layer passed against the frozen "
                              "criteria; the device gates did not run on this machine (no CUDA device layer; see "
                              "summary.device_deferred): they run on a machine with the CUDA layer or in the "
                              "project's CI before the option merges",
}


def merge(reports: list[dict], root: Path | None = None) -> dict:
    """One report from partial reports of the same commit and the same criteria hash."""
    if not reports:
        raise ValueError("nothing to merge")
    keys = {(r.get("code_tree") or r["commit"], r["criteria_sha256"], r["name"]) for r in reports}
    if len(keys) != 1:
        raise ValueError(f"reports of different code or criteria cannot be merged: {sorted(map(str, keys))}")
    by_stage = {}
    for i, r in enumerate(reports):            # every row is kept, with the part (and backend) it came from
        backend = (r.get("environment") or {}).get("backend")
        for c in r["checks"]:
            by_stage.setdefault(c["gate"], []).append({**c, "part": i, "backend": backend})
    order = load_slots()["pipeline"]
    checks = [c for g in order if g in by_stage for c in by_stage[g]]
    checks += [c for g, cs in by_stage.items() if g not in order for c in cs]
    first = reports[0]
    if root is not None:
        crit, _ = load_criteria(root, first["name"])
    else:
        crit = {"device": {"paths": ["core3d"]}} if any(c["gate"] == "cuda.lockstep" and c["verdict"] != "n/a"
                                                       for c in checks) else {}
    summary, verdict = summarize(checks, crit)
    return {**{k: first.get(k) for k in ("schema", "name", "slot", "option", "criteria_sha256", "code_tree")},
            "commits": sorted({str(r["commit"]) for r in reports}),
            "dirty": any(r.get("dirty") for r in reports), "nonce": [r["nonce"] for r in reports],
            "parts": [{"stages": r["stages"], "environment": r["environment"], "created_utc": r["created_utc"],
                       "verdict": r["verdict"]} for r in reports],
            "checks": checks, "summary": summary, "verdict": verdict, "says": SAYS[verdict],
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


# ------------------------------------------------------------------------------------------- command line

def _print(obj, out: Path | None = None) -> None:
    text = json.dumps(obj, indent=1, default=str)
    print(text)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fluidcraft operator", description="level 3: core operator options, frozen "
                                 "criteria and the gate pipeline")
    ap.add_argument("--root", type=Path, default=None, help="repository root (default: found from the current folder)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("slots", help="print the slot table")
    p = sub.add_parser("init", help="write cases/<name>/criteria.json and criteria.md and freeze them")
    p.add_argument("name")
    p.add_argument("--slot", required=True)
    p.add_argument("--option", required=True, help="the name the option will have in the slot's registry")
    p.add_argument("--draft", action="store_true", help="write without freezing (then edit, then 'freeze')")
    p = sub.add_parser("freeze", help="hash the criteria and make them read-only")
    p.add_argument("name")
    p = sub.add_parser("refreeze", help="a signed revision of frozen criteria that were changed")
    p.add_argument("name")
    p.add_argument("--reason", required=True, help="why the criteria changed")
    p.add_argument("--signer", required=True, choices=SIGNERS,
                   help="the role that signs: owner (needed when a normative field changed) or lead (wording only)")
    p.add_argument("--no-commit", action="store_true", help="write the revision without committing it")
    p = sub.add_parser("gate", help="run the gate pipeline and print a gate report")
    p.add_argument("name")
    p.add_argument("--stages", default=None, help="comma-separated subset of the pipeline (default: all)")
    p.add_argument("--nonce", type=int, default=None, help="seed of the held-out checks (default: random)")
    p.add_argument("--suite-run", type=Path, default=None, help="run directory of the full suite (option.off)")
    p.add_argument("--run-suite", action="store_true", help="run the full suite here for option.off (sharded over "
                   "the GPUs present; hours on one GPU: see fluidcraft plan --scope operator)")
    p.add_argument("--suite-dir", type=Path, default=None, help="where --run-suite keeps its run directory")
    p.add_argument("--suite-gpus", default=None, help="comma-separated GPU ids for the shards (default: all present)")
    p.add_argument("--baseline-passed", type=int, default=None, help="passed count of the baseline suite of the "
                   "judge commit (default: the frozen criteria's option_off.baseline_passed)")
    p.add_argument("--regress-report", action="append", default=[], help="CASE=FILE: a stored full-size report")
    p.add_argument("--regress", choices=("all", "quick", "full"), default="all",
                   help="regress.catalogue: both halves (default), the quick runs only, or the stored full-size "
                        "reports only")
    p.add_argument("--keep-going", action="store_true", help="run every stage even after a failure")
    p.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("merge", help="join partial gate reports of one commit")
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    root = find_root(a.root)
    try:
        if a.cmd == "slots":
            _print(load_slots())
            return 0
        if a.cmd == "init":
            _print(init(root, a.name, a.slot, a.option, a.draft))
            return 0
        if a.cmd == "freeze":
            _print({"name": a.name, **freeze(root, a.name)})
            return 0
        if a.cmd == "refreeze":
            _print(refreeze(root, a.name, a.reason, a.signer, commit=not a.no_commit))
            return 0
        if a.cmd == "merge":
            rep = merge([json.loads(p.read_text(encoding="utf-8")) for p in a.reports], root)
            _print(rep, a.out)
            return EXIT[rep["verdict"]]
        reports = dict(item.split("=", 1) for item in a.regress_report)
        rep = run_gate(root, a.name, stages=a.stages.split(",") if a.stages else None, nonce=a.nonce,
                       keep_going=a.keep_going, suite_run=a.suite_run, regress_reports=reports, regress=a.regress,
                       baseline_passed=a.baseline_passed, run_suite=a.run_suite, suite_dir=a.suite_dir,
                       suite_gpus=a.suite_gpus.split(",") if a.suite_gpus else None)
        _print(rep, a.out)
        return EXIT[rep["verdict"]]
    except (ValueError, FileExistsError, FileNotFoundError) as ex:
        print(json.dumps({"error": str(ex)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
