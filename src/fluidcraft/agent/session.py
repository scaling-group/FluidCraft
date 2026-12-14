"""What the user does on the run page, and what the agent reads of it: the session log of a job folder.

``<jobs>/session/events.jsonl`` holds one line per action, from the page (edits of the case, undo, starts of a
stage, stops, notes, "stop here") and from the agent's own tools (previews and runs it started): ``{n, time,
source, kind, ...}``, ``n`` counting up. ``notes.jsonl`` keeps the notes ("Tell the agent") alone. The tool
``session_events(since)`` returns the lines after ``since``; the skills ask the agent to call it before every reply
and to take the user's page actions as their decisions.

The page's Edit form changes only the declared knobs of the case (``KNOBS`` of its bench case), each checked
against its kind, choices and limits and the case's own check, and writes only the case's own file
``cases/<name>/case.toml`` under the server's root; the file before each edit is kept under ``session/edits/`` for
Undo. Nothing else is written, and no command runs but the same tools the agent calls.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import threading
import time
import tomllib
from pathlib import Path
from .. import case_registry

LOCK = threading.Lock()
CASE_FILE = re.compile(r"^cases/[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}/case\.toml$")
NOTE_MAX = 2000


def folder(workdir) -> Path:
    return Path(workdir) / "session"


def _read(path: Path) -> list:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def log(workdir, source: str, kind: str, **data) -> dict:
    """Append one event (``source`` "page" or "agent")."""
    with LOCK:
        d = folder(workdir)
        d.mkdir(parents=True, exist_ok=True)
        path = d / "events.jsonl"
        old = _read(path)
        ev = {"n": (old[-1]["n"] + 1) if old else 1, "time": round(time.time(), 3), "source": source, "kind": kind,
              **data}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, default=str) + "\n")
        if kind == "note":
            with (d / "notes.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"n": ev["n"], "time": ev["time"], "text": data.get("text", "")}) + "\n")
        return ev


def events(workdir, since: int = 0) -> dict:
    """The events after ``since`` (their ``n``), and the newest ``n``."""
    evs = _read(folder(workdir) / "events.jsonl")
    new = [e for e in evs if int(e.get("n", 0)) > int(since)]
    return {"events": new, "last": evs[-1]["n"] if evs else 0,
            "page_actions": sum(1 for e in new if e.get("source") == "page")}


def chosen_runs(workdir, target: str) -> list:
    """``[{d, seconds, job}]`` of the designs of ``target`` run in one go (a ``score`` job) that ended well here,
    oldest first."""
    out = []
    for e in events(workdir)["events"]:
        if e.get("kind") != "run_design" or len(e.get("jobs") or []) != 1:
            continue
        try:
            rec = json.loads((Path(workdir) / e["jobs"][0] / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError):
            continue
        if rec.get("tool") != "score" or (rec.get("args") or {}).get("spec") != target:
            continue
        if rec.get("exit_code") == 0 and rec.get("started") and rec.get("ended"):
            out.append({"d": e.get("d"), "seconds": rec["ended"] - rec["started"], "job": rec["id"]})
    return out


# ------------------------------------------------------------------------------------------------- the case file

def case_path(root: Path, target: str | None) -> Path | None:
    """The case's own file when ``target`` is ``cases/<name>/case.toml`` under ``root`` (else None)."""
    if not target:
        return None
    root = Path(root).resolve()
    p = (root / target).resolve() if not Path(target).is_absolute() else Path(target).resolve()
    try:
        rel = p.relative_to(root).as_posix()
    except ValueError:
        return None
    return p if CASE_FILE.match(rel) and p.is_file() else None


def _declared(bench: str):
    from ..harness import knobs as knobs_mod

    module, case = bench.split(".", 1)
    return knobs_mod.declaration(case_registry.module(module), case) or []


def _check(bench: str, vals: dict) -> list:
    from ..harness import ladder

    info = ladder.staged(bench)
    return list(info["check"](vals)) if info and info.get("check") else []


def form(root: Path, target: str | None) -> dict | None:
    """The Edit form of the case: each declared knob with its value, kind, limits, choices and doc."""
    from ..harness import knobs as knobs_mod
    from ..harness import spec as spec_mod

    path = case_path(root, target)
    if path is None:
        return None
    cs = spec_mod.load(path)
    declared = _declared(cs.bench)
    res = knobs_mod.resolve(declared, cs.spec(), False, {})
    fields = []
    for k in declared:
        if k.env_only or k.kind == "bool":
            continue
        v = res.values.get(k.name)
        fields.append({"name": k.name, "kind": k.kind, "value": knobs_mod._plain(v), "default":
                       knobs_mod._plain(k.default), "limits": knobs_mod._plain(k.limits), "choices":
                       knobs_mod._plain(k.choices), "doc": k.doc, "role": k.role, "set": k.name in cs.knobs})
    return {"file": path.relative_to(Path(root).resolve()).as_posix(), "case": cs.bench, "fields": fields}


def _toml(v) -> str:
    from ..harness import spec as spec_mod

    return spec_mod._toml_value(v)


def set_knobs(text: str, changes: dict) -> str:
    """``text`` (a case.toml) with ``changes`` (name -> value) written into its ``[knobs]`` table, every other
    line kept as it is."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "[knobs]"), None)
    if start is None:
        lines += ["", "[knobs]"]
        start = len(lines) - 1
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    todo = dict(changes)
    for i in range(start + 1, end):
        m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", lines[i])
        if m and m.group(1) in todo:
            if lines[i].count("[") != lines[i].count("]"):
                raise ValueError(f"knob {m.group(1)} spans several lines in the file; edit it there")
            lines[i] = f"{m.group(1)} = {_toml(todo.pop(m.group(1)))}"
    last = end
    while last > start + 1 and not lines[last - 1].strip():
        last -= 1
    lines[last:last] = [f"{k} = {_toml(v)}" for k, v in todo.items()]
    return "\n".join(lines) + "\n"


def edit(root: Path, workdir, target: str, raw: dict) -> dict:
    """Check ``raw`` (knob name -> the form's text) and, when every value is valid, write the case's file.
    Returns ``{"ok", "errors", "diff", "file"}``; nothing is written when anything is wrong."""
    from ..harness import knobs as knobs_mod
    from ..harness import spec as spec_mod

    path = case_path(root, target)
    if path is None:
        return {"ok": False, "errors": {"": "the page edits a case.toml under cases/<name>/ only; this setup has "
                                           "none (ask the agent to write one)"}}
    if not isinstance(raw, dict) or not raw or len(raw) > 64:
        return {"ok": False, "errors": {"": "no changes"}}
    with LOCK:
        text = path.read_text(encoding="utf-8")
        cs = spec_mod.load(path)
        declared = {k.name: k for k in _declared(cs.bench)}
        before = knobs_mod.resolve(list(declared.values()), cs.spec(), False, {}).values
        errors, changes = {}, {}
        for name, value in raw.items():
            k = declared.get(name)
            if k is None or k.env_only:
                errors[str(name)[:64]] = "not a knob of this case"
                continue
            if not isinstance(value, (str, int, float)) or isinstance(value, bool) or len(str(value)) > 200:
                errors[name] = "not a value"
                continue
            try:
                v = knobs_mod.coerce(k, str(value), from_env=True)
            except ValueError as ex:
                errors[name] = str(ex).replace(f"knob {name}: ", "")
                continue
            if knobs_mod._plain(v) != knobs_mod._plain(before.get(name)):
                changes[name] = knobs_mod._plain(v)
        if errors:
            return {"ok": False, "errors": errors}
        if not changes:
            return {"ok": False, "errors": {"": "nothing changed"}}
        after = dict(before, **{k: (tuple(v) if isinstance(v, list) else v) for k, v in changes.items()})
        problems = _check(cs.bench, after)
        if problems:
            return {"ok": False, "errors": {"": "; ".join(problems)}}
        try:
            new = set_knobs(text, changes)
            doc = tomllib.loads(new)
            spec_mod.parse(doc, path)
            res = spec_mod.validate(spec_mod.parse(doc, path), list(declared.values()), False, {})
        except (ValueError, tomllib.TOMLDecodeError) as ex:
            return {"ok": False, "errors": {"": str(ex)}}
        if res.problems:
            return {"ok": False, "errors": {"": "; ".join(res.problems)}}
        d = folder(workdir) / "edits"
        d.mkdir(parents=True, exist_ok=True)
        n = 1 + max([int(p.stem) for p in d.glob("[0-9][0-9][0-9][0-9].toml")] or [0])
        (d / f"{n:04d}.toml").write_text(text, encoding="utf-8")
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(new, encoding="utf-8")
        tmp.replace(path)
        diff = [{"knob": k, "before": knobs_mod._plain(before.get(k)), "after": v} for k, v in changes.items()]
        (d / f"{n:04d}.json").write_text(json.dumps({"file": path.name, "diff": diff, "after_sha256":
                                                     hashlib.sha256(new.encode("utf-8")).hexdigest()}),
                                         encoding="utf-8")
    return {"ok": True, "errors": {}, "diff": diff, "edit": n,
            "file": path.relative_to(Path(root).resolve()).as_posix()}


def undo(root: Path, workdir, target: str) -> dict:
    """Put back the case's file as it was before the newest page edit (refused when the file changed since)."""
    path = case_path(root, target)
    d = folder(workdir) / "edits"
    if path is None or not d.is_dir():
        return {"ok": False, "errors": {"": "nothing to undo"}}
    with LOCK:
        done = [int(p.stem) for p in d.glob("[0-9][0-9][0-9][0-9].json")]
        if not done:
            return {"ok": False, "errors": {"": "nothing to undo"}}
        n = max(done)
        meta = json.loads((d / f"{n:04d}.json").read_text(encoding="utf-8"))
        now = path.read_text(encoding="utf-8")
        if hashlib.sha256(now.encode("utf-8")).hexdigest() != meta.get("after_sha256"):
            return {"ok": False, "errors": {"": "the file changed after that edit (the agent or you edited it); "
                                                 "not undone"}}
        old = (d / f"{n:04d}.toml").read_text(encoding="utf-8")
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(old, encoding="utf-8")
        tmp.replace(path)
        (d / f"{n:04d}.json").rename(d / f"{n:04d}.undone.json")
    return {"ok": True, "errors": {}, "diff": [{"knob": x["knob"], "before": x["after"], "after": x["before"]}
                                               for x in meta.get("diff", [])], "undone": n}


def last_edit(workdir) -> dict | None:
    d = folder(workdir) / "edits"
    done = sorted(int(p.stem) for p in d.glob("[0-9][0-9][0-9][0-9].json")) if d.is_dir() else []
    if not done:
        return None
    meta = json.loads((d / f"{done[-1]:04d}.json").read_text(encoding="utf-8"))
    return {"edit": done[-1], "diff": meta.get("diff", [])}


# ------------------------------------------------------------------------------------------------- the job runner of a folder

OWNER = "server.json"


def owner(workdir) -> dict | None:
    """The live process that runs the jobs of ``workdir`` (another one than this), or None: a second job runner
    over the same folder would take the first one's queued jobs for lost and number its own jobs anew."""
    import os

    try:
        rec = json.loads((Path(workdir) / OWNER).read_text(encoding="utf-8"))
        pid = int(rec["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    import socket

    host = rec.get("host")
    if host and host != socket.gethostname():
        # a session on another machine over a shared folder (a GPU node of a cluster, its page forwarded to this
        # machine): its process cannot be seen from here, so it counts as running while its page answers here
        return rec if _answers(rec.get("url")) else None
    if pid == os.getpid():
        return None
    from .jobs import _alive

    return rec if _alive(pid) else None


def _answers(url) -> bool:
    """Whether the run page at ``url`` (with its token) answers from this machine."""
    if not url:
        return False
    import urllib.request
    from urllib.parse import parse_qs, urlparse

    u = urlparse(url)
    token = (parse_qs(u.query).get("token") or [""])[0]
    try:
        with urllib.request.urlopen(f"{u.scheme}://{u.netloc}/api/state?token={token}", timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001 - not reachable from here
        return False


def claim(workdir, what: str, **extra) -> None:
    """Record this process as the one that runs the jobs of ``workdir`` (``extra``: its run page ``url``, with the
    token ``fluidcraft call`` uses, and its ``level``), with this machine's name."""
    import os
    import socket

    Path(workdir).mkdir(parents=True, exist_ok=True)
    (Path(workdir) / OWNER).write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "what": what,
                                                   "time": time.time(), **extra}), encoding="utf-8")


# ------------------------------------------------------------------------------------------------- the page's actions

class PageActions:
    """The run page's buttons, through the same tools the agent calls (``toolbox``: an
    :class:`fluidcraft.agent.tools.Toolbox` of the same job folder)."""

    def __init__(self, toolbox):
        self.toolbox = toolbox
        self._starting = threading.Lock()

    @property
    def workdir(self) -> Path:
        return self.toolbox.jobs.workdir

    def _target(self) -> str | None:
        try:
            latest = json.loads((self.workdir / "previews" / "latest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return latest.get("target")

    def __call__(self, body: dict) -> tuple[int, dict]:
        action = body.get("action") if isinstance(body, dict) else None
        target = self._target()
        root = self.toolbox.root
        if action == "note":
            text = body.get("text")
            if not isinstance(text, str) or not text.strip() or len(text) > NOTE_MAX:
                return 400, {"error": f"a note is 1 to {NOTE_MAX} characters"}
            stage = str(body.get("stage") or "")[:16]
            return 200, {"ok": True, "event": log(self.workdir, "page", "note", text=text.strip(), stage=stage)}
        if action == "output":
            from ..harness import ladder

            vals, errors = ladder.output_check(body.get("output") if isinstance(body.get("output"), dict) else {})
            if errors or not vals:
                return 400, {"ok": False, "errors": errors or {"": "no output interval given"}}
            cur = ladder.save_output(self.workdir, vals)
            log(self.workdir, "page", "output", output=cur)
            return 200, {"ok": True, "output": cur}
        if action == "stop_here":
            return 200, {"ok": True, "event": log(self.workdir, "page", "stop_here",
                                                  stage=str(body.get("stage") or "")[:16])}
        if target is None:
            return 409, {"error": "no setup preview yet"}
        if action in ("edit", "undo"):
            out = edit(root, self.workdir, target, body.get("knobs")) if action == "edit" else \
                undo(root, self.workdir, target)
            if not out["ok"]:
                return 400, out
            pv = self.toolbox._preview(target)
            log(self.workdir, "page", action, file=out.get("file") or target, diff=out["diff"],
                preview=pv.get("preview"))
            return 200, dict(out, preview=pv.get("preview"), preview_error=pv.get("error"))
        if action == "run_design":
            with self._starting:
                busy = self._busy("run_design")
                if busy:
                    return 409, {"error": f"{busy} is already queued or running; stop it or wait for its end"}
                d = body.get("d")
                if d is not None and (not isinstance(d, int) or isinstance(d, bool) or not 0 < d <= 4096):
                    return 400, {"error": "d is a grid of the design (a whole number)"}
                try:
                    return 200, self.toolbox._run_design(target, d, "page")
                except ValueError as ex:
                    return 400, {"error": str(ex)}
        if action in ("look", "extend", "refine", "long", "certify"):
            with self._starting:                      # one start at a time: a double click starts nothing twice
                busy = self._busy(action)
                if busy:
                    return 409, {"error": f"{busy} is already queued or running; stop it or wait for its end"}
                return self._start(action, target, body)
        return 400, {"error": f"unknown action {str(action)[:40]!r}"}

    def _busy(self, action: str) -> str | None:
        """A job of this server that is queued or running and that a new start of ``action`` would duplicate:
        any stage run (look, refine, certify), except a running first look for an extension (which waits for
        its end) unless an extension is already waiting."""
        live = []
        for d in sorted(self.workdir.glob("job-*")):
            try:
                rec = json.loads((d / "job.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if rec.get("tool") in ("look", "refine", "certify") and not (d / "exit.json").exists() \
                    and rec.get("status") in ("queued", "running"):
                live.append((d.name, rec.get("tool"), (rec.get("args") or {}).get("stage")))
        if action == "extend" and live and all(t == "look" for _, t, _ in live):
            return None
        return live[0][0] if live else None

    def _start(self, action: str, target: str, body: dict) -> tuple[int, dict]:
        if action == "look":
            return self._started(self.toolbox._look(target, 0), "first_look", {})
        if action == "certify":
            return self._started(self.toolbox._certify_case(target), "certify", {})
        d, duration = body.get("d"), body.get("duration")
        if isinstance(d, bool) or not isinstance(d, int) or not 2 <= d <= 1024:
            return 400, {"error": "d must be a whole number of cells per length from 2 to 1024"}
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) \
                or not 0 < duration <= 10000:
            return 400, {"error": "duration must be a number above 0 and at most 10000"}
        try:
            job = self.toolbox._refine(target, d, float(duration), None, action, 0)
        except ValueError as ex:
            return 400, {"error": str(ex)}
        return self._started(job, action, {"d": d, "duration": float(duration)})
    def _started(self, job: dict, stage: str, args: dict) -> tuple[int, dict]:
        jid = job.get("job_id") or job.get("id")
        if not jid:
            log(self.workdir, "page", "error", stage=stage, error=str(job.get("error") or job)[:500])
            return 409, {"error": str(job.get("error") or job.get("reason") or "not started")[:500]}
        log(self.workdir, "page", "start", stage=stage, job=jid, **args)
        return 200, {"ok": True, "job": jid}
