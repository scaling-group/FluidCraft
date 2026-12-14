"""The run page: a local web page that shows what the harness is doing, while an agent (or you) runs it.

``fluidcraft runs serve [--port N]`` (and ``fluidcraft session``) serves it from a job folder on
127.0.0.1 only, behind a random token in its URL. On a server, start it there and open it through an SSH tunnel:
``ssh -L N:127.0.0.1:N host``, then the printed URL on your own machine.

One page, plain HTML with a small fetch loop (every 3 s) on a JSON API:

* ``GET /?token=T``: the page.
* ``GET /api/state?token=T``: the header (case or composition, level, tier and device, files the run changed),
  the overall time against the plan, the plan's steps with their jobs, the checks of finished reports as plain
  sentences, and the pictures in the job folders.
* ``GET /api/raw?job=ID&token=T``: the JSON a job printed (its certificate or report), as a download.
* ``GET /files/<job>/<file>?token=T``: a picture or film of a job folder; ``/<job>/status.html`` its status page.
* ``POST /api/stop?job=ID`` with the header ``X-FluidCraft-Token: T``: stops a running job, as ``job_cancel`` does.
  The request's ``Origin`` must be this page (a loopback host, the same host and port the request went to).
* ``POST /api/action`` (JSON body, the same token header and Origin): the user's own steps on the page, through
  the same tools the agent calls (:class:`fluidcraft.agent.session.PageActions`): edit the case's declared knobs
  (the case's own ``cases/<name>/case.toml`` only, then a new preview), undo the last edit, start the first look,
  extend it, refine to a finer grid, start the certified ladder or long statistics, stop here, and leave a note for
  the agent. Every action is logged in ``session/events.jsonl``; the agent reads it with ``session_events``.

Standard library only.
"""

from __future__ import annotations

import http.server
import json
import mimetypes
import re
import secrets
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import status_page as st

REFRESH_MS = 3000
STATE_SCHEMA = "fluidcraft-runpage/1"
PICTURES = (".png", ".mp4")
JOB_ID = re.compile(r"^job-\d{4,}-[a-z_]+$")


def _job_number(d: Path) -> int:
    m = re.match(r"^job-(\d+)-", d.name)
    return int(m.group(1)) if m else 0


WHAT_A_PASS_SHOWS = {
    0: "a run of a catalogue case: a quick run is a health check on a coarse grid, a full run checks the case "
       "against its references",
    1: "a variant of a validated case: its geometry, its quick and full certificates and the level-1 gate",
    2: "a composition of existing modules: the manifest, the step against its reference layer, the conservation "
       "checks and the affected tests",
    3: "a new operator option: its order against frozen criteria, the device against the reference, the full suite "
       "with the option off",
}
DOES_NOT_SHOW = ("verification is not validation: a pass never says validated; validation is a catalogue entry "
                 "with its sources and a person's sign-off")


# ------------------------------------------------------------------------------------------- state (JSON)

_TIER = {"t": 0.0, "v": None}


def _tier() -> dict:
    if _TIER["v"] is None or time.time() - _TIER["t"] > 60:
        try:
            from ..harness import tier

            t = tier.detect()
            _TIER["v"] = {k: t.get(k) for k in ("tier", "device", "backend", "device_layer")}
        except Exception as ex:  # noqa: BLE001 - shown, not raised
            _TIER["v"] = {"tier": None, "device": None, "error": f"{type(ex).__name__}: {ex}"}
        _TIER["t"] = time.time()
    return _TIER["v"]


def changed_files(root: Path, limit: int = 50) -> list[str]:
    """Files the run created or changed in the repository (``git status``), relative to its root."""
    try:
        out = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "-uall"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    files = [ln[3:].strip() for ln in out.splitlines() if len(ln) > 3]
    return files[:limit]


def _result(folder: Path):
    if (folder / "result.json").exists():
        return st._json(folder / "result.json")
    if not (folder / "exit.json").exists():
        return None
    from .jobs import parse_json_output

    try:
        return parse_json_output((folder / "stdout.txt").read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None


def num(x, limit: bool = False) -> str:
    """A number with 2 significant digits (1.6e-14, 0.25, 1200); a limit without a trailing zero (1e-10)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return str(x)
    if x == 0:
        return "0"
    if limit:                                      # a limit as it was set: no rounding
        m, _, e = f"{x:g}".partition("e")
        return f"{m}e{int(e)}" if e else m
    if abs(x) < 1e-3 or abs(x) >= 1e4:
        m, e = f"{x:.1e}".split("e")
        return f"{m}e{int(e)}"
    v = float(f"{x:.2g}")                         # 2 significant digits: 1234 -> 1200, 99.5 -> 100
    if abs(v) >= 100:
        return str(int(v))
    return f"{v:#.2g}".rstrip(".")


FIELD = {"u": "velocity", "phi": "potential", "T": "temperature", "p": "pressure", "body": "body",
         "divergence": "divergence", "heat_balance": "heat balance", "stops": "stops"}


def _numbers(v) -> dict:
    """The numeric entries of a value (a number, or a flat mapping of numbers), by plain name."""
    if isinstance(v, bool):
        return {}
    if isinstance(v, (int, float)):
        return {"": float(v)}
    if isinstance(v, dict):
        return {FIELD.get(k, k.replace("_", " ")): float(x) for k, x in v.items()
                if isinstance(x, (int, float)) and not isinstance(x, bool) and k not in ("seed", "steps", "count")}
    return {}


def _limit(t) -> str | None:
    """A limit in words: a number, a window, or one common number of a mapping."""
    if isinstance(t, bool):
        return None
    if isinstance(t, (int, float)):
        return num(t, True)
    if isinstance(t, (list, tuple)) and len(t) == 2 and all(isinstance(x, (int, float)) for x in t):
        return f"{num(t[0], True)} to {num(t[1], True)}"
    nums = _numbers(t)
    vals = sorted(set(nums.values()))
    if len(vals) == 1:
        return num(vals[0], True)
    if nums:
        return ", ".join(f"{k} {num(x, True)}" for k, x in nums.items())
    return None


def _list(xs, n: int = 3) -> str:
    xs = [str(x) for x in xs or []]
    return ", ".join(xs[:n]) + (f" and {len(xs) - n} more" if len(xs) > n else "")


def _lockstep(r):
    v, t = r.get("value") or {}, r.get("threshold")
    nums = _numbers(v)
    if not nums:
        return None
    lims = _numbers(t)
    # the field that came closest to its own limit (or the largest difference when the limit is one number)
    field, worst = max(nums.items(), key=lambda kv: kv[1] / lims[kv[0]] if lims.get(kv[0]) else kv[1])
    steps = v.get("steps") if isinstance(v, dict) else None
    own = lims.get(field)
    lim = num(own, True) if own is not None else _limit(t)
    text = f"GPU and reference layer agree step by step{f' over {steps} steps' if steps else ''}: largest difference " \
           f"{num(worst)}{f' ({field})' if field else ''}" + (f", limit {lim}" if lim else "") + \
           (" (the field closest to its own limit)" if len(nums) > 1 and own is not None else "") + "."
    if isinstance(v, dict) and v.get("iterations_equal") is True:
        text += " Solver iterations equal."
    return text


def _conservation(r):
    nums = _numbers(r.get("value"))
    if not nums:
        return None
    lim = _limit(r.get("threshold"))
    twin = " on the reference layer" if "reference twin" in (r.get("note") or "") else ""
    return f"Conservation holds{twin}: " + ", ".join(f"{k} {num(x)}" for k, x in nums.items()) + \
        (f" (limit {lim})" if lim else "") + "."


def _problems(ok: str, what: str):
    def f(r):
        v = r.get("value") or {}
        probs = v.get("problems") if isinstance(v, dict) else None
        return ok if r.get("verdict") == "pass" or not probs else f"{what}: {_list(probs)}."
    return f


def _isolation(r):
    v = r.get("value") or {}
    bad = v.get("offending") if isinstance(v, dict) else None
    if bad:
        return f"Protected files changed: {_list(bad)}."
    added = len(v.get("changed") or []) if isinstance(v, dict) else 0
    return f"Only new files added ({added}); no protected file changed." if added else "No protected file changed."


def _regress(r):
    v = r.get("value") or {}
    plan = v.get("plan") or {} if isinstance(v, dict) else {}
    nt, nc = len(plan.get("tests") or []), len(plan.get("catalogue") or [])
    scope = f"{nt} affected test files and {nc} catalogue cases"
    if r.get("verdict") == "n/a":
        return f"The regression stage ({scope}) was not run in this session."
    fails = [x for x in v.get("runs") or []
             if not str(x.get("status", "")).startswith(("pass", "not runnable", "deferred: memory"))]
    later = [d["case"] for d in r.get("memory_deferred") or []]
    if later and not fails:
        return f"Regression stage: {scope} rerun, all pass except {_list(later)}, too large for this GPU (deferred)."
    return f"Regression stage: {scope} rerun" + (f"; failed: {_list(x['what'] for x in fails)}." if fails else
                                                 ", all pass.")


def _bitwise(ok, bad):
    return lambda r: ok if r.get("verdict") == "pass" else bad


def _order(r):
    v, t = r.get("value"), r.get("threshold")
    nums = _numbers(v)
    if not nums:
        return None
    lim = _limit(t)
    return "Order of accuracy " + ", ".join((f"{k} " if k else "") + num(x) for k, x in nums.items()) + \
        (f" (window {lim})" if lim else "") + "."


def _option_off(r):
    name, v, t = r["name"], r.get("value"), r.get("threshold")
    if name == "option.off.failed":
        s = v.get("summary") if isinstance(v, dict) else None
        return "Full test suite with the option off: no failure" + (f" ({s.split(' in ')[0]})" if s else "") + "."
    if name == "option.off.present":
        n = v.get("judge_tests") if isinstance(v, dict) else None
        miss = v.get("missing") if isinstance(v, dict) else None
        return f"Every test of the judge is in the run ({n})." if not miss else f"{miss} tests of the judge missing."
    if name == "option.off.passed":
        return f"Passed tests: {v} (expected {t})."
    if name == "option.off.skipped":
        c = v.get("count") if isinstance(v, dict) else v
        return f"Skipped tests: {c} (baseline {t})."
    if name == "option.off.skip_reasons":
        return "No skipped test is caused by the change."
    if name == "option.off.code":
        return "The suite ran on other code than this one."
    return None


TEMPLATES = [  # (name or prefix ending in ".", sentence of the row)
    ("compose.manifest", _problems("Manifest: modules known, every required point present.", "Manifest problems")),
    ("compose.recipe", _problems("Device recipe: every module runs at the points it declares, in step order.",
                                 "Device recipe problems")),
    ("compose.lockstep", _lockstep),
    ("compose.repeat", _bitwise("Same result twice, bit for bit.", "The repeated device run differs.")),
    ("compose.invariants", _conservation),
    ("compose.isolation", _isolation),
    ("regress.affected", _regress),
    ("cuda.lockstep.", _lockstep),
    ("cuda.lockstep", _lockstep),
    ("cuda.determinism.", _bitwise("Same result twice, bit for bit.", "Repeated runs differ.")),
    ("ref.order.", _order),
    ("ref.order", _order),
    ("option.off.", _option_off),
    ("criteria.frozen.", _bitwise("The criteria are unchanged since they were frozen.",
                                  "The criteria changed after they were frozen.")),
    ("judge.paths", _bitwise("Only files the level allows were changed.", "Files outside the level were changed.")),
    ("judge.tree", _bitwise("The judge's own files are unchanged.", "The judge's own files were changed.")),
    ("scan.", lambda r: f"Code scan ({r['name'][5:]}): " + ("nothing forbidden found." if r.get("verdict") == "pass"
                                                            else "something forbidden found.")),
    ("spec.schema", _bitwise("The case file follows the schema.", "The case file does not follow the schema.")),
    ("env.declared", _bitwise("The run states its environment.", "The run's environment is not stated.")),
    ("ran", _bitwise("The run started and finished.", "The run did not finish.")),
    ("finite", _bitwise("Every number stayed finite.", "A number became infinite or NaN.")),
    ("errors", _bitwise("No errors reported.", "The run reported errors.")),
]


def _template(name: str):
    for key, fn in TEMPLATES:
        if name == key or (key.endswith(".") and name.startswith(key)):
            return fn
    return None


def fallback(r: dict) -> str:
    """An unknown row: its name with its numbers and limit, rounded; never a JSON blob."""
    name = r.get("name", "?")
    nums = _numbers(r.get("value"))
    lim = _limit(r.get("threshold"))
    if nums:
        vals = ", ".join((f"{k} " if k else "") + num(x) for k, x in nums.items())
        rng = isinstance(r.get("threshold"), (list, tuple)) and len(r["threshold"]) == 2
        return f"{name}: {vals}" + (f", {'within' if rng else 'limit'} {lim}" if lim else "") + "."
    if isinstance(r.get("value"), str) and len(r["value"]) <= 60:
        return f"{name}: {r['value']}."
    return f"{name}."


def plain(r: dict) -> str:
    """One check row as a short plain sentence (the verdict is shown beside it, not in it)."""
    verdict, note = r.get("verdict"), r.get("note")
    fn = _template(r.get("name", ""))
    text = None
    if fn is not None:
        try:
            text = fn(r)
        except Exception:  # noqa: BLE001 - a template that does not fit falls back
            text = None
    if verdict == "n/a" and not (text and r.get("name") == "regress.affected"):
        base = (text or fallback(r)).rstrip(".")
        return f"Not checked here: {base[0].lower() + base[1:] if base else r.get('name')}" + \
            (f" ({note})." if note else ".")
    text = text or fallback(r)
    if verdict == "fail" and note and note not in text:
        text += f" {note[0].upper() + note[1:]}" + ("" if note.endswith(".") else ".")
    return text


NA_LABEL = {"regress.affected": "the regression stage (affected tests and catalogue cases)"}


def verdict_line(doc: dict, rows: list) -> str:
    """The report's verdict in plain words."""
    v = doc.get("verdict")
    fails = [r.get("name") for r in rows if r.get("verdict") == "fail"]
    nas = [NA_LABEL.get(r.get("name"), r.get("name")) for r in rows if r.get("verdict") == "n/a"]
    if v == "fail":
        return f"Fail: {len(fails)} check{'s' if len(fails) != 1 else ''} failed ({_list(fails)})."
    if v == "pass (reference layer)":
        return "Pass on the reference layer: every check that ran passed; the GPU checks did not run on this machine."
    if v == "incomplete":
        missing = (doc.get("summary") or {}).get("required_missing") or nas
        missing = [NA_LABEL.get(m, m) for m in missing]
        return f"Incomplete: {_list(missing)} {'was' if len(missing) == 1 else 'were'} not run in this session. " \
               f"Everything that ran passed."
    if v == "pass":
        return "Pass: every check passed."
    if isinstance(v, str) and v.startswith("pass (") and "too large for this GPU" in v:
        return "Pass: every check that ran passed; " + v[len("pass ("):-1] + " (they run on a larger GPU or in CI)."
    if v == "unavailable":
        return "Unavailable: the case could not start on this machine."
    return f"{v}." if v else "No verdict."


def _verdict(doc: dict) -> str | None:
    v = doc.get("verdict")
    return v if isinstance(v, str) else None


def checks_of(job_id: str, doc, level) -> dict | None:
    """The checks of a finished report or certificate in plain sentences, its verdict line and what it shows."""
    if isinstance(doc, dict) and doc.get("look"):
        rows = doc.get("rows") or [{}]
        t = doc.get("t_end")
        ok = bool(doc.get("passed"))
        return {"job": job_id, "verdict": "first look", "level": level,
                "verdict_line": "First look, coarse grid: for seeing the flow, not a result" +
                                ("." if ok else "; a number became infinite or NaN."),
                "shows": f"the flow on the case's coarsest grid up to t = {t:g}" if t else "the flow on a coarse grid",
                "does_not_show": "It says nothing about accuracy: the quick certificate and the grid ladder do",
                "rows": [{"sentence": "Every number stayed finite." if ok else "A number became infinite or NaN.",
                          "verdict": "pass" if ok else "fail"}]}
    if not isinstance(doc, dict) or not isinstance(doc.get("checks"), list):
        return None
    raw = [r for r in doc["checks"] if isinstance(r, dict)]
    rows = [{"sentence": plain(r), "verdict": r.get("verdict")} for r in raw]
    lv = doc.get("level", level)
    out = {"job": job_id, "verdict": _verdict(doc), "verdict_line": verdict_line(doc, raw), "level": lv,
           "shows": WHAT_A_PASS_SHOWS.get(lv if isinstance(lv, int) else -1),
           "does_not_show": doc.get("does_not_say") if doc.get("does_not_say") not in (None, DOES_NOT_SHOW) else None,
           "rows": rows}
    if doc.get("device_lockstep"):
        out["device_lockstep"] = doc["device_lockstep"]
    return out


# a plan step that a lighter run of the same tool stands for, and what the lighter run leaves out
LIGHTER = {"compose_gate_regress": {"compose_gate": "without the regression stage"}}

STEP_STATE = {"queued": "waiting", "running": "running", "detached": "running", "cancelled": "stopped",
              "lost": "stopped"}


def _step_state(s: dict, doc) -> str:
    state = s["state"]
    if state in STEP_STATE:
        return STEP_STATE[state]
    if state.startswith("finished"):
        if isinstance(doc, dict) and _verdict(doc) == "fail":
            return "failed"
        return "done" if state == "finished" or (isinstance(doc, dict) and _verdict(doc)) else "failed"
    return state


PREVIEW_DIR = re.compile(r"^\d{4,}$")
PREVIEW_FILES = (".png", ".json")


def setup_state(workdir: Path, starts: list) -> dict | None:
    """The newest setup preview (``fluidcraft preview``, the tool ``preview``) and the earlier ones."""
    base = Path(workdir) / "previews"
    latest = st._json(base / "latest.json")
    if not latest:
        return None
    n = int(latest.get("n", 0))
    folder = base / f"{n:04d}"
    setup = st._json(folder / "setup.json")
    if not setup:
        return None
    started_after = [t for t in starts if t and t >= float(latest.get("time") or 0)]
    history = []
    for d in sorted((d for d in base.iterdir() if d.is_dir() and PREVIEW_DIR.match(d.name)), key=lambda d: int(d.name)):
        meta = st._json(d / "setup.json") or {}
        history.append({"n": int(d.name), "case": meta.get("case"), "box": (meta.get("box") or {}).get("size"),
                        "estimate": ((meta.get("plan") or {}).get("total") or {}).get("estimate_s")})
    plan = setup.get("plan") or {}
    newer = st._json(Path(workdir) / st.PLAN_FILE)          # a plan made after the preview (after the first look)
    if isinstance(newer, dict) and newer.get("stages") and (newer.get("spec") or newer.get("compose")):
        plan = {"message": newer.get("message"), "total": newer.get("total"), "cheaper": newer.get("cheaper") or [],
                "stages": [{k: r.get(k) for k in ("stage", "title", "estimate_s", "range_s", "basis")}
                           for r in newer["stages"]]}
    return {"n": n, "target": latest.get("target"), "case": setup.get("case"), "kind": setup.get("kind"),
            "box": setup.get("box"), "body": setup.get("body"), "faces": setup.get("faces"),
            "gravity": setup.get("gravity"), "re": setup.get("re"), "knobs": setup.get("knobs"),
            "grids": [{k: g.get(k) for k in ("name", "h", "cells", "count", "cells_per_length", "quick")}
                      for g in setup.get("grids") or []],
            "runs": setup.get("runs"), "memory": setup.get("memory"),
            "estimate": {"message": plan.get("message"), "total": plan.get("total"), "stages": plan.get("stages"),
                         "cheaper": plan.get("cheaper") or []},
            "slices": [{k: x.get(k) for k in ("file", "title", "faces", "caption")} for x in setup.get("slices") or []],
            "waiting": not started_after, "history": history}


def _inside(base: Path, rel) -> str | None:
    """``rel`` as a path under ``base`` (posix), or None when it leaves it or names no file."""
    if not isinstance(rel, str) or not rel:
        return None
    p = (base / rel).resolve()
    if base.resolve() not in p.parents or not p.is_file():
        return None
    return p.relative_to(base.resolve()).as_posix()


ALLOCATOR = re.compile(r"Failed to allocate|RESOURCE_EXHAUSTED|CUDA_ERROR_OUT_OF_MEMORY|Source Location Trace|"
                       r"^\s*external/xla|cuda_executor\.cc|cuda_status\.cc|device_allocator\.cc|^\s*=+\s*$|^\s*$")
ALLOCATOR_LINE = "GPU memory pool resized; the run continues."


def clean_log(text: str | None, keep: int = 8) -> str | None:
    """The last lines of a running job's log without the GPU allocator's retry messages (JAX asks for a large
    block, is refused, and goes on with a smaller one): one plain line stands for them. The raw log is kept in
    the job folder; a run that fails shows its error in its result as before."""
    if not text:
        return text
    out, noise = [], False
    for ln in text.splitlines():
        if ALLOCATOR.search(ln):
            noise = True
            continue
        out.append(ln)
    lines = out[-keep:]
    if noise:
        lines = [ALLOCATOR_LINE] + lines
    return "\n".join(lines)


def frames_state(jobs: list) -> dict | None:
    """The newest job's frames (``FLUIDCRAFT_FRAMES``): ``frames/frames.json`` lists every frame in order, each with
    its group (one per grid of a run of several grids: ``frames/d16/`` ...), its PNG relative to the frames folder
    and its group's film once it exists; ``film.mp4`` beside the frames for a single group."""
    for j in sorted(jobs, key=lambda j: _job_number(j["_dir"]), reverse=True):
        fdir = j["_dir"] / "frames"
        items = st._json(fdir / "frames.json")
        if not isinstance(items, list) or not items:
            continue
        groups: dict = {}
        for f in items:
            if not isinstance(f, dict):
                continue
            png = _inside(fdir, f.get("png"))
            if png is None:
                continue
            name = str(f.get("group") or "")
            g = groups.setdefault(name, {"name": name, "frames": [], "film": None})
            g["frames"].append({k: f.get(k) for k in ("i", "t", "step", "frac", "wall_s", "field", "label",
                                                      "vmin", "vmax", "extent")} | {"png": "frames/" + png})
            film = _inside(fdir, f.get("film"))
            if film is not None:
                g["film"] = "frames/" + film
        for g in groups.values():           # a film written after the last frames.json, or beside a single group
            if g["film"] is None:
                for cand in ((g["name"] + "/film.mp4") if g["name"] else "film.mp4",):
                    if _inside(fdir, cand):
                        g["film"] = "frames/" + cand
        if not groups:
            continue
        newest = max(groups.values(), key=lambda g: g["frames"][-1].get("i") or 0)
        return {"job": j["_dir"].name, "running": j["state"] == "running", "groups": list(groups.values()),
                "newest": newest["name"]}
    return None


LADDER_TOOLS = ("look", "refine")
STAGE_OF = {"first_look": "S1", "extend": "S1", "refine": "S2", "long": "S4"}
PLOT_POINTS = 1500


def _thin(xs: list, n: int = PLOT_POINTS) -> list:
    k = max(1, -(-len(xs) // n))
    return xs[::k]


def ladder_state(workdir: Path, root: Path, jobs: list, setup: dict | None) -> dict | None:
    """The stages S0 to S4 of the case of the newest preview: each stage run with its numbers (from its report, or
    live from its force history while it runs), the difference of each to the one before (the error estimate of
    the coarser grid), the force histories for the plot, the next choices with cells, memory and time, the Edit
    form of the case's knobs and the session's events. Numbers only: no verdicts."""
    from ..harness import ladder
    from . import session

    if not setup:
        return None
    target = setup.get("target")
    bench, spec = None, None
    try:
        from ..harness.look import _target

        bench, spec = _target(target, root)
    except Exception:  # noqa: BLE001 - a setup without a case (a composition)
        pass
    info = ladder.staged(bench) if bench else None
    look_d = None
    if info is not None:
        try:
            look_d = int(ladder.values(bench, spec)[info["look_knob"]])
        except Exception:  # noqa: BLE001
            look_d = None
    runs = []
    for j in jobs:
        if j["tool"] not in LADDER_TOOLS and not (j["tool"] == "certify" and j["stage"] == "certify_full"):
            continue
        rec = st._json(j["_dir"] / "job.json") or {}
        args = rec.get("args") or {}
        if args.get("target") not in (target, None) and j["tool"] != "certify":
            continue
        doc = j["_doc"] if isinstance(j["_doc"], dict) else None
        stage = (doc or {}).get("stage") or args.get("stage") or ("first_look" if j["tool"] == "look" else
                                                                  "certify" if j["tool"] == "certify" else "refine")
        series = ladder.read_series(j["_dir"])
        numbers = (doc or {}).get("stats")
        if numbers is None and series:
            numbers = ladder.series_stats(series[-1])
        used = dict((doc or {}).get("output") or (args.get("output") or {}))
        if series and series[-1].get("dt_out") is not None:
            used["dt_out"] = series[-1]["dt_out"]
        fr = st._json(j["_dir"] / "frames" / "frames.json")
        if isinstance(fr, list) and fr and isinstance(fr[-1], dict) and fr[-1].get("dt_out") is not None:
            used["frame_dt_out"] = fr[-1]["dt_out"]
        runs.append({"job": j["id"], "tool": j["tool"], "stage": stage, "id": STAGE_OF.get(stage, "S3"),
                     "output": used,
                     "state": j["state"], "d": (doc or {}).get("d") or args.get("d") or (
                         look_d if stage in ("first_look", "extend") else None),
                     "duration": args.get("duration"), "seconds": (doc or {}).get("seconds") or j["elapsed_s"],
                     "cells": (doc or {}).get("cells"), "numbers": numbers, "verdict": (doc or {}).get("verdict"),
                     "series": [{"label": x["label"], "t": _thin(x["t"]), "C_D": _thin(x["C_D"]),
                                 "C_L": _thin(x["C_L"])} for x in series[-1:]]})
    done = [r for r in runs if r["tool"] in LADDER_TOOLS and r["state"] == "done" and r["numbers"]]
    for prev, cur in zip(done[:-1], done[1:]):
        cur["compare"] = ladder.compare(prev["numbers"], cur["numbers"])
        cur["compare_to"] = prev["job"]
    measured = ladder.measured(workdir)
    certify_row = None
    est = (setup.get("estimate") or {}).get("stages") or []
    full = next((x for x in est if x.get("stage") == "certify_full" and x.get("estimate_s") is not None), None)
    if full:
        certify_row = {k: full.get(k) for k in ("estimate_s", "range_s", "basis")}
    options = []
    if info is not None:
        try:
            last = measured[-1] if measured else None
            if last is None and any(r["id"] == "S1" and r["state"] == "running" for r in runs):
                last = {"d": look_d}                 # the first look runs: it can be extended from its end
            options = ladder.options(bench, spec, last, measured, certify_row)
        except Exception as ex:  # noqa: BLE001
            options = [{"kind": "error", "title": f"{type(ex).__name__}: {ex}"}]
    menu_doc = None
    if bench:
        try:
            from ..harness import menu as menu_mod
            from .jobs import read_report

            look_est = next((x.get("estimate_s") for x in est if x.get("stage") == "first_look"), None)
            here = session.chosen_runs(workdir, target)
            menu_doc = menu_mod.design(bench, spec, measured, look_est, runs_here=here)
            if menu_doc is not None:
                menu_doc["words"] = menu_mod.words(menu_doc)
                ch = next((e for e in reversed(session.events(workdir, 0)["events"])
                           if e.get("kind") == "run_design"), None)
                menu_doc["ran"] = ch
                if ch and menu_doc["plan_kind"] == "run":
                    hit = next((x for x in reversed(here) if x["job"] in (ch.get("jobs") or [])), None)
                    if hit:
                        rep = read_report(workdir / hit["job"]) or {}
                        anc = menu_mod.anchor(bench, ladder.values(bench, spec))
                        menu_doc["result"] = {"job": hit["job"], "d": hit["d"], "seconds": hit["seconds"],
                                              "values": menu_mod.result_of(anc, rep)}
                elif ch:                             # the last stage of the run, once it has numbers
                    last_job = (ch.get("jobs") or [None])[-1]
                    hit = next((r for r in done if r["job"] == last_job), None)
                    if hit:
                        menu_doc["result"] = {"job": hit["job"], "d": hit["d"], "numbers": hit["numbers"],
                                              "seconds": hit["seconds"]}
        except Exception as ex:  # noqa: BLE001
            menu_doc = {"error": f"{type(ex).__name__}: {ex}"}
    output = ladder.output_settings(workdir)
    advice = None
    looked = [r for r in done if r["id"] == "S1"]
    if looked:
        r = looked[-1]
        nxt = next((o for o in options if o.get("kind") == "refine"), None)
        pngs = list((workdir / r["job"] / "frames").rglob("*.png"))
        fb = sum(x.stat().st_size for x in pngs) / len(pngs) if pngs else None
        advice = ladder.output_advice(r["numbers"], dict(output, **{k: v for k, v in r["output"].items()
                                                                    if k == "dt_out"}),
                                      nxt["duration"] if nxt else None, fb)
        advice["after"] = r["job"]
        advice["next_duration"] = nxt["duration"] if nxt else None
    ev = session.events(workdir, 0)["events"]
    starts = [e["n"] for e in ev if e.get("kind") == "start"]
    stopped = next((e for e in reversed(ev) if e.get("kind") == "stop_here"), None)
    if stopped is not None and starts and max(starts) > stopped["n"]:
        stopped = None
    try:
        form = session.form(root, target)
    except Exception as ex:  # noqa: BLE001
        form = {"error": f"{type(ex).__name__}: {ex}"}
    return {"case": bench, "unit": (info or {}).get("unit"), "staged": info is not None, "runs": runs,
            "options": options, "menu": menu_doc, "running": any(r["state"] == "running" for r in runs),
            "stopped_here": stopped, "form": form, "last_edit": session.last_edit(workdir),
            "output": output, "output_fields": {k: {"what": v[3], "variable": v[1], "default": v[2]}
                                                for k, v in ladder.OUTPUT.items()}, "advice": advice,
            "events": ev[-12:]}


def state(workdir: Path, root: Path, now: float | None = None) -> dict:
    """Everything the page shows, as JSON."""
    workdir, root = Path(workdir), Path(root)
    now = time.time() if now is None else now
    plan = st._json(workdir / st.PLAN_FILE) or {}
    jobs = []
    for d in sorted(workdir.glob("job-*"), key=_job_number):
        if not (d / "job.json").exists():
            continue
        s = st.job_state(d, now)
        doc = _result(d) if not s["state"] in ("running", "detached", "queued") else None
        stage = s["stage"]
        if stage is None:              # a record without an estimate: the stage from the command itself
            from ..harness import plan as plan_mod

            rec = st._json(d / "job.json") or {}
            try:
                stage = plan_mod.stage_of(rec.get("tool") or "", [str(w) for w in rec.get("argv") or []], doc)
            except Exception:  # noqa: BLE001
                stage = None
        jobs.append({"id": s["id"], "tool": s["tool"], "command": s["command"], "stage": stage,
                     "state": _step_state(s, doc), "elapsed_s": s["elapsed_s"], "eta_s": s["eta_s"],
                     "expected": s["expected"], "progress": s["progress"],
                     "log": clean_log(st._tail(d / "stderr.txt", 40)) if s["state"] in ("running", "detached")
                     else None,
                     "_doc": doc, "_dir": d})
        if (d / "suite").is_dir():
            ss = st.suite_state(d / "suite", s, now)
            jobs.append({"id": ss["id"], "tool": "full suite", "command": None, "stage": "full_suite",
                         "state": _step_state(ss, None), "elapsed_s": ss["elapsed_s"], "eta_s": None,
                         "expected": None, "progress": {}, "log": None, "_doc": None, "_dir": d})
    steps = []
    for r in plan.get("stages", []):
        if r.get("stage") == "session":
            continue
        mine = [j for j in jobs if j["stage"] == r["stage"]]
        note = None
        if not mine:
            for lighter, what in LIGHTER.get(r["stage"], {}).items():
                mine = [j for j in jobs if j["stage"] == lighter]
                if mine:
                    note = what
                    break
        j = mine[-1] if mine else None
        est, rng = r.get("estimate_s"), r.get("range_s")
        if note and j and j.get("expected"):           # a lighter run: its own estimate, not the full step's
            est, rng = j["expected"].get("estimate_s"), j["expected"].get("range_s")
        steps.append({"stage": r["stage"], "title": r.get("title", r["stage"]), "state": j["state"] if j else "waiting",
                      "elapsed_s": j["elapsed_s"] if j else None, "estimate_s": est,
                      "range_s": rng, "job": j["id"] if j else None,
                      "log": j["log"] if j else None, "note": note})
    planned = {s["job"] for s in steps if s["job"]}
    other = [{k: j[k] for k in ("id", "tool", "state", "elapsed_s", "log")} for j in jobs if j["id"] not in planned]
    times = []                         # (start, end or None) of every job that started
    for d in {j["_dir"] for j in jobs}:
        rec = st._json(d / "job.json") or {}
        if rec.get("started"):
            times.append((rec["started"], (st._json(d / "exit.json") or {}).get("ended") or rec.get("ended")))
    starts = [t[0] for t in times]
    running = any(j["state"] in ("running", "waiting") for j in jobs)
    ends = [t[1] for t in times]
    end = now if running or not ends or None in ends else max(ends)
    elapsed = (end - min(starts)) if starts else None
    tot = plan.get("total") or {}
    est, rng = tot.get("estimate_s"), tot.get("range_s")
    over = bool(elapsed is not None and rng and elapsed > rng[1])
    left = None if est is None or elapsed is None else max(0.0, est - elapsed)
    overall = {"elapsed_s": elapsed, "estimate_s": est, "range_s": rng, "left_s": left, "over": over,
               "running": running, "not_started": [s_["title"] for s_ in steps if s_["state"] == "waiting"],
               "note": ("over the estimate: the run goes on; only you stop it" if over and running else None)}
    level = plan.get("level")
    checks = [c for c in (checks_of(j["id"], j["_doc"], level) for j in jobs if j["_doc"] is not None) if c]
    pictures = []
    for d in sorted({j["_dir"] for j in jobs}, key=_job_number):
        for p in sorted(d.rglob("*")):
            if p.relative_to(d).parts[0] == "frames":        # the frames have their own section
                continue
            if p.suffix.lower() in PICTURES and p.is_file() and len(pictures) < 40:
                pictures.append({"job": d.name, "file": p.relative_to(d).as_posix(),
                                 "kind": "video" if p.suffix.lower() == ".mp4" else "image"})
    name = plan.get("compose") or plan.get("spec") or plan.get("operator") or plan.get("case")
    if isinstance(name, str) and ("/" in name or "\\" in name):
        try:
            name = Path(name).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            name = Path(name).name
    header = {"name": name, "level": level, "tier": _tier(), "files": changed_files(root),
              "message": plan.get("message")}
    setup = setup_state(workdir, starts)
    try:
        lad = ladder_state(workdir, root, jobs, setup)
    except Exception as ex:  # noqa: BLE001 - the page shows it
        lad = {"error": f"{type(ex).__name__}: {ex}"}
    return {"schema": STATE_SCHEMA, "time": now, "header": header, "overall": overall, "steps": steps,
            "other_jobs": other, "checks": checks, "does_not_show": DOES_NOT_SHOW, "pictures": pictures,
            "setup": setup, "frames": frames_state(jobs), "ladder": lad}


# ------------------------------------------------------------------------------------------- page

# The page (HTML, style and script) lives in run_page.html beside this module.
PAGE = Path(__file__).with_name("run_page.html").read_text(encoding="utf-8").replace("REFRESH)", f"{REFRESH_MS})")


# ------------------------------------------------------------------------------------------- server

def origin_ok(origin: str | None, host: str | None) -> bool:
    """A POST from this page: its Origin is a loopback host and the same host and port the request went to."""
    if not origin or not host:
        return False
    u = urlparse(origin)
    hostname = (u.hostname or "").lower()
    loop = hostname in ("127.0.0.1", "localhost", "::1")
    return loop and u.scheme == "http" and u.netloc.lower() == host.lower()


class FinishedJob(Exception):
    """A stop asked for a job that has already ended."""


def cancel_folder(folder: Path) -> dict:
    """Stop a running job from its folder, as ``job_cancel`` does for a job of another server process: the
    cancel mark, then the stop of its command (the wrapper records the end)."""
    from .jobs import _stop

    if (folder / "exit.json").exists():           # finished: its process id may belong to another process now
        raise FinishedJob(folder.name)
    (folder / "cancel").write_text("", encoding="utf-8")
    _stop(folder)
    return {"job_id": folder.name, "status": "stopping"}


BODY_MAX = 32768


def make_handler(workdir: Path, root: Path, token: str, cancel=None, actions=None, call=None):
    workdir, root = Path(workdir), Path(root)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):          # quiet: stdout belongs to the caller
            pass

        def _send(self, code: int, body, ctype="application/json", extra=None):
            data = body if isinstance(body, bytes) else (json.dumps(body, default=str) if ctype ==
                                                          "application/json" else str(body)).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith(("text", "application/json"))
                                                      else ""))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self, query) -> bool:
            given = (query.get("token") or [""])[0] or self.headers.get("X-FluidCraft-Token", "")
            return secrets.compare_digest(given.encode("utf-8"), token.encode("utf-8"))

        def _job_dir(self, job: str) -> Path | None:
            if not JOB_ID.match(job or ""):
                return None
            d = workdir / job
            return d if d.is_dir() else None

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            query = parse_qs(u.query)
            if not self._authorized(query):
                return self._send(403, "the run page needs the token of its URL", "text/plain")
            if u.path in ("/", "/index.html"):
                return self._send(200, PAGE, "text/html")
            if u.path == "/api/state":
                try:
                    return self._send(200, dict(state(workdir, root), read_only=actions is None))
                except Exception as ex:  # noqa: BLE001 - the page shows it
                    return self._send(500, {"error": f"{type(ex).__name__}: {ex}"})
            if u.path == "/api/raw":
                d = self._job_dir((query.get("job") or [""])[0])
                doc = _result(d) if d else None
                if doc is None:
                    return self._send(404, "no JSON result for that job", "text/plain")
                return self._send(200, json.dumps(doc, indent=1, default=str).encode("utf-8"), "application/json",
                                  {"Content-Disposition": f'attachment; filename="{d.name}.json"'})
            m = re.match(r"^/files/([^/]+)/(.+)$", u.path)
            if m:
                d = self._job_dir(unquote(m.group(1)))
                if d is None:
                    return self._send(404, "no such job", "text/plain")
                p = (d / unquote(m.group(2))).resolve()
                if d.resolve() not in p.parents or p.suffix.lower() not in PICTURES or not p.is_file():
                    return self._send(404, "no such picture", "text/plain")
                return self._send(200, p.read_bytes(), mimetypes.guess_type(p.name)[0] or "application/octet-stream")
            m = re.match(r"^/preview/([^/]+)/([^/]+)$", u.path)
            if m:
                n, name = unquote(m.group(1)), unquote(m.group(2))
                d = workdir / "previews" / n
                p = (d / name).resolve()
                if not PREVIEW_DIR.match(n) or d.resolve() not in p.parents or p.suffix.lower() not in PREVIEW_FILES \
                        or not p.is_file():
                    return self._send(404, "no such preview file", "text/plain")
                return self._send(200, p.read_bytes(), "image/png" if p.suffix.lower() == ".png" else
                                  "application/json")
            m = re.match(r"^/([^/]+)/status\.html$", u.path)
            if m and self._job_dir(m.group(1)):
                page = self._job_dir(m.group(1)) / st.PAGE
                if page.exists():
                    return self._send(200, page.read_bytes(), "text/html")
            return self._send(404, "not found", "text/plain")

        def do_POST(self):  # noqa: N802
            u = urlparse(self.path)
            query = parse_qs(u.query)
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            # read the body first, so that every answer, a refusal too, reaches the sender (no reset)
            self._body = self.rfile.read(n) if 0 < n <= 32 * BODY_MAX else b""
            self._length = n
            if u.path not in ("/api/stop", "/api/action", "/api/call"):
                return self._send(404, "not found", "text/plain")
            if not origin_ok(self.headers.get("Origin"), self.headers.get("Host")):
                return self._send(403, "refused: the request does not come from the run page", "text/plain")
            if not secrets.compare_digest(self.headers.get("X-FluidCraft-Token", "").encode("utf-8"),
                                          token.encode("utf-8")):
                return self._send(403, "refused: no token or a wrong one", "text/plain")
            if u.path == "/api/action":
                return self._action()
            if u.path == "/api/call":
                return self._call()
            job = (query.get("job") or [""])[0]
            d = self._job_dir(job)
            if d is None:
                return self._send(404, "no such job", "text/plain")
            if (d / "exit.json").exists():
                return self._send(409, "refused: the job has already ended", "text/plain")
            try:
                out = cancel(job) if cancel is not None else cancel_folder(d)
            except FinishedJob:
                return self._send(409, "refused: the job has already ended", "text/plain")
            except Exception as ex:  # noqa: BLE001
                return self._send(500, f"{type(ex).__name__}: {ex}", "text/plain")
            try:
                from . import session

                session.log(workdir, "page", "stop", job=job)
            except OSError:
                pass
            return self._send(200, out)

        def _action(self):
            if actions is None:
                return self._send(501, {"error": "this page server cannot start runs; open the page of the "
                                                 "session that runs the jobs (fluidcraft session)"})
            n, raw = self._length, self._body
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._send(415, {"error": "a JSON body"})
            if not 0 < n <= BODY_MAX:
                self.close_connection = True
                return self._send(413, {"error": f"a body of 1 to {BODY_MAX} bytes"})
            try:
                body = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._send(400, {"error": "not JSON"})
            if not isinstance(body, dict):
                return self._send(400, {"error": "a JSON object"})
            try:
                code, out = actions(body)
            except Exception as ex:  # noqa: BLE001
                return self._send(500, {"error": f"{type(ex).__name__}: {ex}"})
            return self._send(code, out)

        def _call(self):
            """One agent tool, for ``fluidcraft call`` (the same token as the page's buttons)."""
            if call is None:
                return self._send(501, {"error": "this page server takes no tool calls"})
            body = self._json_body()
            if body is None:
                return None
            if not isinstance(body, dict):
                return self._send(400, {"error": "a JSON object"})
            name, args = body.get("tool"), body.get("args") or {}
            if not isinstance(name, str) or not isinstance(args, dict):
                return self._send(400, {"error": "give {\"tool\": name, \"args\": {...}}"})
            try:
                return self._send(200, call(name, args))
            except KeyError as ex:
                return self._send(404, {"error": str(ex.args[0]) if ex.args else "no such tool"})
            except Exception as ex:  # noqa: BLE001 - the agent reads it
                return self._send(400, {"error": f"{type(ex).__name__}: {ex}"})

        def _json_body(self):
            n, raw = self._length, self._body
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._send(415, {"error": "a JSON body"}) or None
            if not 0 < n <= BODY_MAX:
                self.close_connection = True
                return self._send(413, {"error": f"a body of 1 to {BODY_MAX} bytes"}) or None
            try:
                return json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self._send(400, {"error": "not JSON"}) or None

    return Handler


def serve(workdir, root, port: int = 0, token: str | None = None, cancel=None, actions=None, call=None):
    """Start the run server on 127.0.0.1:``port`` (0: a free port); returns ``(server, url)``. ``cancel`` is the
    job server's own ``cancel(job_id)`` when it runs in the same process (the session); ``actions`` the page's
    own steps (:class:`fluidcraft.agent.session.PageActions` of the same job server); ``call(tool, args)`` answers
    ``fluidcraft call`` through the same job server."""
    token = token or secrets.token_urlsafe(18)
    Path(workdir).mkdir(parents=True, exist_ok=True)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", int(port)), make_handler(workdir, root, token, cancel,
                                                                                    actions, call))
    url = f"http://127.0.0.1:{httpd.server_address[1]}/?token={token}"
    httpd.run_page_url = url
    httpd.run_page_token = token
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, url


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="fluidcraft session", description="the job runner and the run page of a job "
                                 "folder on 127.0.0.1, with the page's buttons and `fluidcraft call` (open it on a "
                                 "server through ssh -L N:127.0.0.1:N host)")
    ap.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default 8765; 0 for a free one)")
    ap.add_argument("--workdir", type=Path, default=None, help="the job folder (default <root>/.fluidcraft/jobs)")
    ap.add_argument("--root", type=Path, default=Path("."), help="the repository (default: .)")
    from fluidcraft.harness.gate_pipeline import SCOPES

    ap.add_argument("--scope", choices=SCOPES, default="operator",
                    help="the widest scope of change the session takes (default operator: every tool; each change "
                         "is gated at the scope of what it touches)")
    ap.add_argument("--max-jobs", type=int, default=2, help="runs at once (default 2)")
    ap.add_argument("--case", default=None, help="preview this case (a catalogue id or a case.toml) and print its "
                                                 "options")
    a = ap.parse_args(argv)
    level = SCOPES.index(a.scope)
    workdir = a.workdir or (a.root / ".fluidcraft" / "jobs")
    cancel, actions, call, toolbox = None, None, None, None
    from . import session

    busy = session.owner(workdir)
    try:                                 # the page's own buttons start runs through a job server of this process
        if busy:                         # another process runs these jobs: show them, start nothing
            raise RuntimeError(f"the jobs belong to {busy.get('what')} (process {busy.get('pid')}); this page is "
                               "read-only, use that server's page to act")
        import jax

        jax.config.update("jax_enable_x64", True)
        from .session import PageActions
        from .tools import Toolbox

        from .call import invoke

        toolbox = Toolbox(root=a.root, workdir=workdir, level=level, max_running=a.max_jobs)
        cancel, actions = toolbox.jobs.cancel, PageActions(toolbox)
        call = lambda name, args: invoke(toolbox, name, args)  # noqa: E731
    except Exception as ex:  # noqa: BLE001 - the page still shows the runs
        print(f"run page: no buttons ({type(ex).__name__}: {ex})", flush=True)
    httpd, url = serve(workdir, a.root, a.port, cancel=cancel, actions=actions, call=call)
    if toolbox is not None:
        toolbox.jobs.run_page_url = url
        session.claim(toolbox.jobs.workdir, "fluidcraft session", url=url, level=level)
        if a.case:
            try:
                pv = toolbox._preview(a.case)
                print(f"setup preview: {pv.get('preview') or pv.get('error')}", flush=True)
                menu = toolbox.design(a.case)
                print(menu.get("words") or json.dumps(menu, default=str), flush=True)
            except Exception as ex:  # noqa: BLE001 - the page still runs
                print(f"--case {a.case}: {type(ex).__name__}: {ex}", flush=True)
    print(f"run page: {url}\non a server: ssh -L {httpd.server_address[1]}:127.0.0.1:{httpd.server_address[1]} "
          f"<host>, then open the URL above on your machine (Ctrl-C stops the page, not the runs)", flush=True)
    try:
        while True:                      # start queued jobs as slots free up (the page's and the calls' jobs)
            time.sleep(2.0)
            if toolbox is not None:
                toolbox.jobs.list()
    except KeyboardInterrupt:
        httpd.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
