"""Live status pages of the agent tools' runs: a small HTML file that refreshes itself, so a user can watch a long
run in a browser and stop it or change course with ``job_cancel``.

* ``<job folder>/status.html``: one job: tool, command, state, elapsed time, the expected time of its stage (estimate,
  range and basis from ``fluidcraft plan``), the ETA and progress while it runs (step counters ``step k/N`` or the
  gates started), and the last lines of its output. The job's wrapper process rewrites it every few seconds while
  the job runs and once more when it ends, so it stays current without any tool call.
* ``<workdir>/status.html``: every job of the folder, and the plan last made (``plan.json``): each planned stage
  with its estimate against the elapsed time of the job that runs it.

Pages are written to a temporary file and renamed, so a browser never reads half a page. Standard library only.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from pathlib import Path

REFRESH_S = 5
PLAN_FILE = "plan.json"
PAGE = "status.html"
CSS = ("body{font-family:system-ui,sans-serif;margin:1.2rem;color:#1d2733;max-width:1000px}"
       "table{border-collapse:collapse;width:100%;font-size:.92rem}th,td{border:1px solid #dde3ea;padding:.3rem .5rem;"
       "text-align:left}th{background:#f2f5f8}.bar{background:#eef2f6;height:.7rem;border-radius:4px;overflow:hidden}"
       ".bar>div{background:#3b7bbf;height:100%}.over{color:#b23a3a;font-weight:600}.ok{color:#2b7a4b;font-weight:600}"
       "pre{background:#f6f8fa;padding:.5rem;font-size:.8rem;white-space:pre-wrap;max-height:22rem;overflow:auto}"
       ".small{color:#5a6878;font-size:.85rem}")


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _mins(s) -> str:
    if s is None:
        return "-"
    s = float(s)
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.1f} min"


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _tail(path: Path, lines: int = 15, nbytes: int = 20000) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def progress_of(text: str) -> dict:
    """Progress a run prints: the last gate started (``gate: gate <name>``) and the last step counter
    (``step k/N`` or ``step k of N``)."""
    out = {}
    gates = re.findall(r"gate: gate (\S+)", text)
    if gates:
        out["gate"] = gates[-1]
        out["gates_started"] = len(gates)
    steps = re.findall(r"\bstep\s+(\d+)\s*(?:/|of)\s*(\d+)", text)
    if steps:                                   # a counter of one simulation: shown, not used for the time left
        k, n = (int(x) for x in steps[-1])
        if n > 0:
            out.update(step=k, of=n)
    # the share done of the whole run (``work k/N``), or of the full suite (``suite: ... work k/N``)
    work = re.findall(r"^(suite:)?.*\bwork\s+(\d+)\s*/\s*(\d+)", text, re.M)
    if work:
        suite, k, n = work[-1]
        k, n = int(k), int(n)
        if n > 0:
            out.update(work=k, work_of=n, fraction=round(k / n, 3), of_what="suite" if suite else "run")
    return out


def job_state(folder: Path, now: float | None = None) -> dict:
    """What the page of one job shows, read from its folder."""
    now = time.time() if now is None else now
    job = _json(folder / "job.json") or {}
    end = _json(folder / "exit.json")
    started = job.get("started")
    if end is not None:
        state = "cancelled" if end.get("cancelled") else ("finished" if end.get("exit_code") == 0
                                                          else f"finished (exit {end.get('exit_code')})")
        ended = end.get("ended")
    else:
        rec = job.get("status")
        # a job cancelled (or lost) before it started has no exit.json: its record says so
        state = rec or "running" if started else (rec if rec in ("cancelled", "lost") else "queued")
        ended = None
    elapsed = None if not started else (ended or now) - started
    exp = job.get("expected") or None
    err = _tail(folder / "stderr.txt", 400, 60000)
    prog = progress_of(err)
    eta = None
    if exp and elapsed is not None and end is None:
        suite_t0 = (_json(folder / "suite" / "start.json") or {}).get("t")
        # the share done when the run last reported it (the log file's modification time): the time left then,
        # less the time since (a run that reports rarely does not look slower and slower between its lines)
        try:
            said = (folder / "stderr.txt").stat().st_mtime
        except OSError:
            said = now
        t0 = suite_t0 if prog.get("of_what") == "suite" else started
        if prog.get("of_what") in ("suite", "run") and prog.get("fraction") and t0:
            done = max(said - t0, 0.0)
            eta = max(0.0, done / max(prog["fraction"], 1e-6) - done - max(now - said, 0.0))
        else:
            eta = max(0.0, exp["estimate_s"] - elapsed)
    over = bool(exp and elapsed is not None and end is None and elapsed > exp["range_s"][1])
    return {"id": job.get("id", folder.name), "tool": job.get("tool"), "command": job.get("command"),
            "state": state, "elapsed_s": elapsed, "expected": exp, "eta_s": eta, "progress": prog, "over": over,
            "stage": (exp or {}).get("stage")}


def job_page(folder: Path, now: float | None = None) -> str:
    st = job_state(Path(folder), now)
    exp = st["expected"]
    prog = st["progress"]
    frac = prog.get("fraction")
    if frac is None and exp and st["elapsed_s"] is not None:
        frac = min(1.0, st["elapsed_s"] / max(exp["estimate_s"], 1.0)) if "finished" not in st["state"] else 1.0
    bar = f'<div class="bar"><div style="width:{100 * (frac or 0):.0f}%"></div></div>' if frac is not None else ""
    running = st["state"] in ("running", "detached", "queued")
    rows = [("state", html.escape(st["state"])), ("command", f"<code>{html.escape(str(st['command']))}</code>"),
            ("elapsed", _mins(st["elapsed_s"]))]
    if exp:
        rows.append(("expected", f"{_mins(exp['estimate_s'])} ({_mins(exp['range_s'][0])} to "
                                 f"{_mins(exp['range_s'][1])}; {html.escape(exp['basis'])})"))
    if st["eta_s"] is not None:
        rows.append(("time left (estimate)", _mins(st["eta_s"])))
    if prog:
        parts = []
        if "work" in prog:
            parts.append(f"{100 * prog['fraction']:.0f}% of the full suite's tests" if prog["of_what"] == "suite"
                         else f"{100 * prog['fraction']:.0f}% of the run's cell-steps")
        elif "step" in prog:
            parts.append(f"step {prog['step']} of {prog['of']}")
        if "gate" in prog:
            parts.append(f"gate {html.escape(prog['gate'])} ({prog['gates_started']} started)")
        rows.append(("progress", ", ".join(parts) + bar))
    elif bar:
        rows.append(("progress (by the estimate)", bar))
    if st["over"]:
        rows.append(("note", '<span class="over">running past the upper estimate: it may still finish; stop it '
                             'with job_cancel if you want to change course</span>'))
    lines = _tail(Path(folder) / "stderr.txt") or _tail(Path(folder) / "stdout.txt")
    shown = f"<pre>{html.escape(lines)}</pre>" if lines.strip() else '<p class="small">no output yet</p>'
    refresh = f'<meta http-equiv="refresh" content="{REFRESH_S}">' if running else ""
    body = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8">{refresh}<title>{html.escape(st["id"])}: '
            f'{html.escape(st["state"])}</title><style>{CSS}</style></head><body>'
            f'<h2>{html.escape(str(st["tool"]))} <span class="small">{html.escape(st["id"])}</span></h2>'
            f'<table>{body}</table><h3>last lines</h3>{shown}'
            f'<p class="small">updated {time.strftime("%H:%M:%S")}'
            f'{f", refreshes every {REFRESH_S} s" if running else ""}</p></body></html>')


def suite_state(run: Path, gate: dict, now: float | None = None) -> dict:
    """The full suite an operator gate runs, as a row of its own (stage ``full_suite``)."""
    now = time.time() if now is None else now
    summ = _json(run / "summary.json")
    start = (_json(run / "start.json") or {}).get("t")
    if summ is not None:
        failed = (summ.get("counts") or {}).get("failed")
        state = "finished" if not failed else f"finished ({failed} failed)"
        elapsed = summ.get("seconds")
    else:
        ended = gate["state"] in ("cancelled", "lost") or gate["state"].startswith("finished")
        state = gate["state"] if ended else "running"
        elapsed = None if start is None else now - start
    return {"id": f"{gate['id']} (suite)", "tool": "full suite", "command": None, "state": state,
            "elapsed_s": elapsed, "expected": None, "eta_s": None, "progress": {}, "over": False,
            "stage": "full_suite"}


def index_page(workdir: Path, now: float | None = None) -> str:
    workdir = Path(workdir)
    plan = _json(workdir / PLAN_FILE)
    jobs = []
    for d in sorted(workdir.glob("job-*")):
        if (d / "job.json").exists():
            st = job_state(d, now)
            jobs.append((d, st))
            if (d / "suite").is_dir():                 # the full suite inside an operator gate (run_suite)
                jobs.append((d, suite_state(d / "suite", st, now)))
    running = any(s["state"] in ("running", "detached", "queued") for _, s in jobs)
    parts = []
    if plan:
        tot = plan.get("total") or {}
        parts.append(f"<h2>plan</h2><p>{html.escape(plan.get('message', ''))}</p><table><tr><th>stage</th>"
                     "<th>expected</th><th>range</th><th>job</th><th>elapsed</th><th>state</th></tr>")
        for r in plan.get("stages", []):
            match = [s for _, s in jobs if s["stage"] == r["stage"]]
            s = match[-1] if match else None
            parts.append(f"<tr><td>{html.escape(r['title'])}</td><td>{_mins(r.get('estimate_s'))}</td>"
                         f"<td>{_mins((r.get('range_s') or [None])[0])} to {_mins((r.get('range_s') or [None, None])[1])}"
                         f"</td><td>{html.escape(s['id']) if s else '-'}</td><td>{_mins(s['elapsed_s']) if s else '-'}"
                         f"</td><td>{html.escape(s['state']) if s else 'not started'}</td></tr>")
        parts.append(f"<tr><th>total</th><th>{_mins(tot.get('estimate_s'))}</th><th>"
                     f"{_mins((tot.get('range_s') or [None])[0])} to {_mins((tot.get('range_s') or [None, None])[1])}"
                     f"</th><th colspan=3></th></tr></table>")
    parts.append("<h2>runs</h2><table><tr><th>job</th><th>tool</th><th>state</th><th>elapsed</th><th>expected</th>"
                 "<th>time left</th></tr>")
    for d, s in jobs:
        exp = s["expected"]
        cls = ' class="over"' if s["over"] else ""
        parts.append(f'<tr><td><a href="{html.escape(d.name)}/{PAGE}">{html.escape(s["id"])}</a></td>'
                     f"<td>{html.escape(str(s['tool']))}</td><td{cls}>{html.escape(s['state'])}</td>"
                     f"<td>{_mins(s['elapsed_s'])}</td><td>{_mins(exp['estimate_s']) if exp else '-'}</td>"
                     f"<td>{_mins(s['eta_s'])}</td></tr>")
    parts.append("</table>")
    # reload while a run goes or a planned stage has not finished yet
    done = {x["stage"] for _, x in jobs if x["state"].startswith(("finished", "cancelled"))}
    pending = bool(plan) and any(r.get("stage") not in done for r in plan.get("stages", [])
                                 if r.get("stage") != "session")
    refresh = f'<meta http-equiv="refresh" content="{REFRESH_S}">' if running or pending else ""
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8">{refresh}<title>FluidCraft runs</title>'
            f'<style>{CSS}</style></head><body><h1>FluidCraft runs</h1>{"".join(parts)}'
            f'<p class="small">updated {time.strftime("%H:%M:%S")}; stop a run with job_cancel</p></body></html>')


def write_job(folder) -> Path:
    """Write the job's page; never raises (a broken record must not stop the run the page describes)."""
    folder = Path(folder)
    p = folder / PAGE
    try:
        _write(p, job_page(folder))
    except Exception:  # noqa: BLE001
        pass
    return p


def write_index(workdir) -> Path:
    workdir = Path(workdir)
    p = workdir / PAGE
    try:
        _write(p, index_page(workdir))
    except Exception:  # noqa: BLE001  (as write_job)
        pass
    return p
