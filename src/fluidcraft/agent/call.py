"""Every agent tool from the command line, for any agent with a shell.

``fluidcraft session`` runs the job runner and the run page of a job folder, with the page's buttons. ``fluidcraft
call <tool> [arguments]`` calls one tool of :class:`fluidcraft.agent.tools.Toolbox` by its name.
While a session runs the job folder, the call goes to that process,
so its jobs show on the page and the user's page actions and the agent's calls share one job runner. Without one,
the call runs here, and when it starts jobs it waits for them to end before it prints the answer.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def invoke(toolbox, name: str, args: dict):
    """Call the tool ``name`` of ``toolbox`` with ``args``, every argument checked against the tool's signature."""
    from pydantic import validate_call

    tools = toolbox.tools()
    if name not in tools:
        raise KeyError(f"no tool {name!r} at level {toolbox.level}; the tools of this level: "
                       f"{', '.join(sorted(tools))}")
    if not isinstance(args, dict):
        raise TypeError("the arguments are a JSON object")
    return validate_call(tools[name])(**args)


def parse_arguments(items: list[str]) -> dict:
    """``'{"target": "case.toml"}'`` (one JSON object) or ``target=case.toml quick=true`` (each value read as JSON
    when it is JSON, else as text)."""
    if len(items) == 1 and items[0].lstrip().startswith("{"):
        out = json.loads(items[0])
        if not isinstance(out, dict):
            raise ValueError("the arguments are a JSON object")
        return out
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"{item!r}: give key=value or one JSON object")
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def _post(url: str, name: str, args: dict, timeout: float) -> tuple[int, dict]:
    u = urlparse(url)
    token = (parse_qs(u.query).get("token") or [""])[0]
    origin = f"{u.scheme}://{u.netloc}"
    req = urllib.request.Request(origin + "/api/call", data=json.dumps({"tool": name, "args": args}).encode("utf-8"),
                                 method="POST", headers={"Content-Type": "application/json", "Origin": origin,
                                                         "X-FluidCraft-Token": token})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as ex:
        body = ex.read().decode("utf-8", "replace")
        try:
            return ex.code, json.loads(body)
        except ValueError:
            return ex.code, {"error": body}


def _wait_here(toolbox, out) -> dict:
    """Wait for the jobs this process started (they would lose their runner when it ends)."""
    jobs = [j for j in toolbox.jobs.list() if j.get("status") in ("queued", "running")]
    if not jobs:
        return out
    print(f"fluidcraft call: waiting for {len(jobs)} job(s) started here; `fluidcraft session` runs them in the "
          "background with the run page instead", file=sys.stderr, flush=True)
    while any(j.get("status") in ("queued", "running") for j in jobs):
        time.sleep(2.0)
        jobs = [toolbox.jobs.status(j["job_id"]) for j in jobs]
    return {"answer": out, "jobs": jobs}


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="fluidcraft call", description="call one agent tool (the names of docs/tools.md) "
                                 "from the command line; through the running session of the job folder when one runs")
    ap.add_argument("tool", nargs="?", help="the tool, for example design, run_design, preview, session_events")
    ap.add_argument("arguments", nargs="*", help="key=value pairs or one JSON object")
    ap.add_argument("--root", type=Path, default=Path("."), help="the repository (default: .)")
    ap.add_argument("--workdir", type=Path, default=None, help="the job folder (default <root>/.fluidcraft/jobs)")
    from fluidcraft.harness.gate_pipeline import SCOPES

    ap.add_argument("--scope", choices=SCOPES, default=None,
                    help="the widest scope of change when no session runs (default operator: every tool; a session "
                         "has its own)")
    ap.add_argument("--list", action="store_true", help="print the tools of the scope and their arguments")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds to wait for the session's answer")
    a = ap.parse_args(argv)
    scope_level = None if a.scope is None else SCOPES.index(a.scope)
    from . import session

    workdir = a.workdir or (a.root / ".fluidcraft" / "jobs")
    if a.list or not a.tool:
        from .tools import describe

        rec = session.owner(workdir)
        recorded = (rec or {}).get("level")
        level = scope_level if scope_level is not None else (3 if recorded is None else int(recorded))
        print(json.dumps(describe(level), indent=1))
        return 0
    try:
        args = parse_arguments(a.arguments)
    except ValueError as ex:
        print(f"fluidcraft call: {ex}", file=sys.stderr)
        return 2
    rec = session.owner(workdir)
    if rec is not None:
        if not rec.get("url"):
            print(f"fluidcraft call: the job folder is run by {rec.get('what')} (process {rec.get('pid')}), which "
                  "takes no calls; use its own tools, or start it with a run page", file=sys.stderr)
            return 2
        code, out = _post(rec["url"], a.tool, args, a.timeout)
        print(json.dumps(out, indent=1, default=str, ensure_ascii=False))
        return 0 if code == 200 else 1
    import jax

    jax.config.update("jax_enable_x64", True)
    from .tools import Toolbox

    toolbox = Toolbox(root=a.root, workdir=workdir, level=3 if scope_level is None else scope_level)
    try:
        out = invoke(toolbox, a.tool, args)
    except Exception as ex:  # noqa: BLE001 - the agent reads it
        print(json.dumps({"error": f"{type(ex).__name__}: {ex}"}, indent=1, default=str))
        return 1
    print(json.dumps(_wait_here(toolbox, out), indent=1, default=str, ensure_ascii=False))
    return 0
