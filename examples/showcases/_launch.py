"""Shared helpers of the showcase launchers: environment, preflight check, printing and running one step."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys

SHOWCASES = os.path.dirname(os.path.abspath(__file__))   # the table scripts sit beside their launchers

# Set by every recorded showcase run: the CUDA layer allocates its own GPU memory beside JAX's.
BASE_ENV = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}


def add_common(parser) -> None:
    parser.add_argument("--out", required=True, help="output folder (created)")
    parser.add_argument("--python", default=sys.executable, help="the Python with fluidcraft installed")
    parser.add_argument("--dry-run", action="store_true", help="print the commands and their environment, run nothing")
    parser.add_argument("--no-check", action="store_true", help="skip the check of the CUDA extension modules")


class Step:
    """One command with the environment variables it adds.

    Optional hooks, each called when the step's turn comes: ``skip()`` true leaves the step out; ``argv_fn()`` gives
    the command line in place of ``argv`` (for a step whose inputs depend on an earlier step); ``accept(rc)`` true lets
    a non-zero exit status count as success (for a run that stopped where it may stop)."""

    def __init__(self, name: str, argv: list, env: dict | None = None, log: str | None = None):
        self.name, self.argv, self.env, self.log = name, list(argv), dict(env or {}), log
        self.skip = self.argv_fn = self.accept = None

    def text(self) -> str:
        env = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in self.env.items())
        cmd = " ".join(shlex.quote(str(a)) for a in self.argv)
        return f"{env} {cmd}".strip()


def module_step(name, python, module, args, env=None, log=None) -> Step:
    return Step(name, [python, "-m", module, *args], {**BASE_ENV, **(env or {})}, log)


def tool_step(name, python, tool, args, log=None) -> Step:
    return Step(name, [python, os.path.join(SHOWCASES, *tool.split("/")), *args], {}, log)


def check_extensions(python: str, names) -> list:
    """The extension modules of ``names`` that do not load in ``python`` (empty when all load)."""
    code = ("import json, sys; from fluidcraft import _status; "
            "print(json.dumps({n: _status.extension_state(n) for n in sys.argv[1:]}))")
    res = subprocess.run([python, "-c", code, *names], capture_output=True, text=True)
    if res.returncode != 0:
        return [f"fluidcraft does not import in {python}: {res.stderr.strip().splitlines()[-1:]}"]
    import json

    states = json.loads(res.stdout)
    return [f"{n}: {s['state']} ({s.get('hint') or s.get('error')})" for n, s in states.items() if s["state"] != "loaded"]


def execute(steps, args, needs=()) -> int:
    """Print every step; unless ``--dry-run``, check the extension modules and run the steps in order (stdout and
    stderr of a step go to its log file when it has one). A non-zero exit status that the step's ``accept`` does not
    accept stops the sequence."""
    if args.dry_run:
        for s in steps:
            print(f"# {s.name}")
            print(s.text() + (f" > {s.log} 2>&1" if s.log else ""))
        return 0
    if needs and not args.no_check:
        gaps = check_extensions(args.python, needs)
        if gaps:
            print("The CUDA layer this showcase runs on is not available:", file=sys.stderr)
            for g in gaps:
                print("  " + g, file=sys.stderr)
            print("Build it with cuda/install.sh (docs/install.md); fluidcraft.status() shows the details.",
                  file=sys.stderr)
            return 2
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "launch.txt"), "a", encoding="utf-8") as fh:
        for s in steps:
            fh.write(f"# {s.name}\n{s.text()}\n")
    for s in steps:
        if s.skip is not None and s.skip():
            print(f"[{s.name}] skipped")
            continue
        if s.argv_fn is not None:
            s.argv = s.argv_fn()
        print(f"[{s.name}] {s.text()}", flush=True)
        env = {**os.environ, **{k: str(v) for k, v in s.env.items()}}
        if s.log:
            os.makedirs(os.path.dirname(os.path.abspath(s.log)), exist_ok=True)
            with open(s.log, "w", encoding="utf-8") as fh:
                rc = subprocess.run(s.argv, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        else:
            rc = subprocess.run(s.argv, env=env).returncode
        print(f"[{s.name}] exit {rc}", flush=True)
        if rc != 0:
            if s.accept is not None and s.accept(rc):
                print(f"[{s.name}] exit {rc} accepted", flush=True)
            else:
                return rc
    return 0
