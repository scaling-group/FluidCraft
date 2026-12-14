"""``fluidcraft compose check|gate <compose.toml>``: the L2 gate of a composition from the command line.

``check`` builds the device composition (Collect mode of the CUDA recipe, no step) and compares its recipe with
the manifest; ``gate`` runs every L2 gate: the manifest, the recipe, the lockstep against the reference twin
(judge seed), the repeated run, the conservation checks, the isolation against a judge commit and, with
``--regress``, the affected tests and catalogue entries. Both print one JSON object
``{composition, checks, verdict}``; the exit status is 0 for ``pass``.
"""

from __future__ import annotations

import json
from pathlib import Path


def add_parser(sub) -> None:
    p = sub.add_parser("compose", help="L2: check a composition manifest (compose.toml) or run its whole gate")
    p.add_argument("action", choices=("check", "gate"), help="check: manifest and recipe; gate: every L2 gate")
    p.add_argument("manifest", type=Path, help="a compose.toml")
    p.add_argument("--steps", type=int, help="lockstep steps (default and minimum: the judge's, 20)")
    p.add_argument("--seed", type=int, help="seed of the random start state (default: drawn and recorded)")
    p.add_argument("--judge-commit", help="the commit the changed files are compared with (compose.isolation)")
    p.add_argument("--regress", action="store_true", help="also run the affected tests and catalogue entries")
    p.add_argument("--evidence", type=Path, help="also write the raw evidence (per-step numbers) to this file")
    p.add_argument("--out", type=Path, help="also write the result to this file")


def main(args) -> int:
    from . import evidence

    check_only = args.action == "check"
    ev = evidence.evidence(args.manifest, check_only, args.steps, args.seed, args.judge_commit, None, args.regress)
    rep = evidence.report(ev, check_only)
    rep["environment"] = ev.get("environment")
    if ev.get("lockstep"):
        rep["seed"] = ev["lockstep"]["start"]["seed"]
    text = json.dumps(rep, indent=1, default=str)
    print(text)
    for path, obj in ((args.out, rep), (args.evidence, ev)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
    from .. import tier

    return 0 if tier.is_pass(rep["verdict"]) else 1
