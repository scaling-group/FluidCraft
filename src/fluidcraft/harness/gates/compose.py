"""The L2 (composition) gates in the judge's registry.

Each gate runs the evidence of every composition manifest the candidate adds or changes (``cases/*/compose.toml``)
once, in a fresh interpreter rooted at the judge checkout with the candidate's patch (``ctx.python``), and judges
it in this process from the judge-side table ``compose.json`` (:mod:`fluidcraft.harness.compose.verdicts`).
"""

from __future__ import annotations

import json

from ..compose import manifest as mf
from ..compose import verdicts as vd
from ..compose.gate_registry import check, register

_CACHE: dict = {}


def _manifests(ctx) -> list:
    return sorted(p for p in ctx.touched("cases/*/compose.toml"))


def _evidence(ctx, path: str) -> dict:
    key = (id(ctx), path)
    if key not in _CACHE:
        seed = ctx.seed(f"l2 lockstep {path}")
        code = ("import json, sys\n"
                "from fluidcraft.harness.compose import evidence\n"
                f"ev = evidence.evidence({str(ctx.root / path)!r}, seed={seed}, root={str(ctx.root)!r}, "
                "do_regress=True)\n"
                "print()\n"
                "print('L2-EVIDENCE ' + json.dumps(ev, default=str))\n")
        p = ctx.python(code, timeout=6 * 3600)
        try:
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("L2-EVIDENCE ")][-1]
            _CACHE[key] = json.loads(line[len("L2-EVIDENCE "):])
        except (ValueError, IndexError):
            _CACHE[key] = {"manifest_error": f"evidence run failed (exit {p.returncode}): {p.stderr[-2000:]}"}
        # the changed files as the judge sees them (not as the candidate's interpreter reports them)
        _CACHE[key]["files"] = [(f.path, f.change) for f in ctx.files]
        _CACHE[key]["judge_commit"] = ctx.judge_commit
    return _CACHE[key]


def _gate(name):
    fn = dict(vd.GATES)[name]

    def run_gate(ctx):
        paths = _manifests(ctx)
        if not paths:
            return check(name, None, None, "n/a", gate="L2", note="no composition manifest in the patch")
        tab = mf.table()
        rows = []
        for path in paths:
            row = fn(_evidence(ctx, path), tab)
            row["subject"] = path
            rows.append(row)
        return rows
    return run_gate


for _name, _ in vd.GATES:
    register(_name, evidence=json.loads(mf.TABLE_PATH.read_text(encoding="utf-8"))["gates"][_name]["evidence"],
             owner="compose")(_gate(_name))
