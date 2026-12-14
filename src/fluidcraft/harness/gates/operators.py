"""The level-3 gates in the judge's gate registry (``fluidcraft.harness.gates``).

Each gate of :data:`fluidcraft.harness.operators.gates.GATES` is registered under its name; the registry's context gives
the judge checkout (``ctx.root``, the candidate's patch applied) and the nonce, and the operator under judgement
is the one whose ``cases/<name>/criteria.json`` the patch touches (one per candidate). The rows are the
operator module's rows, passed to the registry's ``check``. Thresholds and floors: :file:`operators.json` and the
frozen criteria. Without the registry (it is imported, not required) this module registers nothing and
``fluidcraft operator gate`` runs the same functions directly.

The whole pipeline runs once per candidate in a child interpreter rooted at the checkout (``ctx.python``), through
:func:`fluidcraft.harness.operators.gates.run_gate` with every stage (``keep_going``): the measurements run in 64-bit
floats exactly as ``fluidcraft operator gate`` runs them, the candidate's code never runs in the judge's process,
and the stages share one context as they do there. ``criteria.frozen`` reads the history of the criteria in the
candidate's own repository (its commits, not the single commit of the checkout); a patch file has no commits and
fails that check. ``option.off`` needs a full-suite run directory, which only ``fluidcraft operator gate
--suite-run`` takes, so here it stays ``n/a``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import PurePosixPath

from ..operators import gates as _op

try:  # the judge's registry
    from . import check, register  # type: ignore[attr-defined]
except ImportError:  # registry not installed: nothing to register
    check = register = None

EVIDENCE = {"criteria.frozen": "E3", "ref.order": "E3", "ref.order.heldout": "E3", "cuda.lockstep": "E2",
            "ref.triad": "E2", "cuda.triad": "E2", "cuda.determinism": "E1", "option.off": "E3",
            "regress.catalogue": "E4", "perf.step": "E1"}
_REPORTS: dict = {}
MARK = "L3-REPORT "


def operator_name(ctx) -> str | None:
    """The operator whose criteria the candidate touches (``cases/<name>/criteria.json``), or None."""
    touched = list(ctx.touched("cases/*/criteria.json")) if hasattr(ctx, "touched") else []
    names = sorted({PurePosixPath(getattr(f, "path", f)).parts[1] for f in touched})
    if len(names) > 1:
        raise ValueError(f"a level-3 candidate judges one operator, the patch touches {names}")
    return names[0] if names else None


def history(ctx) -> dict | None:
    """Where ``criteria.frozen`` reads the criteria's history (``operator.Context(history=...)``): the candidate's
    repository at its commit; for a working-tree candidate also its uncommitted files; None (the checkout itself)
    when the context does not say where the candidate came from."""
    cand = getattr(ctx, "candidate", None) or {}
    repo = getattr(ctx, "repo", None)
    if cand.get("kind") == "patch":
        return {"none": "the candidate is a patch file, which has no commits"}
    if repo is None or not cand.get("tip"):
        return None
    return {"root": str(repo), "head": cand["tip"], "working_tree": cand.get("kind") == "worktree"}


def child_code(root, name: str, nonce: int, hist: dict | None, stages=None, suite_run: str | None = None,
               judge_commit: str | None = None) -> str:
    """The program of the child interpreter: the pipeline (every stage unless ``stages``), its report on one marked
    line; ``suite_run`` is a full-suite run directory of the same code for option.off, ``judge_commit`` the commit
    option.off collects and compares against."""
    return ("import json\n"
            "from fluidcraft.harness.operators import gates as op\n"
            f"rep = op.run_gate({str(root)!r}, {name!r}, stages={stages!r}, nonce={int(nonce)}, keep_going=True, "
            f"history=json.loads({json.dumps(hist)!r}), suite_run={suite_run!r}, judge_commit={judge_commit!r})\n"
            "print()\n"
            f"print({MARK!r} + json.dumps(rep, default=str))\n")


def _report(ctx):
    """The pipeline's report for this candidate (run once per context, whatever its outcome), or None when no
    criteria are touched. The cache keeps the context itself beside its report, so a later context that happens
    to get the same ``id`` never reads an earlier candidate's report."""
    key = id(ctx)
    hit = _REPORTS.get(key)
    if hit is not None and hit[0] is ctx:
        return hit[1]
    name = operator_name(ctx)
    if name is None:
        rep = None
    else:
        try:
            p = ctx.python(child_code(ctx.root, name, ctx.nonce, history(ctx),
                                      suite_run=getattr(ctx, "suite_run", None),
                                      judge_commit=getattr(ctx, "judge_commit", None)))
        except subprocess.TimeoutExpired as ex:
            rep = {"error": f"the level-3 pipeline did not finish within {ex.timeout} s"}
        except OSError as ex:
            rep = {"error": f"the level-3 pipeline could not start: {type(ex).__name__}: {ex}"}
        else:
            lines = [ln for ln in p.stdout.splitlines() if ln.startswith(MARK)]
            try:
                rep = json.loads(lines[-1][len(MARK):])
            except (IndexError, ValueError):
                rep = {"error": f"the level-3 pipeline did not report (exit {p.returncode}): {p.stderr[-2000:]}"}
    _REPORTS[key] = (ctx, rep)
    return rep


def _adapt(gate):
    def run(ctx):
        rep = _report(ctx)
        if rep is None:
            return [check(gate, None, "cases/<name>/criteria.json in the candidate", "n/a", gate=gate,
                          evidence=EVIDENCE[gate], note="no operator criteria in the patch")]
        if "error" in rep:
            return [check(gate, None, "the pipeline runs", "fail", gate=gate, evidence=EVIDENCE[gate],
                          note=rep["error"])]
        out = []
        for r in (r for r in rep["checks"] if r["gate"] == gate):
            c = check(r["name"], r["value"], r["threshold"], r["verdict"], gate=r["gate"], evidence=r["evidence"],
                      source=r["source"], threshold_source=r["threshold_source"], heldout=r["heldout"],
                      counts=r["counts"], note=r.get("note"))
            if "applies" in r:              # a gate that does not apply to this option (not missing)
                c["applies"] = r["applies"]
            if r.get("device_only"):        # tier C: only the CUDA layer can fill it (deferred, not missing)
                c["device_only"] = True
            out.append(c)
        if gate == _op.load_slots()["pipeline"][0]:     # once per certificate: where the measurements ran
            env = rep.get("environment") or {}
            out.append(check("operator.environment", env, "64-bit floats", "pass" if env.get("x64") else "fail",
                             gate=gate, evidence="E1",
                             note="the child interpreter of the level-3 pipeline"))
        return out

    run.__name__ = "l3_" + gate.replace(".", "_")
    return run


if register is not None:
    for _gate in _op.GATES:
        register(_gate, evidence=EVIDENCE[_gate], owner="operator")(_adapt(_gate))
