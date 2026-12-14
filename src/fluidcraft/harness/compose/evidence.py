"""Raw evidence of the L2 gate for one composition manifest (no verdicts; :mod:`fluidcraft.harness.compose.verdicts`
judges it).

:func:`evidence` returns a JSON-ready object: the manifest and its static check, the catalogue entries and tests
the composition affects, the device recipe and its check, and (unless only the check is asked for) the lockstep of
the device composition against its reference twin with the conservation checks per step, the repeated device run,
the files changed against the judge commit and, with the regression stage, the affected tests and quick
certificates. This is the part that runs the candidate's code; the judge runs it in a fresh interpreter.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from . import manifest as mf
from . import verdicts as vd

ROOT = Path(__file__).resolve().parents[4]


def _setup_of(comp):
    mod, _, fn = comp.setup.partition(":")
    return getattr(importlib.import_module(mod), fn)(comp)


def environment() -> dict:
    out = {"python": platform.python_version()}
    try:
        import jax

        out.update(jax=jax.__version__, backend=jax.default_backend(), x64=bool(jax.config.jax_enable_x64))
        gpus = [d for d in jax.devices() if d.platform == "gpu"]
        out["device"] = gpus[0].device_kind if gpus else None
    except Exception as ex:  # reported only
        out["jax_error"] = str(ex)
    from .. import tier

    t = tier.detect()
    out["cuda_layer"] = bool(t["device_layer"])
    out["tier"] = t["tier"]
    out["device_name"] = t["device"]
    out["tier_forced"] = t["forced"]
    out["kernels"] = t.get("kernels")
    return out


def changed_files(judge_commit: str, root: Path) -> list:
    """``[(path, change)]`` of the working tree of ``root`` against ``judge_commit`` (``git diff --name-status``,
    untracked files counted as added)."""
    out = subprocess.run(["git", "-C", str(root), "diff", "--name-status", judge_commit], capture_output=True,
                         text=True, check=True).stdout
    files = []
    for ln in out.splitlines():
        parts = ln.split("\t")
        files.append((parts[-1], parts[0][0]))
    extra = subprocess.run(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"],
                           capture_output=True, text=True, check=True).stdout.split()
    files += [(p, "A") for p in extra]
    return files


def _progress(row: dict) -> None:
    """One line per finished part on stderr, so that a run stopped early still shows what it did."""
    print("l2 " + json.dumps(row, default=str), file=sys.stderr, flush=True)


def regress(plan: dict, root: Path) -> list:
    """Runs the affected tests (pytest) and the quick certificates of the affected catalogue entries that have a
    quick mode; ``[{"what", "status", ...}]``."""
    from .. import catalogue

    out = []
    for t in plan["tests"]:
        tic = time.perf_counter()
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", t], cwd=str(root),
                           capture_output=True, text=True)
        tail = p.stdout.strip().splitlines()[-1:] if p.stdout.strip() else []
        out.append({"what": f"test {t}", "status": "pass" if p.returncode == 0 else f"fail (exit {p.returncode})",
                    "summary": tail[0] if tail else "", "seconds": time.perf_counter() - tic})
        _progress(out[-1])
    entries = {e["id"]: e for e in catalogue.load()["cases"]}
    for cid in plan["catalogue"]:
        e = entries.get(cid)
        if e is None or not e.get("bench_case") or not e.get("quick"):
            out.append({"what": f"catalogue {cid}", "status": "not runnable",
                        "summary": "no quick mode through certify; covered by the module's tests"})
            continue
        tic = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            dest, rep = Path(tmp) / "cert.json", Path(tmp) / "report.json"
            p = subprocess.run([sys.executable, "-m", "fluidcraft.cli", "certify", cid, "--quick", "--out",
                                str(dest), "--report-out", str(rep)], cwd=tmp, capture_output=True, text=True)
            cert = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
            try:
                report = json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else {}
            except ValueError:
                report = {}
        refused = report.get("refused") if isinstance(report, dict) else None
        if isinstance(refused, dict) and refused.get("reason") == "memory":
            # the case's builder refused up front: it does not fit this GPU (the judge checks the claim)
            out.append({"what": f"catalogue {cid}", "status": "deferred: memory",
                        "needs_gb": refused.get("needs_gb"), "have_gb": refused.get("have_gb"),
                        "free_gb": refused.get("free_gb"), "estimate_of": refused.get("what"),
                        "summary": "refused before the run: not enough GPU memory",
                        "seconds": time.perf_counter() - tic})
            _progress(out[-1])
            continue
        v = cert.get("verdict", f"no certificate (exit {p.returncode})")
        if v == "unavailable":
            from .. import tier

            if not tier.has_device_layer():        # tier C: an entry that needs the CUDA layer cannot start here
                out.append({"what": f"catalogue {cid}", "status": f"not runnable here ({tier.NO_DEVICE})",
                            "summary": f"certify --quick: {v}", "seconds": time.perf_counter() - tic})
                _progress(out[-1])
                continue
        out.append({"what": f"catalogue {cid}", "status": "pass" if v == "pass" else f"fail ({v})",
                    "summary": f"certify --quick: {v}", "seconds": time.perf_counter() - tic})
        _progress(out[-1])
    return out


def evidence(path, check_only: bool = False, steps: int | None = None, seed: int | None = None,
             judge_commit: str | None = None, root: Path | None = None, do_regress: bool = False) -> dict:
    import jax

    jax.config.update("jax_enable_x64", True)
    tab = mf.table()
    root = Path(root or ROOT)
    ev = {"schema": "fluidcraft-l2-evidence/1", "manifest_path": str(path), "check_only": bool(check_only),
          "environment": environment(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        comp = mf.load(path)
    except Exception as ex:
        ev["manifest_error"] = f"{type(ex).__name__}: {ex}"
        return ev
    ev["composition"] = comp.to_dict()
    ev["manifest"] = mf.check_manifest(comp, tab)
    ev["affected"] = vd.affected(ev["composition"], tab)
    if judge_commit:
        try:
            ev["files"] = changed_files(judge_commit, root)
            ev["judge_commit"] = judge_commit
        except Exception as ex:
            ev["files_error"] = f"{type(ex).__name__}: {ex}"
    if not ev["environment"].get("cuda_layer"):
        from .. import tier

        t = tier.detect()
        ev["device_error"] = tier.NO_DEVICE if tier.reference_only_here() else             f"the CUDA layer is not usable on this GPU machine: {t['why']}"
        ev["no_device_layer"] = True
        if not check_only:
            # tier C: the reference twin alone, for the conservation checks of the composition
            try:
                from . import lockstep

                seed = int.from_bytes(os.urandom(4), "little") if seed is None else int(seed)
                n = int(steps or tab["lockstep"]["steps"])
                ev["reference_run"] = lockstep.reference_run(_setup_of(comp), n, seed, ev["manifest"]["invariants"],
                                                             progress=_progress)
            except Exception as ex:  # noqa: BLE001 - a failed reference run fails the invariants gate
                ev["reference_error"] = f"{type(ex).__name__}: {ex}"
                ev["traceback"] = traceback.format_exc()
    else:
        try:
            setup = _setup_of(comp)
            seed = int.from_bytes(os.urandom(4), "little") if seed is None else int(seed)
            if check_only:
                import numpy as np

                dev = setup.device(setup.initial(np.random.default_rng(seed)))
                recipe = list(dev.recipe())
                del dev
            else:
                from . import lockstep

                n = int(steps or tab["lockstep"]["steps"])
                named = vd.lockstep_rule(ev, tab)
                rule = tab["lockstep"]["rules"][named] if named else None
                ls = lockstep.run(setup, n, seed, ev["manifest"]["invariants"], progress=_progress, rule=rule)
                ev["lockstep"] = ls
                recipe = ls["recipe"]
            ev["recipe_check"] = mf.check_recipe(comp, recipe, tab)
            ev["recipe"] = recipe
        except Exception as ex:
            ev["device_error"] = f"{type(ex).__name__}: {ex}"
            ev["traceback"] = traceback.format_exc()
    if do_regress and not check_only:
        ev["regress"] = regress(ev["affected"], root)
    return ev


def report(ev: dict, check_only: bool = False) -> dict:
    """The verdict block: the check rows of the gates and the verdict (``pass``, ``fail``, ``incomplete``)."""
    tab = mf.table()
    if check_only:
        names = ["compose.manifest", "compose.recipe"]
    else:
        names = [g["name"] if isinstance(g, dict) else g for g in tab["required"]]
    from .. import tier

    checks = vd.rows(ev, tab, names)
    out = {"composition": ev.get("composition"), "subject": subject(ev), "checks": checks,
           "verdict": vd.verdict(checks, names)}
    if check_only and out["verdict"] == tier.REFERENCE_PASS:
        # a check without the device recipe ran nothing substantive beyond the manifest: not a pass
        out["verdict"] = "incomplete"
        out["note"] = "compose check on a machine without the CUDA layer: the manifest is read, the device recipe " \
                      "is not; run compose gate for the reference-layer checks"
    env = ev.get("environment") or {}
    out["hardware"] = {"tier": env.get("tier"), "device": env.get("device_name"), "backend": env.get("backend"),
                       "kernels": env.get("kernels"), "tier_forced": env.get("tier_forced")}
    deferred = [d for c in checks for d in c.get("memory_deferred") or []]
    if deferred:
        out["regression_deferred"] = deferred
    if out["verdict"] == tier.REFERENCE_PASS:
        out["device_lockstep"] = {"run": False, "why": tier.NO_DEVICE, "where": tier.DEFERRED,
                                  "not_run": [c["name"] for c in checks if tier.is_device_only(c)]}
    return out


def subject(ev: dict) -> dict | None:
    """The ``subject.composition`` block of a certificate (``fluidcraft-certificate/2``): the step, the modules with
    their declared points, the reference constructor, the manifest's and the recipe's SHA-256."""
    import hashlib

    comp = ev.get("composition")
    if comp is None:
        return None
    recipe = ev.get("recipe")
    path = ev.get("manifest_path")
    try:
        msha = hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
    except OSError:
        msha = None
    return {"step": comp["step"], "path": "CUDA layer against the JAX reference layer",
            "modules": [{"cls": m["cls"], "points": m["points"]} for m in comp["modules"]],
            "reference": comp["reference"], "manifest_sha256": msha,
            "recipe_sha256": hashlib.sha256("\n".join(recipe).encode()).hexdigest() if recipe else None,
            "recipe_lines": len(recipe) if recipe else None}

