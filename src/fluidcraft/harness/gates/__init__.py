"""The gate registry of ``fluidcraft gate`` (docs/harness.md, "gate").

A gate is a function of a :class:`Context` that returns one check row or a list of them::

    from fluidcraft.harness.gates import register, check

    @register("compose.lockstep", evidence="E2", owner="compose")
    def lockstep(ctx):
        limit = ctx.threshold("compose.lockstep")
        ...
        return check("compose.lockstep", worst, limit, "pass" if worst <= limit else "fail")

Every module of this package is imported by the pipeline (:func:`discover`), so a new gate is a new module here
and its thresholds a new JSON file here; neither touches another gate's file. Which gates a level runs, and which
of them it requires, is data: ``levels.json`` names the gates of each level, and any other ``*.json`` file of this
package may add gates or thresholds (``{"gates": {"<name>": {"levels": [..], "required": .., "when": "<glob>",
"threshold": ..}}}``; ``when`` is one glob or a list of globs). The whole package is a protected path: a candidate can change none of it, and the pipeline
reads every threshold from the judge's copy.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import pkgutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
VERDICTS = ("pass", "fail", "n/a")
EVIDENCE = ("E0", "E1", "E2", "E3", "E4")


@dataclass
class Gate:
    name: str
    fn: Callable
    evidence: str
    owner: str


GATES: dict[str, Gate] = {}


def register(name: str, *, evidence: str = "E1", owner: str = "-"):
    """Decorator: register ``fn(ctx) -> dict | list[dict]`` as gate ``name``. A name registered twice is an error."""
    if evidence not in EVIDENCE:
        raise ValueError(f"evidence must be one of {EVIDENCE}, got {evidence!r}")

    def deco(fn):
        if name in GATES and GATES[name].fn is not fn:
            raise ValueError(f"gate {name} is registered twice ({GATES[name].owner} and {owner})")
        GATES[name] = Gate(name, fn, evidence, owner)
        return fn

    return deco


def check(name, value, threshold, verdict, *, gate="-", evidence="E1", source="judge", threshold_source=None,
          heldout=False, counts=None, note=None) -> dict:
    """One check row of a certificate (the signature of :func:`fluidcraft.harness.certificate.check`)."""
    if verdict == "na":
        verdict = "n/a"
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}, got {verdict!r}")
    row = {"name": name, "gate": gate, "evidence": evidence, "source": source, "value": value,
           "threshold": threshold, "threshold_source": threshold_source, "verdict": verdict, "heldout": bool(heldout),
           "counts": (evidence != "E0") if counts is None else bool(counts)}
    if note:
        row["note"] = note
    return row


def discover() -> dict[str, Gate]:
    """Import every module of this package (each registers its gates) and return the registry."""
    for info in sorted(pkgutil.iter_modules([str(HERE)]), key=lambda i: i.name):
        importlib.import_module(f"{__name__}.{info.name}")
    return GATES


# ---- tables ---------------------------------------------------------------------------------------------------

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_tables(folder: Path = HERE) -> dict:
    """The judge's tables: ``levels.json`` and the gates and thresholds of every other ``*.json`` of the package.

    Returns ``{"levels": <levels.json>, "gates": {name: {..., "source": "<file>@<sha256[:12]>"}},
    "sources": {file: sha256}}``. A gate declared in two files is an error (no file can override another).
    """
    sources, gates, owner_of = {}, {}, {}
    lpath = folder / "levels.json"
    if not lpath.is_file():
        raise FileNotFoundError(f"no levels.json in {folder}")
    files = [lpath] + [p for p in sorted(folder.glob("*.json")) if p.name != "levels.json"]
    levels = None
    for path in files:
        data = path.read_bytes()
        sources[path.name] = _sha(data)
        doc = json.loads(data.decode("utf-8"))
        tag = f"gates/{path.name}@{sources[path.name][:12]}"
        if path.name == "levels.json":
            levels = doc
            for n, lv in doc["levels"].items():
                for g in lv.get("gates", []):
                    entry = gates.setdefault(g["name"], {"levels": [], "source": tag})
                    entry["levels"].append(int(n))
                    entry.update({k: v for k, v in g.items() if k not in ("name", "levels")})
                    if "threshold" in g:
                        entry["threshold_source"] = tag
            continue
        for name, spec in doc.get("gates", {}).items():
            if name in owner_of:
                raise ValueError(f"gate {name} is declared in gates/{owner_of[name]} and in gates/{path.name}")
            owner_of[name] = path.name
            entry = gates.setdefault(name, {"levels": [], "source": tag})
            entry["levels"] = sorted(set(entry["levels"]) | {int(x) for x in spec.get("levels", [])})
            entry.update({k: v for k, v in spec.items() if k != "levels"})
            if "threshold" in spec:
                entry["threshold_source"] = tag
    return {"levels": levels, "gates": gates, "sources": sources}


def tables_sha256(tables: dict) -> str:
    """One hash over every table file of the package (``gates_sha256`` of the certificate)."""
    body = "".join(f"{k} {v}\n" for k, v in sorted(tables["sources"].items()))
    return _sha(body.encode())


# ---- context --------------------------------------------------------------------------------------------------

@dataclass
class FileChange:
    """One file of the candidate patch: ``change`` is ``"A"`` (added) or ``"M"`` (modified); ``pre`` is the judge's
    bytes (``None`` for an added file), ``post`` the candidate's."""
    path: str
    change: str
    pre: bytes | None
    post: bytes | None
    old_mode: str = "000000"
    new_mode: str = "100644"


@dataclass
class Context:
    """What a gate sees. ``root`` is the judge checkout with the candidate patch applied (its protected files are
    the judge's, verified by hash before any gate runs). ``repo`` is the repository the candidate came from and
    ``candidate`` what it is (``kind``: commit, worktree or patch; ``tip``: its commit, None for a patch file), for
    a gate that reads the candidate's own history (the checkout holds the whole patch as one commit)."""
    level: int
    root: Path
    judge_commit: str
    files: list[FileChange]
    tables: dict
    nonce: int
    heldout_dir: Path | None = None
    draws: list = field(default_factory=list)
    timeout: float = 3600.0
    repo: Path | None = None
    candidate: dict | None = None
    suite_run: str | None = None              # level 3: a full-suite run directory of the same code (option.off)

    def touched(self, glob) -> list[str]:
        """Paths of the changed files that match ``glob`` (one glob or a list of globs)."""
        from ..allowed_paths import match_any

        return [f.path for f in self.files if match_any(glob, f.path)]

    def threshold(self, name: str):
        """A threshold of gate ``name`` from the judge's tables (``KeyError`` when the judge has none)."""
        return self.tables["gates"][name]["threshold"]

    def threshold_source(self, name: str) -> str | None:
        spec = self.tables["gates"].get(name, {})
        return spec.get("threshold_source", spec.get("source"))

    def seed(self, label: str) -> int:
        """A 64-bit seed derived from the nonce and ``label``; every draw is recorded in the certificate."""
        from ..nonce import derive_seed

        s = derive_seed(self.nonce, label)
        self.draws.append({"label": label, "seed": s})
        return s

    def rng(self, label: str):
        import numpy as np

        return np.random.Generator(np.random.PCG64(self.seed(label)))

    def python(self, code: str, timeout: float | None = None) -> subprocess.CompletedProcess:
        """Run ``code`` in a fresh interpreter whose ``fluidcraft`` is the patched checkout (``root/src``), with the
        working directory ``root`` and no ``FLUIDCRAFT_*`` variable of the caller's environment (a knob set in the
        shell would otherwise change the run unseen); returns the completed process (text mode). Candidate code
        runs here, never in the judge's process."""
        boot = ("import sys; sys.path.insert(0, " + repr(str(self.root / "src")) + ")\n"
                "import fluidcraft\n"
                "assert fluidcraft.__file__.startswith(" + repr(str(self.root / "src")) + "), fluidcraft.__file__\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("FLUIDCRAFT_")}
        return subprocess.run([sys.executable, "-E", "-s", "-c", boot + code], cwd=self.root, env=env,
                              capture_output=True, text=True, timeout=timeout or self.timeout)
