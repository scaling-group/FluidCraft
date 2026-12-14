"""Certificate version 2 (``fluidcraft-certificate/2``, design section 6.1): what ran, with which fully resolved
parameters, from which code, on which hardware, every check with its value, threshold, the source of the threshold
and its evidence level, and the trust block (anchor, distance vector, envelope class, the claim it allows).

Evidence levels (design section 2.3)::

    E0 self-reported   the case's own checks: shown, never make a certificate pass (a failure still fails it)
    E1 health          ran, finite, no error, the spec and the environment are as declared
    E2 consistency     device against the reference layer, tangent / adjoint, batch against single runs
    E3 verification    order of accuracy, exact solutions, conservation, divergence
    E4 coverage        inside a validated envelope at a judged resolution
    E5 validation      catalogue admission with sources and a human sign-off: no command produces it

Verdicts: ``fail`` (a check that counts failed, or a self-reported failure), ``unavailable`` (the case could not
start here), ``incomplete`` (a required check is missing or ``n/a``, or more result checks are ``n/a`` than
pass), ``pass``. A certificate never says "validated".

The id is the SHA-256 of the canonical body (sorted keys, no spaces, without ``id``); :func:`verify` recomputes
it. Version 1 certificates (``fluidcraft-certificate/1``) are read by :func:`read`.

Writer API (also used by ``fluidcraft gate``): :func:`check` makes a check row, :func:`assemble` a certificate.
The standard library only.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import time
from pathlib import Path

from . import knobs as knobs_mod
from .hostid import host_id

SCHEMA = "fluidcraft-certificate/2"
SCHEMA_V1 = "fluidcraft-certificate/1"
EVIDENCE = {"E0": "self-reported", "E1": "health", "E2": "consistency", "E3": "verification", "E4": "coverage",
            "E5": "validation"}
EXIT = {"pass": 0, "fail": 1, "unavailable": 3, "incomplete": 4, "pass (reference layer)": 0}
# Checks that only state facts about the run (not results); they do not enter the n/a count.
BOOKKEEPING = ("ran", "errors", "spec.schema", "env.declared")
REQUIRED = ("ran", "finite", "errors", "spec.schema", "env.declared")

SAYS = {
    "pass": "the run is healthy by these checks",
    "fail": "the run failed at least one check (see checks)",
    "incomplete": "a required check is missing or could not be read; nothing is certified",
    "unavailable": "the case could not start here (the CUDA layer is built for sm_90 and tested on H200)",
    "pass (reference layer)": "every required check that runs on the reference layer passed; the stages that need "
                              "the CUDA layer did not run on this machine (see device_lockstep)",
}
DOES_NOT_SAY = {
    "quick": "a quick run is a health check on a coarse, short grid: it says nothing about accuracy",
    "full": "verification is not validation: a certificate never says validated; validation is a catalogue "
            "entry with its sources and a human sign-off",
}


def check(name, value, threshold, verdict, *, gate="-", evidence="E1", source="judge", threshold_source=None,
          heldout=False, counts=None, note=None) -> dict:
    """One check row. ``counts`` defaults to ``evidence != "E0"``; an ``E0`` row never makes a certificate pass,
    but its failure fails it."""
    if verdict not in ("pass", "fail", "n/a"):
        raise ValueError(f"check verdict {verdict!r}")
    if evidence not in EVIDENCE:
        raise ValueError(f"evidence {evidence!r}")
    out = {"name": name, "gate": gate, "evidence": evidence, "source": source, "value": value,
           "threshold": threshold, "threshold_source": threshold_source, "verdict": verdict, "heldout": heldout,
           "counts": (evidence != "E0") if counts is None else counts}
    if note:
        out["note"] = note
    return out


def canonical(obj) -> str:
    return knobs_mod.canonical(obj)


def body_sha256(cert: dict) -> str:
    return hashlib.sha256(canonical({k: v for k, v in cert.items() if k != "id"}).encode()).hexdigest()


def summarise(checks: list[dict], required=()) -> dict:
    names = {c["name"] for c in checks if c["verdict"] != "n/a"}
    missing = sorted(n for n in required if n not in names)
    return {"pass": sum(c["verdict"] == "pass" for c in checks),
            "fail": sum(c["verdict"] == "fail" for c in checks),
            "na": sum(c["verdict"] == "n/a" for c in checks),
            "required_missing": missing}


def verdict_of(checks: list[dict], summary: dict, unavailable: bool = False) -> str:
    """fail, unavailable, incomplete or pass (see the module docstring)."""
    if any(c["verdict"] == "fail" and (c["counts"] or c["evidence"] == "E0") for c in checks):
        return "fail"
    if unavailable:
        return "unavailable"
    if summary["required_missing"]:
        return "incomplete"
    results = [c for c in checks if c["counts"] and c["name"] not in BOOKKEEPING and not c.get("device_only")]
    if sum(c["verdict"] == "n/a" for c in results) > sum(c["verdict"] == "pass" for c in results):
        return "incomplete"
    return "pass"


def assemble(*, level, subject, anchor, trust, provenance, hardware, run, checks, required=REQUIRED,
             mode="quick", case=None, source="run", unavailable=False, extra=None, device_deferred=None,
             regression_deferred=None) -> dict:
    """A version 2 certificate from its parts; computes the summary, the verdict, the texts and the id.
    ``device_deferred``: required gates that only the CUDA layer can run and that did not run on this machine
    (tier C); a certificate that otherwise passes says ``pass (reference layer)`` and names them."""
    summary = summarise(checks, required)
    verdict = verdict_of(checks, summary, unavailable)
    if verdict == "pass" and device_deferred:
        from .tier import DEFERRED, NO_DEVICE, REFERENCE_PASS

        verdict = REFERENCE_PASS
        extra = dict(extra or {}, device_lockstep={"run": False, "why": NO_DEVICE, "where": DEFERRED,
                                                   "not_run": sorted(device_deferred)})
    evidence = sorted({c["evidence"] for c in checks if c["verdict"] == "pass" and c["counts"]})
    if trust is not None:
        trust = dict(trust, evidence=evidence)
    if verdict == "pass" and regression_deferred:
        from .tier import deferred_verdict

        verdict = deferred_verdict(len(regression_deferred))
        extra = dict(extra or {}, regression_deferred=list(regression_deferred))
    says = SAYS.get(verdict) or (SAYS["pass"] + "; regression cases too large for this GPU are deferred to a "
                                 "larger GPU or CI (see regression_deferred)")
    if verdict == "pass" and trust is not None and trust.get("claim"):
        says = says + "; " + trust["claim"]
    if verdict == "incomplete" and summary["required_missing"]:
        says = says + " (missing: " + ", ".join(summary["required_missing"]) + ")"
    cert = {"certificate": SCHEMA, "level": level, "case": case, "mode": mode, "source": source,
            "subject": subject, "anchor": anchor, "trust": trust, "provenance": provenance, "hardware": hardware,
            "run": run, "checks": checks, "required": list(required), "summary": summary, "verdict": verdict,
            "says": says, "does_not_say": DOES_NOT_SAY["quick" if mode == "quick" else "full"]}
    if extra:
        cert.update(extra)
    cert["id"] = body_sha256(cert)
    return cert


def verify(cert: dict) -> bool:
    """Whether a version 2 certificate's id is the hash of its body (it was not edited after it was written)."""
    return cert.get("certificate") == SCHEMA and cert.get("id") == body_sha256(cert)


def read(doc: dict) -> dict:
    """A certificate of either version as ``{schema, verdict, checks, id_ok, note, certificate}``."""
    kind = doc.get("certificate")
    if kind == SCHEMA_V1:
        return {"schema": 1, "verdict": doc.get("verdict"), "checks": doc.get("checks", []), "id_ok": None,
                "note": "a version 1 certificate, read under version 1 rules: it does not record the parameters "
                        "the case ran with, the code, or evidence levels; its catalogue status is the anchor's",
                "certificate": doc}
    if kind == SCHEMA:
        ok = verify(doc)
        return {"schema": 2, "verdict": doc.get("verdict") if ok else "fail", "checks": doc.get("checks", []),
                "id_ok": ok, "note": None if ok else "the id does not match the body: the certificate was edited",
                "certificate": doc}
    raise ValueError(f"not a FluidCraft certificate (certificate = {kind!r})")


def is_certificate(doc) -> bool:
    return isinstance(doc, dict) and doc.get("certificate") in (SCHEMA, SCHEMA_V1)


# ---- provenance and hardware ----------------------------------------------------------------------------------

def _git(root: Path, *args) -> bytes | None:
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def source_root() -> Path:
    """The checkout this package was imported from (``src/fluidcraft/harness`` three levels up)."""
    return Path(__file__).resolve().parents[3]


def provenance_here() -> dict:
    """Commit, dirty flag, SHA-256 of the uncommitted change (``git diff HEAD`` plus untracked files) and the
    files it touches, for the checkout the code was imported from; ``commit`` is ``None`` outside a git
    checkout (an installed package), with the package version instead."""
    root = source_root()
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    head = _git(root, "rev-parse", "HEAD")
    if head is None:
        try:
            from importlib.metadata import version
            ver = version("fluidcraft")
        except Exception:      # noqa: BLE001 - metadata is optional
            ver = None
        return {"commit": None, "dirty": None, "patch_sha256": None, "files_touched": None,
                "package_version": ver, "note": "not a git checkout", "created_utc": created}
    status = (_git(root, "status", "--porcelain", "--untracked-files=all") or b"").decode("utf-8", "replace")
    files = sorted({line[3:].split(" -> ")[-1].strip().strip('"') for line in status.splitlines() if line.strip()})
    patch = hashlib.sha256(_git(root, "diff", "HEAD", "--binary") or b"")
    for line in status.splitlines():
        if line.startswith("??"):
            name = line[3:].strip().strip('"')
            p = root / name
            if p.is_file():
                patch.update(name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return {"commit": head.decode().strip(), "dirty": bool(files),
            "patch_sha256": patch.hexdigest() if files else None, "files_touched": files, "created_utc": created}


def hardware_of(environment: dict | None, extra: dict | None = None) -> dict:
    """The hardware block from a report's environment (the host name as a salted identity, :mod:`.hostid`)."""
    env = dict(environment or {})
    host = env.pop("host", None) or platform.node()
    out = {"backend": env.get("backend"), "devices": env.get("devices"), "device_kind": env.get("device_kind"),
           "jax": env.get("jax"), "x64": env.get("x64"), "python": env.get("python") or platform.python_version(),
           "host_hash": host_id(host)}
    out.update(extra or {})
    return out


def file_sha256(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def fluidcraft_env() -> dict:
    return {k: os.environ[k] for k in sorted(os.environ) if k.startswith("FLUIDCRAFT_")}
