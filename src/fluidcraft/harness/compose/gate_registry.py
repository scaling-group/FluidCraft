"""The gate registry as the L2 gates use it: :func:`register` and :func:`check`.

When the judge's registry (:mod:`fluidcraft.harness.gates`) is installed its functions are used; otherwise this
module provides the same signatures, so that ``fluidcraft compose gate`` runs on its own.
"""

from __future__ import annotations

GATES: dict = {}


def _local_register(name: str, evidence: str = "E1", owner: str | None = None):
    def wrap(fn):
        GATES[name] = {"fn": fn, "evidence": evidence, "owner": owner}
        return fn
    return wrap


def _local_check(name, value, threshold, verdict, *, gate="-", evidence="E1", source="judge", threshold_source=None,
                 heldout=False, counts=None, note=None) -> dict:
    if verdict not in ("pass", "fail", "n/a"):
        raise ValueError(f"verdict {verdict!r}")
    out = {"name": name, "gate": gate, "evidence": evidence, "source": source, "value": value,
           "threshold": threshold, "threshold_source": threshold_source, "verdict": verdict, "heldout": bool(heldout)}
    if counts is not None:
        out["counts"] = bool(counts)
    if note:
        out["note"] = note
    return out


try:  # the judge's gate registry, when present
    from ..gates import check, register

    JUDGE_REGISTRY = True
except ImportError:
    register, check = _local_register, _local_check
    JUDGE_REGISTRY = False
