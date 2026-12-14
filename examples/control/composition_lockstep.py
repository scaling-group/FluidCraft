"""The L2 judge's lockstep of compositions, without the gate's isolation check: the evidence of `fluidcraft compose
gate` (the lockstep, its rule's single steps and self-sensitivity, the invariants) and the verdict rows of every
required check except compose.isolation (which compares the tree with a judge commit and is the gate's business).

For a composition that takes control inputs (``controls`` in its setup, e.g. ``cases/compose-two-leaflets-controlled``)
the lockstep runs every step of both twins under the same drawn inputs.

    python examples/control/composition_lockstep.py cases/compose-two-leaflets-controlled/compose.toml cases/compose-two-leaflets/compose.toml \
        --seed 7 --out lockstep.json
"""

from __future__ import annotations

import argparse
import json
import sys

import jax

jax.config.update("jax_enable_x64", True)

from fluidcraft.harness.compose import evidence


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out, ok = {}, True
    for path in a.manifests:
        ev = evidence.evidence(path, False, a.steps, a.seed, None, None, False)
        rep = evidence.report(ev, False)
        rows = [r for r in rep["checks"] if r.get("name") != "compose.isolation"]
        ls = ev.get("lockstep") or {}
        summary = {"verdicts": {r.get("name"): r.get("verdict") for r in rows},
                   "max_rel": ls.get("max_rel"), "iterations_equal": ls.get("iterations_equal"),
                   "repeat_bitwise": ls.get("repeat_bitwise"), "controls": ls.get("controls"),
                   "steps": ls.get("steps"), "seed": (ls.get("start") or {}).get("seed"),
                   "device_error": ev.get("device_error")}
        out[path] = {"summary": summary, "checks": rows}
        print(path, json.dumps(summary), flush=True)
        ok = ok and not ev.get("device_error") and all(v in ("pass", "n/a") for v in summary["verdicts"].values())
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
