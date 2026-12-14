"""The schema of catalogue entries (docs/harness.md, "the catalogue"), checked by the tests: the required fields,
the allowed values and the admission rules, and the same for the ``cores`` blocks of other solver cores."""

from __future__ import annotations

from fluidcraft.harness import catalogue

STATUSES = ("code-verification", "validated", "report-only", "showcase")
BODIES = ("none", "fixed", "prescribed", "free", "hinged", "deforming", "self-propelled")
HEAT = ("none", "forced", "conjugate", "buoyancy")
DIMS = (2, 3, "generic")
REQUIRED = ("id", "title", "status", "bench_case", "entry", "quick", "physics", "regime", "solver_path", "knobs",
            "validated", "grids", "misses", "cost", "speed", "certify")
CORE_REQUIRED = ("bench_case", "entry", "status", "solver_path", "validated", "misses", "certify")


def problems(entry: dict) -> list[str]:
    """What is wrong with one entry (empty when it follows the schema and the admission rules of docs/harness.md)."""
    out = [f"missing {k}" for k in REQUIRED if k not in entry]
    if out:
        return out
    if entry["status"] not in STATUSES:
        out.append(f"status {entry['status']}")
    ph = entry["physics"]
    if ph.get("body") not in BODIES:
        out.append(f"body {ph.get('body')}")
    if ph.get("heat") not in HEAT:
        out.append(f"heat {ph.get('heat')}")
    if ph.get("dim") not in DIMS:
        out.append(f"dim {ph.get('dim')}")
    if not entry["validated"]:
        out.append("nothing validated")
    for v in entry["validated"]:
        ref = v.get("reference", {})
        if not ref.get("sources"):
            out.append(f"no source for {v.get('quantity')}")
        if entry["status"] in ("report-only", "showcase") and v.get("judged") and not _exact(ref):
            out.append(f"judged against an external source in a {entry['status']} entry: {v.get('quantity')}")
    if ph.get("steady") and entry["speed"] is not None:
        out.append("speed on a steady case")
    for r in entry["cost"]["runs"]:
        if r.get("hardware") != "H200":
            out.append(f"cost without H200: {r.get('label')}")
        if r.get("kind") not in ("recorded", "arithmetic", "estimate"):
            out.append(f"cost kind {r.get('kind')}")
    if entry["bench_case"] is None and entry["entry"].startswith("fluidcraft score"):
        out.append("score entry without a bench case")
    if entry["bench_case"] is not None and entry["entry"] != f"fluidcraft score {entry['bench_case']}":
        out.append("entry does not name the bench case")
    return out + core_problems(entry)


def core_problems(entry: dict) -> list[str]:
    """What is wrong with the ``cores`` block of one entry (the blocks of cores other than the default)."""
    out = []
    for name, block in entry.get("cores", {}).items():
        if name not in catalogue.core_names() or name == catalogue.DEFAULT_CORE:
            out.append(f"core {name}")
            continue
        out += [f"core {name}: missing {k}" for k in CORE_REQUIRED if k not in block]
        if "status" in block and block["status"] not in STATUSES:
            out.append(f"core {name}: status {block['status']}")
        if "bench_case" in block and block.get("entry") != f"fluidcraft --core {name} score {block['bench_case']}":
            out.append(f"core {name}: entry does not name the bench case")
        for v in block.get("validated", []):
            if not v.get("reference", {}).get("sources"):
                out.append(f"core {name}: no source for {v.get('quantity')}")
    return out


def _exact(ref: dict) -> bool:
    """A verification reference (exact input, energy balance, the finer grid), not a published source."""
    return all(s in ("exact", "grid-to-grid comparison") or s.startswith("exact") for s in ref.get("sources", ()))
