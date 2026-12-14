"""The validated envelope of a catalogue entry and the distance of a run from it (design section 6.2).

Every catalogue entry carries an ``envelope`` generated from its existing records (:func:`of_entry`; nothing is
rerun): the regime its judged runs cover (the recorded knob values inside the entry's own regime, where several
entries share a bench case), the knob values the catalogue has results for (from the case's
``KNOBS``), its geometry class, its solver path, the convection schemes and wall treatments of its results, and
its grid ladder. A run is placed against it by a distance vector, one entry per axis (never one number, so the
axis that is out shows):

* ``regime``: per dimensionless number, the decades outside the recorded range, ``|log10(x / nearest end)|``
  (0 inside; ``None`` when the entry records no range for that number). The numbers are the effective ones: when
  a geometry program changes the body's reference length and a knob declares that its numbers scale with it
  (``scales_with_length``), they are taken at the body's length, and ``regime_from_length`` names them;
* ``knobs``: the knobs whose value is not among the recorded values (knobs without a recorded list count
  their default of a full run as recorded; knobs that map to the regime are measured on the regime axis,
  the resolution knob on the resolution axis);
* ``geometry``: ``None`` without a geometry program; with one, the relative change of each parameter of the same
  program (``fluidcraft.geometry`` supplies the comparison between different programs);
* ``composition``: modules or cores added or removed against the entry's solver path;
* ``operators``: operator choices outside the recorded ones (convection scheme);
* ``resolution``: the grid knob's value against the judged ladder.

Classes: ``inside`` when every axis is zero and the resolution is not below the judged grids;
``adjacent`` when composition, operators and knobs agree, the resolution is not below the judged grids, and
either only the regime differs, by at most :data:`ADJACENT_DECADES` in every number, or only geometry
parameters differ, by at most :data:`ADJACENT_GEOMETRY` (with the numbers that moved only with the body's length
within :data:`ADJACENT_DECADES`); ``outside`` otherwise. Trust only goes down: a
certificate never says "validated"; validation is the catalogue entry with its sources.
"""

from __future__ import annotations

import math
import re

from . import catalogue
from . import knobs as knobs_mod
from .. import case_registry

ADJACENT_DECADES = 0.3
ADJACENT_GEOMETRY = 0.10

CLAIMS = {
    "inside": "inside the recorded envelope of {anchor} ({status}), at a recorded resolution",
    "adjacent": "adjacent to a validated case ({anchor}, {status}); verification checks only, not validated",
    "outside": "new result outside the envelope of {anchor}; verification checks only, not validated",
}
NOT_JUDGED = ("{anchor} is {status}: its results are reported, not judged, so no run near it inherits a "
              "judgement")


def _numbers(v):
    return [x for x in (v if isinstance(v, (list, tuple)) else [v]) if isinstance(x, (int, float))
            and not isinstance(x, bool)]


def _schemes(entry: dict) -> list[str]:
    out = set()
    for v in entry.get("validated", []):
        text = v.get("scheme")
        if isinstance(text, str):
            out.update(s for s in re.split(r"\s*(?:,|\band\b)\s*", text.strip()) if s)
    return sorted(out)


def _walls(entry: dict) -> list[str]:
    out = set()
    for v in entry.get("validated", []):
        text = v.get("wall")
        if isinstance(text, str):
            out.update(s.strip() for s in text.split(";") if s.strip())
    return sorted(out)


def of_entry(entry: dict, declared=None) -> dict:
    """The envelope of a catalogue entry from its records and the case's ``KNOBS`` (``declared``)."""
    declared = list(declared or ())
    regime, by_knob = {}, {}
    from_knobs = [k for k in declared if k.regime is not None]
    if from_knobs:
        entry_regime = {n: r for n, r in (entry.get("regime") or {}).items() if r}
        for k in from_knobs:
            own = by_knob.setdefault(k.name, {})
            recorded = k.recorded if k.recorded is not None else (
                tuple(k.recorded_range) if k.recorded_range is not None else (k.default,))
            points = {}
            for value in recorded:
                if k.kind.endswith("s") and not isinstance(value, (list, tuple)):
                    value = (value,)            # one recorded element of a list knob
                for name, number in knobs_mod.regime_of([k], {k.name: value}).items():
                    points.setdefault(name, []).extend(_numbers(number))
            for name, xs in points.items():
                # a bench case shared by several entries records the values of all of them; each entry keeps
                # the values inside its own recorded regime (all of them when none is inside)
                rng = entry_regime.get(name)
                mine = [x for x in xs if rng is not None and rng[0] <= x <= rng[-1]]
                for x in (mine or xs):
                    lo, hi = regime.get(name, (x, x))
                    regime[name] = (min(lo, x), max(hi, x))
                    lo, hi = own.get(name, (x, x))
                    own[name] = (min(lo, x), max(hi, x))
        regime = {n: [lo, hi] for n, (lo, hi) in regime.items()}
        by_knob = {kn: {n: [lo, hi] for n, (lo, hi) in r.items()} for kn, r in by_knob.items() if r}
        source = "the recorded values of the case's knobs"
    else:
        regime = {n: list(r) for n, r in (entry.get("regime") or {}).items() if r}
        source = "the entry's recorded regime"
    knob_env, resolution = {}, None
    for k in declared:
        if k.role in ("run", "io"):
            continue
        if k.role == "resolution":
            rec = list(k.recorded_range) if k.recorded_range is not None else (
                [min(_numbers(k.recorded)), max(_numbers(k.recorded))] if k.recorded else None)
            ladder = [r["resolution"] for r in ((entry.get("grids") or {}).get("ladder") or [])]
            resolution = {"knob": k.name, "recorded": rec,
                          "min_judged": k.judged_min if k.judged_min is not None else (min(ladder) if ladder else
                                                                                         (rec[0] if rec else None))}
            continue
        if k.regime is not None or k.name in ("conv", "convection"):
            continue
        if k.recorded_range is not None:
            knob_env[k.name] = {"range": list(k.recorded_range)}
        else:
            knob_env[k.name] = knobs_mod._plain(list(k.recorded) if k.recorded is not None else [k.default])
    ph = entry.get("physics", {})
    return {"regime": regime, "regime_by_knob": by_knob, "regime_source": source, "knobs": knob_env,
            "geometry": {"geometry": ph.get("geometry"), "family": ph.get("family"), "program": None,
                         "params": {}},
            "composition": [entry.get("solver_path")], "core": entry.get("core", catalogue.DEFAULT_CORE),
            "operators": {"convection": _schemes(entry), "wall": _walls(entry)},
            "resolution": resolution, "status": entry.get("status"),
            "generated": "fluidcraft.harness.envelope.of_entry from the entry's records and the case's KNOBS"}


def _decades(x: float, rng) -> float | None:
    if rng is None:
        return None
    lo, hi = float(rng[0]), float(rng[1])
    if lo <= x <= hi:
        return 0.0
    if x <= 0 or lo <= 0:
        return None
    return round(abs(math.log10(x / (lo if x < lo else hi))), 4)


def _in_recorded(value, recorded) -> bool:
    vals = value if isinstance(value, (list, tuple)) else [value]
    if isinstance(recorded, dict) and "range" in recorded:
        lo, hi = recorded["range"]
        return all(isinstance(v, (int, float)) and lo <= v <= hi for v in vals)
    rec = [tuple(r) if isinstance(r, list) else r for r in recorded]
    whole = tuple(value) if isinstance(value, (list, tuple)) else value
    return whole in rec or all(v in rec for v in vals)


def _from_length(info: dict, rng) -> dict:
    """A number taken at the body's length, with ``value_decades``: how far the knob's own value lies outside
    the recorded range (0 when only the body's length moved it)."""
    ds = [_decades(x, rng) for x in _numbers(info.get("value"))]
    return dict(info, value_decades=None if any(d is None for d in ds) or not ds else max(ds))


def distance(envelope: dict, variant: dict) -> dict:
    """The distance vector of ``variant`` (``{regime, knobs, geometry, core, operators, resolution}``, every
    key optional) from ``envelope``."""
    out = {}
    reg = {}
    own = envelope.get("regime_by_knob") or {}
    scaled = variant.get("regime_from_length") or {}
    from_length = {}
    if variant.get("regime_by_knob") and own:
        # each knob against the range its own recorded values span (two knobs giving the same number, such as two
        # viscosities giving Re, do not widen each other's range)
        names = [n for r in variant["regime_by_knob"].values() for n in r]
        for knob, numbers in variant["regime_by_knob"].items():
            for name, value in numbers.items():
                label = name if names.count(name) == 1 else f"{name} ({knob})"
                ds = [_decades(x, own.get(knob, {}).get(name)) for x in _numbers(value)]
                reg[label] = None if any(d is None for d in ds) or not ds else max(ds)
                if name in scaled.get(knob, {}):
                    from_length[label] = _from_length(scaled[knob][name], own.get(knob, {}).get(name))
    else:
        for name, value in (variant.get("regime") or {}).items():
            xs = _numbers(value)
            ds = [_decades(x, envelope["regime"].get(name)) for x in xs]
            reg[name] = None if any(d is None for d in ds) or not ds else max(ds)
            for numbers in scaled.values():
                if name in numbers:
                    from_length[name] = _from_length(numbers[name], envelope["regime"].get(name))
    out["regime"] = reg
    if from_length:
        out["regime_from_length"] = from_length
    knobs_out = []
    for name, value in (variant.get("knobs") or {}).items():
        rec = envelope["knobs"].get(name)
        if rec is not None and not _in_recorded(value, rec):
            knobs_out.append(name)
    out["knobs_outside_recorded"] = sorted(knobs_out)
    geo = variant.get("geometry")
    if not geo:
        out["geometry"] = None
    elif "relative_change" in geo:
        out["geometry"] = {"program": geo.get("program"), "relative_change": geo["relative_change"]}
    else:
        out["geometry"] = {"different_program": geo.get("different_program", geo.get("program"))}
    comp = []
    core = variant.get("core") or catalogue.DEFAULT_CORE
    if core != envelope.get("core", catalogue.DEFAULT_CORE):
        comp.append(f"core {core}, not {envelope.get('core', catalogue.DEFAULT_CORE)}")
    comp.extend(variant.get("modules_added") or [])
    out["composition"] = comp
    ops = []
    conv = (variant.get("operators") or {}).get("convection")
    rec_conv = envelope["operators"].get("convection") or []
    if conv and rec_conv and conv not in rec_conv:
        ops.append(f"convection {conv} (recorded: {', '.join(rec_conv)})")
    out["operators"] = ops
    res = envelope.get("resolution")
    val = variant.get("resolution")
    if res is not None and variant.get("quick_grid"):
        out["resolution"] = {"knob": res["knob"], "value": knobs_mod._plain(val), "min_judged": res.get("min_judged"),
                             "recorded": res.get("recorded"), "status": "the case's quick grid"}
    elif res is None or val is None:
        out["resolution"] = {"status": "no grid ladder on record" if res is None else "not readable"}
    else:
        xs = _numbers(val)
        finest = max(xs) if xs else None
        status = "inside the recorded ladder"
        if finest is None:
            status = "not readable"
        elif res.get("min_judged") is not None and finest < res["min_judged"]:
            status = "below the judged grids"
        elif res.get("recorded") and finest > res["recorded"][1]:
            status = "above the recorded grids"
        out["resolution"] = {"knob": res["knob"], "value": knobs_mod._plain(val), "min_judged": res.get("min_judged"),
                             "recorded": res.get("recorded"), "status": status}
    return out


def classify(dist: dict) -> tuple[str, list[str]]:
    """``(class, reasons)``: inside, adjacent or outside, with what put it there."""
    reasons = []
    reg = dist.get("regime") or {}
    unknown = [n for n, d in reg.items() if d is None]
    off = {n: d for n, d in reg.items() if d}
    from_length = dist.get("regime_from_length") or {}
    # moved only with the body's length: the knob's own value is inside the recorded range
    off_length = {n: d for n, d in off.items() if (from_length.get(n) or {}).get("value_decades") == 0}
    off_own = {n: d for n, d in off.items() if n not in off_length}
    if unknown:
        reasons.append("no recorded range for " + ", ".join(unknown))
    if off:
        reasons.append("regime " + ", ".join(f"{n} {d:g} decades out"
                                             + (" (with the body's length)" if n in off_length else "")
                                             for n, d in off.items()))
    if dist.get("knobs_outside_recorded"):
        reasons.append("knobs outside the recorded values: " + ", ".join(dist["knobs_outside_recorded"]))
    if dist.get("composition"):
        reasons.append("composition: " + "; ".join(dist["composition"]))
    if dist.get("operators"):
        reasons.append("operators: " + "; ".join(dist["operators"]))
    geo = dist.get("geometry")
    geo_change = None
    if geo:
        if "relative_change" in geo:
            geo_change = max((abs(v) for v in geo["relative_change"].values()), default=0.0)
            if geo_change:
                reasons.append(f"geometry parameters changed by up to {100 * geo_change:.3g}%")
        else:
            reasons.append("a different geometry program")
    res_status = (dist.get("resolution") or {}).get("status")
    below = res_status in ("below the judged grids", "not readable")
    if below:
        reasons.append("resolution " + res_status)
    if not reasons:
        return "inside", []
    same_rest = not (unknown or dist.get("knobs_outside_recorded") or dist.get("composition")
                     or dist.get("operators") or below)
    only_regime = (same_rest and off and not off_length and not geo_change
                   and not (geo and "relative_change" not in geo))
    # a number that moved only because the body's length moved is the same change as the shape's: adjacent when
    # the shape is within ADJACENT_GEOMETRY and that number within ADJACENT_DECADES
    only_geo = same_rest and not off_own and geo_change is not None and geo_change > 0
    if only_regime and max(off.values()) <= ADJACENT_DECADES:
        return "adjacent", reasons
    if only_geo and geo_change <= ADJACENT_GEOMETRY + 1e-9 and \
            all(d <= ADJACENT_DECADES for d in off_length.values()):
        return "adjacent", reasons
    return "outside", reasons


def trust(entry: dict | None, envelope: dict | None, variant: dict) -> dict:
    """The trust block of a certificate: anchor envelope class, distance vector, the claim it allows."""
    if entry is None or envelope is None:
        return {"envelope": "outside", "distance": None, "reasons": ["no catalogue entry for this case"],
                "claim": "a case outside the catalogue; verification checks only, not validated",
                "inherits": None}
    dist = distance(envelope, variant)
    cls, reasons = classify(dist)
    fmt = {"anchor": entry["id"], "status": entry["status"]}
    claim = CLAIMS[cls].format(**fmt)
    if not catalogue.is_judged(entry) and cls != "outside":
        claim += "; " + NOT_JUDGED.format(**fmt)
    return {"envelope": cls, "distance": dist, "reasons": reasons, "claim": claim,
            "inherits": entry["id"] if cls == "inside" and catalogue.is_judged(entry) else None}


def declared_for(entry: dict):
    """The ``KNOBS`` of an entry's bench case (imports its bench module; ``None`` without a bench case)."""
    import importlib

    bench = entry.get("bench_case")
    if not bench or "." not in bench:
        return None
    module_name, case = bench.split(".", 1)
    module = case_registry.module(module_name)
    return knobs_mod.declaration(module, case)


def generate(path=None) -> dict:
    """``{id: envelope}`` for every catalogue entry, from its records and its case's ``KNOBS``."""
    return {e["id"]: of_entry(e, declared_for(e)) for e in catalogue.cases(path)}


def main(argv=None) -> int:
    """``python -m fluidcraft.harness.envelope [--write]``: print the generated envelopes, or write them into the
    catalogue (``envelope`` field of every entry; nothing else changes)."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(prog="python -m fluidcraft.harness.envelope")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--catalogue", type=Path, default=catalogue.PATH)
    args = parser.parse_args(argv)
    doc = json.loads(args.catalogue.read_text(encoding="utf-8"))
    envs = generate(args.catalogue)
    if not args.write:
        print(json.dumps(envs, indent=1, ensure_ascii=False))
        return 0
    for e in doc["cases"]:
        e["envelope"] = envs[e["id"]]
    args.catalogue.write_bytes((json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"wrote {len(envs)} envelopes into {args.catalogue}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
