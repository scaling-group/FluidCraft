"""``fluidcraft advise``: the nearest validated cases for a new problem, a grid from their recorded ladders, a
cost and hardware quote from recorded costs, and plain redirects where this solver is the wrong tool.

Input is a short description (keywords are read) or a spec dict / JSON::

    {"geometry": "cylinder", "dim": 3, "Re": 300, "body": "fixed", "heat": "none", "steady": false,
     "target_error": 0.01, "cells": 2.0e7, "steps": 50000}

The ranking weights are fixed (docs/harness.md, "advise"); every line of the output says why.
"""

from __future__ import annotations

import math
import re

from . import catalogue, cost

GEOMETRY_WORDS = {
    "cylinder": ("cylinder*",),
    "sphere": ("sphere*", "ball", "particle*"),
    "airfoil": ("airfoil", "aerofoil", "naca", "wing", "hydrofoil"),
    "periodic-box": ("periodic box", "taylor-green", "taylor green", "abc flow", "turbulence box", "periodic"),
    "annulus": ("annulus", "couette", "taylor-couette"),
    "cavity": ("cavity", "enclosure", "cube", "box heated"),
    "step": ("backward-facing step", "backward facing step", "step"),
    "coldplate": ("cold plate", "coldplate", "heat sink", "heatsink", "channels", "microchannel"),
    "micropillars": ("pillar*", "pin fin*", "pin-fin*", "micropillar*"),
    "eel": ("eel", "fish", "swimmer", "swimming", "anguilliform"),
    "ventricle": ("heart", "ventricle", "atrium", "cardiac"),
    "valve": ("valve*", "leaflet*"),
}
FAMILY = {"cylinder": "bluff-body", "sphere": "bluff-body", "airfoil": "streamlined", "periodic-box": "periodic",
          "annulus": "internal", "cavity": "enclosure", "step": "internal", "coldplate": "internal",
          "micropillars": "internal", "eel": "swimmer", "ventricle": "cardiovascular", "valve": "cardiovascular",
          "channel": "internal"}
BODY_WORDS = [
    ("self-propelled", ("swim*", "self-propelled", "self propelled", "fish", "eel")),
    ("hinged", ("hinge", "hinged", "leaflet", "valve")),
    ("deforming", ("deforming", "beating", "heart", "ventricle", "prescribed wall motion", "moving wall")),
    ("free", ("settling", "falling", "free body", "freely", "rising", "spring-mounted", "vibrat*")),
    ("prescribed", ("oscillat*", "rotating", "prescribed motion", "flapping", "pitching", "heaving")),
]
HEAT_WORDS = [
    ("buoyancy", ("buoyan*", "natural convection", "rayleigh", "boussinesq")),
    ("conjugate", ("conjugate", "solid conduction", "cold plate", "coldplate", "heat sink", "chip", "die")),
    ("forced", ("heat*", "thermal", "temperature", "nusselt", "cooling", "cooled")),
]

STEADY_REDIRECT = (
    "Steady laminar flow with fixed geometry: a body-fitted steady solver is likely cheaper. In our own cross-check "
    "on the 3D cylinder in a channel (Schaefer & Turek 3D-1Z, Re 20), OpenFOAM's steady solver on a body-fitted mesh "
    "of 3.0 million cells took 666 s on 32 processes (c_D within 0.05% of the reference); time marching here took "
    "3169 s on one H200 with the JAX reference layer at 26.9 million interior cells (c_D within 0.21%). FluidCraft "
    "is built for unsteady flow and moving boundaries.")
# The rule for a validation case: the same main physics, and the dimensionless numbers that
# set the flow (Re, Ra, Pr, ...) within a factor of about 3 of the user's; the shape may be simpler. A new case run
# with the validation case's settings is then taken to be as accurate as the validation case.
FACTOR = 3.0
NUMBERS = ("Re", "Ra", "Pr")
# A problem of the first family may rest on a validation case of the second: a swimmer on a same-scale streamlined
# airfoil (the airfoil's flow at the swimmer's Re stands in for the body's; its motion and dimension may differ).
STAND_INS = {"swimmer": "streamlined"}
NO_VALIDATION = (
    "No validated case of the catalogue has the same main physics with Re, Ra and Pr within a factor of "
    f"{FACTOR:g}. The run can still go ahead, but its accuracy has no recorded basis: a published case of the same "
    "physics and range, or a comparison with a classic solver (OpenFOAM, Fluent) on the same problem, would give one.")

HARDWARE = ("CUDA layer: built for sm_90, tested on H200 (every recorded cost is one H200). Other GPUs and CPUs: "
            "only the JAX reference layer runs; no timing on record there (no measurement).")


def _has(text: str, word: str) -> bool:
    """``word`` in ``text`` as a whole word (a trailing ``*`` makes it a stem: "oscillat*" matches "oscillating")."""
    if word.endswith("*"):
        return re.search(r"(?<![a-z0-9])" + re.escape(word[:-1]), text) is not None
    return re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text) is not None


def parse_description(text: str) -> dict:
    """A spec from a short English description (only what the text states)."""
    t = " " + text.lower() + " "
    spec: dict = {}
    for geo, words in GEOMETRY_WORDS.items():
        if any(_has(t, w) for w in words):
            spec["geometry"] = geo
            break
    if "geometry" not in spec and re.search(r"\b(channel|duct|pipe)\b", t):
        spec["geometry"] = "channel"
    m = re.search(r"\b([23])\s*-?\s*d\b", t)
    if m:
        spec["dim"] = int(m.group(1))
    for key, pat in (("Re", r"\bre(?:ynolds(?: number)?)?\s*(?:=|of|is|~|about|around)?\s*([0-9.]+(?:e[0-9+-]+)?)"),
                     ("Ra", r"\bra(?:yleigh(?: number)?)?\s*(?:=|of|is|~)?\s*([0-9.]+(?:e[0-9+-]+)?)"),
                     ("Pr", r"\bpr(?:andtl(?: number)?)?\s*(?:=|of|is|~)?\s*([0-9.]+(?:e[0-9+-]+)?)")):
        m = re.search(pat, t)
        if m:
            try:
                spec[key] = float(m.group(1))
            except ValueError:
                pass
    for body, words in BODY_WORDS:
        if any(_has(t, w) for w in words):
            spec["body"] = body
            break
    else:
        if spec.get("geometry") in ("cylinder", "sphere", "airfoil", "step", "coldplate", "micropillars"):
            spec["body"] = "fixed"
    for heat, words in HEAT_WORDS:
        if any(_has(t, w) for w in words):
            spec["heat"] = heat
            break
    if re.search(r"\bunsteady\b|\btransient\b|\bshedding\b|\bpulsatile\b|\btime-dependent\b", t):
        spec["steady"] = False
    elif re.search(r"\bsteady\b|\bsteady-state\b", t):
        spec["steady"] = True
    m = re.search(r"([0-9.]+)\s*%", t)
    if m:
        spec["target_error"] = float(m.group(1)) / 100.0
    if re.search(r"compressib|shock|supersonic|mach", t):
        spec["compressible"] = True
    if re.search(r"flexible|elastic|membrane|flag that bends|bending", t):
        spec["flexible"] = True
    if re.search(r"wall shear|shear stress|wss", t):
        spec["wall_quantity"] = True
    return spec


def normalise(spec: dict) -> dict:
    s = dict(spec)
    if isinstance(s.get("heat"), bool):
        s["heat"] = "forced" if s["heat"] else "none"
    s.setdefault("heat", "none")
    s.setdefault("target_error", 0.01)
    return s


def score(entry: dict, spec: dict) -> tuple[float, list[str], list[str]]:
    """``(score, matches, differences)`` of one catalogue entry for a spec."""
    ph, sc, why, diff = entry["physics"], 0.0, [], []
    geo = spec.get("geometry")
    if geo:
        if geo == ph["geometry"]:
            sc += 3; why.append(f"same geometry ({geo})")
        elif FAMILY.get(geo) == ph["family"]:
            sc += 1.5; why.append(f"same family ({ph['family']})")
        else:
            diff.append(f"geometry {ph['geometry']}, not {geo}")
    if spec.get("dim"):
        if ph["dim"] in (spec["dim"], "generic"):
            sc += 1; why.append(f"{spec['dim']}D")
        else:
            diff.append(f"{ph['dim']}D, not {spec['dim']}D")
    body = spec.get("body")
    if body:
        if body == ph["body"]:
            sc += 2; why.append(f"same body motion ({body})")
        elif (body in catalogue.MOVING) == (ph["body"] in catalogue.MOVING):
            sc += 1; why.append(f"{'moving' if body in catalogue.MOVING else 'fixed'} boundary")
            diff.append(f"body {ph['body']}, not {body}")
        else:
            diff.append(f"body {ph['body']}, not {body}")
    heat = spec.get("heat", "none")
    if heat == ph["heat"]:
        sc += 2
        if heat != "none":
            why.append(f"same heat transfer ({heat})")
    elif (heat == "none") != (ph["heat"] == "none"):
        sc -= 2; diff.append(f"heat {ph['heat']}, not {heat}")
    else:
        sc += 1; why.append(f"heat transfer ({ph['heat']}, not {heat})")
    for key in ("Re", "Ra"):
        val, rng = spec.get(key), (entry.get("regime") or {}).get(key)
        if val is None or not rng or val <= 0:
            continue
        lo, hi = max(rng[0], 1e-12), max(rng[1], 1e-12)
        if lo <= val <= hi:
            sc += 1.5; why.append(f"{key} {val:g} inside the recorded {key} {rng[0]:g} to {rng[1]:g}")
        else:
            decades = abs(math.log10(val / (lo if val < lo else hi)))
            sc -= 0.5 * decades
            diff.append(f"{key} {val:g} outside the recorded {rng[0]:g} to {rng[1]:g} ({decades:.1f} decades)")
    if catalogue.is_judged(entry):
        sc += 0.5
    return sc, why, diff


def validation_match(entry: dict, spec: dict) -> dict:
    """Is ``entry`` a validation case for ``spec`` by the rule above? ``{usable, physics, numbers, reasons}``:
    ``physics`` lists what must agree (family of flow, heat transfer, fixed or moving body; the shape may differ),
    ``numbers`` each number with the factor to the entry's recorded range (1 inside)."""
    ph, reasons, same = entry["physics"], [], True
    geo = spec.get("geometry")
    fam = FAMILY.get(geo) if geo else None
    stand_in = fam is not None and STAND_INS.get(fam) == ph["family"]
    if fam is not None and fam != ph["family"] and not stand_in:
        same = False
        reasons.append(f"flow family {ph['family']}, not {fam}")
    if spec.get("dim") and ph["dim"] not in (spec["dim"], "generic") and not stand_in:
        same = False
        reasons.append(f"{ph['dim']}D, not {spec['dim']}D")
    heat = spec.get("heat", "none")
    if heat != ph["heat"]:
        same = False
        reasons.append(f"heat transfer {ph['heat']}, not {heat}")
    body = None if stand_in else spec.get("body")
    if body is not None and (body in catalogue.MOVING) != (ph["body"] in catalogue.MOVING):
        same = False
        reasons.append(f"body {ph['body']}, not {body}")
    elif body is not None and body in catalogue.MOVING and body != ph["body"]:
        same = False
        reasons.append(f"body motion {ph['body']}, not {body}")
    numbers, within = [], True
    for key in NUMBERS:
        val, rng = spec.get(key), (entry.get("regime") or {}).get(key)
        if val is None:
            continue
        if not rng:
            if key == "Pr" and heat == "none":
                continue
            within = False
            numbers.append({"key": key, "value": val, "range": None, "factor": None, "within": False})
            reasons.append(f"{key} not recorded for this case")
            continue
        lo, hi = float(rng[0]), float(rng[1])
        f = 1.0 if lo <= val <= hi else ((lo / val) if val < lo else (val / hi)) if val > 0 else math.inf
        ok = f <= FACTOR + 1e-9
        within = within and ok
        numbers.append({"key": key, "value": val, "range": [lo, hi], "factor": round(f, 2), "within": ok})
        if not ok:
            reasons.append(f"{key} {val:g} is {f:.1f} times outside the validated {lo:g} to {hi:g}")
    judged = catalogue.is_judged(entry)
    if not judged:
        reasons.append(f"{entry['status']}: reported, not judged against its sources")
    return {"usable": same and within and judged, "physics": same, "numbers": numbers, "judged": judged,
            "reasons": reasons, "stand_in": stand_in}


def validation_case(ranked: list, spec: dict) -> dict:
    """The first entry in ``ranked`` (best first) that is a validation case for ``spec``, with the options of its
    anchor when it has one; else the reason none is."""
    from . import menu

    anchored = menu.by_catalogue()
    usable = []
    for sc, e, _, _ in ranked:
        m = validation_match(e, spec)
        if m["usable"]:
            far = max([n["factor"] for n in m["numbers"] if n["factor"]] or [1.0])
            usable.append((-sc, e["id"] not in anchored, far, e, m))
    usable.sort(key=lambda u: u[:3])          # best score; on a tie the one with options, then the nearer range
    if usable:
        e, m = usable[0][3], usable[0][4]
        nums = "".join(
            f", {n['key']} {n['value']:g} " + ("inside" if n["factor"] == 1.0 else f"within {n['factor']:g} times of")
            + " the validated " + (f"{n['range'][0]:g}" if n["range"][0] == n["range"][1] else
                                   f"{n['range'][0]:g} to {n['range'][1]:g}") for n in m["numbers"])
        tail = ("; its validated grids give the options of time and accuracy" if anchored.get(e["id"])
                else "; no options yet (its grid ladder is not recorded as an anchor)")
        what = ("a same-scale streamlined airfoil standing in for the swimmer" if m.get("stand_in")
                else "same main physics")
        return {"id": e["id"], "title": e["title"], "status": e["status"], "match": m, "anchor": anchored.get(e["id"]),
                "words": f"{e['id']} ({e['title']}): {what}{nums}{tail}"}
    near = ranked[0][1] if ranked else None
    return {"id": None, "words": NO_VALIDATION, "nearest": None if near is None else {
        "id": near["id"], "reasons": validation_match(near, spec)["reasons"]}}


def suggest_grid(entry: dict, target: float) -> dict | None:
    g = entry.get("grids")
    if not g or not g.get("ladder"):
        return None
    rungs = [r for r in g["ladder"] if r.get("error") is not None]
    out = {"unit": g["unit"], "quantity": g["quantity"], "observed_order": g.get("observed_order"),
           "recorded": [{k: r[k] for k in ("resolution", "value", "error") if k in r} for r in g["ladder"]]}
    ok = sorted((r for r in rungs if abs(r["error"]) <= target), key=lambda r: r["resolution"])
    if ok:
        out.update(resolution=ok[0]["resolution"], error=ok[0]["error"],
                   reason=f"coarsest recorded grid within {100 * target:g}%")
    elif rungs:
        best = max(rungs, key=lambda r: r["resolution"])
        out.update(resolution=best["resolution"], error=best["error"],
                   reason=f"target {100 * target:g}% not reached on recorded grids; finest recorded grid")
    else:
        return None
    return out


def quote(entry: dict, spec: dict) -> dict:
    runs = entry["cost"]["runs"]
    out = {"recorded": runs, "hardware": HARDWARE}
    cells, steps = spec.get("cells"), spec.get("steps")
    scalable = [r for r in runs if r.get("ns_per_cell_step") or (r.get("ms_per_step") and r.get("cells"))]
    if cells and steps and scalable:
        ref = min(scalable, key=lambda r: abs(math.log(max(r.get("cells") or cells, 1) / cells)))
        ns = ref.get("ns_per_cell_step") or 1e6 * ref["ms_per_step"] / ref["cells"]
        wall = ns * 1e-9 * float(cells) * float(steps)
        est = {"wall_s": wall, "gpu_hours": wall / 3600.0, "ns_per_cell_step": ns,
               "basis": f"estimate scaled from a recorded run ({ref['label']}; {ref['path']})"}
        mem = [r for r in runs if r.get("memory_gb") and r.get("cells")]
        if mem:
            m = mem[0]
            est["memory_gb"] = m["memory_gb"] / m["cells"] * float(cells)
            est["memory_basis"] = f"scaled from {m['memory_gb']} GB at {m['cells']:.3g} cells (arithmetic)"
            est["fits_one_h200"] = est["memory_gb"] < 141
        out["estimate"] = est
    elif cells and steps:
        out["estimate"] = None
        out["note"] = "no per-cell-step cost on record for this case; recorded runs are listed as they are"
    return out


def warnings(spec: dict, best: dict | None) -> list[str]:
    w = []
    moving = spec.get("body") in catalogue.MOVING
    steady = spec.get("steady")
    if steady is None and best is not None and not moving and spec.get("Re") is not None:
        # not stated: steady when the nearest case is a steady one and Re is not above its recorded range's low end
        rng = (best.get("regime") or {}).get("Re")
        steady = bool(best["physics"]["steady"] and rng and spec["Re"] <= rng[0])
    # buoyancy-driven cavities are left out: in our cross-check of the heated cube the time marching here
    # finished sooner than the steady solver (job totals), so the redirect would be wrong there
    if steady and not moving and spec.get("heat") != "buoyancy":
        w.append(STEADY_REDIRECT)
    if spec.get("compressible"):
        w.append("Compressible flow with shocks needs a different solver (this one is incompressible).")
    if (spec.get("Re") or 0) > 1e4:
        w.append("Re above 1e4 is above the recorded runs; there is no turbulence model, and the cost grows with "
                 "the resolution the flow needs.")
    if spec.get("wall_quantity"):
        w.append("Quantities at the wall (wall shear stress) are first order: the immersed boundary (BDIM) is "
                 "first order at the wall.")
    return w


def advise(query: str | dict, top: int = 3, path=None) -> dict:
    """The advice for a description (str) or a spec (dict): ``{spec, matches, warnings, hardware}``."""
    spec = normalise(parse_description(query) if isinstance(query, str) else query)
    ranked = []
    for e in catalogue.cases(path):
        s, why, diff = score(e, spec)
        ranked.append((s, e, why, diff))
    ranked.sort(key=lambda r: -r[0])
    calibration = cost.calibration_here()
    matches = []
    for s, e, why, diff in ranked[:top]:
        note = ("judged against its sources" if catalogue.is_judged(e)
                else "reported, not judged (" + e["status"] + ")")
        matches.append({"id": e["id"], "title": e["title"], "status": e["status"], "score": round(s, 2),
                        "why": why, "differs": diff, "judgement": note, "entry": e["entry"],
                        "misses": e["misses"], "grid": suggest_grid(e, spec["target_error"]),
                        "cost": quote(e, spec), "cost_v2": cost.quote(spec, e, calibration),
                        "speed": e["speed"]})
    return {"spec": spec, "validation_case": validation_case(ranked, spec), "matches": matches,
            "warnings": warnings(spec, ranked[0][1] if ranked else None), "hardware": HARDWARE}


def render(result: dict) -> str:
    """The advice as plain text."""
    lines = ["Problem as read: " + ", ".join(f"{k}={v}" for k, v in result["spec"].items())]
    vc = result.get("validation_case")
    if vc:
        lines.append("Validation case: " + vc["words"])
        if vc.get("nearest"):
            lines.append(f"   nearest: {vc['nearest']['id']}: " + "; ".join(vc["nearest"]["reasons"]))
    for w in result["warnings"]:
        lines.append("NOTE: " + w)
    for i, m in enumerate(result["matches"], 1):
        lines.append("")
        lines.append(f"{i}. {m['id']}: {m['title']}  [{m['status']}; {m['judgement']}]")
        lines.append("   why: " + ("; ".join(m["why"]) or "nothing specific matched"))
        if m["differs"]:
            lines.append("   differs: " + "; ".join(m["differs"]))
        lines.append("   run: " + m["entry"])
        g = m["grid"]
        if g:
            order = f", observed order {g['observed_order']}" if g.get("observed_order") else ""
            lines.append(f"   grid: {g['unit']} {g['resolution']:g} ({g['reason']}; recorded error "
                         f"{100 * g['error']:+.2f}% in {g['quantity']}{order})")
        else:
            lines.append("   grid: no recorded grid ladder with errors; see the entry's validated grids")
        c = m["cost"]
        if c.get("estimate"):
            e = c["estimate"]
            mem = f", memory about {e['memory_gb']:.0f} GB" if "memory_gb" in e else ""
            lines.append(f"   cost: about {e['gpu_hours']:.3g} GPU hours on one H200{mem} ({e['basis']})")
        lines.extend(cost.render(m.get("cost_v2") or {}))
        for r in c["recorded"][:3]:
            bits = [f"{k} {r[k]:g}" for k in ("cells", "steps", "ms_per_step", "ns_per_cell_step", "wall_s",
                                               "gpu_hours", "memory_gb") if isinstance(r.get(k), (int, float))]
            lines.append(f"   recorded ({r['kind']}): {r['label']}; {r['path']}; " + ", ".join(bits))
        if not c["recorded"]:
            lines.append("   recorded cost: none on record")
        if m["speed"]:
            lines.append(f"   speed: {m['speed']['statement']} (scope: {m['speed']['scope']})")
        if m["misses"]:
            lines.append("   misses: " + " ".join(m["misses"]))
    lines.append("")
    lines.append(result["hardware"])
    return "\n".join(lines)
