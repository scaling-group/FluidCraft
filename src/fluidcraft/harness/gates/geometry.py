"""Geometry gates of ``fluidcraft gate`` (owner: geometry; :mod:`fluidcraft.geometry.gates` does the work).

A candidate's ``cases/<name>/geometry.py``, or a touched ``case.toml`` whose ``[geometry]`` table names a program
(its own ``geometry.py`` or a library shape such as ``program = "sphere3d"`` with changed ``params``), is checked
in a fresh interpreter rooted at the patched checkout (:meth:`Context.python`): the judge process never
imports candidate code. The thresholds come from the judge's ``geometry.json``; the sample points from a seed
derived from the nonce (recorded in the certificate's draws). A touched ``case.toml`` without a ``[geometry]``
table gives rows that do not apply (``applies`` false): they neither pass nor count as missing.

``default.bitwise`` runs the case named by a touched ``case.toml`` twice on its quick grid, with ``spec=None``
and with the spec of the anchor's defaults, and requires equal reports apart from wall clocks; for a case
whose body has a library program it also proves the program against the case's own shape function on the
default grids, bit for bit (:mod:`fluidcraft.geometry.bitwise`).
"""

from __future__ import annotations

import json

from . import check, register

NAMES = ("geom.trace", "geom.eikonal", "geom.normal", "geom.thickness", "geom.clearance", "geom.closed",
         "geom.volume")
_RESULTS: dict = {}


def _tomls(ctx) -> list[str]:
    programs = ctx.touched("cases/*/geometry.py")
    tomls = {p.rsplit("/", 1)[0] + "/case.toml" for p in programs} | set(ctx.touched("cases/*/case.toml"))
    return sorted(t for t in tomls if (ctx.root / t).is_file())


def _last_json(proc) -> dict:
    lines = [ln for ln in (proc.stdout or "").strip().splitlines() if ln.startswith("{")]
    if not lines:
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        return {"error": f"exit {proc.returncode}: {' | '.join(tail)[:500]}"}
    return json.loads(lines[-1])


def _geometry(ctx) -> dict:
    key = id(ctx)
    if key in _RESULTS:
        return _RESULTS[key]
    thresholds = {}
    for name in NAMES:
        try:
            thresholds[name] = ctx.threshold(name)
        except KeyError:
            pass
    out = {}
    for toml in _tomls(ctx):
        nonce = f"{ctx.seed('geometry:' + toml) & (2 ** 64 - 1):016x}"
        code = ("import json, sys\n"
                "import jax\n"
                "jax.config.update('jax_enable_x64', True)\n"
                "from fluidcraft.geometry import gates\n"
                f"r = gates.check_toml({toml!r}, nonce={nonce!r}, thresholds=json.loads({json.dumps(thresholds)!r}),"
                " require_geometry=True)\n"
                "print(json.dumps(r, default=str))\n")
        out[toml] = _last_json(ctx.python(code))
    _RESULTS[key] = out
    return out


def _rows(ctx, name: str, evidence: str):
    results = _geometry(ctx)
    if not results:
        r = check(name, None, None, "n/a", gate="L1", evidence=evidence, note="no geometry program in the patch")
        r["applies"] = False
        return r
    rows = []
    for toml, res in results.items():
        label = name if len(results) == 1 else f"{name}/{toml.split('/')[-2]}"
        if "error" in res:
            rows.append(check(label, None, None, "fail", gate="L1", evidence=evidence, note=res["error"]))
            continue
        if res.get("skipped"):                  # a case.toml without a [geometry] table: nothing to check
            r = check(label, None, None, "n/a", gate="L1", evidence=evidence,
                      note=f"does not apply: {res['skipped']}")
            r["applies"] = False
            rows.append(r)
            continue
        mine = next((c for c in res["checks"] if c["name"] == name), None)
        if mine is None:
            rows.append(check(label, None, None, "n/a", gate="L1", evidence=evidence, note="not computed"))
            continue
        rows.append(check(label, mine["value"], mine["threshold"], mine["verdict"], gate="L1", evidence=evidence,
                          threshold_source=ctx.threshold_source(name), heldout=mine.get("heldout", False),
                          note=mine.get("note")))
    return rows


@register("geom.trace", evidence="E1", owner="geometry")
def trace(ctx):
    return _rows(ctx, "geom.trace", "E1")


@register("geom.eikonal", evidence="E3", owner="geometry")
def eikonal(ctx):
    return _rows(ctx, "geom.eikonal", "E3")


@register("geom.normal", evidence="E3", owner="geometry")
def normal(ctx):
    return _rows(ctx, "geom.normal", "E3")


@register("geom.thickness", evidence="E3", owner="geometry")
def thickness(ctx):
    return _rows(ctx, "geom.thickness", "E3")


@register("geom.clearance", evidence="E3", owner="geometry")
def clearance(ctx):
    return _rows(ctx, "geom.clearance", "E3")


@register("geom.closed", evidence="E3", owner="geometry")
def closed(ctx):
    return _rows(ctx, "geom.closed", "E3")


@register("geom.volume", evidence="E3", owner="geometry")
def volume(ctx):
    return _rows(ctx, "geom.volume", "E3")


@register("default.bitwise", evidence="E3", owner="geometry")
def default_bitwise(ctx):
    tomls = sorted(t for t in ctx.touched("cases/*/case.toml") if (ctx.root / t).is_file())
    if not tomls:
        r = check("default.bitwise", None, None, "n/a", gate="L1", evidence="E3", note="no case.toml in the patch")
        r["applies"] = False
        return r
    rows = []
    for toml in tomls:
        code = ("import json\n"
                "import jax\n"
                "jax.config.update('jax_enable_x64', True)\n"
                "from fluidcraft.geometry import bitwise\n"
                f"print(json.dumps(bitwise.default_gate({toml!r}), default=str))\n")
        res = _last_json(ctx.python(code))
        label = "default.bitwise" if len(tomls) == 1 else f"default.bitwise/{toml.split('/')[-2]}"
        if "error" in res:
            rows.append(check(label, None, "bit for bit", "fail", gate="L1", evidence="E3", note=res["error"]))
            continue
        verdict = {True: "pass", False: "fail", None: "n/a"}[res["equal"]]
        rows.append(check(label, res["value"], "reports equal apart from wall clocks; programs bit for bit",
                          verdict, gate="L1", evidence="E3", note=res.get("note")))
    return rows
