"""The L2 composition manifest (``compose.toml``) and its checks that need no GPU.

A **composition** is a step class with modules placed at points of its time step (the points of the CUDA
recipe, ``cuda/step3d/include/fluidcraft/step3d/recipe.h``), together with the reference-layer twin that
steps the same composition. The manifest says which modules a composition has, the points each one occupies,
the setup function that builds the device composition and its reference twin, and its parameters::

    [composition]
    name = "cylinder-heat-buoyancy"
    step = "step3d.Flow3D"
    setup = "fluidcraft.cases.common.compositions_3d:cylinder_heat"     # setup(composition) -> an object with device() and reference()
    reference = "fluidcraft.ref.buoyancy.make_step"   # the reference-layer constructor the twin is built on
    params = { cells = 28 }
    invariants = []                                   # extra invariants; the modules' own are collected

    [[modules]]
    cls = "heat3d.Heat3D"
    args = { buoyancy = true }
    points = ["scalar *", "flow * pre-stage", "post-step"]

A ``*`` in a point stands for any one word in its place (``flow * couple`` is ``flow 1 couple`` and
``flow 2 couple``). The judge-side table (``fluidcraft/harness/gates/compose.json``) lists for every module class
its name in the recipe, the points it may occupy, the points it must occupy, the points a coupling adds
(``buoyancy`` adds the pre-stage points of both flow stages), its conservation checks, and the catalogue entries
and tests a composition with it affects.

This module needs only the standard library, so that the manifest check runs anywhere.
"""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# unknowns of a body of fluidcraft.cuda.rigid3d by its kind (a free sphere six, a hinged body one, fixed walls none)
UNKNOWNS = {"sphere": 6, "hinged_box": 1, "hinged_leaflet": 1, "tube": 0, "root": 0}
TABLE_PATH = Path(__file__).resolve().parent.parent / "gates" / "compose.json"


def table(path: Path | None = None) -> dict:
    """The judge-side L2 table (thresholds, modules, points)."""
    return json.loads(Path(path or TABLE_PATH).read_text(encoding="utf-8"))


@dataclass
class ModuleUse:
    cls: str
    points: list
    args: dict = field(default_factory=dict)


@dataclass
class Composition:
    name: str
    step: str
    setup: str
    reference: str
    modules: list
    params: dict = field(default_factory=dict)
    invariants: list = field(default_factory=list)
    path: str | None = None

    def module(self, cls: str) -> ModuleUse | None:
        for m in self.modules:
            if m.cls == cls:
                return m
        return None

    def to_dict(self) -> dict:
        return {"name": self.name, "step": self.step, "setup": self.setup, "reference": self.reference,
                "params": self.params, "invariants": list(self.invariants),
                "modules": [{"cls": m.cls, "args": m.args, "points": list(m.points)} for m in self.modules],
                "path": self.path}


class ManifestError(ValueError):
    pass


def parse(data: dict, path: str | None = None) -> Composition:
    """A :class:`Composition` from the parsed TOML (``[composition]`` and ``[[modules]]``)."""
    if "composition" not in data:
        raise ManifestError("no [composition] table")
    c = data["composition"]
    missing = [k for k in ("name", "step", "setup", "reference") if k not in c]
    if missing:
        raise ManifestError(f"[composition] lacks {', '.join(missing)}")
    unknown = sorted(set(c) - {"name", "step", "setup", "reference", "params", "invariants"})
    if unknown:
        raise ManifestError(f"[composition] has unknown keys {', '.join(unknown)}")
    mods = []
    for i, m in enumerate(data.get("modules", [])):
        if "cls" not in m or "points" not in m:
            raise ManifestError(f"modules[{i}] needs cls and points")
        extra = sorted(set(m) - {"cls", "points", "args"})
        if extra:
            raise ManifestError(f"modules[{i}] has unknown keys {', '.join(extra)}")
        if not isinstance(m["points"], list) or not all(isinstance(p, str) for p in m["points"]):
            raise ManifestError(f"modules[{i}].points must be a list of strings")
        mods.append(ModuleUse(str(m["cls"]), list(m["points"]), dict(m.get("args", {}))))
    unknown = sorted(set(data) - {"composition", "modules"})
    if unknown:
        raise ManifestError(f"unknown top-level tables {', '.join(unknown)}")
    return Composition(str(c["name"]), str(c["step"]), str(c["setup"]), str(c["reference"]), mods,
                       dict(c.get("params", {})), list(c.get("invariants", [])), path)


def load(path) -> Composition:
    p = Path(path)
    with p.open("rb") as f:
        data = tomllib.load(f)
    return parse(data, str(p))


# ------------------------------------------------------------------------------------------------ points


def expand(pattern: str, points: list) -> list:
    """The points a pattern names, in step order (``*`` matches one word)."""
    words = pattern.split()
    out = []
    for p in points:
        pw = p.split()
        if len(pw) == len(words) and all(w == "*" or w == x for w, x in zip(words, pw)):
            out.append(p)
    return out


def declared_points(use: ModuleUse, points: list) -> tuple[list, list]:
    """``(points in step order, patterns that name no point)``."""
    got, empty = set(), []
    for pat in use.points:
        e = expand(pat, points)
        if not e:
            empty.append(pat)
        got.update(e)
    return [p for p in points if p in got], empty


def collected_invariants(comp: Composition, tab: dict) -> list:
    """The step's and every module's conservation checks, plus the manifest's extra ones (no repeats)."""
    out = list(tab["steps"].get(comp.step, {}).get("invariants", []))
    for m in comp.modules:
        out += tab["modules"].get(m.cls, {}).get("invariants", [])
    out += comp.invariants
    seen, res = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            res.append(x)
    return res


def check_manifest(comp: Composition, tab: dict | None = None) -> dict:
    """The static check ``compose.manifest``: ``{"problems": [...], "modules": {cls: [points]}, ...}``.

    Problems: an unknown step or module class; a repeated module; a point pattern that names no point; a point
    outside the module's allowed points (a module in the wrong slot); a required point not declared; a coupling
    switched on in ``args`` without its points, or its points without the coupling; an unknown invariant; a
    setup that is not ``module:function``; more bodies or unknowns than the module allows; a swimming body
    without its following window.
    """
    tab = tab or table()
    points = tab["points"]
    problems = []
    if comp.step not in tab["steps"]:
        problems.append(f"unknown step {comp.step!r}; steps: {', '.join(sorted(tab['steps']))}")
    if not re.fullmatch(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*", comp.setup):
        problems.append(f"setup must be 'package.module:function', got {comp.setup!r}")
    seen = set()
    decl = {}
    for m in comp.modules:
        if m.cls in seen:
            problems.append(f"module {m.cls} appears twice")
        seen.add(m.cls)
        info = tab["modules"].get(m.cls)
        if info is None:
            problems.append(f"unknown module class {m.cls!r}; known: {', '.join(sorted(tab['modules']))}")
            continue
        got, empty = declared_points(m, points)
        decl[m.cls] = got
        for pat in empty:
            problems.append(f"{m.cls}: point {pat!r} names no point of the step")
        allowed = set(info["allowed"])
        for p in got:
            if p not in allowed:
                problems.append(f"{m.cls}: point {p!r} is not one {info['recipe_name']} records at "
                                f"(allowed: {', '.join(info['allowed'])})")
        for p in info.get("required", []):
            if p not in got:
                problems.append(f"{m.cls}: required point {p!r} not declared")
        for flag, cpoints in info.get("coupling", {}).items():
            on = bool(m.args.get(flag))
            have = [p for p in cpoints if p in got]
            if on and len(have) != len(cpoints):
                problems.append(f"{m.cls}: {flag} is on but its points {', '.join(p for p in cpoints if p not in got)} "
                                f"are not declared")
            if not on and have:
                problems.append(f"{m.cls}: points {', '.join(have)} belong to {flag}, which is off")
        lim = info.get("limits")
        if lim and isinstance(m.args.get("bodies"), list):
            bodies = m.args["bodies"]
            if len(bodies) > lim["bodies"]:
                problems.append(f"{m.cls}: {len(bodies)} bodies, at most {lim['bodies']} (more is L3)")
            dofs = sum(UNKNOWNS.get(b.get("kind"), 1) if isinstance(b, dict) else 1 for b in bodies)
            if dofs > lim["unknowns"]:
                problems.append(f"{m.cls}: {dofs} unknowns, at most {lim['unknowns']} (more is L3)")
        if "fringe" in info.get("rules", {}) and not m.args.get("fringe"):
            problems.append(f"{m.cls}: {info['rules']['fringe']}")
    for inv in comp.invariants:
        if inv not in tab["invariants"]:
            problems.append(f"unknown invariant {inv!r}; known: {', '.join(sorted(tab['invariants']))}")
    return {"problems": problems, "modules": decl, "invariants": collected_invariants(comp, tab)}


# ------------------------------------------------------------------------------------------------ recipe


def parse_recipe(lines: list) -> list:
    """``[(point, module, launch)]`` of the lines of ``recipe()`` (``"<point>: <module>/<launch>"``)."""
    out = []
    for ln in lines:
        point, _, rest = ln.partition(": ")
        module, _, launch = rest.partition("/")
        out.append((point.strip(), module.strip(), launch.strip()))
    return out


def check_recipe(comp: Composition, lines: list, tab: dict | None = None) -> dict:
    """The gate ``compose.recipe``: the recipe of the built device composition against the manifest.

    Per declared module the points where its recipe name records launches must equal the declared points
    (a module that did not join the recipe shows as points with no launch, which ``recipe()`` alone does not
    report as an error); every module in the recipe must be the step's or a declared one; the lines must follow
    the order of the step's points; every point must be a known one.
    """
    tab = tab or table()
    points = tab["points"]
    rank = {p: i for i, p in enumerate(points)}
    rec = parse_recipe(lines)
    problems = []
    unknown_points = sorted({p for p, _, _ in rec if p not in rank})
    if unknown_points:
        problems.append(f"recipe points not in the step: {', '.join(unknown_points)}")
    last = -1
    for p, m, ln in rec:
        r = rank.get(p, last)
        if r < last:
            problems.append(f"recipe out of step order at {p}: {m}/{ln}")
            break
        last = r
    observed = {}
    for p, m, _ in rec:
        observed.setdefault(m, [])
        if p not in observed[m]:
            observed[m].append(p)
    core_mods = set(tab["steps"].get(comp.step, {}).get("modules", []))
    names = {}
    for m in comp.modules:
        info = tab["modules"].get(m.cls)
        if info is None:
            continue
        name = info["recipe_name"]
        names[name] = m.cls
        want, _ = declared_points(m, points)
        have = observed.get(name, [])
        if not have:
            problems.append(f"{m.cls} ({name}) records nothing: the module did not join the recipe")
            continue
        missing = [p for p in want if p not in have]
        extra = [p for p in have if p not in want]
        if missing:
            problems.append(f"{m.cls} ({name}): declared points with no launch: {', '.join(missing)}")
        if extra:
            problems.append(f"{m.cls} ({name}): launches at undeclared points: {', '.join(extra)}")
    for name in observed:
        if name not in core_mods and name not in names:
            problems.append(f"module {name!r} in the recipe is neither the step's nor declared")
    return {"problems": problems, "observed": observed, "lines": len(lines)}
