"""``CaseSpec``: one variant of a catalogue case, written as ``case.toml`` (design: level 1 of the harness).

::

    [case]
    anchor = "oscillating-cylinder-2d"   # catalogue id of the validated case it starts from
    bench  = "oscillating_cylinder_2d.run"                  # run entry (optional: the anchor's bench case)
    level  = 1                        # 0 read-only, 1 parameters and shapes, 2 composition, 3 operators
    core   = "projection"             # solver core (optional, default projection)

    [knobs]                           # only names the bench case declares in its KNOBS
    case  = "re35kc1"
    d     = [16]
    shift = true

    [geometry]                        # optional shape program (checked by the geometry gates)
    program = "geometry.py"
    params  = { radius = 0.5 }
    differentiable = ["radius"]

    [run]
    quick = true

:func:`load` parses and checks the file against the catalogue (the anchor exists, the bench case is the anchor's)
and returns a :class:`CaseSpec`; :func:`validate` checks the knobs against the case's declaration
(:mod:`fluidcraft.harness.knobs`). The standard library only (``tomllib``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import tomllib
from pathlib import Path

from . import catalogue, knobs as knobs_mod

SECTIONS = {"case": ("anchor", "bench", "level", "core"), "knobs": None, "geometry": ("program", "params",
                                                                                         "differentiable"),
            "run": ("quick",)}
LEVELS = (0, 1, 2, 3)


class SpecError(ValueError):
    """A case.toml that does not follow the schema; ``problems`` lists every reason."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclasses.dataclass
class CaseSpec:
    path: str | None
    sha256: str | None
    anchor: str
    bench: str
    level: int
    core: str
    knobs: dict
    geometry: dict | None
    quick: bool | None

    def spec(self) -> dict:
        """The dict handed to :func:`fluidcraft.harness.knobs.resolve` (knobs plus the geometry block)."""
        out = dict(self.knobs)
        if self.geometry is not None:
            out["geometry"] = dict(self.geometry)
        return out


def parse(doc: dict, path: Path | None = None, sha256: str | None = None) -> CaseSpec:
    """A :class:`CaseSpec` from the parsed TOML ``doc``; raises :class:`SpecError` with every problem."""
    problems = []
    for name in doc:
        if name not in SECTIONS:
            problems.append(f"unknown section [{name}]; sections: {', '.join(SECTIONS)}")
    for name, keys in SECTIONS.items():
        block = doc.get(name, {})
        if not isinstance(block, dict):
            problems.append(f"[{name}] must be a table")
            continue
        if keys is not None:
            for key in block:
                if key not in keys:
                    problems.append(f"unknown key {key!r} in [{name}]; keys: {', '.join(keys)}")
    case = doc.get("case") if isinstance(doc.get("case"), dict) else {}
    anchor = case.get("anchor")
    entry = None
    if not isinstance(anchor, str) or not anchor:
        problems.append("[case] anchor (a catalogue id) is required")
    else:
        entry = catalogue.find(anchor)
        if entry is None:
            problems.append(f"anchor {anchor!r} is not in the catalogue")
        elif entry["id"] != anchor:
            problems.append(f"anchor must be a catalogue id: {anchor!r} is {entry['id']!r}")
    core = case.get("core", catalogue.DEFAULT_CORE)
    if core in ("projection-bdim",):          # the name used in the design for the default core
        core = catalogue.DEFAULT_CORE
    if core not in catalogue.core_names():
        problems.append(f"core {core!r} not in {list(catalogue.core_names())}")
    bench = case.get("bench")
    if entry is not None:
        view = entry
        if core != catalogue.DEFAULT_CORE:
            try:
                view = catalogue.with_core(entry, core)
            except KeyError as ex:
                problems.append(str(ex.args[0]))
        own = view.get("bench_case")
        if bench is None:
            bench = own
        if own is None:
            problems.append(f"anchor {anchor!r} has no bench case to run ({entry['entry']})")
        elif bench != own:
            problems.append(f"bench {bench!r} is not the anchor's bench case {own!r}")
    level = case.get("level", 1)
    if isinstance(level, bool) or level not in LEVELS:
        problems.append(f"level must be one of {list(LEVELS)}, got {level!r}")
    geometry = doc.get("geometry")
    if geometry is not None and isinstance(geometry, dict):
        geometry = dict(geometry)
        program = geometry.get("program")
        if not isinstance(program, str) or not program:
            problems.append("[geometry] program (a file name or a shape name) is required")
        elif path is not None and ("/" in program or "\\" in program or program.endswith(".py")):
            geometry["program"] = str((Path(path).parent / program).resolve())
        if "params" in geometry and not isinstance(geometry["params"], dict):
            problems.append("[geometry] params must be a table")
        if "differentiable" in geometry and not (isinstance(geometry["differentiable"], list) and all(
                isinstance(v, str) for v in geometry["differentiable"])):
            problems.append("[geometry] differentiable must be a list of parameter names")
    run = doc.get("run") if isinstance(doc.get("run"), dict) else {}
    quick = run.get("quick")
    if quick is not None and not isinstance(quick, bool):
        problems.append("[run] quick must be true or false")
    knob_values = doc.get("knobs") if isinstance(doc.get("knobs"), dict) else {}
    for key in knob_values:
        if key in knobs_mod.RESERVED:
            problems.append(f"{key!r} is not a knob; use the [{key}] section")
    if problems:
        raise SpecError(problems)
    return CaseSpec(Path(path).as_posix() if path is not None else None, sha256, anchor, bench, int(level), core,
                    dict(knob_values), geometry, quick)


def load(path) -> CaseSpec:
    """Read and check ``case.toml``."""
    path = Path(path)
    raw = path.read_bytes()
    try:
        doc = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as ex:
        raise SpecError([f"{path.name}: not valid TOML ({ex})"]) from None
    return parse(doc, path, hashlib.sha256(raw).hexdigest())


def validate(case_spec: CaseSpec, declared, quick: bool, environ=None) -> knobs_mod.ResolvedKnobs:
    """Resolve the spec's knobs against the case's declaration; the problems list says what is wrong
    (a case without KNOBS accepts no knobs)."""
    declared = list(declared or ())
    res = knobs_mod.resolve(declared, case_spec.spec(), quick, environ)
    if not declared and case_spec.knobs:
        res.problems.insert(0, f"{case_spec.bench} declares no KNOBS; it takes no knobs")
    return res


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return repr(v)


def scaffold(anchor: str, declared) -> str:
    """The text of a new case.toml for ``anchor``: every knob of its case, commented out at its default (a knob
    without a default value is listed by name), so that a variant sets only what it changes."""
    entry = catalogue.find(anchor)
    if entry is None or entry["id"] != anchor:
        raise SpecError([f"anchor {anchor!r} is not a catalogue id"])
    if entry["bench_case"] is None:
        raise SpecError([f"anchor {anchor!r} has no bench case to run ({entry['entry']})"])
    lines = [f"# A variant of {entry['id']}: {entry['title']} ({entry['status']})",
             "# Uncomment and change only the knobs the variant changes (fluidcraft info " + entry["id"] + ").",
             "", "[case]", f'anchor = "{anchor}"', "level = 1", "", "[knobs]"]
    for k in declared or ():
        if k.role == "io":
            continue
        doc = f"  # {k.doc}" if k.doc else ""
        if k.default is None:
            lines.append(f"# {k.name} ={doc} (default: the case's own choice)")
        else:
            lines.append(f"# {k.name} = {_toml_value(k.default)}{doc}")
    lines += ["", "[run]", "quick = true", ""]
    return "\n".join(lines)
