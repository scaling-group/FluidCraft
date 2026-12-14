"""The catalogue of validated cases (``catalogue.json`` beside this module).

A solver core other than the default adds its own blocks to the entries it runs (the ``cores`` field of an
entry, filled by :func:`load` from the core's ``CATALOGUE_BLOCKS`` file, see :mod:`fluidcraft.core`).

Each entry is a recorded result: what was compared with which source, on which grids, at what recorded cost,
with its misses. ``status`` says how the entry may be used: ``code-verification`` and ``validated`` are judged
against their sources; ``report-only`` and ``showcase`` are reported, not judged.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

PATH = Path(__file__).with_name("catalogue.json")

JUDGED = ("code-verification", "validated")
MOVING = ("prescribed", "free", "hinged", "deforming", "self-propelled")


@functools.lru_cache(maxsize=None)
def _load(path: str, blocks: tuple) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, file in blocks:
        own = json.loads(Path(file).read_text(encoding="utf-8"))["blocks"]
        for entry in doc["cases"]:
            if entry["id"] in own:
                entry.setdefault("cores", {})[name] = own[entry["id"]]
    return doc


def load(path: Path | str | None = None) -> dict:
    """The whole catalogue document (``{"schema", "about", "cases"}``); the shipped catalogue comes with the
    blocks of the registered cores."""
    if path is not None and Path(path).resolve() != PATH.resolve():
        return _load(str(path), ())
    from .. import core
    return _load(str(PATH), tuple((name, str(file)) for name, file in core.CATALOGUE_BLOCKS.items()))


def cases(path: Path | str | None = None) -> list[dict]:
    return load(path)["cases"]


def find(key: str, path: Path | str | None = None) -> dict | None:
    """The entry whose ``id`` or ``bench_case`` is ``key`` (a bare case name matches ``<module>.<name>`` too)."""
    key = key.replace(":", ".", 1)
    entries = cases(path)
    for c in entries:
        if key in (c["id"], c["bench_case"]):
            return c
    bare = [c for c in entries if c["bench_case"] and c["bench_case"].rsplit(".", 1)[-1] == key]
    return bare[0] if len(bare) == 1 else None


DEFAULT_CORE = "projection"
CORE_FIELDS = ("bench_case", "entry", "status", "solver_path", "knobs", "validated", "grids", "misses", "cost",
               "speed", "certify")


def core_names() -> tuple:
    """The registered solver cores (:data:`fluidcraft.core.NAMES`)."""
    from .. import core
    return core.NAMES


def cores_of(entry: dict) -> tuple:
    """The cores that run an entry: the default core (always), then the cores of its ``cores`` block."""
    return (DEFAULT_CORE,) + tuple(entry.get("cores", {}))


def with_core(entry: dict, core: str | None) -> dict:
    """The entry as seen through ``core``: the fields of its core block replace the entry's own."""
    if core in (None, DEFAULT_CORE):
        return entry
    block = entry.get("cores", {}).get(core)
    if block is None:
        raise KeyError(f"{entry['id']} has no {core} core; cores: {', '.join(cores_of(entry))}")
    out = {k: v for k, v in entry.items() if k != "cores"}
    out.update({k: block[k] for k in CORE_FIELDS if k in block})
    out["core"] = core
    return out


def find_for_core(key: str, core: str, path: Path | str | None = None) -> dict | None:
    """The entry whose id, bench case or ``cores[core]`` bench case is ``key`` (bare case names too)."""
    entry = find(key, path)
    if entry is not None:
        return entry
    key = key.replace(":", ".", 1)
    hits = []
    for c in cases(path):
        bench = c.get("cores", {}).get(core, {}).get("bench_case")
        if bench and key in (bench, bench.rsplit(".", 1)[-1]):
            hits.append(c)
    return hits[0] if len(hits) == 1 else None


def is_judged(entry: dict) -> bool:
    return entry["status"] in JUDGED
