"""Solver cores behind one contract (:mod:`fluidcraft.core.contract`).

``projection`` (the default) is the incompressible projection method on the staggered grid with BDIM bodies.
Further cores register themselves: a module that defines ``CORE`` (an object following :class:`Core`) adds a
core under ``CORE.name``, either as a module of this package or as a module named by an entry point of the
group ``fluidcraft.cores`` in an installed package. A core that runs catalogue cases names its own blocks of
the catalogue entries in ``CATALOGUE_BLOCKS`` (a JSON file ``{"blocks": {<catalogue id>: <block>}}``, read by
:func:`fluidcraft.harness.catalogue.load`), so a core brings its cases with it and the rest of the tree does not
name it. :func:`get` returns a core by name;
:func:`supporting` lists the cores that run a description.
"""

from __future__ import annotations

import importlib
import pkgutil
from importlib import metadata

from .contract import Body, CaseDescription, Core, CoreResult, Probe, Side
from .projection import ProjectionCore

DEFAULT = "projection"
ENTRY_POINTS = "fluidcraft.cores"


def _registered() -> tuple[dict, dict]:
    """``({name: core}, {name: path of its catalogue blocks})``: the default first, then the other cores by name."""
    cores, blocks = {DEFAULT: ProjectionCore()}, {}
    mods = [importlib.import_module(f"{__name__}.{m.name}") for m in pkgutil.iter_modules(__path__)
            if not m.name.startswith("_")]
    mods += [ep.load() for ep in metadata.entry_points(group=ENTRY_POINTS)]
    found = [(m.CORE, getattr(m, "CATALOGUE_BLOCKS", None)) for m in mods if getattr(m, "CORE", None) is not None]
    for obj, path in sorted(found, key=lambda f: f[0].name):
        if obj.name in cores:
            raise RuntimeError(f"two cores named {obj.name!r}")
        cores[obj.name] = obj
        if path is not None:
            blocks[obj.name] = path
    return cores, blocks


CORES, CATALOGUE_BLOCKS = _registered()
NAMES = tuple(CORES)


def get(name: str | None = None):
    name = DEFAULT if name is None else name
    if name not in CORES:
        raise KeyError(f"unknown core {name!r}; cores: {', '.join(NAMES)}")
    return CORES[name]


def supporting(case: CaseDescription) -> dict:
    """``{core name: None or the reason it does not run case}``."""
    return {name: core.supports(case) for name, core in CORES.items()}


__all__ = ["Body", "CaseDescription", "Core", "CoreResult", "Probe", "Side", "CORES", "CATALOGUE_BLOCKS", "DEFAULT",
           "NAMES", "get", "supporting"]
