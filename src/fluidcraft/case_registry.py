"""Where the runnable cases live: the case packages and the module behind a case id.

A case id is ``<module>.<name>``: ``<module>`` is a module of one of :data:`PACKAGES` (the physics subpackages
``fluidcraft.cases.flows``, ``heat``, ``bodies`` and ``structures``; module names are unique across them, so the id
does not name the subpackage) and ``<name>`` a key of its ``CASES`` mapping. ``fluidcraft.cases.common`` holds the
shared pieces and is not a case package. Standard library only, so that the gates can use it.
"""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType

# the validation and verification cases of the package, by physics (whether a case is in the catalogue is recorded
# in harness/catalogue.json, not by its folder)
PACKAGES = ("fluidcraft.cases.flows", "fluidcraft.cases.heat", "fluidcraft.cases.bodies", "fluidcraft.cases.structures")
# the solver checks and the speed measurements of a repository checkout (tests/checks, tests/benchmarks; not
# installed); found when importable, that is when Python runs from the repository's root folder
CHECKOUT_PACKAGES = ("tests.checks", "tests.benchmarks")


def _checkout_packages() -> tuple[str, ...]:
    out = []
    for name in CHECKOUT_PACKAGES:
        try:
            pkg = importlib.import_module(name)
        except ImportError:
            continue
        if getattr(pkg, "FLUIDCRAFT_CASES", False):
            out.append(name)
    return tuple(out)


def modules() -> list[tuple[str, str]]:
    """``[(package, module name)]`` of every case module, sorted by module name (subpackages are not cases)."""
    out = []
    for package in PACKAGES + _checkout_packages():
        pkg = importlib.import_module(package)
        out.extend((package, info.name) for info in pkgutil.iter_modules(pkg.__path__) if not info.ispkg)
    names = [n for _, n in out]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise RuntimeError(f"case modules with the same name in two packages: {dupes}")
    return sorted(out, key=lambda pn: pn[1])


def dotted(name: str) -> str:
    """``schaefer_turek_2d`` -> ``fluidcraft.cases.flows.schaefer_turek_2d`` (a dotted name passes through)."""
    if "." in name:
        return name
    for package, mod in modules():
        if mod == name:
            return f"{package}.{mod}"
    raise KeyError(f"no case module named {name!r}")


def module(name: str) -> ModuleType:
    """The case module of a short name (``schaefer_turek_2d``) or a dotted one."""
    return importlib.import_module(dotted(name))
