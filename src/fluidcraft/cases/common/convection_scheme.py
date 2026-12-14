"""The convection scheme of the benchmark runs.

A bench that names no scheme runs the default of the reference layer
(``fluidcraft.ref.ops.DEFAULT_CONVECTION``, ``"quick"``); this module is the one place where the benches
resolve it. Three ways to name a scheme, from the narrowest to the widest:

* the ``conv`` key of a run specification (the benches that have one): :func:`name` resolves it,
  :func:`select` gives the operator on the run's grid, :func:`suffix` the part of the run name
  (nothing for ``"central"``, ``_<name>`` otherwise, so the names of recorded runs keep their meaning);
* ``--convection <name>`` on the command line of ``fluidcraft`` and of every bench module with an
  entry point of its own (:func:`entry`): the whole invocation runs with that default
  (``ops.default_convection``), which is how a result recorded under the earlier default
  (``central``) is reproduced by a bench without a ``conv`` key;
* ``ops.default_convection(name)`` around any block of code.

Every report says which default produced it: :func:`stamp` writes the top-level key
``convection_default``.
"""

from __future__ import annotations

import functools
import sys

from fluidcraft.ref import boundary, ops
from fluidcraft.ref.grid import Grid

NAMES = tuple(ops.CONVECTION)
OPTION = "--convection"


def name(spec=None) -> str:
    """The scheme name of ``spec``: ``None`` is the current default; a name is checked."""
    return ops.convection_name(spec)


def suffix(spec=None) -> str:
    """The run-name part of a scheme: empty for ``"central"``, ``_<name>`` otherwise."""
    resolved = name(spec)
    return "" if resolved == "central" else f"_{resolved}"


def select(spec, grid: Grid):
    """The operator ``convection(u, h)`` of ``spec`` on ``grid`` (:func:`fluidcraft.ref.boundary.convection_for`).

    ``"central"`` is :func:`fluidcraft.ref.ops.convection_central` itself; any other scheme keeps the
    central one within ``boundary.EDGE_CELLS`` cells of a bounded side and acts everywhere on a
    periodic grid.
    """
    return boundary.convection_for(grid, name(spec))


def options(spec, grid: Grid) -> dict:
    """Keyword arguments for a step maker: ``{"convection": operator}``."""
    return {"convection": select(spec, grid)}


def stamp(report: dict) -> dict:
    """Record the default scheme of this moment in ``report`` (key ``convection_default``)."""
    report["convection_default"] = name()
    return report


def split_option(argv):
    """``(name or None, remaining arguments)``: ``--convection <name>`` or ``--convection=<name>`` taken out."""
    rest, chosen, k = [], None, 0
    argv = list(argv)
    while k < len(argv):
        arg = argv[k]
        if arg == OPTION:
            if k + 1 >= len(argv):
                raise SystemExit(f"{OPTION} needs a scheme name, one of {NAMES}")
            chosen, k = argv[k + 1], k + 2
        elif arg.startswith(OPTION + "="):
            chosen, k = arg[len(OPTION) + 1:], k + 1
        else:
            rest.append(arg)
            k += 1
    if chosen is not None and chosen not in NAMES:
        raise SystemExit(f"{OPTION} must be one of {NAMES}, got {chosen!r}")
    return chosen, rest


def entry(main):
    """Give a bench entry point ``main(argv=None)`` the option ``--convection <name>``.

    The option may stand anywhere on the command line. With it the whole invocation runs inside
    ``ops.default_convection(name)``; without it nothing changes. The reports of the entry point
    record the default through :func:`stamp`.
    """

    @functools.wraps(main)
    def wrapped(argv=None):
        chosen, rest = split_option(sys.argv[1:] if argv is None else argv)
        if chosen is None:
            return main(rest)
        with ops.default_convection(chosen):
            return main(rest)

    return wrapped
