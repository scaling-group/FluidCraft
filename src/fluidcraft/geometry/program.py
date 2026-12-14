"""The geometry protocol: a shape is a small Python program.

A geometry program is one ``.py`` file (a ``geometry.py`` beside a ``case.toml``, or a program of the shapes library
:mod:`fluidcraft.geometry.shapes`) that defines

``DIM``
    2 or 3.
``PARAMS``
    ``{name: Param(...)}``: every parameter the program reads, with its default. Nothing else may be passed.
``DIFFERENTIABLE``
    names of the continuous parameters that may be handed to a gradient (empty for a host program).
``sdf(points, p) -> (distance, normal)``
    ``points`` is a tuple of ``DIM`` coordinate arrays of one shape; ``distance`` is the signed distance to the
    surface, positive in the fluid, and ``normal`` a tuple of ``DIM`` arrays, the unit normal pointing into the
    fluid. This is the ``SignedDistance`` that :func:`fluidcraft.ref.bdim.measure` wants, with ``p`` bound.
``velocity(points, t, p) -> tuple``
    the velocity of the body surface at time ``t`` (zeros for a body at rest).

and optionally

``LENGTH``
    the name of the parameter that is the body's reference length (the diameter, the chord), or a function of
    ``p``; the clearance gate divides by it.
``BOX(p) -> (lo, hi)``
    a box that holds the body; the gates sample inside it.
``VOLUME(p)``
    the exact volume (area in 2D) of the body, where a closed form exists.
``BOX_CUTS_BODY``
    ``True`` when the body runs on beyond ``BOX`` (a base, a wall); ``VOLUME`` is then the solid inside ``BOX``.
``HOST``
    ``True`` for a program that runs on the host with NumPy only (an outline given as a polyline, a raster); it
    cannot be traced or differentiated, so ``DIFFERENTIABLE`` must be empty.

A traceable program (``HOST`` false) writes its arithmetic with the namespace of its inputs,
``xp = namespace(points)``: NumPy arrays in, NumPy arithmetic (the host measurement of a case); JAX arrays or
tracers in, ``jax.numpy`` (inside ``jax.jit``, under ``jax.grad``). It is closed form: no root finding, no loops
over data, no Python branches on array values.

The time-independence of ``sdf`` is part of the protocol: a body that changes its shape or moves through the box is
a composition (L2), not a geometry program.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

SHAPES_DIR = Path(__file__).resolve().parent / "shapes"
KINDS = ("float", "int", "point", "choice", "bool")


@dataclass(frozen=True)
class Param:
    """One declared parameter: its default, kind, bounds or choices, and what it means."""

    default: Any
    kind: str = "float"
    min: float | None = None
    max: float | None = None
    choices: tuple | None = None
    doc: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown parameter kind {self.kind!r}; have {KINDS}")

    def check(self, name: str, value, dim: int):
        """The value as the program will see it (tuples for points, Python numbers); raises on a bad value."""
        if self.kind == "choice":
            if value not in (self.choices or ()):
                raise ValueError(f"parameter {name!r}: {value!r} is not one of {self.choices}")
            return value
        if self.kind == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"parameter {name!r}: expected true or false, got {value!r}")
            return value
        if self.kind == "point":
            if isinstance(value, (str, bytes)) or len(value) != dim:
                raise ValueError(f"parameter {name!r}: expected {dim} coordinates, got {value!r}")
            out = tuple(float(v) for v in value)
            if not all(math.isfinite(v) for v in out):
                raise ValueError(f"parameter {name!r}: coordinates must be finite")
            return out
        if self.kind == "int":
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"parameter {name!r}: expected an integer, got {value!r}")
            out = int(value)
        else:
            if isinstance(value, bool):
                raise ValueError(f"parameter {name!r}: expected a number, got {value!r}")
            out = float(value)
            if not math.isfinite(out):
                raise ValueError(f"parameter {name!r}: must be finite")
        if self.min is not None and out < self.min:
            raise ValueError(f"parameter {name!r}: {out} is below its minimum {self.min}")
        if self.max is not None and out > self.max:
            raise ValueError(f"parameter {name!r}: {out} is above its maximum {self.max}")
        return out


def namespace(points):
    """``jax.numpy`` when any coordinate array is a JAX array or tracer, NumPy otherwise."""
    if "jax" in sys.modules:
        import jax

        for a in points:
            if isinstance(a, jax.Array):
                import jax.numpy as jnp

                return jnp
    return np


def resting(points, t, p):
    """The velocity of a body at rest: zeros of the points' shape, in their namespace."""
    xp = namespace(points)
    return tuple(xp.zeros_like(points[0]) for _ in points)


@dataclass
class Program:
    """A loaded geometry program and where it came from."""

    module: ModuleType
    source: str            # the library name ("cylinder2d") or the file path as given
    path: Path
    sha256: str
    dim: int
    params: dict
    differentiable: tuple
    host: bool
    errors: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.stem

    def defaults(self) -> dict:
        return {k: v.default for k, v in self.params.items()}

    def resolve(self, values: dict | None = None, frame: dict | None = None) -> dict:
        """The parameters the program runs with: its defaults, then the case's ``frame`` (where the anchor puts
        the body; names the program does not declare are left out), then ``values`` (the spec's ``params``).
        Unknown names in ``values`` and bad values raise ``ValueError``."""
        out = {}
        merged = dict(self.defaults())
        frame = {k: v for k, v in (frame or {}).items() if k in self.params}   # what this program can take
        for source in (frame, values or {}):
            for k, v in source.items():
                if k not in self.params:
                    raise ValueError(f"{self.name}: unknown parameter {k!r}; declared: {sorted(self.params)}")
                merged[k] = v
        for k, v in merged.items():
            out[k] = self.params[k].check(k, v, self.dim)
        return out

    def sdf(self, points, p: dict):
        return self.module.sdf(points, p)

    def velocity(self, points, t, p: dict):
        fn = getattr(self.module, "velocity", None)
        return (fn or resting)(points, t, p)

    def length(self, p: dict) -> float:
        ref = getattr(self.module, "LENGTH", None)
        if ref is None:
            return 1.0
        return float(ref(p)) if callable(ref) else float(p[ref])

    def box(self, p: dict):
        fn = getattr(self.module, "BOX", None)
        if fn is None:
            return None
        lo, hi = fn(p)
        return tuple(float(v) for v in lo), tuple(float(v) for v in hi)

    def volume(self, p: dict):
        fn = getattr(self.module, "VOLUME", None)
        return None if fn is None else float(fn(p))

    def bind(self, p: dict, t: float = 0.0, host: bool = False):
        """``(sdf(points), velocity(points))`` with ``p`` bound, in the shape :func:`fluidcraft.ref.bdim.measure`
        takes. With ``host`` the points are turned into NumPy arrays first: the measurement of a case that
        evaluates its shape on the host (as the original functions of those cases do)."""
        module = self.module

        if host:
            def sdf(points):
                return module.sdf(tuple(np.asarray(c) for c in points), p)

            def velocity(points):
                return self.velocity(tuple(np.asarray(c) for c in points), t, p)
        else:
            def sdf(points):
                return module.sdf(points, p)

            def velocity(points):
                return self.velocity(points, t, p)
        return sdf, velocity


def library() -> list[str]:
    """The names of the programs in the shapes library."""
    return sorted(f.stem for f in SHAPES_DIR.glob("*.py") if not f.name.startswith("_"))


def locate(program: str, base_dir: Path | str | None = None) -> Path:
    """The file of ``program``: a library name, or a path (relative paths against ``base_dir``)."""
    text = str(program)
    if "/" not in text and "\\" not in text and not text.endswith(".py"):
        path = SHAPES_DIR / f"{text}.py"
        if not path.is_file():
            raise FileNotFoundError(f"no shape {text!r} in the library; have {library()}")
        return path
    path = Path(text)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    if not path.is_file():
        raise FileNotFoundError(f"geometry program {text!r} not found (looked at {path})")
    return path.resolve()


def load(program: str | Path, base_dir: Path | str | None = None) -> Program:
    """Import a geometry program and check its declarations (not its arithmetic: that is the gates' job)."""
    path = locate(str(program), base_dir)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    name = f"fluidcraft_geometry_{path.stem}_{digest[:12]}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dim = getattr(module, "DIM", None)
    if dim not in (2, 3):
        raise ValueError(f"{path.name}: DIM must be 2 or 3, got {dim!r}")
    params = getattr(module, "PARAMS", None)
    if not isinstance(params, dict) or not all(isinstance(v, Param) for v in params.values()):
        raise ValueError(f"{path.name}: PARAMS must be a dict of fluidcraft.geometry.Param")
    if not callable(getattr(module, "sdf", None)):
        raise ValueError(f"{path.name}: defines no sdf(points, p)")
    vel = getattr(module, "velocity", None)
    if vel is not None and not callable(vel):
        raise ValueError(f"{path.name}: velocity must be a function velocity(points, t, p)")
    host = bool(getattr(module, "HOST", False))
    diff = tuple(getattr(module, "DIFFERENTIABLE", ()))
    for k in diff:
        if k not in params:
            raise ValueError(f"{path.name}: DIFFERENTIABLE names {k!r}, which is not in PARAMS")
        if params[k].kind not in ("float", "point"):
            raise ValueError(f"{path.name}: DIFFERENTIABLE parameter {k!r} is not continuous ({params[k].kind})")
    if host and diff:
        raise ValueError(f"{path.name}: a HOST program cannot declare DIFFERENTIABLE parameters")
    ref = getattr(module, "LENGTH", None)
    if isinstance(ref, str) and ref not in params:
        raise ValueError(f"{path.name}: LENGTH names {ref!r}, which is not in PARAMS")
    prog = Program(module=module, source=str(program), path=path, sha256=digest, dim=dim, params=dict(params),
                   differentiable=diff, host=host)
    prog.resolve()
    return prog


def from_block(block: dict, base_dir: Path | str | None = None, frame: dict | None = None):
    """``(program, params, differentiable)`` from a case spec's ``[geometry]`` table
    ``{"program": ..., "params": {...}, "differentiable": [...]}``."""
    if not isinstance(block, dict) or "program" not in block:
        raise ValueError("[geometry] needs a 'program' (a library name or a path to a geometry.py)")
    unknown = set(block) - {"program", "params", "differentiable"}
    if unknown:
        raise ValueError(f"[geometry]: unknown keys {sorted(unknown)}")
    prog = load(block["program"], base_dir)
    params = prog.resolve(block.get("params") or {}, frame)
    diff = tuple(block.get("differentiable") or ())
    bad = [k for k in diff if k not in prog.differentiable]
    if bad:
        raise ValueError(f"[geometry]: {bad} are not declared DIFFERENTIABLE by {prog.name} "
                         f"(declared: {list(prog.differentiable)})")
    return prog, params, diff


def describe(block: dict, base_dir: Path | str | None = None, frame: dict | None = None,
             case: str | None = None) -> dict:
    """The certificate's ``subject.geometry``: program, file hash, resolved parameters, differentiable list.

    ``case`` (a bench case id or catalogue id with a geometry anchor, :mod:`fluidcraft.geometry.case_geometry`) takes
    the case's frame (``ValueError`` for a case that does not read a ``[geometry]`` table) of its coarsest recorded grid when ``frame`` is not given, so that the parameters are the
    ones the body runs with there (``frame_grid`` names that grid; a run's report carries the values of each of
    its grids)."""
    grid = None
    if frame is None and case is not None:
        from .case_geometry import find

        try:
            anchor = find(case)
        except KeyError as ex:
            raise ValueError(f"case {case!r} has no geometry anchor: it does not read a [geometry] table") from ex
        if not anchor.wired:
            from .case_geometry import ANCHORS

            wired = ", ".join(k for k, a in ANCHORS.items() if a.wired)
            raise ValueError(f"case {anchor.case} does not read a [geometry] table (cases that do: {wired})")
        layouts = anchor.layouts(False)
        lay = ([l for l in layouts if "quick" not in l.note] or layouts)[0]
        frame, grid = lay.frame, lay.name
    prog, params, diff = from_block(block, base_dir, frame)
    out = {"program": str(block["program"]), "library": prog.path.parent == SHAPES_DIR, "sha256": prog.sha256,
           "params": {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()},
           "differentiable": list(diff), "host": prog.host, "dim": prog.dim}
    if grid is not None:
        out["frame_grid"] = grid
    return out


def bind_block(block: dict, frame: dict):
    """``(sdf(points), velocity(points), info)`` of a ``[geometry]`` table for a case that measures a static body
    once: the program's parameters resolved over the case's ``frame``, the velocity taken at time 0 and the shape
    evaluated on the host, ``info`` the certificate's description (:func:`describe`)."""
    prog, params, diff = from_block(block, None, frame)
    sdf, velocity = prog.bind(params, t=0.0, host=True)
    info = {"program": str(block["program"]), "name": prog.name, "library": prog.path.parent == SHAPES_DIR,
            "sha256": prog.sha256, "params": {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()},
            "differentiable": list(diff), "host": prog.host, "dim": prog.dim}
    return sdf, velocity, info

