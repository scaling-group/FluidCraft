"""Where each wired case puts its body and its grids (:class:`CaseGrid`, one grid of a case): the anchors of the
geometry gates and of the bit-for-bit proofs.

A :class:`CaseGeometry` names a bench case, the library program that stands for its body, the case's frame (the
parameter values that put the body where the case has it), its default grids, the box and its sides, and the
case's original shape function. The gates read the box, the spacing and the anchor's own values (clearance,
thickness) from here; :mod:`fluidcraft.geometry.bitwise` evaluates the original function and the program on the
default grids and compares the bytes.

``wired`` cases read a case spec's ``[geometry]`` table (``run(quick, spec)``); the others are proofs only (their
spec reader belongs to the case's own module).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class CaseGrid:
    """One grid of a case, as the gates and proofs see it."""

    name: str
    h: float                                  # spacing where the body is (the finest level of nested grids)
    lo: tuple
    hi: tuple
    sides: tuple                              # ((low, high), ...) boundary kinds per direction
    points: Callable[[], list]                # [(label, points)] where the case evaluates its shape
    frame: dict                               # program parameters that put the body where the case has it
    original: Callable                        # the case's own sdf(points) on these points
    original_velocity: Callable | None = None
    reference_frame: dict | None = None       # the anchor's own body where it differs from ``frame`` (scaled box)
    compare: str = "sdf"                      # "sdf": distance, normal, velocity; "moving"; "lattice"
    host: bool = True                         # the case evaluates its shape on the host (NumPy arithmetic)
    note: str = ""


@dataclass
class CaseGeometry:
    case: str
    catalogue: tuple
    program: str
    wired: bool
    eps_cells: float
    layouts: Callable[[bool], list]           # quick -> [CaseGrid]; the first one is the gates' grid
    notes: list = field(default_factory=list)
    for_spec: Callable | None = None          # (quick, knobs, block, base_dir) -> [CaseGrid]: the box a case.toml's knobs give


# --------------------------------------------------------------------------- sphere_3d.run: the sphere

def _b22(quick: bool) -> list:
    return _b22_layouts(quick)


def _b22_layouts(quick: bool, lateral: float | None = None, length: float | None = None,
                 upstream: float | None = None, unit: float = 1.0) -> list:
    """The grids of B22. Without arguments the case as recorded; ``lateral``, ``length`` and ``upstream`` (in the
    run's length unit) and ``unit`` (that unit in the case's units: the body's ``LENGTH`` for
    ``reference_length = "body"``) give the box a case.toml's knobs make, in the case's units, as ``b22.simulate``
    builds it."""
    from fluidcraft.cases.flows import sphere_3d

    lateral = sphere_3d.LATERAL_D if lateral is None else lateral
    length = sphere_3d.LENGTH_D if length is None else length
    upstream = sphere_3d.UPSTREAM_D if upstream is None else upstream
    plain = unit == 1.0 and (lateral, length, upstream) == (sphere_3d.LATERAL_D, sphere_3d.LENGTH_D, sphere_3d.UPSTREAM_D)
    out = []
    for d in ((8,) if quick else (8,) + sphere_3d.LEVELS):
        grid = sphere_3d.make_grid(d, lateral, length) if not plain else sphere_3d.make_grid(d)
        c = sphere_3d.centre(grid, upstream) if not plain else sphere_3d.centre(grid)

        def points(grid=grid, unit=unit):
            pts = [(f"faces {k}", grid.faces(k)) for k in range(3)] + [("centres", grid.centres())]
            return pts if unit == 1.0 else [(label, tuple(np.asarray(x) * unit for x in xs)) for label, xs in pts]

        frame = sphere_3d.geometry_frame(grid, upstream) if not plain else sphere_3d.geometry_frame(grid)
        ref_frame = None
        if unit != 1.0:
            frame = {"centre": tuple(unit * x for x in frame["centre"]), "diameter": sphere_3d.DIAMETER}
            ref_frame = {"centre": frame["centre"], "diameter": sphere_3d.DIAMETER * unit}
        out.append(CaseGrid(
            name=f"d{d}", h=grid.h * unit, lo=(0.0, 0.0, 0.0), hi=tuple(x * unit for x in grid.lengths),
            sides=(("inflow", "outflow"), ("slip", "slip"), ("slip", "slip")), points=points,
            frame=frame, original=_scaled(sphere_3d.make_sdf(c), unit), original_velocity=sphere_3d.at_rest,
            reference_frame=ref_frame,
            note=("quick grid" if d == 8 else "a grid of the recorded ladder")
            + ("" if plain else " (box of the case.toml's knobs)")))
    return out


def _scaled(sdf, unit: float):
    """``sdf`` of a body given in the case's units, on points of a layout scaled by ``unit`` (the case's own sphere
    scaled with the box: distances times ``unit``, normals unchanged)."""
    if unit == 1.0:
        return sdf

    def f(points):
        d, n = sdf(tuple(np.asarray(p) / unit for p in points))
        return np.asarray(d) * unit, n
    return f


def _b22_for_spec(quick: bool, knobs: dict | None, block: dict | None, base_dir=None) -> list:
    """The grids of B22 for a case.toml's ``[knobs]`` (box and reference length; see ``sphere.KNOBS``). ``base_dir``
    is the case.toml's folder, where a relative ``program`` (``geometry.py``) lies."""
    from pathlib import Path

    from fluidcraft.cases.flows import sphere_3d
    from .program import library

    k = dict(knobs or {})
    unit = 1.0
    if k.get("reference_length", "case") == "body" and block is not None:
        program = str(block.get("program", ""))
        if base_dir is not None and program and program not in library() and not Path(program).is_absolute():
            block = {**block, "program": str((Path(base_dir) / program).resolve())}
        length = sphere_3d.body_length(block)
        if length is None:
            raise ValueError('reference_length = "body" needs a [geometry] program that declares LENGTH')
        unit = length / sphere_3d.DIAMETER
    return _b22_layouts(quick, k.get("lateral"), k.get("length"), k.get("upstream"), unit)


# --------------------------------------------------------------------------- naca0012_2d.run: the NACA 0012

XC2_TE = "sharp"     # the trailing edge of the case's run (``xa.run``)


def _xa(quick: bool) -> list:
    from fluidcraft.cases.flows import naca0012_2d

    out = []
    for n in ((45,) if quick else (45, 90, 180)):
        nst = naca0012_2d.make_nested(n)
        side = naca0012_2d.COARSE_CELLS * naca0012_2d.H_COARSE

        def points(nst=nst):
            return [(f"finest faces {k}", nst.faces(0, k)) for k in range(2)]

        out.append(CaseGrid(
            name=f"n{n}", h=nst.grids[0].h, lo=(0.0, 0.0), hi=(side, side),
            sides=(("inflow", "outflow"), ("slip", "slip")), points=points, frame=naca0012_2d.geometry_frame(XC2_TE),
            original=lambda pts: naca0012_2d.sdf(pts, XC2_TE),
            original_velocity=lambda pts: tuple(np.zeros(np.asarray(pts[0]).shape) for _ in range(2)),
            note="test grid (quick)" if n == 45 else "a grid of the recorded ladder"))
    return out


# --------------------------------------------------------------------------- schaefer_turek_2d.run: the Schaefer-Turek cylinder

def _b2(quick: bool) -> list:
    from fluidcraft.cases.flows import schaefer_turek_2d

    out = []
    for level in ((-1,) if quick else (-1, 0, 1, 2)):
        grid = schaefer_turek_2d.make_grid(level)

        def points(grid=grid):
            # the case measures with bdim.measure, which hands the shape JAX arrays
            import jax.numpy as jnp
            return [(f"faces {k}", tuple(jnp.asarray(c) for c in grid.faces(k))) for k in range(2)] \
                + [("centres", grid.centres())]

        out.append(CaseGrid(
            name=f"level{level}", h=grid.h, lo=(0.0, 0.0), hi=tuple(grid.lengths),
            sides=(("inflow", "outflow"), ("wall", "wall")), points=points,
            frame={"centre": schaefer_turek_2d.CENTRE, "diameter": schaefer_turek_2d.DIAMETER}, original=schaefer_turek_2d.cylinder_sdf,
            original_velocity=schaefer_turek_2d.at_rest, note="quick grid" if level < 0 else "a grid of the recorded ladder"))
    return out


# --------------------------------------------------------------------------- oscillating_cylinder_2d.run: the oscillating cylinder

B3_PHASES = (0.0, 0.1, 0.25, 0.4, 0.75)    # fractions of the period where the moving cylinder is compared


def _b3(quick: bool) -> list:
    import math

    import jax
    import jax.numpy as jnp

    from fluidcraft.cases.bodies import oscillating_cylinder_2d

    re, kc = oscillating_cylinder_2d.PARAMETERS["re100kc5"]
    period = kc * oscillating_cylinder_2d.DIAMETER / oscillating_cylinder_2d.U_MAX
    amplitude = kc * oscillating_cylinder_2d.DIAMETER / (2.0 * math.pi)
    w = oscillating_cylinder_2d.omega(kc)
    out = []
    for d, domain in (((16, 7.75),) if quick else ((16, 7.75), (16, oscillating_cylinder_2d.DOMAIN), (32, oscillating_cylinder_2d.DOMAIN))):
        grid = oscillating_cylinder_2d.make_grid(d, domain)
        centre = (0.5 * grid.lengths[0], 0.5 * grid.lengths[1])

        def position(t, centre=centre):
            return (centre[0] - amplitude * jnp.sin(w * t), jnp.asarray(centre[1]))

        def points(grid=grid):
            # the prescribed step evaluates the shape inside jax.jit at the body's position of the moment
            return [(f"faces {k}", tuple(jnp.asarray(c) for c in grid.faces(k))) for k in range(2)]

        out.append(CaseGrid(
            name=f"d{d}_L{domain:g}", h=grid.h, lo=(0.0, 0.0), hi=tuple(grid.lengths),
            sides=(("wall", "wall"), ("wall", "wall")), points=points,
            frame={"centre": centre, "diameter": oscillating_cylinder_2d.DIAMETER},
            original=jax.jit(oscillating_cylinder_2d.cylinder_sdf), compare="moving", host=False,
            note=f"positions at t/T = {list(B3_PHASES)}; period {period:g}; "
                 f"{'quick grid' if domain != oscillating_cylinder_2d.DOMAIN else 'recorded grid'}"))
        out[-1].position = position
        out[-1].times = tuple(f * period for f in B3_PHASES)
    return out


# --------------------------------------------------------------------------- chip_micropillars_3d.run: the egg-shaped micropillars

def _h11(quick: bool) -> list:
    from fluidcraft.cases.heat import chip_micropillars_3d
    from fluidcraft.cases.common import micropillars_3d as geo

    rows = 12
    out = []
    for n in ((1,) if quick else (1, 2)):
        h_um, cells, ghost, x_first = chip_micropillars_3d.layout(n, rows)
        half = 0.5 * h_um
        x = (np.arange(2 * (cells[0] + 2 * ghost[0]) + 1) - 2 * ghost[0]) * half
        y = (np.arange(2 * (cells[1] + 2 * ghost[1]) + 1) - 2 * ghost[1]) * half
        z = np.arange(2 * cells[2] + 1) * half
        frame = {"rows": rows, "x_first": x_first, "lx": cells[0] * h_um, "lz": cells[2] * h_um,
                 "width": geo.PILLAR_W, "nose": geo.NOSE, "tail": geo.TAIL, "height": geo.PILLAR_H,
                 "base": geo.BASE, "pitch_x": geo.PITCH_X, "pitch_z": geo.PITCH_Z, "raster": geo.RASTER}

        def points(x=x, y=y, z=z):
            # the node lattice of node_distance, one y-plane at a time (the full lattice is large)
            return [(f"node plane y={j}", np.meshgrid(x, y[j:j + 1], z, indexing="ij")) for j in range(y.size)]

        def original(h_um=h_um, cells=cells, ghost=ghost, x_first=x_first):
            return geo.node_distance(h_um, cells, ghost, rows, x_first)

        out.append(CaseGrid(
            name=f"n{n}", h=h_um, lo=(0.0, 0.0, 0.0), hi=(cells[0] * h_um, geo.Y_TOP, cells[2] * h_um),
            sides=(("inflow", "outflow"), ("wall", "wall"), ("periodic", "periodic")), points=points,
            frame=frame, original=original, compare="lattice",
            note=f"{rows} rows; the case builds its immersion from node_distance's lattice (h8geo.node_sdf), so "
                 "the distance on that lattice is what is compared"))
        out[-1].half = half
    return out


# --------------------------------------------------------------------------- cylinder_re100_2d.run: the cylinder in a free stream

def _b18_layouts(quick: bool, knobs: dict | None = None) -> list:
    """The grids of B18's staged flow (the first look's, then the finer ones) in the box of the knobs."""
    from fluidcraft.cases.bodies import cylinder_re100_2d
    from ..harness import knobs as knobs_mod

    vals = knobs_mod.values(cylinder_re100_2d.KNOBS["run"], knobs or None, False)
    lu, ld, height = float(vals["lu"]), float(vals["ld"]), float(vals["height"])
    centre = (lu, 0.5 * height)
    out = []
    ds = [int(vals["look_d"])] + ([] if quick else [int(d) for d in vals["d"] if int(d) != int(vals["look_d"])])
    for d in ds:
        grid = cylinder_re100_2d.make_grid(d, lu, ld, height)

        def points(grid=grid):
            import jax.numpy as jnp
            return [(f"faces {k}", tuple(jnp.asarray(c) for c in grid.faces(k))) for k in range(2)]

        out.append(CaseGrid(
            name=f"d{d}", h=grid.h, lo=(0.0, 0.0), hi=(lu + ld, height),
            sides=(("inflow", "outflow"), ("slip", "slip")), points=points,
            frame={"centre": centre, "diameter": 1.0},
            original=lambda pts, c=centre: cylinder_re100_2d.cylinder_sdf(pts, c),
            original_velocity=lambda pts: tuple(np.zeros_like(np.asarray(pts[0])) for _ in pts),
            note="first look grid" if d == int(vals["look_d"]) else "a finer grid (refine)"))
    return out


def _b18(quick: bool) -> list:
    return _b18_layouts(quick)


def _b18_for_spec(quick: bool, knobs: dict | None, block: dict | None, base_dir=None) -> list:
    return _b18_layouts(quick, knobs)


ANCHORS = {
    "sphere_3d.run": CaseGeometry("sphere_3d.run", ("sphere-re100-3d", "sphere-re300-3d"), "sphere3d", True, 1.0, _b22,
                      for_spec=_b22_for_spec),
    "naca0012_2d.run": CaseGeometry("naca0012_2d.run", ("naca0012-2d",), "naca4_2d", True, 1.0, _xa),
    "schaefer_turek_2d.run": CaseGeometry("schaefer_turek_2d.run", ("schaefer-turek-2d",), "cylinder2d", True, 1.0, _b2),
    "oscillating_cylinder_2d.run": CaseGeometry("oscillating_cylinder_2d.run", ("oscillating-cylinder-2d",), "cylinder2d", True, 1.0, _b3),
    "cylinder_re100_2d.run": CaseGeometry("cylinder_re100_2d.run", ("cylinder-re100-2d",), "cylinder2d", False, 1.0, _b18, for_spec=_b18_for_spec),
    "chip_micropillars_3d.run": CaseGeometry("chip_micropillars_3d.run", ("chip-micropillars-3d",), "egg_pillars3d", False, 1.0, _h11),
}


def find(case: str) -> CaseGeometry:
    """The anchor of a bench case id (``sphere_3d.run``) or of a catalogue id (``sphere-re100-3d``)."""
    if case in ANCHORS:
        return ANCHORS[case]
    for a in ANCHORS.values():
        if case in a.catalogue or case == a.case.split(".")[-1]:
            return a
    raise KeyError(f"no geometry anchor for {case!r}; have {sorted(ANCHORS)} "
                   f"({', '.join(c for a in ANCHORS.values() for c in a.catalogue)})")
