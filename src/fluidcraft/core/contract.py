"""The contract between a case and a solver core.

A **case description** (:class:`CaseDescription`) says what is solved, in physical units and independent of any
discretisation: the domain (a box from the origin), the kind of each side, the fluid (``nu``, ``rho``), the
bodies (signed distance functions, negative inside), the initial state, the end time, and what is observed
(forces on bodies, pressure at probes, pressure differences between probes). ``u_ref`` and ``l_ref`` fix the
nondimensionalisation: ``Re = u_ref l_ref / nu``, force coefficients ``2 F / (rho u_ref^2 l_ref^(d-1))``, and
the resolution of a run is counted in cells per ``l_ref``.

A **core** turns a description and a resolution into a :class:`CoreResult`: histories of the observables on
one time axis, the final fields with the points where they live, and the core's own metadata (spacing, time
step, steps, wall clock, and what the core needs to state, such as the Mach number of a weakly compressible
core). A core says which descriptions it can run (:meth:`Core.supports` returns ``None`` or the reason).

Cases (``fluidcraft.cases``) analyse a :class:`CoreResult` the same way whichever core produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

SIDE_KINDS = ("periodic", "wall", "inflow", "outflow")


@dataclass(frozen=True)
class Side:
    """One side of the box: ``periodic``, ``wall`` (no slip, at rest), ``inflow`` (``velocity(points)`` returns
    the components) or ``outflow``."""

    kind: str
    velocity: Callable | None = None

    def __post_init__(self):
        if self.kind not in SIDE_KINDS:
            raise ValueError(f"side kind {self.kind!r}")
        if self.kind == "inflow" and self.velocity is None:
            raise ValueError("an inflow side needs a velocity profile")


@dataclass(frozen=True)
class Body:
    """A body by its signed distance (``sdf(points)`` returns the distance, or ``(distance, normal)``)."""

    name: str
    sdf: Callable
    motion: str = "fixed"

    def distance(self, points):
        out = self.sdf(points)
        return out[0] if isinstance(out, tuple) else out


@dataclass(frozen=True)
class Probe:
    """A pressure probe at ``point``; with ``normal`` (into the fluid) the point is on a wall."""

    name: str
    point: tuple
    normal: tuple | None = None


@dataclass(frozen=True)
class CaseDescription:
    name: str
    dim: int
    extent: tuple
    sides: tuple                     # ((low, high), ...) per axis
    nu: float
    u_ref: float
    l_ref: float
    u_max: float                     # largest expected speed (time step, Mach number)
    t_end: float
    steady: bool
    rho: float = 1.0
    bodies: tuple = ()
    probes: tuple = ()
    differences: tuple = ()          # (name, probe a, probe b): p_a - p_b
    initial: Callable | None = None  # points -> (velocity components, pressure or None)
    exact: Callable | None = None    # (points, t) -> (velocity components, pressure)
    heat: str = "none"
    area: float | None = None        # reference area of the force coefficients (default l_ref^(d-1))
    tags: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.extent) != self.dim or len(self.sides) != self.dim:
            raise ValueError("extent and sides need one entry per dimension")
        for low, high in self.sides:
            if (low.kind == "periodic") != (high.kind == "periodic"):
                raise ValueError("a periodic side needs a periodic opposite side")

    @property
    def reynolds(self) -> float:
        return self.u_ref * self.l_ref / self.nu

    def side_kinds(self) -> tuple:
        return tuple((lo.kind, hi.kind) for lo, hi in self.sides)

    def coefficient_scale(self) -> float:
        """``2 / (rho u_ref^2 A)``: force to force coefficient, ``A = area`` or ``l_ref^(d-1)``."""
        area = self.l_ref ** (self.dim - 1) if self.area is None else self.area
        return 2.0 / (self.rho * self.u_ref ** 2 * area)


@dataclass
class CoreResult:
    """What a core returns for one run. Histories share the time axis ``t``; forces are physical (per unit
    depth in 2D); ``fields`` holds the final ``velocity`` (one array per component) with ``velocity_points``
    (the points of each component) and ``pressure`` with ``pressure_points``."""

    core: str
    case: str
    resolution: float
    h: float
    dt: float
    steps: int
    t: np.ndarray
    forces: dict = field(default_factory=dict)       # body -> (steps, dim)
    pressure: dict = field(default_factory=dict)     # difference or probe name -> (steps,)
    fields: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def coefficients(self, case: CaseDescription) -> dict:
        """``{body: {"c_d": ..., "c_l": ...}}`` (drag along axis 0, lift along axis 1)."""
        s = case.coefficient_scale()
        return {b: {"c_d": s * f[:, 0], "c_l": s * f[:, 1]} for b, f in self.forces.items()}

    @property
    def finite(self) -> bool:
        arrays = list(self.forces.values()) + list(self.pressure.values())
        arrays += list(self.fields.get("velocity", ()))
        if "pressure" in self.fields:
            arrays.append(self.fields["pressure"])
        return all(bool(np.all(np.isfinite(np.asarray(a)))) for a in arrays)


class Core(Protocol):
    name: str

    def supports(self, case: CaseDescription) -> str | None:
        """``None`` when the core runs ``case``, else the reason it does not."""

    def run(self, case: CaseDescription, resolution, t_end: float | None = None, **options) -> CoreResult:
        """March ``case`` at ``resolution`` cells per ``l_ref`` to ``t_end`` (default: the description's)."""
