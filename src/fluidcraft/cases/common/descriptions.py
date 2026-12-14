"""Case descriptions shared by the cores: the 2D Taylor-Green vortex, the 3D ABC flow and the channel flow
around a cylinder of Schaefer & Turek (1996), tests 2D-1 and 2D-2. The constants of the channel are those of
:mod:`fluidcraft.cases.flows.schaefer_turek_2d` (the projection core's case), so both cores solve the same problem."""

from __future__ import annotations

import math

import numpy as np

from fluidcraft.core.contract import Body, CaseDescription, Probe, Side

TWO_PI = 2.0 * math.pi


def taylor_green_2d(nu: float = 0.01, t_end: float = 1.0) -> CaseDescription:
    """Decaying Taylor-Green vortex on [0, 2 pi]^2: u = sin x cos y F, v = -cos x sin y F,
    p = (cos 2x + cos 2y) F^2 / 4, F = exp(-2 nu t)."""

    def exact(points, t):
        x, y = points[0], points[1]
        f = math.exp(-2.0 * nu * t)
        return ((np.sin(x) * np.cos(y) * f, -np.cos(x) * np.sin(y) * f),
                0.25 * (np.cos(2.0 * x) + np.cos(2.0 * y)) * f * f)

    per = Side("periodic")
    return CaseDescription(name="taylor-green-abc", dim=2, extent=(TWO_PI, TWO_PI), sides=((per, per),) * 2,
                           nu=nu, u_ref=1.0, l_ref=TWO_PI, u_max=1.0, t_end=t_end, steady=False,
                           initial=lambda p: exact(p, 0.0), exact=exact)


def abc_3d(nu: float = 0.05, t_end: float = 0.5) -> CaseDescription:
    """Arnold-Beltrami-Childress flow (A = B = C = 1) on [0, 2 pi]^3: u = u0 F, p = -|u0|^2 F^2 / 2,
    F = exp(-nu t)."""

    def exact(points, t):
        x, y, z = points
        f = math.exp(-nu * t)
        u = (np.sin(z) + np.cos(y), np.sin(x) + np.cos(z), np.sin(y) + np.cos(x))
        return tuple(c * f for c in u), -0.5 * sum(c * c for c in u) * f * f

    per = Side("periodic")
    return CaseDescription(name="abc-3d", dim=3, extent=(TWO_PI,) * 3, sides=((per, per),) * 3, nu=nu,
                           u_ref=1.0, l_ref=TWO_PI, u_max=2.0, t_end=t_end, steady=False,
                           initial=lambda p: exact(p, 0.0), exact=exact)


def schaefer_turek_2d(test: str, length: float = 2.2) -> CaseDescription:
    """Schaefer & Turek (1996) 2D-1 (Re 20, steady) or 2D-2 (Re 100, periodic): channel 2.2 x 0.41, cylinder
    D = 0.1 at (0.2, 0.2), parabolic inflow of peak Um (0.3 or 1.5), nu = 1e-3, rho = 1; c_D and c_L use the
    mean inflow speed 2 Um / 3; Delta P = p(0.15, 0.2) - p(0.25, 0.2). The start is Poiseuille flow everywhere
    with, in 2D-2, the vortex of :func:`fluidcraft.cases.flows.schaefer_turek_2d.initial_velocity` behind the cylinder."""
    from fluidcraft.cases.flows import schaefer_turek_2d as b2

    if test not in b2.CASES_UM:
        raise ValueError(f"test {test!r}: one of {tuple(b2.CASES_UM)}")
    um = b2.CASES_UM[test]
    height = b2.H

    def inflow(points):
        y = points[1]
        return (4.0 * um * y * (height - y) / height ** 2, np.zeros_like(y))

    def initial(points):
        x, y = points[0], points[1]
        ux = 4.0 * um * y * (height - y) / height ** 2
        uy = np.zeros_like(y)
        if test == "2D-2":
            uy = 0.5 * (2.0 * um / 3.0) * np.exp(-((x - 0.35) ** 2 + (y - 0.22) ** 2) / 0.03 ** 2)
        return (ux, uy), None

    def cylinder(points):
        return np.hypot(points[0] - b2.CENTRE[0], points[1] - b2.CENTRE[1]) - 0.5 * b2.DIAMETER

    probes = (Probe("front", b2.FRONT, b2.FRONT_NORMAL), Probe("rear", b2.REAR, b2.REAR_NORMAL))
    return CaseDescription(
        name=f"schaefer-turek-{test.lower()}", dim=2, extent=(length, height),
        sides=((Side("inflow", inflow), Side("outflow")), (Side("wall"), Side("wall"))),
        nu=b2.NU, rho=b2.RHO, u_ref=2.0 * um / 3.0, l_ref=b2.DIAMETER, u_max=um, t_end=b2.T_END[test],
        steady=(test == "2D-1"), bodies=(Body("cylinder", cylinder),), probes=probes,
        differences=(("delta_p", "front", "rear"),), initial=initial,
        tags={"family": "schaefer-turek", "test": test})


def schaefer_turek_3d_1z() -> CaseDescription:
    """Schaefer & Turek (1996) 3D-1Z (Re 20, steady): channel 2.5 x 0.41 x 0.41 with four no-slip side walls,
    a cylinder of diameter 0.1 along z from wall to wall with its axis at (0.5, 0.2), inflow
    16 Um y z (H - y)(H - z) / H^4 with Um = 0.45 (mean 0.2), nu = 1e-3; c_D = 2 F_x / (rho Ubar^2 D H),
    c_L likewise with F_y; Delta P = p(0.45, 0.2, 0.205) - p(0.55, 0.2, 0.205). Constants of
    :mod:`fluidcraft.cases.flows.schaefer_turek_3d_1z`, the projection core's case."""
    from fluidcraft.cases.flows import schaefer_turek_3d_1z as xc

    height, um = xc.H, xc.UM

    def inflow(points):
        y, z = points[1], points[2]
        return (16.0 * um * y * z * (height - y) * (height - z) / height ** 4, np.zeros_like(y), np.zeros_like(y))

    def initial(points):
        return inflow(points), None

    def cylinder(points):
        return np.hypot(points[0] - xc.CENTRE[0], points[1] - xc.CENTRE[1]) - 0.5 * xc.DIAMETER

    probes = (Probe("front", xc.FRONT, xc.FRONT_NORMAL), Probe("rear", xc.REAR, xc.REAR_NORMAL))
    wall = Side("wall")
    return CaseDescription(
        name="schaefer-turek-3d-1z", dim=3, extent=(xc.LENGTH, height, height),
        sides=((Side("inflow", inflow), Side("outflow")), (wall, wall), (wall, wall)),
        nu=xc.NU, rho=xc.RHO, u_ref=xc.UBAR, l_ref=xc.DIAMETER, u_max=um, t_end=16.0, steady=True,
        bodies=(Body("cylinder", cylinder),), probes=probes, differences=(("delta_p", "front", "rear"),),
        initial=initial, area=xc.DIAMETER * height, tags={"family": "schaefer-turek", "test": "3D-1Z"})
