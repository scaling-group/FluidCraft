"""B18: vortex-induced vibration of an elastically mounted cylinder, 2D and laminar (Re = 100).

Sources:

* P&M: T. K. Prasanth, S. Mittal, J. Fluid Mech. 594, 463-491, 2008,
  doi:10.1017/S0022112007009202. Two degrees of freedom (streamwise X and
  transverse Y, equal springs), m* = 4 m / (pi rho D^2) = rho_b / rho = 10,
  no damping, f_N D^2 / nu = 16.6 with f_N the natural frequency in vacuum,
  so F_N = f_N D / U = 16.6 / Re and U* = 1 / F_N (pp. 469-471). Domain:
  inflow 10 D upstream, outflow 25.5 D downstream, slip side walls H apart,
  blockage B = D / H = 5 % for the mesh tables (pp. 471-473). Tables 1-3:
  five meshes and domains at Re = 100.
* SLR: D. Shiels, A. Leonard, A. Roshko, J. Fluids Struct. 15, 3-21, 2001,
  doi:10.1006/jfls.2000.0330. Transverse only, Re = 100, unbounded domain
  (viscous vortex method): m* y'' + b* y' + k* y = c_y (eq. 3) with
  m* = m / (rho D^2 / 2), b* = b / (rho U D / 2), k* = k / (rho U^2 / 2).
  Table 1 (p. 6) collects five fixed-cylinder results at Re = 100; table 2
  (p. 7) the responses, among them the limit m* = b* = k* = 0.

The model: the bounded MAC grid of :mod:`fluidcraft.ref.boundary` with a uniform
inflow, a convective outflow at the free-stream speed and slip sides, the
cylinder a rigid body of :func:`fluidcraft.ref.free_body.make_coupled_step`
(standard BDIM, half band one cell, WaterLily's second stage) with the
:class:`fluidcraft.ref.free_body.Mount` option: a linear spring and damper,
implicit in the Schur system, and locked degrees of freedom. The rotation is
always locked (neither paper lets the cylinder rotate, and a massless cylinder
has no rotational inertia).

Units: D = 1, U = 1, rho_f = 1, so nu = 1 / Re, times are in D / U and the
force coefficients are twice the forces. A run has two phases: the cylinder
is held for ``t_fixed`` (the fixed-cylinder baseline, and P&M's initial
condition "the fully developed unsteady flow past a fixed cylinder at the
same Re", p. 472), then released for ``t_free``.

Conversions: the density ratio is s = m*_PM = (2 / pi)
m*_SLR; the stiffness over rho_f is s (pi / 4) (2 pi F_N)^2 (P&M) or k* / 2
(SLR); the damping over rho_f is b* / 2.

The held cylinder over a range of Re (``case=fixed``, Re 10 to 1000) is compared
with two more sources (:data:`HENDERSON_1995`, :data:`BRAZA_1986`,
:func:`re_references`):

* Henderson: R. D. Henderson, Phys. Fluids 7, 2102-2104, 1995,
  doi:10.1063/1.868459. Spectral elements, unbounded free stream; Table I
  (p. 2104) fits the skin-friction drag C_Df, the pressure drag C_Dp and the
  base pressure -C_pb against Re, a steady-wake branch (Re 25-60) and a
  shedding branch (means over a cycle, Re about 46-1000). C_pb = (p_b -
  p_inf) / (rho U^2 / 2), p_b the time-averaged pressure at the rear point
  (p. 2102).
* Braza: M. Braza, P. Chassaing, H. Ha Minh, J. Fluid Mech. 165, 79-130,
  1986, doi:10.1017/S0022112086003014. Finite volumes on a log-polar grid;
  St at Re 100, 200 and 1000, the mean C_D at Re 100 and 1000 and the mean
  pressure drag at Re 100 (pp. 93-98).

Above Re about 190 the real flow is three-dimensional (Henderson, J. Fluid
Mech. 352, 65-112, 1997): a run there is a 2D model, comparable with these 2D
computations only. The quantities of the comparison come from the held phase
(:func:`make_diagnostics`, :func:`window_means`): the mean C_D over the last
window whether or not the wake sheds, its pressure and viscous parts and the
base pressure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import ops
from fluidcraft.ref.bdim import history_free, wall_offset_cells
from fluidcraft.ref.boundary import Side, make_fill, net_outflux
from fluidcraft.ref.free_body import Mount, RigidBody, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import convection_scheme as convection_option
from fluidcraft.cases.common import field_snapshots

# --------------------------------------------------------------------------- the published values

RE = 100.0
FN_D2_NU = 16.6                 # P&M p. 470: f_N D^2 / nu, so F_N = 16.6 / Re
PM_MASS = 10.0                  # P&M p. 470: m* = rho_b / rho
LU, LD, HEIGHT = 10.0, 25.5, 20.0     # P&M pp. 471-473: L_u / D, L_d / D, H / D at B = 5 %

# SLR table 1 (p. 6): fixed cylinder at Re = 100, (St, C_D, C_L); the table does not say whether
# C_L is the amplitude or the rms (the caption of SLR fig. 4 calls c_L an amplitude)
FIXED_SOURCES = {
    "Stansby & Slaouti 1993": (0.166, 1.32, 0.35),
    "Anagnostopoulos 1994": (0.167, 1.20, 0.27),
    "Henderson 1995": (0.166, 1.35, 0.33),
    "Zhou, So & Lam 1999": (0.162, 1.48, 0.31),
    "Shiels, Leonard & Roshko 2001": (0.167, 1.33, 0.30),
}
# P&M tables 1-3 (pp. 472-473): Re = 100, m* = 10, B = 5 %, dt = 0.0625; one group, five meshes
# and domains (mesh: nodes, L_u / D, L_d / D)
PM_COLUMNS = ("st", "y_max", "x_rms", "x_mean", "cl_max", "cd_rms", "cd_mean")
PM_SOURCES = {
    "M7k (7437, 10, 25.5)": (0.1643, 0.516, 0.00494, 0.1115, 0.1929, 0.2486, 1.90),
    "M15k (15004, 10, 25.5)": (0.1644, 0.503, 0.00484, 0.1100, 0.1900, 0.2434, 1.88),
    "M7k2 (7779, 15, 25.5)": (0.1642, 0.516, 0.00500, 0.1110, 0.2087, 0.2507, 1.90),
    "M9k (9603, 25, 25.5)": (0.1644, 0.516, 0.00505, 0.1110, 0.2090, 0.2550, 1.90),
    "M23k (23644, 10, 50)": (0.1642, 0.510, 0.00494, 0.1105, 0.1950, 0.2484, 1.89),
}
# SLR table 2 (p. 7), Re = 100, b* = 0: (k*, m*_SLR) -> (A*, f*, C_L, C_LW, C_D); C_L and C_LW
# are signed amplitudes (negative: in antiphase with the displacement, fig. 10 caption)
SLR_TABLE2 = {
    (0.0, 0.0): (0.47, 0.156, 0.00, -0.71, 1.73),
    # k* = 0 with mass: the response falls steeply as m* grows
    (0.0, 0.25): (0.35, 0.140, -0.04, -0.47, 1.49),
    (0.0, 0.4): (0.24, 0.136, -0.06, -0.34, 1.40),
    (0.0, 0.625): (0.12, 0.138, -0.05, -0.19, 1.32),
    (0.0, 0.88): (0.10, 0.144, -0.07, -0.20, 1.29),
    (0.0, 1.5): (0.09, 0.150, -0.10, -0.23, 1.30),
    (0.0, 2.5): (0.07, 0.154, -0.15, -0.25, 1.31),
    (0.0, 4.0): (0.05, 0.158, -0.20, -0.28, 1.32),
    (4.74, 5.0): (0.46, 0.156, 0.04, -0.65, 1.70),
    (2.0, 0.0): (0.58, 0.200, 1.22, -0.22, 2.32),
    (9.88, 5.0): (0.57, 0.198, 1.35, -0.02, 2.23),
    (0.707, 0.0): (0.57, 0.184, 0.45, -0.75, 2.16),
    (2.48, 1.25): (0.57, 0.188, 0.48, -0.76, 2.19),
}
# Anagnostopoulos & Bearman (1992) as retold by SLR (pp. 16-17): the experiment at the reduced
# velocity where f = f_n; its mass ratio is two orders larger and its damping is not zero
AB_EXPERIMENT = {"a": 0.48, "re": 115.0, "u_r": 1.02}

# Henderson 1995, Table I (p. 2104): fits to the spectral-element results, Re = U d / nu. Eq. (3), the power law
# f = a0 / Re^a1: every curve of the steady wake and C_Df of the shedding wake; eq. (4), f = a0 - a1 Re^a2 exp(a3 Re):
# C_Dp and -C_pb of the shedding wake (time means over a cycle). The fits hold inside the simulated ranges only.
HENDERSON_1995 = {
    "steady": {"cd_viscous": (5.6106, 0.6400), "cd_pressure": (2.8676, 0.2815), "minus_cpb": (1.0521, 0.1854)},
    "periodic": {"cd_viscous": (2.5818, 0.4369), "cd_pressure": (1.4114, 0.2668, 0.1648, -3.375e-3),
                 "minus_cpb": (1.7826, 1.6575, -0.0427, -2.660e-3)},
}
# the simulated ranges (p. 2102: steady from Re 25 in steps of 5 up to 60; shedding from the cross-over between 45
# and 50, Re1 = 46 +- 1, up to 1000, figs. 1-2)
HENDERSON_RANGE = {"steady": (25.0, 60.0), "periodic": (45.0, 1000.0)}
HENDERSON_RE1 = 46.0            # onset of shedding (p. 2103)
HENDERSON_RE2 = 188.5           # onset of three-dimensionality (p. 2103); 2D above it is a model of a 3D flow
# Braza, Chassaing & Ha Minh 1986 (Re = U D / nu, St = f D / U): St from the lift, p. 93 (Re 100: 0.16, 200: 0.20,
# 1000: 0.21) and p. 96 (Re 1000, the retained grid (b): St 0.21, C_D 1.198; grid (a): 0.217 and 1.21); mean C_D
# at Re 100, p. 98: 1.28 shedding, 1.17 for the steady symmetric solution; mean pressure drag at Re 100, p. 98: 1.02
BRAZA_1986 = {
    100.0: {"periodic": {"st": 0.16, "cd_mean": 1.28, "cd_pressure": 1.02}, "steady": {"cd_mean": 1.17}},
    200.0: {"periodic": {"st": 0.20}},
    1000.0: {"periodic": {"st": 0.21, "cd_mean": 1.198}},
}

# --------------------------------------------------------------------------- numerics

DIFFUSION_SAFETY = 0.5      # dt <= safety h^2 / (4 nu), as B2
CFL = 0.25                  # dt <= CFL h / U, as B2
EPS_CELLS = 1.0             # BDIM half band
SCHEMES = ("bdim", "hf_c1")  # the production immersion; the history-free band with the smooth switch
TOL = 1e-8                  # relative residual of the Poisson solves
COARSEST_SIDE = 32          # every direction coarsens to at most this many cells
DENSE_MAX = 2048            # fluidcraft.ref.multigrid.DENSE_MAX
T_FIXED = 150.0
T_FREE = {"fixed": 0.0, "pm": 300.0, "pm_y": 300.0, "zero": 150.0, "slr": 150.0}
WINDOW = 60.0               # analysis window at the end of each phase, in D / U
CHUNK = 200
COLUMNS = ("x", "y", "vx", "vy", "omega", "fx", "fy", "tz", "cg_first", "cg_second", "cg_max",
           "res_max")
DOF = {"none": (False, False, False), "y": (False, True, False), "xy": (True, True, False)}
PERTURB = (1.5, 0.2, 0.3, 0.5)   # the starting vortex: offset from the centre, radius, amplitude / U
# per step of the held phase (make_diagnostics): the pressure part of the force over rho_f, the pressure at the
# rear and the front points of the cylinder and the mean pressure along the inflow side (pressures over rho_f)
DIAG_COLUMNS = ("fx_pressure", "fy_pressure", "p_rear", "p_front", "p_inflow")
STEADY_TOL = 1e-3           # a wake without shedding is steady when C_D and C_L vary less than this over the window


def case_parameters(case: str, re: float = RE, mass: float | None = None, fn: float | None = None,
                    mslr: float | None = None, kstar: float | None = None,
                    bstar: float | None = None, dof: str | None = None) -> dict:
    """Density ratio, stiffness and damping over rho_f, and free directions of a case.

    ``fixed``: nothing moves. ``pm``: P&M's point (``mass`` = m*_PM, ``fn`` =
    F_N, defaults 10 and 16.6 / Re), X and Y free; ``pm_y``: the same,
    transverse only. ``zero``: SLR's limit m* = b* = k* = 0, transverse.
    ``slr``: SLR's parameters ``mslr``, ``kstar``, ``bstar``, transverse.
    """
    if case == "fixed":
        out = {"density_ratio": 1.0, "stiffness": 0.0, "damping": 0.0, "dof": "none"}
    elif case in ("pm", "pm_y"):
        s = PM_MASS if mass is None else float(mass)
        f_n = FN_D2_NU / re if fn is None else float(fn)
        out = {"density_ratio": s, "stiffness": s * (math.pi / 4.0) * (2.0 * math.pi * f_n) ** 2,
               "damping": 0.0, "dof": "xy" if case == "pm" else "y", "f_n": f_n,
               "u_star": 1.0 / f_n, "m_pm": s, "m_slr": 0.5 * math.pi * s}
        out["k_star"] = 2.0 * out["stiffness"]
    elif case in ("zero", "slr"):
        m = 0.0 if (case == "zero" or mslr is None) else float(mslr)
        k = 0.0 if (case == "zero" or kstar is None) else float(kstar)
        b = 0.0 if (case == "zero" or bstar is None) else float(bstar)
        out = {"density_ratio": 2.0 * m / math.pi, "stiffness": 0.5 * k, "damping": 0.5 * b,
               "dof": "y", "m_slr": m, "m_pm": 2.0 * m / math.pi, "k_star": k, "b_star": b}
        if m > 0.0 and k > 0.0:
            out["f_n"] = math.sqrt(k / m) / (2.0 * math.pi)
            out["u_star"] = 1.0 / out["f_n"]
    else:
        raise ValueError(f"unknown case {case!r}")
    if dof is not None:
        if dof not in DOF:
            raise ValueError(f"dof must be one of {sorted(DOF)}, got {dof!r}")
        out["dof"] = dof
    return out


# --------------------------------------------------------------------------- grid and geometry

def _coarsest(n: int) -> int:
    """Size of a direction after the multigrid halvings (even and at least 8, fluidcraft.ref.multigrid)."""
    while n % 2 == 0 and n >= 8:
        n //= 2
    return n


def _ghost(cells: int, coarsest_side: int = COARSEST_SIDE) -> int:
    """Fewest ghost cells per side for which the stored size coarsens to at most ``coarsest_side``."""
    for g in range(1, 4097):
        if _coarsest(cells + 2 * g) <= coarsest_side:
            return g
    raise ValueError(f"no ghost count found for {cells} cells")


def make_grid(d_cells: float, lu: float = LU, ld: float = LD, height: float = HEIGHT,
              coarsest_side: int = COARSEST_SIDE) -> Grid:
    """The uniform grid of a domain ``(lu + ld) x height`` with ``d_cells`` cells per diameter.

    The lengths must be whole numbers of cells, and so must ``lu`` and half
    the height: the cylinder's rest position is then a grid node on every
    level. ``coarsest_side`` only sets how many dead ghost cells pad the
    stored arrays, that is the multigrid hierarchy. The coarsest level is
    inverted densely in every stage (the geometry moves): D/h = 24, whose
    coarsest level is 27 x 31, took 25 ms per held step and D/h = 32, with
    9 x 21, took 10 ms, so a fine level asks for a small one.
    """
    counts = []
    for length in (lu, 0.5 * height, lu + ld, height):
        c = length * d_cells
        if abs(c - round(c)) > 1e-9:
            raise ValueError(f"{length} D is not a whole number of cells at D/h = {d_cells}")
        counts.append(int(round(c)))
    nx, ny = counts[2], counts[3]
    ghost = (_ghost(nx, coarsest_side), _ghost(ny, coarsest_side))
    shape = (nx + 2 * ghost[0], ny + 2 * ghost[1])
    if _coarsest(shape[0]) * _coarsest(shape[1]) > DENSE_MAX:
        raise ValueError(f"the coarsest multigrid level of {shape} is too large")
    return Grid.bounded((nx, ny), 1.0 / d_cells, ghost=ghost)


def cylinder_sdf(points, xc):
    dx, dy = points[0] - xc[0], points[1] - xc[1]
    r = jnp.hypot(dx, dy)
    rs = jnp.where(r > 0.0, r, 1.0)
    return r - 0.5, (dx / rs, dy / rs)


def free_stream(points):
    return (np.ones_like(points[0]), np.zeros_like(points[0]))


def boundary_conditions():
    """Uniform inflow, convective outflow at the free-stream speed, slip sides (P&M p. 471)."""
    return ((Side("inflow", free_stream), Side("outflow", speed=1.0)), (Side("slip"), Side("slip")))


def initial_velocity(grid: Grid, centre):
    """The free stream everywhere, and a small vortex behind the cylinder that starts the shedding."""
    dx, dy, radius, amplitude = PERTURB
    xv, yv = grid.faces(1)
    r2 = (xv - centre[0] - dx) ** 2 + (yv - centre[1] - dy) ** 2
    return (jnp.ones(grid.shape), jnp.asarray(amplitude * np.exp(-r2 / radius ** 2)))


def configure(case: str, d_cells: float, lu: float = LU, ld: float = LD, height: float = HEIGHT,
              cfl: float = CFL, re: float = RE, tol: float = TOL, shift: bool = False,
              scheme: str = "bdim", coarse: int = COARSEST_SIDE, sigma: float | None = None,
              conv: str | None = None, **parameters) -> dict:
    """Grid, time step and physical parameters of one configuration.

    The step is ``min(DIFFUSION_SAFETY h^2 / (4 nu), cfl h)``; with ``sigma``
    it is ``sigma h^2 / nu`` instead (and must respect ``cfl``). BDIM's wall
    sits a fraction of a cell inside the body that depends on ``nu dt / h^2``
    (:func:`fluidcraft.ref.bdim.wall_offset_cells`), so grid levels at one
    ``sigma`` differ only in ``h``, while levels at one ``cfl`` also move
    the wall in cells.

    ``scheme="hf_c1"`` swaps BDIM's mixing for the history-free band with the
    smooth switch (:func:`fluidcraft.ref.bdim.history_free`), a comparison run;
    ``shift`` moves the signed distance by BDIM's mean wall offset at the
    step's sigma (:func:`fluidcraft.ref.bdim.wall_offset_cells`). ``conv`` names the
    convection scheme (:func:`fluidcraft.cases.common.convection_scheme.select`; ``None``: the default
    scheme, ``"central"``: the scheme of the runs recorded before QUICK became the default).
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    conv = convection_option.name(conv)
    grid = make_grid(d_cells, lu, ld, height, int(coarse))
    h = grid.h
    nu = 1.0 / re
    sigma_fixed = None if sigma is None else float(sigma)
    if sigma_fixed is None:
        dt = min(DIFFUSION_SAFETY * h * h / (4.0 * nu), cfl * h)
    else:
        dt = sigma_fixed * h * h / nu
        if dt > cfl * h * (1.0 + 1e-12) or sigma_fixed > 0.25 * DIFFUSION_SAFETY * (1.0 + 1e-12):
            raise ValueError(f"sigma = {sigma_fixed} gives dt = {dt}, beyond the limits of the step")
    sigma = nu * dt / (h * h)
    par = case_parameters(case, re, **parameters)
    return {"case": case, "d_cells": float(d_cells), "h": h, "grid": grid, "shape": tuple(grid.shape),
            "cells": tuple(grid.cells), "ghost": tuple(grid.ghost), "lu": lu, "ld": ld,
            "height": height, "blockage": 1.0 / height, "centre": (lu, 0.5 * height), "re": re,
            "nu": nu, "cfl": cfl, "dt": dt, "sigma": sigma, "sigma_fixed": sigma_fixed, "tol": tol,
            "eps_cells": EPS_CELLS,
            "shift": bool(shift), "scheme": scheme, "coarse": int(coarse), "convection": conv,
            "shift_cells": wall_offset_cells(sigma, EPS_CELLS) if shift else 0.0, **par}


# --------------------------------------------------------------------------- running

def state_hash(state) -> str:
    """SHA-256 of the velocity, potential, centre and body velocities of a state."""
    m = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(state[:5]):
        m.update(np.ascontiguousarray(np.asarray(leaf, dtype=np.float64)).tobytes())
    return m.hexdigest()


def make_diagnostics(setup: dict):
    """``diag(state) -> array``: the row of :data:`DIAG_COLUMNS` of a state of the held cylinder.

    * ``fx_pressure``, ``fy_pressure``: the pressure part of the fluid's force
      over rho_f, summed by parts as :func:`fluidcraft.ref.free_body.make_coupled_step`
      sums it in its impulse (and :mod:`fluidcraft.cases.flows.schaefer_turek_2d` in ``force_p``):
      ``-<own phi, D(mu0 e_j)> / dt`` over the interior cells, ``mu0`` the
      band's weights of the cylinder at its rest place (with the wall shift
      of ``shift``). It is the pressure acting on the band, a smeared surface
      integral of ``-p n``, not a quadrature on the circle. The step's impulse
      takes the potential ``phi_1 / 2 + phi_2`` of its two stages (the middle
      of the step); the state keeps ``2 phi_2``, the second stage's (the end
      of the step), which is used here. The two are equal to the solver
      tolerance in a steady state; in a periodic one the series is shifted by
      half a step, which a mean over whole cycles does not see to O(dt^2).
      The viscous part is the force minus this part (:func:`window_means`), so
      the two add up to the force of COLUMNS exactly: it is everything the
      mixing of the band takes out of the momentum, the shear stress at the
      wall.
    * ``p_rear``, ``p_front``: the pressure ``phi / dt`` at the rear and the
      front points of the cylinder at rest, ``(x_c +- D / 2, y_c)``, by B2's
      wall probe ``neumann`` (:func:`fluidcraft.cases.flows.schaefer_turek_2d._neumann`: a fit on
      samples 3.5 to 6.5 cells out along the normal, anchored by
      ``dp/dn = nu d^2 u_n / dn^2`` at the wall).
    * ``p_inflow``: the mean of ``phi / dt`` over the first interior column of
      cells, half a cell inside the inflow side: the free-stream pressure
      ``p_inf`` of Henderson's base pressure coefficient. The far field of the
      cylinder at the inflow side decays with the distance ``lu``; the front
      stagnation pressure (``p_front - p_inflow`` against ``U^2 / 2``) shows
      how well this level stands for the free stream.

    The probes stay at the rest place: the rows are meaningful in the held
    phase only (the free phase records NaN).
    """
    from fluidcraft.ref.bdim import kern0
    from fluidcraft.cases.flows import schaefer_turek_2d

    grid, dt = setup["grid"], setup["dt"]
    h, n = grid.h, grid.ndim
    cx, cy = setup["centre"]
    shift = setup["shift_cells"] * h if setup.get("shift") else 0.0
    mu0 = []
    for d in range(n):
        dist = cylinder_sdf(tuple(jnp.asarray(p) for p in grid.faces(d)), (cx, cy))[0]
        mu0.append(kern0((dist + shift) / (EPS_CELLS * h)))
    cell_w = jnp.asarray(grid.cell_mask(), dtype=mu0[0].dtype)
    vol = h ** n
    band = [ops.divergence(tuple(mu0[d] if d == j else jnp.zeros_like(mu0[d]) for d in range(n)), h)
            for j in range(n)]
    rear = schaefer_turek_2d._neumann(grid, (cx + 0.5, cy), (1.0, 0.0), nu=setup["nu"])
    front = schaefer_turek_2d._neumann(grid, (cx - 0.5, cy), (-1.0, 0.0), nu=setup["nu"])
    gx, gy = grid.ghost
    ny = grid.cells[1]

    def diag(state):
        u, phi = state[0], state[1]
        p = phi / dt
        force_p = [-vol * ops.fixed_sum(cell_w * phi * band[j]) / dt for j in range(n)]
        p_inflow = ops.fixed_sum(p[gx, gy:gy + ny]) / ny
        return jnp.stack(force_p + [schaefer_turek_2d._evaluate(rear, p, u), schaefer_turek_2d._evaluate(front, p, u), p_inflow])

    return diag


def make_runner(step, chunk: int, diagnostics=None):
    """``runner(state, limit) -> (state, rows, k, diag)``: up to ``limit`` (at most ``chunk``) steps, compiled once.

    It stops before a step once the body velocity is not finite. ``rows``
    holds one row of COLUMNS per step taken (NaN after ``k``); ``diag`` one
    row of :data:`DIAG_COLUMNS` per step from ``diagnostics(state)`` of the
    state after the step (:func:`make_diagnostics`), all NaN without it.
    """
    width = len(DIAG_COLUMNS)

    def row_of(st, hist):
        ext = st[5]
        cg = ext["cg"].astype(hist.dtype)
        return jnp.concatenate([jnp.stack(st[2]), st[3], ext["force"],
                                jnp.stack([cg[0, 0], cg[1, 0], jnp.max(cg), jnp.max(ext["res"])])])

    def run_chunk(state, limit):
        hist = jnp.full((chunk, len(COLUMNS)), jnp.nan)

        def cond(carry):
            k, st = carry[0], carry[1]
            return (k < limit) & jnp.all(jnp.isfinite(st[3]))

        if diagnostics is None:
            def body_fn(carry):
                k, st, hist = carry
                st = step(st)
                row = row_of(st, hist)
                return k + 1, st, jax.lax.dynamic_update_slice(hist, row[None, :], (k, jnp.zeros_like(k)))

            k, state, hist = jax.lax.while_loop(cond, body_fn, (jnp.asarray(0, jnp.int32), state, hist))
            return state, hist, k, jnp.full((chunk, width), jnp.nan)

        def body_diag(carry):
            k, st, hist, dhist = carry
            st = step(st)
            row = row_of(st, hist)
            at = (k, jnp.zeros_like(k))
            return (k + 1, st, jax.lax.dynamic_update_slice(hist, row[None, :], at),
                    jax.lax.dynamic_update_slice(dhist, diagnostics(st)[None, :], at))

        k, state, hist, dhist = jax.lax.while_loop(
            cond, body_diag, (jnp.asarray(0, jnp.int32), state, hist, jnp.full((chunk, width), jnp.nan)))
        return state, hist, k, dhist

    return jax.jit(run_chunk)


def build(setup: dict, chunk: int = CHUNK, maxiter: int = 500):
    """``(init, {"fixed": runner, "free": runner or None}, solved)`` of a configuration.

    ``solved`` gives the number of free degrees of freedom of each phase; the
    sixth state entry has their layout (:func:`with_extra`).
    """
    grid, dt, nu = setup["grid"], setup["dt"], setup["nu"]
    bc = boundary_conditions()
    centre = setup["centre"]
    body = RigidBody(cylinder_sdf, setup["density_ratio"], (0.0, 0.0, 0.0))
    shift = None
    if setup["shift"]:
        offset = setup["shift_cells"] * grid.h
        shift = lambda t: offset                                     # noqa: E731
    free = DOF[setup["dof"]]
    k, c = setup["stiffness"], setup["damping"]
    slots = history_free(EPS_CELLS * grid.h, "c1") if setup.get("scheme", "bdim") == "hf_c1" else {}
    slots = {**slots, **convection_option.options(setup.get("convection"), grid)}

    def make(dofs, stiff, damp):
        mount = Mount((stiff, stiff), (damp, damp), centre, dofs)
        return make_coupled_step(grid, nu, dt, body, None, eps_cells=EPS_CELLS, tol=setup["tol"],
                                 maxiter=maxiter, mount=mount, bc=bc, sdf_shift=shift, **slots)

    runners = {"fixed": make_runner(make(DOF["none"], 0.0, 0.0), chunk, make_diagnostics(setup)),
               "free": make_runner(make(free, k, c), chunk) if any(free) else None}
    solved = {"fixed": 0, "free": sum(free)}
    u0 = make_fill(grid, bc)(initial_velocity(grid, centre))
    zeros = jnp.zeros(grid.shape)
    init = (u0, zeros, tuple(jnp.asarray(np.float64(v)) for v in centre), jnp.zeros(3), jnp.zeros(3))
    return init, runners, solved


def with_extra(state, grid: Grid, solved: int, steps: int, dt: float):
    """The five-entry state with the sixth entry of a phase with ``solved`` free degrees of freedom."""
    ext = initial_extra(grid, 3, solved=solved)
    ext["k"] = jnp.asarray(steps, dtype=jnp.int32)
    ext["t"] = jnp.asarray(steps * dt)
    return tuple(state[:5]) + (ext,)


def march(state, runner, steps: int, chunk: int, rows: list, log=None, label: str = "",
          dt: float = 0.0, offset: int = 0, budget: float | None = None, y0: float = 0.0, live=None,
          diag_rows: list | None = None):
    """Advance ``steps`` steps in chunks; appends the rows (and the rows of :data:`DIAG_COLUMNS` to
    ``diag_rows``). Returns ``(state, taken, seconds, finite)``.

    Stops early when the body velocity is not finite, or after a chunk once
    ``budget`` seconds are spent.
    """
    taken, seconds = 0, 0.0
    while taken < steps:
        limit = min(chunk, steps - taken)
        start = time.perf_counter()
        state, hist, k, dhist = runner(state, limit)
        k = int(k)
        jax.block_until_ready(state)
        seconds += time.perf_counter() - start
        rows.append(np.asarray(hist[:k]))
        if diag_rows is not None:
            diag_rows.append(np.asarray(dhist[:k]))
        taken += k
        if live is not None:
            live(state, offset + taken, taken >= steps, rows[-1])
        if k < limit:
            return state, taken, seconds, False
        if log is not None and (taken // chunk) % 25 == 0:
            last = rows[-1][-1]
            log(f"  {label} step {offset + taken} t={(offset + taken) * dt:.2f} y={last[1] - y0:+.4f} "
                f"cd={2.0 * last[5]:.4f} cl={2.0 * last[6]:+.4f} cg={int(last[10])} ({seconds:.0f} s)")
        if budget is not None and seconds >= budget:
            break
    return state, taken, seconds, True


def save_state(path: Path, state, history, steps_fixed: int, steps_free: int,
               planned_fixed: int, diagnostics=None) -> None:
    """The state (float64, exact), the history (and the rows of :data:`DIAG_COLUMNS`) and the step counts of a
    run, for a later job."""
    u, phi, xc, q, q_prev = state[:5]
    tmp = Path(str(path) + ".tmp.npz")
    extra = {} if diagnostics is None else {"diagnostics": diagnostics}
    np.savez(tmp, u0=np.asarray(u[0]), u1=np.asarray(u[1]), phi=np.asarray(phi),
             xc=np.asarray([float(c) for c in xc]), q=np.asarray(q), q_prev=np.asarray(q_prev),
             history=history, steps_fixed=steps_fixed, steps_free=steps_free,
             planned_fixed=planned_fixed, **extra)
    tmp.replace(path)


def _saved_diagnostics(path: Path, rows: int) -> np.ndarray:
    """The rows of :data:`DIAG_COLUMNS` a saved state holds (NaN for a state saved before they were recorded)."""
    with np.load(path, allow_pickle=False) as z:
        if "diagnostics" in z.files and z["diagnostics"].shape == (rows, len(DIAG_COLUMNS)):
            return np.asarray(z["diagnostics"])
    return np.full((rows, len(DIAG_COLUMNS)), np.nan)


def load_state(path: Path):
    z = np.load(path, allow_pickle=False)
    state = ((jnp.asarray(z["u0"]), jnp.asarray(z["u1"])), jnp.asarray(z["phi"]),
             tuple(jnp.asarray(c) for c in z["xc"]), jnp.asarray(z["q"]), jnp.asarray(z["q_prev"]))
    return (state, np.asarray(z["history"]), int(z["steps_fixed"]), int(z["steps_free"]),
            int(z["planned_fixed"]))


def simulate(setup: dict, t_fixed: float = T_FIXED, t_free: float | None = None, chunk: int = CHUNK,
             log=None, state_file: Path | None = None, budget: float | None = None,
             snapshot: bool = True, name: str = "b18", built=None) -> dict:
    """Run the two phases of a configuration; returns the history, timings and final hashes.

    With ``state_file`` the run resumes from that file if it exists and saves
    its final state there, so a later call with a longer ``t_free`` continues
    it (the held time of a resumed run stays the one it was started with). ``built``
    replaces :func:`build`'s result (a repeat with the same compiled runners).
    """
    grid, dt = setup["grid"], setup["dt"]
    t_free = T_FREE[setup["case"]] if t_free is None else t_free
    n_fixed = int(math.ceil(t_fixed / dt - 1e-9))
    n_free = int(math.ceil(t_free / dt - 1e-9)) if setup["dof"] != "none" else 0
    start = time.perf_counter()
    init, runners, solved = build(setup, chunk) if built is None else built
    resumed = state_file is not None and Path(state_file).exists()
    t_begin = 0.0
    from fluidcraft import restart

    init_from = restart.init_path()
    if resumed:
        state, old, done_fixed, done_free, n_fixed = load_state(Path(state_file))
        rows = [old]
        diag_rows = [_saved_diagnostics(Path(state_file), old.shape[0])]
    elif init_from is not None:
        state, t_begin = start_state(setup, init_from)
        rows, done_fixed, done_free = [], 0, 0
        diag_rows = []
    else:
        state, rows, done_fixed, done_free = init, [], 0, 0
        diag_rows = []
    seconds = {"fixed": 0.0, "free": 0.0}
    compile_seconds = {}
    finite = True
    saver = restart.Saver.from_env()
    live = _watch(setup, name, n_fixed + n_free, dt, t_begin, saver)
    for phase, total, done in (("fixed", n_fixed, done_fixed), ("free", n_free, done_free)):
        if total - done <= 0 or runners[phase] is None or not finite:
            continue
        offset = done if phase == "fixed" else n_fixed + done
        state = with_extra(state, grid, solved[phase], offset, dt)
        t0 = time.perf_counter()
        jax.block_until_ready(runners[phase](state, 0))            # compile (zero steps)
        compile_seconds[phase] = time.perf_counter() - t0
        state, taken, spent, finite = march(state, runners[phase], total - done, chunk, rows, log,
                                            phase, dt, offset, budget, setup["centre"][1],
                                            live=live if live is None or phase != "fixed" or n_free == 0
                                            else (lambda st, k, end, r=None: live(st, k, False, r)),
                                            diag_rows=diag_rows)
        seconds[phase] = spent
        if phase == "fixed":
            done_fixed = done + taken
            if done_fixed < n_fixed:
                break                                  # out of budget (or not finite) while held
        else:
            done_free = done + taken
    if live is not None:
        live.close()
    saved_to = save_error = None
    if saver is not None:
        if finite and all(bool(jnp.all(jnp.isfinite(c))) for c in state[0]):
            saver.save(_state_arrays(state, grid), _state_meta(setup), t_begin + (done_fixed + done_free) * dt)
            save_error, saved_to = saver.close(), str(saver.path)
        else:                                          # a diverged run leaves no state to start from
            saver.close()
            save_error = "not saved: the run is not finite"
            try:
                Path(saver.path).unlink()              # nor a checkpoint of it
            except OSError:
                pass
    history = np.concatenate(rows) if rows else np.zeros((0, len(COLUMNS)))
    diagnostics = np.concatenate(diag_rows) if diag_rows else np.zeros((0, len(DIAG_COLUMNS)))
    if diagnostics.shape != (history.shape[0], len(DIAG_COLUMNS)):     # a march that records no diagnostics
        diagnostics = np.full((history.shape[0], len(DIAG_COLUMNS)), np.nan)
    complete = finite and done_fixed == n_fixed and done_free == n_free
    if state_file is not None and finite:
        save_state(Path(state_file), state, history, done_fixed, done_free, n_fixed, diagnostics)
    if snapshot and field_snapshots.enabled():
        u, phi, xc = state[0], state[1], state[2]
        points = tuple(jnp.asarray(p) for p in grid.centres())
        field_snapshots.save("B18", name, grid, u, p=phi, sdf=np.asarray(cylinder_sdf(points, xc)[0]),
                    time=(done_fixed + done_free) * dt, configuration=setup["case"],
                    d_over_h=setup["d_cells"], y=f"{float(xc[1]) - setup['centre'][1]:+.4f}")
    u = state[0]
    return {"setup": setup, "history": history, "steps_fixed": done_fixed, "steps_free": done_free,
            "planned": {"fixed": n_fixed, "free": n_free}, "complete": bool(complete),
            "finite": bool(finite), "resumed": bool(resumed), "seconds": seconds,
            "compile_seconds": compile_seconds, "wall_seconds": time.perf_counter() - start,
            "net_outflux": float(net_outflux(u, grid)),
            "max_div_interior": _max_divergence(u, grid, state[2]),
            "state_sha256": state_hash(state),
            "history_sha256": hashlib.sha256(np.ascontiguousarray(history).tobytes()).hexdigest(),
            "diagnostics": diagnostics,
            **({"t_start": t_begin} if t_begin else {}), **({"init_from": str(init_from)} if init_from and not resumed else {}),
            **({"saved_to": saved_to} if saved_to else {}), **({"save_error": save_error} if save_error else {})}


def _watch(setup: dict, name: str, total: int, dt: float, t0: float = 0.0, saver=None):
    """What a run reports as it goes, after each chunk: the live frames (:mod:`fluidcraft.frames`; the vorticity,
    the cylinder drawn from its distance), the force history beside them, and the checkpoints of
    ``FLUIDCRAFT_STATE_EVERY`` (:mod:`fluidcraft.restart`). ``None`` when none of them is on."""
    from fluidcraft import frames as _frames

    fr = None
    grid = setup["grid"]
    if _frames.enabled() and total > 0:
        fr = _frames.Frames.from_env("vorticity", f"cylinder {setup['case']}, D/h {setup['d_cells']:g}: vorticity",
                                     "diverging", vrange=(-3.0, 3.0), sub=name)
    if fr is None and saver is None:
        return None
    box, extent = _frames.interior_corners(grid), _frames.box_extent(grid)
    points = tuple(jnp.asarray(p) for p in grid.centres())
    thin = max(1, int(round(_frames.history_dt() / dt)))   # every row of a chunk, thinned to FLUIDCRAFT_HISTORY_DT
    if fr is not None:
        fr.history_dt, fr.duration = thin * dt, total * dt

    class Watch:
        body, at = None, None

        def __call__(self, state, k, last, rows=None):
            if fr is not None and rows is not None and len(rows):
                first = k - len(rows) + 1                  # the step number of the chunk's first row
                for i in range(len(rows)):
                    if (first + i) % thin == 0:          # the force of a step at its middle, as analyse
                        fr.record(t0 + (first + i - 0.5) * dt, C_D=2.0 * float(rows[i][5]),
                                  C_L=2.0 * float(rows[i][6]))
            if saver is not None and saver.due(k * dt) and not last:
                saver.save(_state_arrays(state, grid), _state_meta(setup), t0 + k * dt)
            if fr is None or not fr.due(k / total, last=last, t=t0 + k * dt):
                return
            u, xc = state[0], state[2]
            mask = (np.asarray(cylinder_sdf(points, xc)[0])[1:, 1:] < 0.0)[box]
            c = (float(xc[0]), float(xc[1]))
            body = self.body if self.body is not None and self.at == c else None
            if body is None:                           # a new callable only when the cylinder has moved
                self.at, self.body = c, (lambda x, y: np.hypot(x - c[0], y - c[1]) - 0.5)
                body = self.body
            fr.add(_frames.vorticity_2d(np.asarray(u[0]), np.asarray(u[1]), grid.h)[box], mask, extent,
                   t=t0 + k * dt, step=k, frac=k / total, sdf=body)

        def close(self):
            if fr is not None:
                fr.close()

    return Watch()


def _state_arrays(state, grid: Grid) -> dict:
    """Host copies of a state for :mod:`fluidcraft.restart`: the velocity, the potential, the cylinder's place."""
    from fluidcraft import restart

    u, phi, xc = state[0], state[1], state[2]
    return dict({"u0": np.asarray(u[0]), "u1": np.asarray(u[1]), "p": np.asarray(phi),
                 "xc": np.asarray([float(c) for c in xc])}, **restart.grid_arrays(grid))


def _state_meta(setup: dict) -> dict:
    return {"case": "B18", "box": _restart_box(setup), "body": {"cylinder": 1.0},
            "cells_per_length": setup["d_cells"], "re": setup["re"], "configuration": setup["case"]}


def _restart_box(setup: dict) -> dict:
    return {"lu": setup["lu"], "ld": setup["ld"], "height": setup["height"]}


def start_state(setup: dict, path) -> tuple:
    """``(state, t0)``: the five-entry start state of ``setup`` from a saved state of another grid of the same
    box (:mod:`fluidcraft.restart`): the velocity interpolated, then projected once with the cylinder at its
    saved place, so the start is divergence-free; the cylinder at rest."""
    from fluidcraft import restart
    from fluidcraft.ref.bdim import measure

    saved, meta = restart.load(path)
    restart.check_same_case(meta, "B18", _restart_box(setup), {"cylinder": 1.0},
                            {"re": setup["re"], "configuration": setup["case"]})
    grid = setup["grid"]
    xc = tuple(float(c) for c in saved["xc"]) if "xc" in saved else tuple(setup["centre"])
    bc = boundary_conditions()
    u = restart.velocity_onto(saved, grid)
    imm = measure(grid, lambda pts: cylinder_sdf(pts, xc), lambda pts: tuple(jnp.zeros_like(pts[0])
                                                                            for _ in pts), EPS_CELLS)
    u = restart.project_start(u, grid, bc, imm, tol=setup["tol"])
    state = (u, jnp.zeros(grid.shape), tuple(jnp.asarray(np.float64(v)) for v in xc), jnp.zeros(3), jnp.zeros(3))
    return state, restart.init_time(float(saved.get("t", 0.0)))


def _max_divergence(u, grid: Grid, xc) -> float:
    """Largest |div u| h / U over the interior cells more than two cells outside the cylinder."""
    points = tuple(jnp.asarray(p) for p in grid.centres())
    fluid = np.asarray(cylinder_sdf(points, xc)[0]) > 2.0 * grid.h
    div = np.asarray(ops.divergence(u, grid.h))
    return float(np.max(np.abs(div[fluid & grid.cell_mask()])) * grid.h)


# --------------------------------------------------------------------------- analysis

def upward_crossings(t, y):
    """Times of the upward zero crossings of ``y``, linearly interpolated."""
    s = np.nonzero((y[:-1] < 0.0) & (y[1:] >= 0.0))[0]
    return t[s] - y[s] * (t[s + 1] - t[s]) / (y[s + 1] - y[s])


def _parabola_peak(y, k):
    """The extremum of the parabola through ``y[k - 1 : k + 2]`` (``y[k]`` if at an end)."""
    if k <= 0 or k >= len(y) - 1:
        return float(y[k])
    a, b, c = y[k - 1], y[k], y[k + 1]
    den = a - 2.0 * b + c
    if den == 0.0:
        return float(b)
    return float(b - 0.125 * (c - a) ** 2 / den)


def cycle_table(t, y):
    """Complete cycles of ``y`` between upward crossings of its middle value.

    A linear trend is removed first (the mean position of a cylinder without
    a spring drifts, and a drifting mean would bias the crossings). The trend
    is fitted together with the fundamental, ``a + b t + c sin(w t) + d cos(w
    t)`` by least squares, because a line fitted alone picks up a slope from
    the oscillation; ``w`` comes from the crossings and the fit is repeated.
    Returns ``(ups, rows)``; each row has the period and the maximum and
    minimum of the detrended cycle (parabolic through the three samples at
    the peak).
    """
    raw = y
    y = raw - 0.5 * (float(np.max(raw)) + float(np.min(raw)))
    ups = upward_crossings(t, y)
    for _ in range(3):
        if ups.size < 3:
            break
        w = 2.0 * math.pi * (ups.size - 1) / (ups[-1] - ups[0])
        basis = np.stack([np.ones_like(t), t - t[0], np.sin(w * t), np.cos(w * t)], axis=1)
        coef = np.linalg.lstsq(basis, raw, rcond=None)[0]
        y = raw - (coef[0] + coef[1] * (t - t[0]))
        ups = upward_crossings(t, y)
    rows = []
    for a, b in zip(ups[:-1], ups[1:]):
        idx = np.nonzero((t >= a) & (t < b))[0]
        if idx.size < 4:
            continue
        seg = y[idx]
        hi = _parabola_peak(y, int(idx[int(np.argmax(seg))]))
        lo = _parabola_peak(y, int(idx[int(np.argmin(seg))]))
        rows.append({"start": float(a), "period": float(b - a), "max": hi, "min": lo})
    return ups, rows


def _trapezoid(y, x):
    """Trapezoidal quadrature of the samples ``y`` at ``x``."""
    return np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))


def fundamental(t, y, ups):
    """Complex amplitude of ``y`` at the frequency of the cycles ``ups`` (first to last crossing).

    ``y ~ mean + Re(A exp(i omega (t - ups[0])))`` over a whole number of cycles
    (trapezoidal quadrature on the samples inside, whose ends are cut at the
    sample level: accurate to a fraction of a sample of the period).
    """
    sel = (t >= ups[0]) & (t <= ups[-1])
    ts, ys = t[sel], y[sel]
    omega = 2.0 * math.pi * (len(ups) - 1) / (ups[-1] - ups[0])
    span = ts[-1] - ts[0]
    mean = _trapezoid(ys, ts) / span
    return 2.0 * _trapezoid((ys - mean) * np.exp(-1j * omega * (ts - ups[0])), ts) / span


def periodic_statistics(t, y, ups) -> dict:
    """Mean, rms about the mean, extremes and amplitude of ``y`` over the whole cycles of ``ups``."""
    sel = (t >= ups[0]) & (t <= ups[-1])
    ts, ys = t[sel], y[sel]
    span = ts[-1] - ts[0]
    mean = float(_trapezoid(ys, ts) / span)
    rms = float(math.sqrt(_trapezoid((ys - mean) ** 2, ts) / span))
    k_hi, k_lo = int(np.argmax(ys)), int(np.argmin(ys))
    hi, lo = _parabola_peak(ys, k_hi), _parabola_peak(ys, k_lo)
    return {"mean": mean, "rms": rms, "max": hi, "min": lo, "amplitude": 0.5 * (hi - lo)}


def analyse_window(t_force, cd, cl, t_state=None, x=None, y=None, vy=None, dt: float = 0.0,
                   window: float = WINDOW, f_n: float | None = None) -> dict:
    """Statistics of the last ``window`` of a phase.

    The cycles are those of the transverse displacement when the cylinder
    moves (else of the lift). Returned amplitudes: ``y_max`` is P&M's (the
    largest displacement from the anchor), ``a`` is SLR's (half the peak to
    peak, mean over the cycles; the mean position may drift when k* = 0).
    ``cl_wake`` follows SLR eq. (8): c_yw = c_y + (pi / 2) y'', with the
    acceleration from the velocities at the two ends of each step.
    """
    out = {"window": window}
    moving = y is not None and float(np.ptp(y)) > 1e-9
    lead_t, lead = (t_state, y) if moving else (t_force, cl)
    sel = lead_t >= lead_t[-1] - window
    ups, rows = cycle_table(lead_t[sel], lead[sel])
    out["cycles"] = len(rows)
    if len(rows) < 3:
        out["periodic"] = False
        return out
    periods = np.asarray([r["period"] for r in rows])
    freq = 1.0 / float(np.mean(periods))
    amps = np.asarray([0.5 * (r["max"] - r["min"]) for r in rows])
    half = len(rows) // 2
    out.update({
        "periodic": True, "frequency": freq, "st": freq,
        "period_spread": float(np.ptp(periods) / np.mean(periods)),
        "cycle_amplitude_mean": float(np.mean(amps)), "cycle_amplitude_min": float(np.min(amps)),
        "cycle_amplitude_max": float(np.max(amps)),
        "cycle_amplitude_spread": float(np.ptp(amps) / np.mean(amps)),
        "cycle_amplitude_trend": float(np.mean(amps[half:]) / np.mean(amps[:half]) - 1.0),
    })
    if f_n is not None:
        out["f_over_f_n"] = freq / f_n
    d_stat = periodic_statistics(t_force, cd, ups)
    l_stat = periodic_statistics(t_force, cl, ups)
    out.update({"cd_mean": d_stat["mean"], "cd_rms": d_stat["rms"], "cd_max": d_stat["max"],
                "cd_amplitude": d_stat["amplitude"],
                "cl_mean": l_stat["mean"], "cl_rms": l_stat["rms"], "cl_max": l_stat["max"],
                "cl_min": l_stat["min"], "cl_amplitude": l_stat["amplitude"]})
    if not moving:
        return out
    y_stat = periodic_statistics(t_state, y, ups)
    x_stat = periodic_statistics(t_state, x, ups)
    out.update({"a": float(np.mean(amps)), "y_max": max(abs(y_stat["max"]), abs(y_stat["min"])),
                "y_mean": y_stat["mean"], "y_rms": y_stat["rms"], "y_top": y_stat["max"],
                "y_bottom": y_stat["min"], "x_mean": x_stat["mean"], "x_rms": x_stat["rms"],
                "x_amplitude": x_stat["amplitude"]})
    # lift against displacement at the fundamental: c_y ~ |C| sin(omega t + phi) for y ~ A sin(omega t)
    y_c, l_c = fundamental(t_state, y, ups), fundamental(t_force, cl, ups)
    out["cl_fundamental"] = float(abs(l_c))
    out["y_fundamental"] = float(abs(y_c))
    out["phase_cl_y_deg"] = float(np.degrees(np.angle(l_c / y_c))) if abs(y_c) > 0.0 else None
    if vy is not None and dt > 0.0:
        accel = np.diff(vy) / dt                       # at the middle of the steps 2..n
        wake = cl[1:] + 0.5 * math.pi * accel
        w_stat = periodic_statistics(t_force[1:], wake, ups)
        w_c = fundamental(t_force[1:], wake, ups)
        out.update({"cl_wake_amplitude": w_stat["amplitude"], "cl_wake_fundamental": float(abs(w_c)),
                    "phase_cl_wake_y_deg": float(np.degrees(np.angle(w_c / y_c)))})
    return out


def _number(v: float):
    """A float for the report, ``None`` when it is not finite (JSON has no NaN)."""
    v = float(v)
    return v if math.isfinite(v) else None


def window_means(t_force, cd, cl, diag, window: float = WINDOW, periodic: bool | None = None) -> dict:
    """Time means over the last ``window`` of a held phase, whether or not the wake sheds.

    ``diag`` has the rows of :data:`DIAG_COLUMNS` (:func:`make_diagnostics`).
    The wake is ``"periodic"`` when the lift has at least three cycles in the
    window (:func:`analyse_window`; ``periodic`` passes its verdict), and the
    means are then taken over its whole cycles, the cycles of
    :func:`analyse_window` (``cd_mean`` is its ``cd_mean`` to the bit).
    Otherwise the means are over the whole window, and the wake is
    ``"steady"`` when C_D and C_L vary less than :data:`STEADY_TOL` there, else
    ``"unsettled"``; the ranges and the drift of C_D (the second half's mean
    less the first half's) are reported to judge it.

    Coefficients with U = 1, D = 1, rho_f = 1: ``C_D = 2 F_x``; the pressure
    drag ``cd_pressure = 2 F_x,pressure``; the viscous (skin-friction) drag
    ``cd_viscous = cd_mean - cd_pressure_mean``, so the two parts add up to
    the total; the base pressure ``cpb = (p_rear - p_inflow) / (U^2 / 2)``
    (Henderson's C_pb, ``p_inflow`` standing for p_inf) and its front
    counterpart ``cp_front`` (about 1 at a stagnation point when ``p_inflow``
    is the free-stream pressure; viscous effects raise it at low Re).
    """
    t_force, cd, cl = np.asarray(t_force), np.asarray(cd), np.asarray(cl)
    diag = np.asarray(diag)
    if t_force.size < 2:
        return {}
    sel = t_force >= t_force[-1] - window
    ts = t_force[sel]
    if periodic is None:
        periodic = analyse_window(t_force, cd, cl, window=window).get("periodic", False)
    col = {c: diag[:, k] for k, c in enumerate(DIAG_COLUMNS)}
    series = {"cd": cd, "cl": cl, "cd_pressure": 2.0 * col["fx_pressure"],
              "cl_pressure": 2.0 * col["fy_pressure"], "cpb": 2.0 * (col["p_rear"] - col["p_inflow"]),
              "cp_front": 2.0 * (col["p_front"] - col["p_inflow"])}
    out = {}
    ups = None
    if periodic:
        ups, _ = cycle_table(ts, cl[sel])
        if ups.size < 2:
            periodic, ups = False, None
    if periodic:
        means = {k: periodic_statistics(t_force, v, ups)["mean"] for k, v in series.items()}
        out.update(wake="periodic", averaged_over="whole cycles", t_from=float(ups[0]), t_to=float(ups[-1]),
                   cycles=int(ups.size - 1))
    else:
        if ts.size < 2:
            return {}
        span = ts[-1] - ts[0]
        means = {k: float(_trapezoid(v[sel], ts) / span) for k, v in series.items()}
        cd_range, cl_range = float(np.ptp(cd[sel])), float(np.ptp(cl[sel]))
        half = ts.size // 2
        drift = float(np.mean(cd[sel][half:]) - np.mean(cd[sel][:half])) if half > 0 else 0.0
        steady = cd_range < STEADY_TOL and cl_range < STEADY_TOL
        out.update(wake="steady" if steady else "unsettled", averaged_over="window", t_from=float(ts[0]),
                   t_to=float(ts[-1]), cd_range=cd_range, cl_range=cl_range, cd_drift=drift,
                   steady_tol=STEADY_TOL)
    cd_mean, cdp = means["cd"], means["cd_pressure"]
    out.update(cd_mean=_number(cd_mean), cl_mean=_number(means["cl"]), cd_pressure_mean=_number(cdp),
               cd_viscous_mean=_number(cd_mean - cdp), cl_pressure_mean=_number(means["cl_pressure"]),
               pressure_share=_number(cdp / cd_mean) if cd_mean else None,
               cpb_mean=_number(means["cpb"]), cp_front_mean=_number(means["cp_front"]))
    return out


def analyse(setup: dict, sim: dict, window: float = WINDOW) -> dict:
    """The fixed-phase and free-phase statistics of a run."""
    hist, dt = np.asarray(sim["history"]), setup["dt"]
    n1, n2 = sim["steps_fixed"], sim["steps_free"]
    col = {c: hist[:, k] for k, c in enumerate(COLUMNS)}
    steps = np.arange(1, hist.shape[0] + 1)
    t_state, t_force = dt * steps, dt * (steps - 0.5)
    cd, cl = 2.0 * col["fx"], 2.0 * col["fy"]
    cx, cy = setup["centre"]
    out = {}
    if n1 > 0:
        a = slice(0, n1)
        out["fixed"] = analyse_window(t_force[a], cd[a], cl[a], window=min(window, 0.5 * n1 * dt))
        out["fixed"]["t_end"] = float(n1 * dt)
        diag = sim.get("diagnostics")
        if diag is not None and np.shape(diag) == (hist.shape[0], len(DIAG_COLUMNS)):
            out["fixed"]["means"] = window_means(t_force[a], cd[a], cl[a], np.asarray(diag)[a],
                                                 min(window, 0.5 * n1 * dt), out["fixed"]["periodic"])
    if n2 > 0:
        b = slice(n1, n1 + n2)
        out["free"] = analyse_window(t_force[b], cd[b], cl[b], t_state[b], col["x"][b] - cx,
                                     col["y"][b] - cy, col["vy"][b], dt,
                                     min(window, 0.5 * n2 * dt), setup.get("f_n"))
        out["free"]["t_end"] = float((n1 + n2) * dt)
        out["free"]["cl_abs_max_all"] = float(np.max(np.abs(cl[b])))
        # the balance the Schur system solves, checked from the history: s M a = F_fluid + F_mount
        # with the exact area for M (the step uses the discrete one, which differs by O(h^2))
        if setup["dof"] in ("y", "xy") and n2 > 2:
            y, vy = col["y"][b] - cy, col["vy"][b]
            accel = np.diff(vy) / dt
            y_mid, v_mid = 0.5 * (y[1:] + y[:-1]), 0.5 * (vy[1:] + vy[:-1])
            residual = (setup["density_ratio"] * 0.25 * math.pi * accel - col["fy"][b][1:]
                        + setup["stiffness"] * y_mid + setup["damping"] * v_mid)
            out["free"]["balance_residual_max"] = float(np.max(np.abs(residual)))
            out["free"]["balance_force_scale"] = float(np.max(np.abs(col["fy"][b])))
    cg = col["cg_max"]
    out["cg"] = {"max": int(np.max(cg)) if cg.size else 0, "mean_max_per_step": float(np.mean(cg)) if cg.size else 0.0,
                 "pressure_mean": float(np.mean(0.5 * (col["cg_first"] + col["cg_second"]))) if cg.size else 0.0,
                 "residual_max": float(np.max(col["res_max"])) if cg.size else 0.0}
    return out


def _deviation(value: float, reference: float) -> dict:
    return {"reference": reference, "difference": value - reference,
            "relative": (value - reference) / reference if reference != 0.0 else None}


def _spread(values) -> dict:
    lo, hi = min(values), max(values)
    mid = 0.5 * (lo + hi)
    return {"min": lo, "max": hi, "range": hi - lo, "relative_range": (hi - lo) / mid if mid else None}


def henderson_fit(re: float, branch: str) -> dict:
    """Henderson 1995's fits (Table I, eqs. 3-4) at ``re`` on ``branch`` (``"steady"`` or ``"periodic"``):
    ``cd_viscous`` (C_Df), ``cd_pressure`` (C_Dp), their sum ``cd_mean`` and ``cpb`` (C_pb, negative)."""
    c = HENDERSON_1995[branch]

    def power(a):                                      # eq. (3)
        return a[0] / re ** a[1]

    def shedding(a):                                   # eq. (4)
        return a[0] - a[1] * re ** a[2] * math.exp(a[3] * re)

    form = power if branch == "steady" else shedding
    cdf, cdp, minus_cpb = power(c["cd_viscous"]), form(c["cd_pressure"]), form(c["minus_cpb"])
    return {"cd_viscous": cdf, "cd_pressure": cdp, "cd_mean": cdf + cdp, "cpb": -minus_cpb}


def re_references(re: float, fixed: dict) -> dict:
    """The held phase's means (:func:`window_means`) and St against Henderson 1995 and Braza et al. 1986.

    Henderson's branch is the run's wake (``"steady"`` or ``"periodic"``; an
    unsettled wake takes the branch its Re has, below or above Re1 = 46), the
    fit is evaluated also outside its simulated range (``inside_fit_range``
    says). Braza's values are given at Re 100, 200 and 1000 only. Deviations
    only, nothing is judged; above Re2 = 188.5 the flow these 2D references
    describe is a 2D model of a 3D flow.
    """
    m = fixed["means"]
    wake = m.get("wake")
    branch = wake if wake in ("steady", "periodic") else ("steady" if re < HENDERSON_RE1 else "periodic")
    fit = henderson_fit(re, branch)
    lo, hi = HENDERSON_RANGE[branch]
    mine = {"cd_mean": m.get("cd_mean"), "cd_pressure": m.get("cd_pressure_mean"),
            "cd_viscous": m.get("cd_viscous_mean"), "cpb": m.get("cpb_mean")}
    out = {"re": re, "wake": wake, "two_d_model_of_3d_flow": re > HENDERSON_RE2,
           "henderson_1995": {"branch": branch, "fit_range": [lo, hi], "inside_fit_range": lo <= re <= hi,
                              "values": {k: {"fluidcraft": v, **_deviation(v, fit[k])}
                                         for k, v in mine.items() if v is not None}}}
    if fixed.get("periodic"):
        mine["st"] = fixed.get("st")
    row = next((v for key, v in BRAZA_1986.items() if abs(key - re) < 1e-9), None)
    refs = (row or {}).get(branch, {})
    braza = {k: {"fluidcraft": mine[k], **_deviation(mine[k], ref)} for k, ref in refs.items()
             if mine.get(k) is not None}
    if braza:
        out["braza_1986"] = {"branch": branch, "values": braza}
    return out


def compare(setup: dict, analysis: dict) -> dict:
    """fluidcraft's deviation from every source and the spread among the sources; nothing is judged.

    The fixed phase is compared with SLR's table 1 (five computations; their
    domains differ from this one). The free phase is compared with P&M's
    tables 1-3 (``pm``, ``pm_y``) or with the row of SLR's table 2 that has
    the case's ``(k*, m*)``.
    """
    out = {}
    fixed = analysis.get("fixed", {})
    if fixed.get("periodic"):
        rows = {}
        for ref, name in enumerate(("st", "cd_mean", "cl_amplitude")):
            rows[name] = {"fluidcraft": fixed[name],
                          "sources": {src: _deviation(fixed[name], v[ref]) for src, v in FIXED_SOURCES.items()},
                          "spread_of_sources": _spread([v[ref] for v in FIXED_SOURCES.values()])}
        rows["cl_rms"] = {"fluidcraft": fixed["cl_rms"],
                          "note": "SLR table 1 does not say whether C_L is the amplitude or the rms"}
        out["fixed"] = rows
    if fixed.get("means"):
        out["re_references"] = re_references(setup["re"], fixed)
    free = analysis.get("free", {})
    if not free.get("periodic") or "a" not in free:
        return out
    case = setup["case"]
    if case in ("pm", "pm_y"):
        mine = {"st": free["st"], "y_max": free["y_max"], "x_rms": free["x_rms"],
                "x_mean": free["x_mean"], "cl_max": free["cl_max"], "cd_rms": free["cd_rms"],
                "cd_mean": free["cd_mean"]}
        rows = {}
        for k, name in enumerate(PM_COLUMNS):
            if case == "pm_y" and name in ("x_rms", "x_mean"):
                continue
            rows[name] = {"fluidcraft": mine[name],
                          "sources": {src: _deviation(mine[name], v[k]) for src, v in PM_SOURCES.items()},
                          "spread_of_sources": _spread([v[k] for v in PM_SOURCES.values()])}
        out["pm"] = rows
        if case == "pm":
            # static balance of the streamwise spring, X_mean = 2 C_D / (pi m* (2 pi F_N)^2)
            implied = 0.5 * free["cd_mean"] / setup["stiffness"]
            out["pm_mean_balance"] = {"x_mean": free["x_mean"], "cd_mean_over_2k": implied,
                                      "difference": free["x_mean"] - implied}
    else:
        key = (round(setup.get("k_star", 0.0), 4), round(setup.get("m_slr", 0.0), 4))
        ref = SLR_TABLE2.get(key)
        if ref is not None:
            mine = {"a": free["a"], "frequency": free["frequency"], "cl": free["cl_amplitude"],
                    "cl_wake": free.get("cl_wake_amplitude"), "cd_mean": free["cd_mean"]}
            names = ("a", "frequency", "cl", "cl_wake", "cd_mean")
            rows = {}
            for k, name in enumerate(names):
                if mine[name] is None:
                    continue
                target = abs(ref[k]) if name in ("cl", "cl_wake") else ref[k]
                rows[name] = {"fluidcraft": mine[name], "slr": _deviation(mine[name], target)}
            out["slr"] = {"row": {"k_star": key[0], "m_star": key[1]}, "values": rows}
        if case == "zero":
            partner = SLR_TABLE2[(4.74, 5.0)]
            sources = {"SLR m* = 0, k* = 0 (computation, unbounded)": SLR_TABLE2[(0.0, 0.0)][0],
                       "SLR m* = 5, k* = 4.74 (computation, k*_eff = -0.06)": partner[0],
                       "Anagnostopoulos & Bearman 1992 (experiment, Re = 115, via SLR)": AB_EXPERIMENT["a"]}
            out["zero_amplitude"] = {"fluidcraft": free["a"],
                                     "sources": {s: _deviation(free["a"], v) for s, v in sources.items()},
                                     "spread_of_sources": _spread(list(sources.values()))}
    return out


# --------------------------------------------------------------------------- reports

DEFAULTS = {"lu": LU, "ld": LD, "height": HEIGHT, "cfl": CFL, "re": RE, "tol": TOL}


def run_name(case: str, d_cells: float, options: dict) -> str:
    name = f"b18_{case}_d{d_cells:g}"
    tags = (("height", "H"), ("lu", "lu"), ("ld", "ld"), ("cfl", "cfl"), ("sigma", "s"), ("re", "re"),
            ("tol", "tol"),
            ("mass", "m"), ("fn", "fn"), ("mslr", "ms"), ("kstar", "k"), ("bstar", "b"), ("dof", ""))
    for key, tag in tags:
        if key in options and options[key] is not None and options[key] != DEFAULTS.get(key):
            value = options[key]
            name += f"_{tag}{value:g}" if not isinstance(value, str) else f"_{value}"
    if options.get("shift"):
        name += "_shift"
    if options.get("scheme", "bdim") != "bdim":
        name += f"_{options['scheme']}"
    if options.get("coarse", COARSEST_SIDE) != COARSEST_SIDE:
        name += f"_c{int(options['coarse'])}"
    return name + convection_option.suffix(options.get("conv"))


def report(sim: dict, name: str, window: float = WINDOW) -> dict:
    setup = sim["setup"]
    keep = {k: (list(v) if isinstance(v, tuple) else v) for k, v in setup.items() if k != "grid"}
    keep["stored_cells"] = int(np.prod(setup["shape"]))
    analysis = analyse(setup, sim, window)
    steps = {"fixed": sim["steps_fixed"], "free": sim["steps_free"]}
    timing = {"seconds": sim["seconds"], "compile_seconds": sim["compile_seconds"],
              "wall_seconds": sim["wall_seconds"],
              "ms_per_step": {p: (1e3 * sim["seconds"][p] / steps[p] if steps[p] and sim["seconds"][p] else None)
                              for p in steps}}
    return {"case": "B18", "impl": "ref", "name": name, "convection_default": convection_option.name(),
            "setup": keep, "steps": steps,
            "planned": sim["planned"], "complete": sim["complete"], "finite": sim["finite"],
            "resumed": sim["resumed"], "analysis": analysis, "compare": compare(setup, analysis),
            "timing": timing, "net_outflux": sim["net_outflux"],
            "max_div_interior": sim["max_div_interior"], "state_sha256": sim["state_sha256"],
            "history_sha256": sim["history_sha256"]}


def environment() -> dict:
    return {"jax": jax.__version__, "backend": jax.default_backend(),
            "devices": [str(d) for d in jax.devices()], "python": platform.python_version(),
            "host": platform.node(), "x64": jnp.zeros(()).dtype.name == "float64"}


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """``fluidcraft score cylinder_re100_2d.run``: a short smoke run of the zero-mass case, twice (bit for bit).

    D/h = 8 in a small domain, the cylinder held for 2 D/U and free for 2 D/U
    (quick: D/h = 4, 1 and 1). The checks say only that the run is finite,
    that the massless cylinder moves, that its transverse force vanishes and
    that the repeat gives the same bits; the benchmark itself is run on the GPU.

    The knobs (:data:`KNOBS`) set the staged runs (``fluidcraft look`` and ``fluidcraft refine``), not this
    smoke run in its own small box: a spec with other values than the defaults is refused here.
    """
    if spec:
        from fluidcraft.harness import knobs as knobs_mod

        changed = [k.name for k in KNOBS["run"] if k.name in spec
                   and knobs_mod._plain(spec[k.name]) != knobs_mod._plain(k.default_for(quick))]
        if changed:
            raise ValueError(f"B18's certificate is the smoke run in its own box; the knobs {', '.join(changed)} "
                             "set the first look and the refinement (fluidcraft look / refine), not this run")
    d_cells, t = (4, 1.0) if quick else (8, 2.0)
    setup = configure("zero", d_cells, lu=4.0, ld=8.0, height=8.0)
    built = build(setup, 50)
    sims = [simulate(setup, t_fixed=t, t_free=t, chunk=50, snapshot=False, built=built)
            for _ in range(2)]
    sim = sims[0]
    rep = report(sim, f"b18_zero_d{d_cells}_smoke", window=t)
    hist = sim["history"]
    free = hist[sim["steps_fixed"]:]
    checks = {"finite": sim["finite"] and bool(np.all(np.isfinite(hist))),
              "massless_cylinder_moves": bool(np.max(np.abs(free[:, 3])) > 1e-4),
              "transverse_force_vanishes": bool(np.max(np.abs(free[:, 6])) < 1e-8),
              "repeat_bitwise": sims[0]["history_sha256"] == sims[1]["history_sha256"]
              and sims[0]["state_sha256"] == sims[1]["state_sha256"]}
    rep.update(quick=quick, checks=checks, passed=all(checks.values()))
    return rep


CASES = {"run": run}

# --------------------------------------------------------------------------- the staged flow: first look, refinement
#
# The fixed cylinder (P&M's initial condition) on the coarsest grid until the shedding has formed (the first look),
# then a finer grid started from that state for a few periods (``fluidcraft refine``): the user reads the numbers of
# each stage and picks the next. Saving and starting from a state go through FLUIDCRAFT_STATE_OUT and
# FLUIDCRAFT_INIT_FROM (fluidcraft.restart).

from fluidcraft.harness.knobs import Knob  # noqa: E402

LOOK_D = 8                    # cells per diameter of the first look
LOOK_T = 60.0                 # D / U: the wake sheds regularly well before this at Re = 100
LADDER = (16, 24, 32)         # the finer grids offered after the first look
PERIOD_HINT = 6.0             # D / U: about 1 / St at Re = 100, until a run has measured its own period

KNOBS = {"run": [
    Knob("re", "float", default=RE, recorded=(RE,), limits=(10.0, 1000.0), regime=lambda v: {"Re": v},
         doc="Reynolds number U D / nu (steady wake below about 46, laminar 2D shedding above; above about 190 "
             "the real flow is 3D (Henderson 1997), so the run is a 2D model of a 3D flow, comparable with 2D "
             "references only)"),
    Knob("lu", "float", default=LU, recorded=(LU,), limits=(2.0, 60.0), role="numerics",
         doc="box length upstream of the cylinder's centre (the cylinder's place), in D"),
    Knob("ld", "float", default=LD, recorded=(LD,), limits=(4.0, 120.0), role="numerics",
         doc="box length downstream of the cylinder's centre, in D"),
    Knob("height", "float", default=HEIGHT, recorded=(HEIGHT,), limits=(4.0, 80.0), role="numerics",
         doc="box height between the slip sides, in D (blockage 1 / height)"),
    Knob("d", "ints", default=LADDER, quick=(4,), recorded=LADDER, limits=(4, 128), role="resolution",
         judged_min=16, doc="cells per diameter of the finer grids (refine)"),
    Knob("look_d", "int", default=LOOK_D, limits=(4, 64), role="numerics",
         doc="cells per diameter of the first look"),
    Knob("look_t", "float", default=LOOK_T, limits=(5.0, 600.0), role="numerics",
         doc="length of the first look, in D / U"),
]}


def check(vals: dict) -> list:
    """Problems of a set of knob values beyond each knob's own limits: every length must be a whole number of
    cells on every grid (the cylinder's centre a grid node)."""
    out = []
    for d in sorted({int(vals["look_d"]), *[int(x) for x in vals["d"]]}):
        try:
            make_grid(d, float(vals["lu"]), float(vals["ld"]), float(vals["height"]))
        except ValueError as ex:
            out.append(f"D/h {d}: {ex}")
    return out


def stage_grid(vals: dict, d: int) -> dict:
    """Cells and time step of the grid with ``d`` cells per diameter (no solver)."""
    grid = make_grid(d, float(vals["lu"]), float(vals["ld"]), float(vals["height"]))
    h, nu = grid.h, 1.0 / float(vals["re"])
    dt = min(DIFFUSION_SAFETY * h * h / (4.0 * nu), CFL * h)
    return {"d": int(d), "cells": int(np.prod(grid.cells)), "shape": list(grid.cells), "dt": dt}


def look_runs(vals: dict) -> list:
    """The first look's one simulation, for ``fluidcraft plan``."""
    g = stage_grid(vals, int(vals["look_d"]))
    return [{"label": f"first look, d {g['d']}", "cells": g["cells"],
             "steps": int(math.ceil(float(vals["look_t"]) / g["dt"] - 1e-9))}]


def _peak_bytes():
    try:
        stats = jax.devices()[0].memory_stats() or {}
        return int(stats.get("peak_bytes_in_use")) if stats.get("peak_bytes_in_use") else None
    except Exception:  # noqa: BLE001 - not every backend reports it
        return None


def history_dt() -> float:
    """The force history's sample interval the user set (``FLUIDCRAFT_HISTORY_DT``, D / U; default 0.05)."""
    import os

    try:
        v = float(os.environ.get("FLUIDCRAFT_HISTORY_DT") or 0.05)
    except ValueError:
        v = 0.05
    return v if v > 0 else 0.05


def _write_history(t, cd, cl, group: str, label: str, dt: float) -> float | None:
    """The run's force history, one sample per ``FLUIDCRAFT_HISTORY_DT`` (the nearest whole number of steps of
    ``dt``), into the frames folder's ``history.json`` beside the series of other groups (fluidcraft.frames'
    format, with ``dt_out``, the interval used). Returns ``dt_out``."""
    import os

    step = max(1, int(round(history_dt() / dt)))
    folder = os.environ.get("FLUIDCRAFT_FRAMES")
    if not folder:
        return step * dt
    path = Path(folder) / "history.json"
    try:
        old = json.loads(path.read_text(encoding="utf-8")).get("series", [])
    except (OSError, ValueError, AttributeError):
        old = []
    live = next((x for x in old if x.get("group") == group and x.get("t")), None)
    if live is not None:                       # the run recorded it as it went (fluidcraft.frames)
        return live.get("dt_out") or step * dt
    keep = slice(step - 1, None, step)                  # steps step, 2 step, ...: the live recording's rows
    t, cd, cl = t[keep], cd[keep], cl[keep]
    mine = {"group": group, "label": label, "dt_out": step * dt, "t": [round(float(x), 6) for x in t],
            "C_D": [float(x) for x in cd], "C_L": [float(x) for x in cl]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"series": [s for s in old if s.get("group") != group] + [mine]}), encoding="utf-8")
    tmp.replace(path)
    return step * dt


def _env_float(name: str):
    import os

    try:
        return float(os.environ[name]) if os.environ.get(name) else None
    except ValueError:
        return None


def stage_run(spec: dict | None, d: int, t_run: float, stage: str, init_from=None) -> dict:
    """One staged run of the fixed cylinder: ``d`` cells per diameter for ``t_run`` D / U, from the start
    (the first look) or from a saved state of another grid of the same box (``init_from``). Returns the
    report: the force statistics (data only, fluidcraft.harness.ladder), the timing and the saved state."""
    import os

    from fluidcraft.harness import knobs as knobs_mod
    from fluidcraft.harness import ladder

    vals = knobs_mod.values(KNOBS["run"], spec, False)
    problems = check(vals)
    if problems:
        raise ValueError("; ".join(problems))
    setup = configure("fixed", d, float(vals["lu"]), float(vals["ld"]), float(vals["height"]), re=float(vals["re"]))
    if init_from is not None:
        from fluidcraft import restart

        _, meta = restart.load(init_from)
        restart.check_same_case(meta, "B18", _restart_box(setup), {"cylinder": 1.0},
                                {"re": setup["re"], "configuration": setup["case"]})
    name = f"{stage}_d{d}"
    cells = int(np.prod(setup["cells"]))
    planned = int(math.ceil(t_run / setup["dt"] - 1e-9))

    def progress(msg):
        m = __import__("re").search(r"step (\d+)", msg)
        k = int(m.group(1)) if m else 0
        print(f"{stage} (D/h {d}): {msg.strip()}; work {round(1000 * k / max(planned, 1))}/1000", file=sys.stderr,
              flush=True)

    before = os.environ.get("FLUIDCRAFT_INIT_FROM")
    if init_from is not None:
        os.environ["FLUIDCRAFT_INIT_FROM"] = str(init_from)
    else:
        os.environ.pop("FLUIDCRAFT_INIT_FROM", None)
    try:
        sim = simulate(setup, t_fixed=t_run, t_free=0.0, chunk=50, log=progress, snapshot=False, name=name)
    finally:                                           # the variable is this run's only
        if before is None:
            os.environ.pop("FLUIDCRAFT_INIT_FROM", None)
        else:
            os.environ["FLUIDCRAFT_INIT_FROM"] = before
    hist = np.asarray(sim["history"])
    t0 = float(sim.get("t_start") or 0.0)
    n = hist.shape[0]
    t = t0 + setup["dt"] * (np.arange(1, n + 1) - 0.5)
    cd, cl = 2.0 * hist[:, COLUMNS.index("fx")], 2.0 * hist[:, COLUMNS.index("fy")]
    dt_out = _write_history(t, cd, cl, name, f"D/h {d}", setup["dt"])
    march_s = float(sim["seconds"]["fixed"])
    finite = bool(sim["finite"] and np.all(np.isfinite(hist[:, :7])))
    return {"case": "B18", "impl": "ref", "stage": stage, "look": stage == "first_look",
            "d": int(d), "cells": cells, "dt": setup["dt"], "steps": int(sim["steps_fixed"]),
            "t_start": t0, "t_end": t0 + sim["steps_fixed"] * setup["dt"],
            "knobs": knobs_mod._plain(vals), "init_from": str(init_from) if init_from else None,
            "state": sim.get("saved_to"), **({"save_error": sim["save_error"]} if sim.get("save_error") else {}),
            "seconds": round(float(sim["wall_seconds"]), 2),
            "compile_s": round(float(sim["compile_seconds"].get("fixed", 0.0)), 2),
            "startup_s": round(max(0.0, float(sim["wall_seconds"]) - march_s), 2),
            "ns_per_cell_step": round(1e9 * march_s / max(1, cells * sim["steps_fixed"]), 2),
            "peak_bytes": _peak_bytes(),
            "output": {"history_dt": history_dt(), "dt_out": dt_out,
                       "frame_dt": _env_float("FLUIDCRAFT_FRAME_DT"), "state_every": _env_float("FLUIDCRAFT_STATE_EVERY")},
            "stats": ladder.stats(t, cd, cl), "checks": {"finite": finite}, "passed": finite}


def look(spec: dict | None = None) -> dict:
    """The first look: the fixed cylinder on ``look_d`` cells per diameter for ``look_t`` D / U."""
    from fluidcraft.harness import knobs as knobs_mod

    vals = knobs_mod.values(KNOBS["run"], spec, False)
    return stage_run(spec, int(vals["look_d"]), float(vals["look_t"]), "first_look")


def refine(spec: dict | None, d: int, duration: float, init_from, stage: str = "refine") -> dict:
    """A finer grid (``d`` cells per diameter) from a saved state, for ``duration`` D / U (``stage`` "extend":
    the first look's own grid, continued)."""
    return stage_run(spec, int(d), float(duration), stage, init_from)


LOOK = {"run": look}
LOOK_PLAN = {"run": look_runs}
STAGED = {"run": {"refine": refine, "grid": stage_grid, "check": check, "look_knob": "look_d",
                  "time_knob": "look_t", "ladder_knob": "d", "unit": "D/U", "period": PERIOD_HINT}}

FLOAT_KEYS = ("lu", "ld", "height", "cfl", "sigma", "re", "tol", "mass", "fn", "mslr", "kstar", "bstar")


def parse(spec: str) -> dict:
    """``case=pm,d=16[,height=20][,lu=..][,ld=..][,cfl=..][,sigma=..][,tol=..][,tfixed=..][,tfree=..][,window=..]
    [,mass=..][,fn=..][,mslr=..][,kstar=..][,bstar=..][,dof=none|y|xy][,shift=1][,scheme=bdim|hf_c1][,coarse=32][,conv=central|quick]``."""
    opts = {}
    for item in spec.split(","):
        key, value = item.split("=")
        opts[key.strip()] = value.strip()
    allowed = {"case", "d", "tfixed", "tfree", "window", "dof", "shift", "scheme", "coarse", "conv", *FLOAT_KEYS}
    unknown = set(opts) - allowed
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)} in {spec!r}")
    out = {"case": opts["case"], "d": float(opts["d"]),
           "t_fixed": float(opts.get("tfixed", T_FIXED)),
           "t_free": float(opts["tfree"]) if "tfree" in opts else None,
           "window": float(opts.get("window", WINDOW)), "options": {}}
    for key in FLOAT_KEYS:
        if key in opts:
            out["options"][key] = float(opts[key])
    if "dof" in opts:
        out["options"]["dof"] = opts["dof"]
    if opts.get("shift", "0") == "1":
        out["options"]["shift"] = True
    if "scheme" in opts:
        out["options"]["scheme"] = opts["scheme"]
    if "coarse" in opts:
        out["options"]["coarse"] = int(opts["coarse"])
    if "conv" in opts:
        out["options"]["conv"] = opts["conv"]
    return out


@convection_option.entry
def main(argv=None) -> int:
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="python -m fluidcraft.cases.bodies.cylinder_re100_2d")
    parser.add_argument("runs", nargs="+", help="case=pm,d=16[,key=value...] (see parse)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, default=None,
                        help="resume from and save the final state to <dir>/<run name>_state.npz")
    parser.add_argument("--budget", type=float, default=None,
                        help="seconds of marching per phase; an unfinished run is saved to --state-dir")
    parser.add_argument("--chunk", type=int, default=CHUNK)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.state_dir is not None:
        args.state_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for spec in args.runs:
        o = parse(spec)
        name = run_name(o["case"], o["d"], o["options"])
        # one state per held time: a run with another t_fixed is another run
        state_file = (None if args.state_dir is None
                      else args.state_dir / f"{name}_tf{o['t_fixed']:g}_state.npz")
        setup = configure(o["case"], o["d"], **o["options"])
        print(f"{name} start {time.strftime('%H:%M:%S')} shape={setup['shape']} dt={setup['dt']:.6f} "
              f"sigma={setup['sigma']:.4f}"
              + (f" (resuming {state_file})" if state_file is not None and state_file.exists() else ""),
              flush=True)
        sim = simulate(setup, o["t_fixed"], o["t_free"], args.chunk, log=lambda s: print(s, flush=True),
                       state_file=state_file, budget=args.budget, name=name)
        rep = report(sim, name, o["window"])
        rep["spec"] = spec
        rep["environment"] = environment()
        steps = sim["steps_fixed"] + sim["steps_free"]
        stem = name + f"_t{steps * setup['dt']:.0f}"
        np.savez_compressed(args.out_dir / f"{stem}_history.npz", history=sim["history"],
                            columns=np.asarray(COLUMNS), dt=setup["dt"], steps_fixed=sim["steps_fixed"],
                            steps_free=sim["steps_free"], diagnostics=sim["diagnostics"],
                            diagnostic_columns=np.asarray(DIAG_COLUMNS))
        text = json.dumps(rep, indent=2, default=float)
        (args.out_dir / f"{stem}.json").write_text(text + chr(10), encoding="utf-8")
        a = rep["analysis"]
        fx, fr = a.get("fixed", {}), a.get("free", {})
        line = f"{stem} complete={sim['complete']} steps={sim['steps_fixed']}+{sim['steps_free']}"
        if fx.get("periodic"):
            line += f" fixed: St={fx['st']:.4f} Cd={fx['cd_mean']:.4f} Cl_amp={fx['cl_amplitude']:.4f}"
        if fr.get("periodic"):
            line += (f" free: A={fr.get('a', float('nan')):.4f} Ymax={fr.get('y_max', float('nan')):.4f} "
                     f"f={fr['frequency']:.4f} Cd={fr['cd_mean']:.4f} Cl_max={fr['cl_max']:.4f} "
                     f"trend={fr['cycle_amplitude_trend']:+.2e}")
        ms = rep["timing"]["ms_per_step"]
        line += f" ms/step={ms['fixed']}/{ms['free']} cg_max={a['cg']['max']}"
        print(line, flush=True)
        means = fx.get("means") or {}
        if means:
            def show(v):
                return "nan" if v is None else f"{v:.4f}"
            print(f"{stem} held means: wake={means['wake']} Cd={show(means['cd_mean'])} "
                  f"Cdp={show(means['cd_pressure_mean'])} Cdf={show(means['cd_viscous_mean'])} "
                  f"Cpb={show(means['cpb_mean'])} Cp_front={show(means['cp_front_mean'])}", flush=True)
        if not sim["finite"]:
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
