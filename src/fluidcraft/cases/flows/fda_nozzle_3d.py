"""The FDA benchmark nozzle at throat Reynolds number 500 (laminar, steady), sudden-expansion orientation.

Case (Hariharan et al. 2011, J. Biomech. Eng. 133, 041002, section 2 and figure 1; Stewart et al. 2012,
Cardiovasc. Eng. Technol. 3, 139-160, figure 1 and table 1): an axisymmetric nozzle with the flow from a pipe of
diameter 0.012 m through a conical concentrator (20 degrees included angle, 0.022685 m long, 0.012 m to 0.004 m)
into a throat of diameter d = 0.004 m and length 0.040 m, which ends in a sudden expansion back to 0.012 m (step
height 0.004 m = d). The axial origin z = 0 is the sudden expansion: throat -0.040 <= z <= 0, cone
-0.062685 <= z <= -0.040. Newtonian fluid, rho = 1056 kg/m^3, mu = 0.0035 Pa s; Re_t = rho U_t d / mu on the mean
throat velocity U_t (Re_t 500: U_t = 0.4143 m/s, Q = 5.21e-6 m^3/s, Re of the inlet pipe Re_t / 3). Re_t 500 is
laminar everywhere in the experiments, the jet included; its recirculation reattaches beyond z = 0.08 m
(20 step heights).

Non-dimensional form used here: lengths over d, velocities over U_t, pressure over rho U_t^2, time over d / U_t,
so nu = 1 / Re_t. Pipe radius 1.5, throat radius 0.5, throat -10 <= z <= 0, cone -15.67125 <= z <= -10
(half angle 10.0 degrees), the nozzle volume flux pi / 4. The 12 measurement stations of the experiments are at
z = -22, -16, -12, -5, -2, 0, 2, 4, 6, 8, 15, 20 (``STATIONS``; -0.088 ... 0.080 m over d).

Set-up, all of it the JAX reference layer (:func:`fluidcraft.ref.boundary.make_bounded_immersed_step`, the BDIM
step of :mod:`fluidcraft.cases.flows.schaefer_turek_3d_1z`): a box with the nozzle axis along direction 0 through the middle of the
cross-section; the nozzle wall is immersed with BDIM (``fluidcraft.ref.bdim``, half band ``EPS_CELLS``), its
signed distance the exact distance in the meridian half plane (z, r) to the wall polyline revolved about the
axis (:func:`nozzle_sdf`); the box sides are no-slip walls in the solid beyond the pipe (at least ``PAD_CELLS``
cells of solid). The inflow plane z = z_in carries the Poiseuille profile of the pipe inside r < 1.5 (zero
outside), scaled so that its discrete volume flux is pi / 4 exactly; the outflow plane z = z_out is the
convective condition (speed: the pipe's bulk velocity 1/9) with backflow treatment and the flux balance weighted by
mu0 (``outflow="weighted"``, ``prescribed="kept"``: the inflow faces keep their values; the mode the 3D CUDA core
reproduces). ``wall_shift`` (default on) moves the wall by the mean BDIM offset at the step's sigma
(:func:`fluidcraft.ref.bdim.measure`). Defaults z_in = -26 (0.104 m upstream, 4 d ahead of the first station) and
z_out = 52 (0.208 m, 2.6 times the last station's distance).

Time step: dt = min(CFL h / U_REF, SIGMA_MAX h^2 / nu) rounded down to divide one time unit, CFL 0.25 against
U_REF = 2 (the jet's centreline peak is about 1.78), so dt = 0.125 / n for n = d / h <= 500: 8 n steps per unit.
The run starts from the local Poiseuille profile of every cross-section, the throat's continued downstream as a
jet (the first projection makes it divergence-free), or from a saved state (``init``: the same grid continues
bit for bit; another grid is interpolated, with the frame shift of a different box width). It marches in units of
one time unit until, at three consecutive unit ends after ``t_min``, the change per unit of the centreline axial
velocity (over U_t) and of the centreline pressure coefficient at all 12 stations is below ``STEADY``, or until
``t_max``, or until the wall-clock ``budget``.

Output: the centreline axial velocity at the stations and at every point of the reference table, the pressure
coefficient C_p = (p(z) - p(0)) / (rho U_t^2 / 2) on the axis and on a ring next to the wall (cell centres
1 to 2.5 h inside the wall), the radial profiles of the axial velocity (azimuthal means in bins of h) at the six
stations of the reference profiles, the volume flux through every cross-section (mass conservation), and the
comparison with ``REFERENCE`` at Re_t 500 (also in m/s and Pa).

Reference values (``REFERENCE``): read by eye from the figures of Stewart et al. 2012 (experimental means of three
laboratories, Hariharan et al. 2011, with 95 % confidence intervals); the reading precision is stated with each
table. The wall-pressure data at Re_t 500 carry an experimental offset of 100-250 Pa that the source reports; the
band of the laminar simulations of that study is recorded beside them.

``fluidcraft score fda_nozzle_3d.run`` runs the case. :func:`parse_spec` reads a run specification
``d=16,re=500[,tmax=..,tmin=..,shift=1,zin=..,zout=..,init=..,budget=..(minutes),tol=..,conv=..,unit=..,part=..]``
into the options of :func:`simulate` (``quick=1`` the seconds-long CPU check); a finer grid starts from a coarser
grid's saved state (``init=``).
"""

from __future__ import annotations

import hashlib
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import ops
from fluidcraft.ref.bdim import measure, wall_offset_cells
from fluidcraft.ref.boundary import Side, make_bounded_immersed_step, make_fill, net_outflux, poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.multigrid import DENSE_MAX, _coarsen_flags
from fluidcraft.ref.poisson import dead_cells, make_preconditioner
from fluidcraft.cases.common import convection_scheme as convection_option

# ---------------------------------------------------------------- the case (SI, the sources' numbers)
D_M = 0.004                       # throat diameter d (m)
RHO = 1056.0                      # kg/m^3
MU = 0.0035                       # Pa s
FLOW_RATES = {500: 5.21e-6, 2000: 2.08e-5, 3500: 3.64e-5, 5000: 5.21e-5, 6500: 6.77e-5}   # Stewart 2012, table 1
STATIONS_M = (-0.088, -0.064, -0.048, -0.020, -0.008, 0.0, 0.008, 0.016, 0.024, 0.032, 0.060, 0.080)
PROFILE_STATIONS_M = (-0.088, -0.048, -0.008, 0.008, 0.024, 0.080)

# ---------------------------------------------------------------- the geometry over d
R_PIPE = 1.5
R_THROAT = 0.5
L_THROAT = 0.040 / D_M            # 10
L_CONE = 0.022685 / D_M           # 5.67125
Z_THROAT = -L_THROAT              # throat entry (cone exit)
Z_CONE = -(L_THROAT + L_CONE)     # cone entry, -15.67125
Q_ND = math.pi * R_THROAT ** 2    # volume flux over U_t d^2: pi / 4
STATIONS = tuple(z / D_M for z in STATIONS_M)
PROFILE_STATIONS = tuple(z / D_M for z in PROFILE_STATIONS_M)

# ---------------------------------------------------------------- the method
Z_IN, Z_OUT = -26.0, 52.0         # inflow and outflow planes over d
QUICK = {"d": 4, "zin": -18.0, "zout": 6.0, "tmax": 0.125, "tmin": 0.0, "unit": 0.0625}   # 2 x 2 steps
EPS_CELLS = 1.0
PAD_CELLS = 3                     # solid cells (at least) between the pipe wall and the box sides
CFL, U_REF = 0.25, 2.0
SIGMA_MAX = 0.125                 # explicit diffusion: Heun is stable to sigma = 1/6 in 3D
STEADY = 1e-4                     # change per unit time of u_c / U_t and of C_p at the stations
T_MIN, T_MAX = 60.0, 150.0
RING = (1.0, 2.5)                 # the near-wall ring: cell centres this many h inside the wall
CROSS_ALIGN = 16                  # stored cross-section size: a multiple of this (multigrid depth)


def u_throat_m_s(re: float) -> float:
    """The mean throat velocity of ``re`` (m/s) from rho, mu and d (Re_t 500: 0.41430 m/s)."""
    return re * MU / (RHO * D_M)


def q_scale_pa(re: float) -> float:
    """rho U_t^2 / 2 (Pa)."""
    return 0.5 * RHO * u_throat_m_s(re) ** 2


# ---------------------------------------------------------------- reference values (Re_t 500)
# Stewart et al. 2012 (doi 10.1007/s13239-012-0087-5), the experimental means of the three laboratories of
# Hariharan et al. 2011 (doi 10.1115/1.4003440) interpolated by the source to the plotted points, read by eye from
# the figures at 400 dpi. Values in SI (m, m/s, Pa); ``ci`` the half width of the plotted 95 % confidence
# interval where it is visible (None where the bar is hidden by the symbol). Hariharan et al. 2011 figure 8(a)
# shows the same centreline data over the mean inlet velocity.
REFERENCE = {
    "re": 500,
    "u_throat_m_s": u_throat_m_s(500),
    "centreline": {
        "source": "Stewart et al. 2012, figure 3(a): experimental mean +/- 95 % CI, Re_t 500",
        "reading": "+/- 0.003 m/s for z <= -0.048 m, +/- 0.01 m/s elsewhere; z +/- 0.0005 m",
        "points": [   # (z m, u m/s, ci m/s)
            (-0.088, 0.088, None), (-0.064, 0.088, None), (-0.048, 0.201, 0.02), (-0.042, 0.380, None),
            (-0.020, 0.680, 0.025), (-0.008, 0.733, 0.035), (0.000, 0.729, None), (0.008, 0.727, 0.025),
            (0.016, 0.704, 0.025), (0.024, 0.667, None), (0.032, 0.637, None), (0.040, 0.626, 0.025),
            (0.048, 0.616, 0.025), (0.060, 0.538, 0.065), (0.080, 0.460, 0.055)],
    },
    "profiles": {
        "source": "Stewart et al. 2012, figure 5(a)-(f): radial profiles of the axial velocity, Re_t 500",
        "reading": "+/- 0.002 m/s at z = -0.088 m, +/- 0.005 m/s at -0.048 m, +/- 0.01 m/s elsewhere; "
                   "r +/- 0.00005 m",
        "points": {   # z m: [(r m, u m/s), ...]
            -0.088: [(0.0, 0.087), (0.0015, 0.082), (0.003, 0.066), (0.0045, 0.038), (0.006, 0.002)],
            -0.048: [(0.0, 0.199), (0.001, 0.198), (0.002, 0.184), (0.0025, 0.167), (0.003, 0.132),
                     (0.0032, 0.073)],
            -0.008: [(0.0001, 0.730), (0.0005, 0.711), (0.001, 0.607), (0.0015, 0.375), (0.0018, 0.190),
                     (0.002, 0.020)],
            0.008: [(0.0003, 0.712), (0.0006, 0.679), (0.0009, 0.602), (0.0012, 0.493), (0.0015, 0.350),
                    (0.0018, 0.216), (0.0021, 0.120), (0.0024, 0.054), (0.003, 0.0), (0.0045, -0.021)],
            0.024: [(0.0, 0.667), (0.0003, 0.651), (0.0006, 0.603), (0.0009, 0.526), (0.0012, 0.436),
                    (0.0015, 0.334), (0.0018, 0.238), (0.0021, 0.159), (0.0024, 0.097), (0.003, 0.020),
                    (0.0045, -0.034)],
            0.080: [(0.0, 0.457), (0.0003, 0.449), (0.0006, 0.420), (0.0009, 0.377), (0.0012, 0.331),
                    (0.0015, 0.277), (0.0018, 0.226), (0.0021, 0.174), (0.0024, 0.126), (0.0027, 0.084),
                    (0.003, 0.044), (0.0045, -0.040), (0.0048, -0.042)],
        },
    },
    "wall_pressure": {
        "source": "Stewart et al. 2012, figure 4(a): wall pressure relative to z = 0, Re_t 500",
        "reading": "+/- 10 Pa",
        "experiment_upstream_pa": 527.0,          # the plateau z = -0.088 ... -0.064 m (three taps)
        "experiment_upstream_ci_pa": 70.0,
        "experiment_offset_pa": (100.0, 250.0),   # stated by the source (errors at the z = 0 tap)
        "laminar_cfd_upstream_pa": (300.0, 330.0),  # the band of the study's laminar simulations
        "experiment_throat_pa": [(-0.040, 250.0), (-0.030, 178.0), (-0.020, 122.0), (-0.010, 30.0)],
    },
}


def reference_nd(re: float = 500.0) -> dict:
    """``REFERENCE`` over d, U_t and rho U_t^2 / 2 (centreline: z, u, ci; profiles: z -> (r, u))."""
    ut = u_throat_m_s(re)
    c = [(z / D_M, u / ut, None if ci is None else ci / ut) for z, u, ci in REFERENCE["centreline"]["points"]]
    prof = {z / D_M: [(r / D_M, u / ut) for r, u in pts] for z, pts in REFERENCE["profiles"]["points"].items()}
    wp = REFERENCE["wall_pressure"]
    q = q_scale_pa(re)
    cp = {"experiment_upstream": wp["experiment_upstream_pa"] / q,
          "experiment_upstream_ci": wp["experiment_upstream_ci_pa"] / q,
          "laminar_cfd_upstream": [v / q for v in wp["laminar_cfd_upstream_pa"]],
          "experiment_throat": [(z / D_M, p / q) for z, p in wp["experiment_throat_pa"]]}
    return {"centreline": c, "profiles": prof, "cp": cp}


# ---------------------------------------------------------------- geometry


def wall_radius(z, xp=np):
    """The wall radius of the nozzle at the axial positions ``z`` (over d): 1.5 in the pipes, the cone's linear
    radius, 0.5 in the throat (z < 0), 1.5 from the sudden expansion (z >= 0) on."""
    z = xp.asarray(z)
    cone = R_PIPE + (z - Z_CONE) * (R_THROAT - R_PIPE) / L_CONE
    return xp.where(z < Z_CONE, R_PIPE, xp.where(z < Z_THROAT, cone, xp.where(z < 0.0, R_THROAT, R_PIPE)))


def wall_polyline(z_lo: float, z_hi: float) -> list:
    """The wall in the meridian half plane as (z, r) vertices from ``z_lo`` to ``z_hi``; the vertical segment at
    z = 0 is the face of the sudden expansion."""
    return [(z_lo, R_PIPE), (Z_CONE, R_PIPE), (Z_THROAT, R_THROAT), (0.0, R_THROAT), (0.0, R_PIPE), (z_hi, R_PIPE)]


def nozzle_volume(z_lo: float, z_hi: float) -> float:
    """The fluid volume between ``z_lo`` < Z_CONE and ``z_hi`` > 0 (over d^3): pipes, frustum, throat."""
    frustum = math.pi * L_CONE / 3.0 * (R_PIPE ** 2 + R_PIPE * R_THROAT + R_THROAT ** 2)
    return math.pi * R_PIPE ** 2 * ((Z_CONE - z_lo) + z_hi) + frustum + math.pi * R_THROAT ** 2 * L_THROAT


def nozzle_sdf(z_in: float, centre, length: float):
    """``sdf(points) -> (d, normal)`` of the nozzle wall in grid coordinates (direction 0 along the axis from the
    inflow plane, ``centre`` the axis' (y, z)); d > 0 in the fluid, the normal its gradient (into the fluid).

    The distance is exact: the nearest point of a surface of revolution lies in the point's meridian half plane, so
    it is the distance in (z, r) to the wall polyline (:func:`wall_polyline`, extended 10 d beyond both ends of
    the box); the sign is r < :func:`wall_radius`.
    """
    yc, zc = float(centre[0]), float(centre[1])
    verts = wall_polyline(z_in - 10.0, z_in + length + 10.0)
    segs = [(verts[k], verts[k + 1]) for k in range(len(verts) - 1)]

    def sdf(points):
        za = jnp.asarray(points[0]) + z_in
        dy, dz = jnp.asarray(points[1]) - yc, jnp.asarray(points[2]) - zc
        r = jnp.sqrt(dy * dy + dz * dz)
        best, vz, vr = None, None, None
        for (az, ar), (bz, br) in segs:
            ez, er = bz - az, br - ar
            t = jnp.clip(((za - az) * ez + (r - ar) * er) / (ez * ez + er * er), 0.0, 1.0)
            pz, pr = za - (az + t * ez), r - (ar + t * er)
            d2 = pz * pz + pr * pr
            if best is None:
                best, vz, vr = d2, pz, pr
            else:
                closer = d2 < best
                best = jnp.where(closer, d2, best)
                vz, vr = jnp.where(closer, pz, vz), jnp.where(closer, pr, vr)
        dist = jnp.sqrt(best)
        sign = jnp.where(r < wall_radius(za, jnp), 1.0, -1.0)
        safe = jnp.where(dist > 0.0, dist, 1.0)
        nz, nr = sign * vz / safe, sign * vr / safe
        rs = jnp.where(r > 0.0, r, 1.0)
        return sign * dist, (nz, nr * dy / rs, nr * dz / rs)

    return sdf


def at_rest(points):
    return tuple(jnp.zeros_like(jnp.asarray(points[0])) for _ in points)


# ---------------------------------------------------------------- grid


def coarsest(shape) -> int:
    """Cells of the coarsest multigrid level of a stored ``shape`` (:func:`fluidcraft.ref.multigrid._coarsen_flags`)."""
    shape = tuple(shape)
    while any(_coarsen_flags(shape)):
        shape = tuple(m // 2 if f else m for m, f in zip(shape, _coarsen_flags(shape)))
    return math.prod(shape)


def make_grid(n: int, z_in: float = Z_IN, z_out: float = Z_OUT) -> Grid:
    """``n`` cells per throat diameter; the box from ``z_in`` to ``z_out`` (``(z_out - z_in) n`` cells, rounded),
    a square cross-section of an even number of cells, at least ``3 n + 2 PAD_CELLS``, with one ghost layer and a
    stored size that is a multiple of ``CROSS_ALIGN``; ghost layers along the axis pad the stored length to the
    smallest multiple of 16 whose multigrid hierarchy ends at or below ``DENSE_MAX`` cells."""
    h = 1.0 / n
    nx = int(round((z_out - z_in) * n))
    nx += nx % 2                    # even, so that the ghost layers pad both ends alike
    if nx < 8:
        raise ValueError("the box needs at least 8 cells along the axis")
    nc = 2 * math.ceil((2 * R_PIPE * n + 2 * PAD_CELLS) / 2)
    while (nc + 2) % CROSS_ALIGN:
        nc += 2
    sx = nx + 2
    sx += (-sx) % 16
    while coarsest((sx, nc + 2, nc + 2)) > DENSE_MAX:
        sx += 16
    return Grid((sx, nc + 2, nc + 2), h, periodic=(False, False, False), ghost=((sx - nx) // 2, 1, 1))


def axis_centre(grid: Grid) -> tuple:
    """(y, z) of the nozzle axis in grid coordinates: the middle of the cross-section (a corner of four cells)."""
    return 0.5 * grid.lengths[1], 0.5 * grid.lengths[2]


# ---------------------------------------------------------------- inflow, initial state


def _poiseuille(r, radius):
    """The Poiseuille profile of volume flux pi / 4 in a pipe of ``radius``."""
    um = Q_ND / (math.pi * radius ** 2)
    return np.where(r < radius, 2.0 * um * (1.0 - (r / radius) ** 2), 0.0)


def inflow_scale(grid: Grid) -> float:
    """The factor that makes the discrete volume flux of the pipe's Poiseuille profile through the inflow plane
    (sum over its interior faces times h^2) exactly pi / 4."""
    yc, zc = axis_centre(grid)
    y = (np.arange(grid.cells[1]) + 0.5) * grid.h - yc
    z = (np.arange(grid.cells[2]) + 0.5) * grid.h - zc
    yy, zz = np.meshgrid(y, z, indexing="ij")
    flux = float(np.sum(_poiseuille(np.hypot(yy, zz), R_PIPE)) * grid.h ** 2)
    return Q_ND / flux


def inflow_profile(grid: Grid):
    yc, zc = axis_centre(grid)
    s = inflow_scale(grid)

    def velocity(points):
        r = np.hypot(np.asarray(points[1]) - yc, np.asarray(points[2]) - zc)
        ux = s * _poiseuille(r, R_PIPE)
        return (ux, np.zeros_like(ux), np.zeros_like(ux))

    return velocity


def boundary_conditions(grid: Grid):
    wall = (Side("wall"), Side("wall"))
    u_pipe = (R_THROAT / R_PIPE) ** 2
    return ((Side("inflow", inflow_profile(grid)), Side("outflow", speed=u_pipe, backflow=True)), wall, wall)


def initial_velocity(grid: Grid, z_in: float):
    """The local Poiseuille profile of every cross-section (radius :func:`wall_radius` upstream of the expansion,
    the throat's downstream of it: a jet), on the axial faces."""
    yc, zc = axis_centre(grid)
    px, py, pz = grid.faces(0)
    za = np.asarray(px) + z_in
    radius = np.where(za < 0.0, wall_radius(za), R_THROAT)
    r = np.hypot(np.asarray(py) - yc, np.asarray(pz) - zc)
    um = Q_ND / (math.pi * radius ** 2)
    ux = np.where(r < radius, 2.0 * um * (1.0 - (r / radius) ** 2), 0.0)
    return (jnp.asarray(ux), jnp.zeros(grid.shape), jnp.zeros(grid.shape))


def fixed_dt(grid: Grid, nu: float) -> tuple:
    """``(dt, steps per unit time)``: ``min(CFL h / U_REF, SIGMA_MAX h^2 / nu)`` rounded down to divide 1."""
    limit = min(CFL * grid.h / U_REF, SIGMA_MAX * grid.h ** 2 / nu)
    per_unit = int(math.ceil(1.0 / limit - 1e-9))
    return 1.0 / per_unit, per_unit


# ---------------------------------------------------------------- probes


def _bracket(x: float, h: float, offset: float, g: int, n: int):
    """Stored indices (i, i + 1) and the weight of i + 1 for linear interpolation at ``x`` between points
    ``(k + offset) h``, k = 0 .. n (clamped to the interior)."""
    s = x / h - offset
    i = int(math.floor(s))
    i = min(max(i, 0), n - 1)
    return g + i, g + i + 1, s - i


def make_probes(grid: Grid, z_in: float, zs):
    """``probe(u, p) -> dict`` of device arrays: the centreline axial velocity and pressure at ``zs`` (over d),
    the near-wall ring pressure at ``zs`` and the volume flux through every axial face plane (interior)."""
    g, n, h = grid.ghost, grid.cells, grid.h
    j = (g[1] + n[1] // 2 - 1, g[1] + n[1] // 2)
    k = (g[2] + n[2] // 2 - 1, g[2] + n[2] // 2)
    fx = [_bracket(z - z_in, h, 0.0, g[0], n[0]) for z in zs]
    cx = [_bracket(z - z_in, h, 0.5, g[0], n[0] - 1) for z in zs]
    yc, zc = axis_centre(grid)
    y = (np.arange(n[1]) + 0.5) * h - yc
    zz = (np.arange(n[2]) + 0.5) * h - zc
    r = np.hypot(*np.meshgrid(y, zz, indexing="ij"))
    rings = []
    for z in zs:
        rw = float(wall_radius(z if z != 0.0 else -1e-12))      # at z = 0: the throat's wall
        m = (r >= rw - RING[1] * h) & (r <= rw - RING[0] * h)
        if not m.any():
            m = r <= rw - RING[0] * h
        rings.append(m / m.sum())
    ring = jnp.asarray(np.stack(rings))
    fi0, fi1, fw = (jnp.asarray(np.array([b[e] for b in fx])) for e in range(3))
    ci0, ci1, cw = (jnp.asarray(np.array([b[e] for b in cx])) for e in range(3))
    jy, kz = jnp.asarray(np.array(j)), jnp.asarray(np.array(k))
    inner = (slice(g[1], g[1] + n[1]), slice(g[2], g[2] + n[2]))

    def axis_mean(a, i):
        return jnp.mean(a[i][:, jy][:, :, kz], axis=(1, 2))

    def probe(u, p):
        uc = (1.0 - fw) * axis_mean(u[0], fi0) + fw * axis_mean(u[0], fi1)
        pc = (1.0 - cw) * axis_mean(p, ci0) + cw * axis_mean(p, ci1)
        p0 = p[ci0][:, inner[0], inner[1]]
        p1 = p[ci1][:, inner[0], inner[1]]
        pr = jnp.sum(((1.0 - cw)[:, None, None] * p0 + cw[:, None, None] * p1) * ring, axis=(1, 2))
        flux = jnp.sum(u[0][g[0]:g[0] + n[0] + 1, inner[0], inner[1]], axis=(1, 2)) * h * h
        return {"u_c": uc, "p_c": pc, "p_ring": pr, "flux": flux}

    return probe


def radial_profile(grid: Grid, u0, z: float, z_in: float) -> dict:
    """Azimuthal means of the axial velocity on the plane ``z`` (linear between the two nearest face planes) in
    bins of width h about the axis, from the cell centres of the cross-section; r of a bin its mean radius."""
    g, n, h = grid.ghost, grid.cells, grid.h
    i0, i1, w = _bracket(z - z_in, h, 0.0, g[0], n[0])
    inner = (slice(g[1], g[1] + n[1]), slice(g[2], g[2] + n[2]))
    plane = (1.0 - w) * np.asarray(u0[i0][inner]) + w * np.asarray(u0[i1][inner])
    yc, zc = axis_centre(grid)
    y = (np.arange(n[1]) + 0.5) * h - yc
    zz = (np.arange(n[2]) + 0.5) * h - zc
    r = np.hypot(*np.meshgrid(y, zz, indexing="ij"))
    nb = int(math.ceil((R_PIPE + h) / h))
    idx = np.minimum((r / h).astype(int), nb)
    rs, us = [], []
    for b in range(nb):
        m = idx == b
        if m.any():
            rs.append(float(r[m].mean()))
            us.append(float(plane[m].mean()))
    return {"z": z, "r": rs, "u": us}


# ---------------------------------------------------------------- states


def save_state(path, grid: Grid, u, phi, t: float, steps: int, z_in: float) -> None:
    yc, zc = axis_centre(grid)
    np.savez(path, u0=np.asarray(u[0]), u1=np.asarray(u[1]), u2=np.asarray(u[2]), phi=np.asarray(phi),
             h=grid.h, ghost=np.asarray(grid.ghost), shape=np.asarray(grid.shape), t=t, steps=steps,
             z_in=z_in, centre=np.asarray([yc, zc]))


def interpolate_state(path, grid: Grid, z_in: float):
    """Trilinear interpolation of a saved velocity onto the faces of ``grid`` in the nozzle's frame (axial position
    and distance from the axis), each component from its own face positions; constant beyond the saved box.
    The result is not divergence-free; the first projection makes it so."""
    from scipy.interpolate import RegularGridInterpolator

    data = np.load(path)
    h0, g0, shape0 = float(data["h"]), data["ghost"], tuple(int(m) for m in data["shape"])
    shift = (z_in - float(data["z_in"]),) + tuple(float(data["centre"][e]) - axis_centre(grid)[e] for e in range(2))
    out = []
    for d in range(3):
        axes = [(np.arange(m) - gg + (0.0 if e == d else 0.5)) * h0 for e, (m, gg) in enumerate(zip(shape0, g0))]
        f = RegularGridInterpolator(axes, data[f"u{d}"], bounds_error=False, fill_value=None)
        pts = np.stack([np.clip(np.asarray(x) + s, a[0], a[-1]) for x, s, a in zip(grid.faces(d), shift, axes)],
                       axis=-1)
        out.append(f(pts.reshape(-1, 3)).reshape(grid.shape))
    return tuple(out)


def load_state(path, grid: Grid, z_in: float):
    """``(u, phi, t, steps, interpolated)``: the same grid and frame continue exactly; another one is interpolated
    (the time restarts at zero)."""
    data = np.load(path)
    same = (tuple(int(v) for v in data["shape"]) == grid.shape and abs(float(data["h"]) - grid.h) < 1e-15
            and tuple(int(v) for v in data["ghost"]) == grid.ghost and abs(float(data["z_in"]) - z_in) < 1e-12)
    if same:
        u = tuple(jnp.asarray(data[f"u{d}"]) for d in range(3))
        return u, jnp.asarray(data["phi"]), float(data["t"]), int(data["steps"]), False
    u = tuple(jnp.asarray(a) for a in interpolate_state(path, grid, z_in))
    return u, jnp.zeros(grid.shape), 0.0, 0, True


def state_hash(u) -> str:
    m = hashlib.sha256()
    for c in u:
        m.update(np.ascontiguousarray(np.asarray(c)).tobytes())
    return m.hexdigest()


def save_planes(path, grid: Grid, u, p, t: float, z_in: float) -> None:
    """The two meridian planes through the axis (normal 2 and normal 1) of the cell-centred velocity and the
    pressure, interior cells, float32 (the planes average the two cell layers next to the axis)."""
    g, n = grid.ghost, grid.cells
    c = [0.5 * (np.asarray(u[d]) + np.roll(np.asarray(u[d]), -1, axis=d)) for d in range(3)]
    p = np.asarray(p)
    sl0 = slice(g[0], g[0] + n[0])
    out = {"h": grid.h, "cells": np.asarray(n), "t": t, "z_in": z_in}
    k = g[2] + n[2] // 2
    j = g[1] + n[1] // 2
    for name, arr in (("ux", c[0]), ("uy", c[1]), ("uz", c[2]), ("p", p)):
        out[f"xy_{name}"] = (0.5 * (arr[sl0, g[1]:g[1] + n[1], k - 1] + arr[sl0, g[1]:g[1] + n[1], k])).astype(
            np.float32)
        out[f"xz_{name}"] = (0.5 * (arr[sl0, j - 1, g[2]:g[2] + n[2]] + arr[sl0, j, g[2]:g[2] + n[2]])).astype(
            np.float32)
    np.savez_compressed(path, **out)


# ---------------------------------------------------------------- the run


def simulate(d: int, re: float = 500.0, z_in: float = Z_IN, z_out: float = Z_OUT, wall_shift: bool = True,
             t_max: float = T_MAX, t_min: float = T_MIN, unit: float = 1.0, eps_cells: float = EPS_CELLS,
             tol: float = 1e-10, init_from=None, save_to=None, planes_to=None, budget: float | None = None,
             convection: str | None = None, log=None) -> dict:
    """March the nozzle at throat Reynolds number ``re`` on ``d`` cells per throat diameter until steady, ``t_max``
    (time over d / U_t) or the wall-clock ``budget`` (seconds), in segments of ``unit`` time; returns the report."""
    clock0 = time.perf_counter()
    convection = convection_option.name(convection)
    grid = make_grid(d, z_in, z_out)
    h = grid.h
    nu = 1.0 / re
    bc = boundary_conditions(grid)
    fill = make_fill(grid, bc)
    dt, per_unit = fixed_dt(grid, nu)
    seg = max(1, int(round(per_unit * unit)))
    seg_t = seg * dt
    sigma = nu * dt / h ** 2
    yc, zc = axis_centre(grid)
    a = time.perf_counter()
    imm = measure(grid, nozzle_sdf(z_in, (yc, zc), grid.lengths[0]), at_rest, eps_cells,
                  sigma if wall_shift else None)
    measure_seconds = time.perf_counter() - a
    if init_from is None:
        u, phi, t0, steps0, interpolated = fill(initial_velocity(grid, z_in)), jnp.zeros(grid.shape), 0.0, 0, False
    else:
        u, phi, t0, steps0, interpolated = load_state(init_from, grid, z_in)
        u = fill(u)
    if t0 >= t_max - 1e-9:
        raise ValueError(f"the state is at t = {t0:g}, at or beyond t_max = {t_max:g}")
    ref = reference_nd(re)
    zs = sorted(set(STATIONS) | {c[0] for c in ref["centreline"]} | {c[0] for c in ref["cp"]["experiment_throat"]})
    zs = [z for z in zs if z_in < z < z_in + grid.lengths[0]]
    probe = make_probes(grid, z_in, zs)
    step = make_bounded_immersed_step(grid, nu, dt, bc, tol=tol, outflow="weighted", prescribed="kept",
                                      **convection_option.options(convection, grid))

    def segment(u, phi, imm):
        mu = poisson_weights(imm, grid)
        precond = make_preconditioner(mu, h, "mg", grid.periodic)

        def body(carry, _):
            u, phi, _ = carry
            u_new, phi, st = step(u, phi, imm, precond)
            p = (0.5 * st["phi1"] + st["phi2"]) / dt
            return (u_new, phi, p), st["iterations"]

        (u, phi, p), iters = jax.lax.scan(body, (u, phi, jnp.zeros_like(phi)), None, length=seg)
        return u, phi, p, iters, probe(u, p)

    a = time.perf_counter()
    run = jax.jit(segment).lower(u, phi, imm).compile()
    compile_seconds = time.perf_counter() - a

    def say(text):
        if log is not None:
            log(text)

    i0 = zs.index(0.0) if 0.0 in zs else None
    st_idx = [zs.index(z) for z in STATIONS if z in zs]
    units, iters_all = [], []
    seconds, steps, t = 0.0, 0, t0
    p, pr = None, None
    met, steady_at, stopped, prev = 0, None, "t_max", None
    while t < t_max - 1e-9:
        a = time.perf_counter()
        u, phi, p, iters, pr = jax.block_until_ready(run(u, phi, imm))
        unit_seconds = time.perf_counter() - a
        seconds += unit_seconds
        t += seg_t
        steps += seg
        iters_all.append(np.asarray(iters))
        uc = np.asarray(pr["u_c"])
        pc = np.asarray(pr["p_c"])
        cp = 2.0 * (pc - pc[i0]) if i0 is not None else 2.0 * pc
        now = np.concatenate([uc[st_idx], cp[st_idx]])
        row = {"t": t, "seconds": unit_seconds, "cg_mean": float(iters_all[-1].mean()),
               "u_c_stations": uc[st_idx].tolist()}
        if not np.all(np.isfinite(now)):
            stopped = "not finite"
            units.append(row)
            break
        if prev is not None:
            rate = float(np.max(np.abs(now - prev))) / seg_t
            row["change_per_time"] = rate
            met = met + 1 if rate < STEADY else 0
            if met == 0:
                steady_at = None
            elif met >= 3 and steady_at is None:
                steady_at = t
        prev = now
        units.append(row)
        say(f"fda d={d} re={re:g} t={t:.2f} u_c(0)={uc[i0] if i0 is not None else float('nan'):.5f} "
            f"change={row.get('change_per_time', float('nan')):.2e} {unit_seconds:.1f}s cg={row['cg_mean']:.2f}")
        if steady_at is not None and t >= t_min - 1e-9:
            stopped = "steady"
            break
        if budget is not None and time.perf_counter() - clock0 + 1.5 * unit_seconds > budget:
            stopped = "budget"
            break

    it = np.concatenate(iters_all, axis=0)
    mu = poisson_weights(imm, grid)
    live = np.asarray(jnp.logical_not(dead_cells(mu)))
    div = np.asarray(ops.divergence(u, h))[live]
    uc = np.asarray(pr["u_c"])
    pc = np.asarray(pr["p_c"])
    prng = np.asarray(pr["p_ring"])
    flux = np.asarray(pr["flux"])
    pref = pc[i0] if i0 is not None else 0.0
    cp_c = 2.0 * (pc - pref)
    cp_w = 2.0 * (prng - pref)
    profiles = [radial_profile(grid, u[0], z, z_in) for z in PROFILE_STATIONS if z_in < z < z_in + grid.lengths[0]]
    stored, cells = int(np.prod(grid.shape)), int(np.prod(grid.cells))
    finite = bool(np.all(np.isfinite(uc)) and np.all(np.isfinite(pc)) and np.all(np.isfinite(flux)))
    ut, q = u_throat_m_s(re), q_scale_pa(re)
    out = {
        "case": "fda_nozzle_3d.run", "impl": "ref", "convection": convection, "convection_default": convection_option.name(),
        "re": re, "d": d, "h": h, "nu": nu, "z_in": z_in, "z_out": z_in + grid.lengths[0],
        "stored": list(grid.shape), "cells": list(grid.cells), "ghost": list(grid.ghost),
        "stored_count": stored, "cell_count": cells, "multigrid_coarsest": coarsest(grid.shape),
        "wall_shift": wall_shift, "eps_cells": eps_cells, "tol": tol,
        "wall_shift_cells": wall_offset_cells(sigma, eps_cells) if wall_shift else None,
        "dt": dt, "steps_per_unit": per_unit, "segment_steps": seg, "sigma": sigma, "cfl_u_ref": dt * U_REF / h,
        "t_start": t0, "t_end": t, "steps": steps, "steps_before": steps0, "interpolated_start": interpolated,
        "init_from": None if init_from is None else str(init_from),
        "stopped": stopped, "steady_at": steady_at, "steady_threshold": STEADY, "t_min": t_min, "t_max": t_max,
        "seconds": seconds, "compile_seconds": compile_seconds, "measure_seconds": measure_seconds,
        "ms_per_step": 1e3 * seconds / max(steps, 1),
        "ns_per_stored_cell_step": 1e9 * seconds / max(steps * stored, 1),
        "cg_iterations_per_solve_mean": float(it.mean()), "cg_iterations_per_solve_max": int(it.max()),
        "inflow_scale": inflow_scale(grid), "q_nominal": Q_ND,
        "flux_error_max": float(np.max(np.abs(flux / Q_ND - 1.0))),
        "net_outflux": float(net_outflux(u, grid)) / Q_ND,
        "max_div": float(np.max(np.abs(div))) * h,
        "finite": finite, "state_sha256": state_hash(u),
        "probes": {"z": zs, "u_c": uc.tolist(), "cp_centre": cp_c.tolist(), "cp_wall": cp_w.tolist()},
        "stations": {"z": [zs[i] for i in st_idx], "z_m": [zs[i] * D_M for i in st_idx],
                     "u_c": uc[st_idx].tolist(), "u_c_m_s": (uc[st_idx] * ut).tolist(),
                     "cp_centre": cp_c[st_idx].tolist(), "cp_wall": cp_w[st_idx].tolist(),
                     "dp_centre_pa": (cp_c[st_idx] * q).tolist(), "dp_wall_pa": (cp_w[st_idx] * q).tolist()},
        "profiles": profiles, "units": units,
    }
    out["comparison"] = compare(out, re)
    if save_to is not None:
        save_state(save_to, grid, u, phi, t, steps0 + steps, z_in)
        out["saved_to"] = str(save_to)
    if planes_to is not None:
        save_planes(planes_to, grid, u, p, t, z_in)
        out["planes"] = str(planes_to)
    return out


def compare(res: dict, re: float) -> dict | None:
    """The run against ``REFERENCE`` (Re_t 500 only): differences over U_t (centreline, profiles) and C_p."""
    if abs(re - REFERENCE["re"]) > 1e-9:
        return None
    ref = reference_nd(re)
    zs, uc = res["probes"]["z"], res["probes"]["u_c"]
    cpc = res["probes"]["cp_centre"]
    rows = []
    for z, u, ci in ref["centreline"]:
        if z not in zs:
            continue
        ours = uc[zs.index(z)]
        rows.append({"z": z, "z_m": z * D_M, "reference": u, "ours": ours, "diff": ours - u,
                     "ci": ci, "within_ci": None if ci is None else bool(abs(ours - u) <= ci)})
    prof = []
    for pr in res["profiles"]:
        pts = ref["profiles"].get(pr["z"])
        if not pts or not pr["r"]:
            continue
        diffs = [float(np.interp(r, pr["r"], pr["u"])) - u for r, u in pts]
        prof.append({"z": pr["z"], "z_m": pr["z"] * D_M, "r": [r for r, _ in pts], "reference": [u for _, u in pts],
                     "diff": diffs, "max_abs_diff": max(abs(v) for v in diffs)})
    up = [cpc[zs.index(z)] for z in STATIONS[:2] if z in zs]
    cp = ref["cp"]
    pressure = {"ours_upstream": float(np.mean(up)) if up else None,
                "experiment_upstream": cp["experiment_upstream"], "experiment_ci": cp["experiment_upstream_ci"],
                "laminar_cfd_upstream": cp["laminar_cfd_upstream"],
                "throat": [{"z": z, "reference": v, "ours": cpc[zs.index(z)] if z in zs else None}
                           for z, v in cp["experiment_throat"]]}
    with_ci = [r for r in rows if r["ci"] is not None]
    return {"centreline": rows, "centreline_max_abs_diff": max((abs(r["diff"]) for r in rows), default=None),
            "centreline_within_ci": f"{sum(r['within_ci'] for r in with_ci)} of {len(with_ci)}",
            "profiles": prof, "pressure": pressure,
            "units": "lengths over d, velocities over U_t, pressure as C_p = dp / (rho U_t^2 / 2)"}


# ---------------------------------------------------------------- harness entry


KNOBS = {"run": [
    Knob("d", "int", default=16, quick=QUICK["d"], role="resolution", judged_min=16,
         doc="cells per throat diameter (h = d / n)"),
    Knob("re", "float", default=500.0, recorded=(500.0,), regime=lambda re: {"Re": re},
         doc="throat Reynolds number (laminar at 500)"),
    Knob("t_max", "float", default=T_MAX, quick=QUICK["tmax"], role="run",
         doc="time units (d / U_t) at most; the run stops earlier when steady"),
]}


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """The nozzle on one grid (quick: d = 4 in a short box, four steps, on a CPU) with checks: finite,
    the volume flux through every cross-section equal to the inflow's, the divergence at solver tolerance."""
    from fluidcraft.harness import knobs

    k = knobs.values(KNOBS["run"], spec, quick)
    if quick:
        res = simulate(k["d"], k["re"], z_in=QUICK["zin"], z_out=QUICK["zout"], t_max=k["t_max"],
                       t_min=QUICK["tmin"], unit=QUICK["unit"])
    else:
        res = simulate(k["d"], k["re"], t_max=k["t_max"])
    checks = {"finite": res["finite"], "mass": res["flux_error_max"] < 1e-6, "divergence": res["max_div"] < 1e-6}
    if not quick:
        checks["steady"] = res["stopped"] == "steady"
    return {"case": "fda_nozzle_3d.run", "impl": "ref", "quick": quick, "result": res, "checks": checks,
            "passed": all(checks.values())}


CASES = {"run": run}


# ---------------------------------------------------------------- command line


def _flag(v: str) -> bool:
    return v in ("1", "true", "True", "yes")


def parse_spec(spec: str) -> dict:
    """``key=value,...`` with keys d, re, tmax, tmin, shift, zin, zout, unit, eps, tol, init (state file),
    budget (minutes), conv, part (run-name suffix), quick (1: the quick defaults for every key not given)."""
    names = {"d": ("d", int), "re": ("re", float), "tmax": ("t_max", float), "tmin": ("t_min", float),
             "shift": ("wall_shift", _flag), "zin": ("z_in", float), "zout": ("z_out", float),
             "unit": ("unit", float), "eps": ("eps_cells", float), "tol": ("tol", float),
             "init": ("init_from", str), "budget": ("budget", lambda v: 60.0 * float(v)),
             "conv": ("convection", str), "part": ("part", str), "quick": ("quick", _flag)}
    out = {}
    for item in spec.split(","):
        if not item:
            continue
        key, value = item.split("=", 1)
        if key not in names:
            raise SystemExit(f"unknown key {key!r}; keys: {', '.join(names)}")
        name, cast = names[key]
        out[name] = cast(value)
    if out.pop("quick", False):
        for key, name in (("d", "d"), ("zin", "z_in"), ("zout", "z_out"), ("tmax", "t_max"), ("tmin", "t_min"),
                          ("unit", "unit")):
            out.setdefault(name, QUICK[key])
    if "d" not in out:
        raise SystemExit("a run needs d=<cells per throat diameter> (or quick=1)")
    return out


def run_name(opts: dict) -> str:
    """``fda_re<re>_d<d>``, ``_bdim`` without the wall shift, ``_<scheme>`` when the spec names one (``conv``)."""
    name = f"fda_re{opts.get('re', 500.0):g}_d{opts['d']}"
    if not opts.get("wall_shift", True):
        name += "_bdim"
    conv = opts.get("convection")
    return name + (f"_{convection_option.name(conv)}" if conv else "")
