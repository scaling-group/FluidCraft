"""LV: blood flow in a kinematic left ventricle, the wall motion given (heart case stage 1).

The idealized ventricle of Zheng et al. (2012), as reproduced by Lazpita et al. (2024): half a prolate spheroid
(long half axis four times the short one) below a fixed base plane, scaled self-similarly about the centre of the
base so that its volume follows V(t); two tubes from the base to the top side of the domain are the mitral and the
aortic orifice. Each tube is closed by a plug that slides in and out along the tube with the cycle phase. The top side is an
outflow with the backflow option and the balance correction
(:mod:`fluidcraft.ref.prescribed_deforming`); the five other sides are walls.

Units: the mitral tube diameter D = 2.4 cm and the peak mean E-wave velocity U = 0.86 m/s; the period is
T = 1 s = 35.83 D/U. Axis 0 is the long axis (apex low, base high).

The geometry, the wall motion, the reference step (:func:`reference_step`) and the device solver
(:func:`device_solver`) are used by the tests; the device's lockstep against the reference is
``tests/checks/idealized_left_ventricle_lockstep.py``.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import boundary as bd
from fluidcraft.ref import prescribed_deforming as dfm
from fluidcraft.ref.swimmer3d import ellipse_distance
from fluidcraft.ref.grid import Grid


# ------------------------------------------------------------------ the case

T = 0.86 * 1.0 / 0.024                 # the period in D/U (1 s at 0.86 m/s over 2.4 cm)
K_ASPECT = 4.0                          # b = 4 a
ESV = 67.0 / 2.4 ** 3                   # end-systolic volume, D^3 (67 ml)
B_ES = (3.0 * K_ASPECT ** 2 * ESV / (2.0 * math.pi)) ** (1.0 / 3.0)   # long half axis at ESV (Lazpita's formula)
A_ES = B_ES / K_ASPECT
TUBE_LEN = 2.0                          # tubes from the base to the top side, >= 2 D (Lazpita)
MITRAL = {"offset": 0.55 / 2.4, "radius": 0.5}
AORTIC = {"offset": -1.35 / 2.4, "radius": 0.4 / 2.4}
PLUG_MARGIN = 0.06                      # plug radius beyond the tube radius (into the tube wall)
PLUG_LEN = 0.25                         # plug length inside the tube when closed
PLUG_OUT = 0.25                         # plug's lower end above the top side when open
TUBE_BELOW = 0.25                       # the tubes start this far below the base plane (inside the cavity)

# flow pulses: (start, duration) in units of T, peak in D^3 per D/U (positive: filling)
Q_E = math.pi / 4.0                     # mean velocity 1 in the mitral tube
E_WAVE = (0.02, 0.25, Q_E)
A_WAVE = (0.50, 0.14, Q_E / 2.0)        # E/A = 2
_SYS = (0.69, 0.29)
Q_S = (E_WAVE[1] * E_WAVE[2] + A_WAVE[1] * A_WAVE[2]) / _SYS[1]
S_WAVE = (_SYS[0], _SYS[1], -Q_S)
PULSES = (E_WAVE, A_WAVE, S_WAVE)
Q_REF = Q_S                             # max |dV/dt|
# valve ramps (start, width) in units of T: mitral closes, aortic opens / closes, mitral opens
# valve models: "iris" (revision 1, the default) and "plug" (revision 0, the first G1 run). Per model: ramp
# width, mitral closes / opens, aortic opens / closes (starts, units of T).
SCHEDULES = {
    "plug": {"ramp": 0.01, "mitral": (0.665, 0.985), "aortic": (0.655, 0.995)},
    "iris": {"ramp": 0.03, "mitral": (0.66, 0.98), "aortic": (0.64, 0.99)},
    # revision 2 (Zheng's curve): both switches in Zheng's own instants, the isovolumic contraction 0.64-0.675 and the
    # end of ejection at 1.0 (E filling starts at once); the aortic valve closes while E starts
    "iris2": {"ramp": 0.03, "mitral": (0.645, 1.0), "aortic": (0.64, 1.02)},
}
VALVE = "iris"
CURVE = "analytic"                      # "analytic" (revisions 0, 1) or "zheng" (revision 2)
FIRST_HOLE = None                       # revision 2: an opening iris jumps to this inner radius (D) at once
REVISION = 1


def use_revision(n: int) -> None:
    """Set the case revision: 0 plugs, 1 irises, 2 Zheng's curve with irises that
    open with a finite first hole. Call before building a body or a solver (the compiled geometry reads these)."""
    global VALVE, CURVE, FIRST_HOLE, REVISION, NU, Q_REF
    if n not in (0, 1, 2, 3):
        raise ValueError("revision 0, 1, 2 or 3")
    VALVE = {0: "plug", 1: "iris", 2: "iris2", 3: "iris2"}[n]
    CURVE = "zheng" if n >= 2 else "analytic"
    FIRST_HOLE = 0.1 if n >= 2 else None
    REVISION = n                        # 3: revision 2's case on the widened boxes G1w, G2w (LEVELS)
    NU = peak_mitral_velocity() / RE
    Q_REF = Z_S if n >= 2 else Q_S
IRIS_THICK = 0.15                       # iris depth below the top side (G1 4.2 cells, G2 6.3); centred on the top side,
                                        # so a closed iris leaves no fluid pocket between it and the outflow faces
IRIS_OVER = 0.1                         # closed iris: inner radius -IRIS_OVER (no hole on the axis)

RE = 2000.0
NU = 1.0 / RE
EPS_CELLS = 1.0
CONVECTION = "quick"
TOL = 1e-10

# grids: D/h, interior cells (axis 0, 1, 2), ghost layers (stored axes 1, 2 multiples of 32)
LEVELS = {
    "dev": (13, (82, 30, 30), (3, 1, 1)),
    "G1": (28, (180, 62, 62), (2, 1, 1)),
    "G2": (42, (264, 94, 94), (4, 1, 1)),
    # diagnostic only (not a criterion grid): G1 with axis 0 stored as 192 = 3 x 2^6, so that the hierarchy coarsens
    # axis 0 down to 12 cells like the others (G1 stops at 23); 0.14 D more room below the apex
    "G1b": (28, (188, 62, 62), (2, 1, 1)),
    # revision 3: the same D/h with the box enlarged, so that Zheng's end-diastolic ellipsoid
    # (diameter 2.16 D, apex 4.32 D below the base) clears the side and bottom walls by >= 3 cells of G1 (0.107 D):
    # sides G1w 16.8 / G2w 17.6 cells, bottom G1w 11.1 / G2w 10.6 cells
    "G1w": (28, (188, 94, 94), (2, 1, 1)),
    "G2w": (42, (276, 126, 126), (2, 1, 1)),
    # G3: D/h 63, h ratio 1.5 to G2w; the sides 190 cells = 3.016 D (G2w 3.0 D),
    # axis 0 412 cells = 6.540 D (G2w 6.571 D; stored 416 = 13 x 32), so the apex clears the bottom by 13.9 cells
    "G3": (63, (412, 190, 190), (2, 1, 1)),
}


def _pulse_volume(phase, start, tau, peak):
    """The volume of one sin^2 pulse delivered by ``phase`` (in units of T), times T (D^3)."""
    x = jnp.clip((phase - start) / tau, 0.0, 1.0)
    return peak * T * tau * (0.5 * x - jnp.sin(2.0 * jnp.pi * x) / (4.0 * jnp.pi))


# Zheng et al. (2012), figure 1(c), digitized: E and A as sin^2 pulses over
# [0, 0.305] and [0.495, 0.639] s with E/A = 1.92; ejection from 0.675 s, a quarter sin^2 to the minimum
# -454 ml/s at 0.80 s, then -454 (1 - x)^0.8 back to zero at 1.0 s (x over 0.80-1.0). The figure's ejection holds
# 78.8 ml; the filling peaks are scaled so that filling equals ejection (E 415, A 216 ml/s; EDV 146 ml as the text).
ML_PER_S = 2.4 ** 2 * 86.0              # one D^2 U in ml/s
Z_E_WAVE = (0.0, 0.305)
Z_A_WAVE = (0.495, 0.144)
Z_EA = 1.92
Z_RISE = (0.675, 0.125)
Z_DECAY = (0.80, 0.20, 0.8)            # start, duration, exponent
Z_S = 454.0 / ML_PER_S                 # peak ejection rate, D^2 U
_Z_SYS = Z_S * (Z_RISE[1] / 2.0 + Z_DECAY[1] / (1.0 + Z_DECAY[2]))
Z_E = _Z_SYS / (Z_E_WAVE[1] / 2.0 + Z_A_WAVE[1] / (2.0 * Z_EA))
Z_A = Z_E / Z_EA


def _zheng_volume(phase):
    v = _pulse_volume(phase, Z_E_WAVE[0], Z_E_WAVE[1], Z_E) + _pulse_volume(phase, Z_A_WAVE[0], Z_A_WAVE[1], Z_A)
    x = jnp.clip((phase - Z_RISE[0]) / Z_RISE[1], 0.0, 1.0)
    v = v - Z_S * T * Z_RISE[1] * (0.5 * x - jnp.sin(jnp.pi * x) / (2.0 * jnp.pi))
    y = jnp.clip((phase - Z_DECAY[0]) / Z_DECAY[1], 0.0, 1.0)
    q = 1.0 + Z_DECAY[2]
    return v - Z_S * T * Z_DECAY[1] * (1.0 - (1.0 - y) ** q) / q


def volume(t):
    """V(t) in D^3: ESV plus the pulses delivered so far in the cycle (periodic, back to ESV at the cycle's end)."""
    phase = jnp.mod(jnp.asarray(t) / T, 1.0)
    if CURVE == "zheng":
        return ESV + _zheng_volume(phase)
    return ESV + sum(_pulse_volume(phase, *p) for p in PULSES)


def peak_mitral_velocity() -> float:
    """The peak E-wave mean velocity in the mitral tube, U (Re = this D / nu)."""
    return (Z_E if CURVE == "zheng" else Q_E) / (math.pi * MITRAL["radius"] ** 2)


def flow_rate(t):
    """dV/dt, exact (the derivative of :func:`volume`)."""
    return jax.jvp(volume, (jnp.asarray(t, dtype=jnp.float64),), (jnp.asarray(1.0, dtype=jnp.float64),))[1]


def end_diastolic_volume() -> float:
    if CURVE == "zheng":
        return ESV + T * (Z_E_WAVE[1] * Z_E + Z_A_WAVE[1] * Z_A) / 2.0
    return ESV + T * (E_WAVE[1] * E_WAVE[2] + A_WAVE[1] * A_WAVE[2]) / 2.0


def _ramp(x):
    x = jnp.clip(x, 0.0, 1.0)
    return jnp.sin(0.5 * jnp.pi * x) ** 2


def opening(t, valve: str | None = None):
    """``(mitral, aortic)`` opening in [0, 1] at time ``t`` (1: open) for the valve model's schedule."""
    sc = SCHEDULES[valve or VALVE]
    ramp = sc["ramp"]
    phase = jnp.mod(jnp.asarray(t) / T, 1.0)
    wrapped = jnp.where(phase < 0.5, phase + 1.0, phase)     # ramps that cross the cycle's end
    m_close, m_open = sc["mitral"]
    a_open, a_close = sc["aortic"]
    mitral = jnp.where(wrapped < m_open, 1.0 - _ramp((wrapped - m_close) / ramp), _ramp((wrapped - m_open) / ramp))
    aortic = jnp.where(wrapped < a_close, _ramp((wrapped - a_open) / ramp), 1.0 - _ramp((wrapped - a_close) / ramp))
    return mitral, aortic


def geometry(level: str) -> dict:
    """The grid and the positions of the case on a level of :data:`LEVELS`."""
    per_d, cells, ghost = LEVELS[level]
    h = 1.0 / per_d
    grid = Grid.bounded(cells, h, ghost=ghost)
    top = cells[0] * h
    base = top - TUBE_LEN
    c1, c2 = 0.5 * cells[1] * h, 0.5 * cells[2] * h
    return {"grid": grid, "h": h, "top": top, "base": base, "c1": c1, "c2": c2, "per_d": per_d}


def _spheroid(geo):
    zb, c1, c2 = geo["base"], geo["c1"], geo["c2"]

    def part(points, t):
        s = (volume(t) / ESV) ** (1.0 / 3.0)
        rate = flow_rate(t) / (3.0 * volume(t))               # s'/s
        a, c = A_ES * s, B_ES * s
        z, y, x = points[0] - zb, points[1] - c1, points[2] - c2
        rho = jnp.sqrt(y * y + x * x)
        dist, (qr, qz) = ellipse_distance(rho, z, a, c)
        inside = (rho / a) ** 2 + (z / c) ** 2 < 1.0
        sgn = jnp.where(inside, 1.0, -1.0)
        dr, dz = rho - qr, z - qz
        nrm = jnp.hypot(dr, dz)
        # on the surface: the implicit gradient, pointing inside
        gr, gz = -rho / (a * a), -z / (c * c)
        gn = jnp.hypot(gr, gz)
        tiny = nrm < 1e-12
        nr = jnp.where(tiny, gr / jnp.where(gn > 0.0, gn, 1.0), sgn * dr / jnp.where(tiny, 1.0, nrm))
        nz = jnp.where(tiny, gz / jnp.where(gn > 0.0, gn, 1.0), sgn * dz / jnp.where(tiny, 1.0, nrm))
        rs = jnp.where(rho > 0.0, rho, 1.0)
        normal = (nz, jnp.where(rho > 0.0, nr * y / rs, 0.0), jnp.where(rho > 0.0, nr * x / rs, 0.0))
        return sgn * dist, normal, (rate * z, rate * y, rate * x)

    return part


def _base_plane(geo):
    zb = geo["base"]

    def part(points, t):
        zero = jnp.zeros_like(points[0])
        return zb - points[0], (zero - 1.0, zero, zero), (zero, zero, zero)

    return part


def _cylinder(geo, valve, radius, start=None, speed=None):
    """Fluid inside the cylinder about the tube axis above ``start(t)`` (fluid part); velocity ``speed(t)`` along 0."""
    c1, c2 = geo["c1"] + valve["offset"], geo["c2"]

    def part(points, t):
        y, x = points[1] - c1, points[2] - c2
        rho = jnp.sqrt(y * y + x * x)
        rs = jnp.where(rho > 0.0, rho, 1.0)
        zero = jnp.zeros_like(points[0])
        lo = start(t)
        v = speed(t) + zero
        radial = (radius - rho, (zero, -y / rs, -x / rs), (v, zero, zero))
        axial = (points[0] - lo, (zero + 1.0, zero, zero), (v, zero, zero))
        return dfm.intersect(lambda p, tt: radial, lambda p, tt: axial)(points, t)

    return part


def _plug_start(geo, which):
    def lo(t):
        o = opening(t, "plug")[which]
        return geo["top"] - PLUG_LEN + o * (PLUG_LEN + PLUG_OUT)
    return lo


def _iris(geo, which, valve):
    """The iris of a tube as a solid part (positive inside): an annular slab about the tube's axis between the inner
    radius r(t) and the tube radius plus PLUG_MARGIN, its material moving radially at r'(t); r = R + margin when
    open, -IRIS_OVER when closed."""
    c1, c2 = geo["c1"] + valve["offset"], geo["c2"]
    zc = geo["top"]
    outer = valve["radius"] + PLUG_MARGIN

    def r_in(t):
        o = opening(t)[which]
        if FIRST_HOLE is None:
            return o * (outer + IRIS_OVER) - IRIS_OVER
        # revision 2: closed (-IRIS_OVER) at o = 0; any o > 0 opens a hole of at least FIRST_HOLE at once (an
        # impulsive step of the geometry, so that no weakly linked column of cells forms on the axis)
        return jnp.where(o > 0.0, FIRST_HOLE + o * (outer - FIRST_HOLE), -IRIS_OVER)

    def part(points, t):
        y, x = points[1] - c1, points[2] - c2
        rho = jnp.sqrt(y * y + x * x)
        rs = jnp.where(rho > 0.0, rho, 1.0)
        er = (jnp.zeros_like(rho), y / rs, x / rs)
        zero = jnp.zeros_like(rho)
        r, dr = jax.jvp(r_in, (jnp.asarray(t, dtype=jnp.float64),), (jnp.asarray(1.0, dtype=jnp.float64),))
        v = (zero, dr * er[1], dr * er[2])
        dz = points[0] - zc
        slab = (IRIS_THICK - jnp.abs(dz), (-jnp.sign(dz), zero, zero), v)
        out_ = (outer - rho, tuple(-c for c in er), v)
        inn = (rho - r, er, v)
        return dfm.intersect(lambda p, tt: slab, lambda p, tt: out_, lambda p, tt: inn)(points, t)

    return part


def lv_body(geo, valve: str | None = None):
    """The fluid region at time t: (spheroid below the base) or either tube, outside both valves (plugs or irises)."""
    valve = valve or VALVE
    cavity = dfm.intersect(_spheroid(geo), _base_plane(geo))
    tubes = []
    plugs = []
    for which, vv in enumerate((MITRAL, AORTIC)):
        below = geo["base"] - TUBE_BELOW
        tubes.append(_cylinder(geo, vv, vv["radius"], start=lambda t, b=below: b,
                               speed=lambda t: jnp.asarray(0.0)))
        if valve in ("iris", "iris2"):
            plugs.append(dfm.solid(_iris(geo, which, vv)))
            continue
        lo = _plug_start(geo, which)
        speed = lambda t, lo=lo: jax.jvp(lo, (jnp.asarray(t, dtype=jnp.float64),),
                                         (jnp.asarray(1.0, dtype=jnp.float64),))[1]
        plugs.append(dfm.solid(_cylinder(geo, vv, vv["radius"] + PLUG_MARGIN, start=lo, speed=speed)))
    return dfm.intersect(dfm.union(cavity, *tubes), *plugs)


def conditions():
    wall = bd.Side("wall")
    return ((wall, bd.Side("outflow", speed=1.0, backflow=True)), (wall, wall), (wall, wall))


def time_step(h: float) -> float:
    """Courant 0.3 on the aortic jet at the peak of ejection: 0.03 h for revisions 0 and 1 (9.9 U),
    0.3 h over the jet of Zheng's curve for revision 2 (10.5 U)."""
    if REVISION < 2:
        return 0.03 * h
    return 0.3 * h * math.pi * AORTIC["radius"] ** 2 / Z_S


# ------------------------------------------------------------------ the reference layer (L1)

def reference_step(level: str = "dev", outflow: str = "balance"):
    geo = geometry(level)
    grid = geo["grid"]
    step = dfm.make_deforming_step(grid, NU, time_step(geo["h"]), conditions(), lv_body(geo), EPS_CELLS,
                                   convection=CONVECTION, tol=TOL, outflow=outflow)
    return geo, step


# ------------------------------------------------------------------ the device (L2)

def device_solver(level: str = "dev", t0: float = 0.0, host: bool = False, device_copy: bool = False,
                  mg_dtype=np.float64, hist_cap: int = 65536, valve: str | None = None, maxiter: int = 500):
    from fluidcraft.cuda.deform3d import Deform3D

    geo = geometry(level)
    dev = Deform3D(geo["grid"], NU, time_step(geo["h"]), conditions(), lv_body(geo, valve), eps_cells=EPS_CELLS,
                   convection=CONVECTION, tol=TOL, mg_dtype=mg_dtype, host=host, t0=t0, device_copy=device_copy,
                   hist_cap=hist_cap, maxiter=maxiter)
    return geo, dev
