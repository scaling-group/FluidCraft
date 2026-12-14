"""FOIL: a rigid 2D foil in prescribed pitch and heave in a uniform stream (thrust, lift, moment, power).

Units: chord c = 1, free stream U = 1 along +x, rho = 1, nu = U c / Re, time in c / U. Forces per unit span
over rho U^2 c / 2, the moment over rho U^2 c^2 / 2, the power over rho U^3 c / 2.

Shapes, in the body frame (leading edge at the origin, chord along +x):

* ``ellipse``: semi-axes c / 2 and ``thickness`` c / 2, centre at x = c / 2. The signed distance is exact: the
  nearest point on the ellipse is the root of Eberly's one-dimensional equation, found by a fixed number of
  bisections (``ELLIPSE_BISECTIONS``), so it is traced inside the compiled step.
* ``naca0012``: y_t = 5 t (0.2969 sqrt(x) - 0.1260 x - 0.3516 x^2 + 0.2843 x^3 + a4 x^4), t = ``thickness``;
  ``te="sharp"`` (a4 = -0.1036, closed) or ``"blunt"`` (a4 = -0.1015, base 0.00252 c thick). With x = s^2 the
  outline is a polynomial in s; the nearest point is the best of ``NACA_SAMPLES`` samples of s refined by
  safeguarded Newton steps (``NACA_NEWTON``), and for the blunt edge the nearest point of the base segment.

On the grid the shape is evaluated only in the fixed block of cells the body can reach over its motion plus a
margin (:func:`window`); outside it the distance is a constant beyond the BDIM band and the ownership bound, so
the iterations cost a few per cent of the grid whatever the size of the box.

Kinematics (``Kinematics``), nose-up pitch angle theta about the pivot at ``pivot`` c from the leading edge:

    y(t) = heave sin(w t),      theta(t) = bias + pitch sin(w t + phase),      w = 2 pi f,

so ``phase`` is how far the pitch is ahead of the heave (90 deg: theta = bias + pitch cos(w t), as Dong et al.).
The frequency comes from ``k`` (f = k U / (2 pi c)) when given, else from the Strouhal number ``st``: with
``st_on="heave"`` St = 2 heave f / U, with ``"te"`` St = f A / U, A the peak-to-peak excursion of the trailing
edge. The body turns about the pivot; in the counter-clockwise convention of the solver its angle is -theta.

Domain: a box from ``up`` c ahead of the pivot to ``down`` c behind it, ``half`` c above and below, on a uniform
grid of ``d`` cells per chord: uniform inflow (U, 0), convective outflow (speed U), free-slip sides (as B18 and
B22). The fluid starts as the free stream; the motion starts at t = ``t0`` periods (``t0 = -0.25`` with the
Dong kinematics starts the foil at its lowest point, as the paper's text says; the start sets the side a
deflected 2D wake goes to).

Step and forces: :func:`fluidcraft.ref.prescribed_rigid.make_prescribed_step` with the shape turned by
``orientation`` (gap G1 of the propulsion case notes: the signed distance evaluated in the body frame, surface
velocity V + Omega x r, impulse and inertia about the pivot). The force of the fluid on the body is

    F = -Q / dt + (M1 q1 - M0 q0) / dt,     moment: also - (V_y P_x - V_x P_y) at the middle of the step,

with Q the generalized impulse of the step, M the discrete inertia of the field inside the body at the start
(0) and the end (1) of the step, q = (V_x, V_y, Omega) and P = M q its momentum; the last term is the change
of the rotation mode, whose lever arms move with the pivot. Thrust T = -F_x, lift L = F_y, the moment is
reported nose up. Input power (by the foil to the fluid) P_in = -(F_y dy/dt + M_ccw Omega), evaluated at the
middle of the step where the force is centred; output power T U; efficiency eta = mean(T) U / mean(P_in)
(Dong et al. eq. 2.13; Lewin & Haj-Hariri's -W_o / W_i; Senturk & Smits' C_T / C_P).

Statistics: cycles are counted from the start; per cycle the means of C_T, C_L, C_M, C_P, the rms of C_L
and eta of the cycle; the window is the last ``avg`` cycles. ``convergence`` gives the change of the cycle
means between the last two cycles and between the last cycle and the window.

The case is ``fluidcraft score foil_pitch_heave_2d.run`` (:func:`run`, knobs :data:`KNOBS`).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import ops
from fluidcraft.ref.boundary import Side, make_fill, poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells
from fluidcraft.ref.prescribed_rigid import PrescribedBody, make_prescribed_step
from fluidcraft.cases.common import convection_scheme as convection_option
from fluidcraft.cases.common import field_snapshots

U = 1.0
CHORD = 1.0
NACA_COEFFS = (0.2969, -0.1260, -0.3516, 0.2843)
NACA_A4 = {"sharp": -0.1036, "blunt": -0.1015}
ELLIPSE_BISECTIONS = 64        # bracket widths up to 1e3 resolved to double precision
NACA_SAMPLES = 65              # samples of s = sqrt(x / c) on [0, 1]
NACA_NEWTON = 8
EPS_CELLS = 1.0
CFL = 0.25                     # dt <= CFL h / (U + largest surface speed of the motion)
SIGMA_MAX = 0.125              # nu dt / h^2 (explicit diffusion of the Heun step)
BLOCKS_PER_CYCLE = 20          # the march is read back every 1/20 of a cycle
# Stored sizes coarsen to at most this many cells per direction. The moving body rebuilds the hierarchy and inverts
# the coarsest level densely every step: on a CPU at c/h 16, 17 x 25 coarsest cells cost 285 ms per step and 10 x 7
# cost 15 ms, so dead padding cells are cheaper than a large coarsest level (B18 found the same on the GPU).
COARSEST_SIDE = 8
SHAPES = ("ellipse", "naca0012")
ST_ON = ("heave", "te")

# Presets: the kinematics and shapes of the three sources. Every entry can be overridden by a key of the spec.
PRESETS = {
    # Dong, Mittal & Najjar (2006), J. Fluid Mech. 566, 309-343, section 2.3, eqs 2.10-2.11, table 1: the 2D
    # foil (AR infinite), ellipse 0.12 c, pitch about the centre leading the heave by 90 deg.
    "dong": {"shape": "ellipse", "thickness": 0.12, "pivot": 0.5, "heave": 0.5, "pitch": 30.0, "bias": 0.0,
             "phase": 90.0, "re": 200.0, "st": 0.6, "st_on": "heave", "k": None, "t0": -0.25, "te": "sharp"},
    # Senturk & Smits (2019), AIAA J. 57(7), 2663-2669, section II: NACA 0012 pitching about c / 4, 8 deg;
    # St = f A / U with A the trailing-edge excursion (peak to peak).
    "senturk": {"shape": "naca0012", "thickness": 0.12, "pivot": 0.25, "heave": 0.0, "pitch": 8.0, "bias": 0.0,
                "phase": 0.0, "re": 1000.0, "st": 0.3, "st_on": "te", "k": None, "t0": 0.0, "te": "sharp"},
    # Lewin & Haj-Hariri (2003), J. Fluid Mech. 492, 339-362, section 4.1: pure heave Y0 / c = h sin(k t U / c),
    # Re 500. Their section is a Joukowski airfoil whose thickness the text does not give; NACA 0012 stands in
    # (efficiency is the quantity compared). Default point: kh = 0.8 at k = 4 (h = 0.2).
    "lewin": {"shape": "naca0012", "thickness": 0.12, "pivot": 0.25, "heave": 0.2, "pitch": 0.0, "bias": 0.0,
              "phase": 0.0, "re": 500.0, "st": None, "st_on": "heave", "k": 4.0, "t0": 0.0, "te": "sharp"},
}

# Reference values (numbers only; sources cited). (T) printed in the text, (F) read from a figure by eye with
# the stated precision, (fit) evaluated from the authors' fitted formulas, not their data points.
REFERENCE = {
    "dong": {
        "source": "Dong, Mittal & Najjar 2006, J. Fluid Mech. 566, 309-343: 2D foil (AR infinite), Re 200, bias 0",
        # mean C_T: (T) 0.91 at St 0.6 (p. 316), the rest (F) figure 22(a), +-0.05
        "c_t": {0.4: 0.2, 0.6: 0.91, 0.7: 1.33, 0.8: 1.83, 1.0: 3.6, 1.2: 5.5},
        # eta: (F) figure 22(b), +-0.01
        "eta": {0.4: 0.185, 0.5: 0.258, 0.6: 0.260, 0.7: 0.243, 0.8: 0.223, 1.0: 0.190, 1.2: 0.162},
        "st_peak_eta": 0.53,        # (T) p. 338
        "note": "mean lift: only that it is much smaller than the mean thrust (T, p. 323, deflected wake)",
    },
    "senturk": {
        "source": "Senturk & Smits 2019, AIAA J. 57(7), 2663-2669, eqs 3-6 (fits; pitch 8 deg about c/4)",
        "fit": "C_D = 0.0185 + 4.6 Re^-0.5, beta = 2.9 - 24 Re^-0.5, eps = 7.1 - 24 Re^-0.5, "
               "C_T = beta St^2 - C_D, C_P = eps St^2 f c / U, eta = C_T / C_P",
    },
    "lewin": {
        "source": "Lewin & Haj-Hariri 2003, J. Fluid Mech. 492, 339-362, figure 13 (F, eta +-0.003), Re 500, "
                  "Joukowski section (thickness not given; NACA 0012 here)",
        # eta by kh, then k
        "eta": {0.8: {2.0: 0.029, 3.333: 0.024, 4.0: 0.045, 5.333: 0.036, 6.667: 0.033, 8.0: 0.029, 10.0: 0.018},
                1.0: {3.0: 0.058, 3.333: 0.040, 4.0: 0.065, 5.0: 0.065, 5.333: 0.099, 5.714: 0.098, 6.667: 0.088,
                      8.0: 0.078, 10.0: 0.063}},
        "note": "kh = 0.8 periodic and symmetric for every k; kh = 1.0 asymmetric at k = 5.714 (their figs 2, 9)",
    },
}


# --------------------------------------------------------------------------- shapes (body frame)

def _naca_y(s, t, a4):
    """Half thickness at x = s^2 and its first two derivatives in s."""
    a0, a1, a2, a3 = NACA_COEFFS
    k = 5.0 * t
    y = k * (a0 * s + a1 * s ** 2 + a2 * s ** 4 + a3 * s ** 6 + a4 * s ** 8)
    y1 = k * (a0 + 2 * a1 * s + 4 * a2 * s ** 3 + 6 * a3 * s ** 5 + 8 * a4 * s ** 7)
    y2 = k * (2 * a1 + 12 * a2 * s ** 2 + 30 * a3 * s ** 4 + 56 * a4 * s ** 6)
    return y, y1, y2


def naca_half_thickness(x, thickness: float = 0.12, te: str = "sharp"):
    """y_t(x) of the four-digit section (x in chords, clipped to [0, 1])."""
    s = jnp.sqrt(jnp.clip(jnp.asarray(x), 0.0, 1.0))
    return _naca_y(s, thickness, NACA_A4[te])[0]


def naca_sdf(x, y, thickness: float = 0.12, te: str = "sharp"):
    """``(d, n_x, n_y)`` of the NACA 00tt section at body-frame points: d < 0 inside, n the outward normal."""
    a4 = NACA_A4[te]
    px, q = x, jnp.abs(y)

    def dist2(s):
        yy = _naca_y(s, thickness, a4)[0]
        return (s * s - px) ** 2 + (yy - q) ** 2

    def sample(k, best):
        s_best, d_best = best
        sk = k / (NACA_SAMPLES - 1.0)
        dk = dist2(sk)
        take = dk < d_best
        return jnp.where(take, sk, s_best), jnp.where(take, dk, d_best)

    s0 = jnp.zeros_like(px)
    s, d2 = jax.lax.fori_loop(1, NACA_SAMPLES, sample, (s0, dist2(s0)))

    def newton(_, best):
        s_best, d_best = best
        yy, y1, y2 = _naca_y(s_best, thickness, a4)
        g = 2.0 * (s_best * s_best - px) * 2.0 * s_best + 2.0 * (yy - q) * y1
        hh = 2.0 * (4.0 * s_best * s_best + 2.0 * (s_best * s_best - px) + y1 * y1 + (yy - q) * y2)
        step = jnp.where(hh > 0.0, g / jnp.where(hh > 0.0, hh, 1.0), 0.0)
        step = jnp.clip(step, -1.0 / (NACA_SAMPLES - 1.0), 1.0 / (NACA_SAMPLES - 1.0))
        s_new = jnp.clip(s_best - step, 0.0, 1.0)
        d_new = dist2(s_new)
        take = d_new < d_best
        return jnp.where(take, s_new, s_best), jnp.where(take, d_new, d_best)

    s, d2 = jax.lax.fori_loop(0, NACA_NEWTON, newton, (s, d2))
    yy, y1, _ = _naca_y(s, thickness, a4)
    cx, cy = s * s, yy
    # outward normal of the upper surface at the nearest point: (-dy/ds, dx/ds) normalised
    tx, ty = 2.0 * s, y1
    tn = jnp.hypot(tx, ty)
    fx, fy = -ty / tn, tx / tn
    y_te = 5.0 * thickness * (sum(NACA_COEFFS) + a4)          # half thickness at the trailing edge
    if y_te > 1e-12:                                          # the base of a blunt trailing edge
        by = jnp.clip(q, 0.0, y_te)
        db2 = (px - 1.0) ** 2 + (q - by) ** 2
        base = db2 < d2
        cx, cy = jnp.where(base, 1.0, cx), jnp.where(base, by, cy)
        fx, fy = jnp.where(base, 1.0, fx), jnp.where(base, 0.0, fy)
        d2 = jnp.where(base, db2, d2)
    d = jnp.sqrt(d2)
    inside = (px > 0.0) & (px < 1.0) & (q < naca_half_thickness(px, thickness, te))
    sign = jnp.where(inside, -1.0, 1.0)
    safe = jnp.where(d > 1e-12, d, 1.0)
    nx = jnp.where(d > 1e-12, sign * (px - cx) / safe, fx)
    ny = jnp.where(d > 1e-12, sign * (q - cy) / safe, fy)
    ny = jnp.where(y < 0.0, -ny, ny)
    ny = jnp.where(q < 1e-12 * thickness, 0.0, ny)    # on the chord line: the mean of the two mirror normals
    return sign * d, nx, ny


def ellipse_sdf(x, y, thickness: float = 0.12):
    """``(d, n_x, n_y)`` of the ellipse with semi-axes 1/2 and ``thickness`` / 2 centred at (1/2, 0).

    Exact distance (D. Eberly, "Distance from a point to an ellipse", the robust bisection form): for a point
    (p, q) of the first quadrant, the nearest point is (r0 p / (s + r0), q / (s + 1)) with r0 = (a / b)^2 and s
    the root of (r0 z0 / (s + r0))^2 + (z1 / (s + 1))^2 = 1, z = (p / a, q / b). On the major axis inside the
    focal segment the nearest point leaves the axis and is closed form.
    """
    a, b = 0.5 * CHORD, 0.5 * thickness * CHORD
    px, py = jnp.abs(x - a), jnp.abs(y)
    z0, z1 = px / a, py / b
    g = z0 * z0 + z1 * z1 - 1.0
    r0 = (a / b) ** 2
    n0 = r0 * z0
    lo = z1 - 1.0
    hi = jnp.where(g < 0.0, 0.0, jnp.hypot(n0, z1) - 1.0)

    def bisect(_, bracket):
        lo, hi = bracket
        s = 0.5 * (lo + hi)
        f = (n0 / (s + r0)) ** 2 + (z1 / (s + 1.0)) ** 2 - 1.0
        return jnp.where(f > 0.0, s, lo), jnp.where(f > 0.0, hi, s)

    lo, hi = jax.lax.fori_loop(0, ELLIPSE_BISECTIONS, bisect, (lo, hi))
    s = 0.5 * (lo + hi)
    x0 = r0 * px / (s + r0)
    x1 = py / jnp.where(s + 1.0 > 0.0, s + 1.0, 1.0)
    # on the axis (q = 0): inside the evolute's cusp the nearest point is off the axis
    focal = (a * a - b * b) / a
    on_axis = py < 1e-12 * b
    ax0 = jnp.where(px < focal, a * a * px / (a * a - b * b), a)
    ax1 = jnp.where(px < focal, b * jnp.sqrt(jnp.clip(1.0 - (ax0 / a) ** 2, 0.0, 1.0)), 0.0)
    x0, x1 = jnp.where(on_axis, ax0, x0), jnp.where(on_axis, ax1, x1)
    d = jnp.hypot(px - x0, py - x1)
    sign = jnp.where(z0 * z0 + z1 * z1 < 1.0, -1.0, 1.0)
    gx, gy = x0 / (a * a), x1 / (b * b)
    gn = jnp.hypot(gx, gy)
    gn = jnp.where(gn > 0.0, gn, 1.0)
    nx = jnp.where(x - a < 0.0, -gx / gn, gx / gn)
    ny = jnp.where(y < 0.0, -gy / gn, gy / gn)
    ny = jnp.where(on_axis, 0.0, ny)          # on the axis: the mean of the two mirror normals (symmetric)
    return sign * d, nx, ny


def body_frame_sdf(shape: str, thickness: float, te: str = "sharp"):
    """``f(x, y) -> (d, n_x, n_y)`` of a shape in its body frame (leading edge at the origin)."""
    if shape == "ellipse":
        return lambda x, y: ellipse_sdf(x, y, thickness)
    if shape == "naca0012":
        if te not in NACA_A4:
            raise ValueError(f"te must be one of {sorted(NACA_A4)}, got {te!r}")
        return lambda x, y: naca_sdf(x, y, thickness, te)
    raise ValueError(f"unknown shape {shape!r}; have {SHAPES}")


def oriented_sdf(local, pivot: float):
    """``sdf(points, xc, angle)`` of a shape turned counter-clockwise by ``angle`` about ``xc``, where its
    body-frame point (``pivot``, 0) sits (the form :class:`fluidcraft.ref.prescribed_rigid.PrescribedBody` takes)."""

    def sdf(points, xc, angle):
        c, s = jnp.cos(angle), jnp.sin(angle)
        rx, ry = points[0] - xc[0], points[1] - xc[1]
        bx = pivot + c * rx + s * ry                          # R(-angle) (p - xc) + (pivot, 0)
        by = -s * rx + c * ry
        d, nx, ny = local(bx, by)
        return d, (c * nx - s * ny, s * nx + c * ny)          # R(angle) n

    return sdf


def windowed(sdf, shape, block, far: float):
    """``sdf`` evaluated only on the index ``block = ((i0, i1), (j0, j1))`` of arrays of the grid's ``shape``; the
    rest gets the distance ``far`` and the normal (1, 0). Points of any other shape are evaluated whole."""
    (i0, i1), (j0, j1) = block
    shape = tuple(shape)

    def out(points, xc, angle):
        if tuple(jnp.shape(points[0])) != shape:
            return sdf(points, xc, angle)
        d, (nx, ny) = sdf(tuple(c[i0:i1, j0:j1] for c in points), xc, angle)
        full = jnp.full(shape, far, dtype=d.dtype).at[i0:i1, j0:j1].set(d)
        fx = jnp.ones(shape, dtype=d.dtype).at[i0:i1, j0:j1].set(nx)
        fy = jnp.zeros(shape, dtype=d.dtype).at[i0:i1, j0:j1].set(ny)
        return full, (fx, fy)

    return out


def window(grid: Grid, p: dict, pivot_rest) -> tuple[tuple, float]:
    """``(block, far)``: the stored cells within ``reach`` of the pivot's rest position plus ``far`` (the ownership
    bound and three cells), widened by two cells; every point outside is farther than ``far - h`` from the body."""
    h = grid.h
    rx, ry = reach(p)
    far = own_margin(h) + 3.0 * h
    block = []
    for d, (centre, r) in enumerate(zip(pivot_rest, (rx, ry))):
        g, n = grid.ghost[d], grid.shape[d]
        lo = int(math.floor((centre - r - far) / h + g)) - 2
        hi = int(math.ceil((centre + r + far) / h + g)) + 2
        block.append((max(lo, 0), min(hi, n)))
    return tuple(block), far


# --------------------------------------------------------------------------- kinematics

@dataclass(frozen=True)
class Kinematics:
    """Heave ``heave`` sin(w t) and nose-up pitch ``bias + pitch sin(w t + phase)`` (degrees), f in U / c."""

    heave: float
    pitch: float
    bias: float
    phase: float
    f: float
    pivot: float

    @property
    def omega(self) -> float:
        return 2.0 * math.pi * self.f

    @property
    def period(self) -> float:
        return 1.0 / self.f

    def y(self, t):
        return self.heave * jnp.sin(self.omega * t)

    def ydot(self, t):
        return self.heave * self.omega * jnp.cos(self.omega * t)

    def theta(self, t):
        """Nose-up pitch angle in radians."""
        return math.radians(self.bias) + math.radians(self.pitch) * jnp.sin(self.omega * t
                                                                            + math.radians(self.phase))

    def thetadot(self, t):
        return math.radians(self.pitch) * self.omega * jnp.cos(self.omega * t + math.radians(self.phase))

    def surface_speed(self) -> float:
        """Upper bound of the speed of any point of the body (heave plus the pitch rate times the longer arm)."""
        arm = max(self.pivot, CHORD - self.pivot)
        return abs(self.heave) * self.omega + math.radians(abs(self.pitch)) * self.omega * arm


def te_excursion(heave: float, pitch: float, bias: float, phase: float, pivot: float, n: int = 4096) -> float:
    """Peak-to-peak excursion of the trailing edge over a cycle (in c), y - (c - pivot) sin(theta)."""
    wt = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    th = math.radians(bias) + math.radians(pitch) * np.sin(wt + math.radians(phase))
    yte = heave * np.sin(wt) - (CHORD - pivot) * np.sin(th)
    return float(yte.max() - yte.min())


def frequency(p: dict) -> float:
    """f c / U from ``k`` or from ``st`` (``st_on``)."""
    if p.get("k") is not None:
        return float(p["k"]) * U / (2.0 * math.pi * CHORD)
    if p.get("st") is None:
        raise ValueError("give st or k")
    if p["st_on"] == "heave":
        if p["heave"] <= 0.0:
            raise ValueError("st_on=heave needs a heave amplitude")
        return float(p["st"]) * U / (2.0 * p["heave"])
    if p["st_on"] == "te":
        a = te_excursion(p["heave"], p["pitch"], p["bias"], p["phase"], p["pivot"])
        if a <= 0.0:
            raise ValueError("st_on=te needs a motion of the trailing edge")
        return float(p["st"]) * U / a
    raise ValueError(f"st_on must be one of {ST_ON}")


def kinematics(p: dict) -> Kinematics:
    return Kinematics(float(p["heave"]), float(p["pitch"]), float(p["bias"]), float(p["phase"]), frequency(p),
                      float(p["pivot"]))


def make_body(p: dict, pivot_rest, grid: Grid | None = None) -> tuple[PrescribedBody, Kinematics]:
    """The prescribed body of a parameter set; ``pivot_rest`` is the lab position of the pivot at y(t) = 0.
    With ``grid`` the shape is evaluated only in the block of :func:`window` on that grid's arrays."""
    kin = kinematics(p)
    local = body_frame_sdf(p["shape"], float(p["thickness"]), p.get("te", "sharp"))
    sdf = oriented_sdf(local, float(p["pivot"]))
    if grid is not None:
        block, far = window(grid, p, pivot_rest)
        sdf = windowed(sdf, grid.shape, block, far)
    x0, y0 = float(pivot_rest[0]), float(pivot_rest[1])
    body = PrescribedBody(
        sdf,
        position=lambda t: (jnp.asarray(x0) + 0.0 * t, y0 + kin.y(t)),
        velocity=lambda t: jnp.stack([0.0 * t, kin.ydot(t), -kin.thetadot(t)]),
        orientation=lambda t: -kin.theta(t))
    return body, kin


# --------------------------------------------------------------------------- parameters, grid and step

def parameters(spec: dict | None = None) -> dict:
    """The full parameter set: the preset ``case`` overridden by the keys of ``spec`` that are not None."""
    spec = dict(spec or {})
    case = spec.get("case") or "dong"
    if case not in PRESETS:
        raise ValueError(f"unknown case {case!r}; have {sorted(PRESETS)}")
    p = dict(PRESETS[case])
    p.update({k: v for k, v in spec.items() if v is not None})
    if "st" in spec and spec["st"] is not None and spec.get("k") is None:
        p["k"] = None                                       # an St given in the spec wins over a preset k
    p["case"] = case
    for key in ("thickness", "pivot", "heave", "pitch", "bias", "phase", "re", "t0"):
        p[key] = float(p[key])
    if p["shape"] not in SHAPES:
        raise ValueError(f"unknown shape {p['shape']!r}; have {SHAPES}")
    if p["st_on"] not in ST_ON:
        raise ValueError(f"st_on must be one of {ST_ON}")
    return p


def _coarsest(n: int) -> int:
    while n % 2 == 0 and n >= 8:
        n //= 2
    return n


def _ghost(cells: int) -> int:
    for g in range(1, 4097):
        if _coarsest(cells + 2 * g) <= COARSEST_SIDE:
            return g
    raise ValueError(f"no ghost count found for {cells} cells")


def make_grid(d_cells: int, up: float, down: float, half: float) -> Grid:
    """``(up + down) x 2 half`` chords with ``d_cells`` cells per chord; lengths must be whole cells."""
    counts = []
    for length in (up, up + down, half):
        c = length * d_cells
        if abs(c - round(c)) > 1e-9:
            raise ValueError(f"{length} c is not a whole number of cells at c/h = {d_cells}")
        counts.append(int(round(c)))
    nx, ny = counts[1], 2 * counts[2]
    return Grid.bounded((nx, ny), CHORD / d_cells, ghost=(_ghost(nx), _ghost(ny)))


def free_stream(points):
    return (np.full_like(np.asarray(points[0]), U), np.zeros_like(np.asarray(points[0])))


def boundary_conditions():
    return ((Side("inflow", free_stream), Side("outflow", speed=U)), (Side("slip"), Side("slip")))


def reach(p: dict) -> tuple[float, float]:
    """How far the body reaches from the pivot's rest position: (along x, across y), in c."""
    arm = max(float(p["pivot"]), CHORD - float(p["pivot"]))
    if p["shape"] == "ellipse":
        arm = max(arm, 0.5 * CHORD + abs(0.5 * CHORD - float(p["pivot"])))
    return arm, abs(float(p["heave"])) + arm


def own_margin(h: float) -> float:
    return max(4.0 * h, 0.05 * CHORD)


def check_layout(p: dict, d_cells: int, up: float, down: float, half: float) -> list[str]:
    """Problems of a layout: the body and its ownership band must stay away from the domain sides."""
    h = CHORD / d_cells
    rx, ry = reach(p)
    gap = own_margin(h) + 2.0 * h
    out = []
    if up < rx + gap:
        out.append(f"up = {up:g} c leaves less than {gap:.3g} c between the body and the inflow")
    if down < rx + gap:
        out.append(f"down = {down:g} c leaves less than {gap:.3g} c between the body and the outflow")
    if half < ry + gap:
        out.append(f"half = {half:g} c leaves less than {gap:.3g} c between the body and the sides")
    return out


def time_step(kin: Kinematics, h: float, nu: float, cfl: float) -> tuple[int, float]:
    """``(steps per cycle, dt)``: dt <= cfl h / (U + surface speed) and <= SIGMA_MAX h^2 / nu, a whole number of
    steps per cycle that is a multiple of ``BLOCKS_PER_CYCLE``."""
    dt_max = min(cfl * h / (U + kin.surface_speed()), SIGMA_MAX * h * h / nu)
    spc = BLOCKS_PER_CYCLE * math.ceil(kin.period / (dt_max * BLOCKS_PER_CYCLE) - 1e-12)
    return spc, kin.period / spc


def run_name(p: dict, d_cells: int, up: float, down: float, half: float, cycles: int, conv=None) -> str:
    def g(v):
        return f"{v:g}".replace(".", "p").replace("-", "m")
    freq = f"k{g(p['k'])}" if p.get("k") is not None else f"st{g(p['st'])}"
    name = (f"foil_{p['case']}_{p['shape']}_{freq}_re{g(p['re'])}_h{g(p['heave'])}_a{g(p['pitch'])}"
            f"_d{d_cells}_box{g(up)}-{g(down)}-{g(half)}_c{cycles}")
    return name + convection_option.suffix(conv)


# --------------------------------------------------------------------------- simulation

def simulate(p: dict, d_cells: int, up: float = 5.0, down: float = 10.0, half: float = 5.0, cycles: int = 10,
             cfl: float = CFL, eps_cells: float = EPS_CELLS, tol: float = 1e-10, wall_shift: bool = False,
             conv=None, log=None, budget: float | None = None, checkpoint: Path | None = None,
             snapshot: bool = False) -> dict:
    """March one configuration; returns setup, per-step history and timings.

    One compiled step is called from Python; the history is read back in blocks of 1/20 cycle. With ``budget`` (seconds of marching) and
    ``checkpoint`` an unfinished run saves its double-precision state and a later call resumes it."""
    problems = check_layout(p, d_cells, up, down, half)
    if problems:
        raise ValueError("; ".join(problems))
    grid = make_grid(d_cells, up, down, half)
    h = grid.h
    nu = U * CHORD / p["re"]
    pivot_rest = (up, half)
    body, kin = make_body(p, pivot_rest, grid)
    shape_block, far = window(grid, p, pivot_rest)
    spc, dt = time_step(kin, h, nu, cfl)
    m = spc // BLOCKS_PER_CYCLE
    n_blocks = BLOCKS_PER_CYCLE * int(cycles)
    t_start = p["t0"] * kin.period
    conv = convection_option.name(conv)
    bc = boundary_conditions()
    step = make_prescribed_step(grid, nu, dt, bc, body, eps_cells=eps_cells, wall_shift=wall_shift,
                                own_margin=own_margin(h), tol=tol, **convection_option.options(conv, grid))
    fill = make_fill(grid, bc)
    zero = jnp.zeros(grid.shape)

    def momentum(t):
        """``M q`` at ``t``: the discrete inertia of the field inside the body times its velocity."""
        imm, modes = step.geometry(t)[:2]
        mass = jnp.stack([jnp.stack([
            h * h * sum(ops.fixed_sum(a * (1.0 - m_) * b) for a, m_, b in zip(ej, imm.mu0, ek))
            for ek in modes]) for ej in modes])
        return mass @ jnp.asarray(body.velocity(t))

    # One compiled step called from Python: XLA on the CPU compiles the step inside a scan 10 to 30 times slower than
    # the step alone (c/h 16: 130 to 440 s against 7 to 15 s), and a call costs little next to a step.
    def one(u, phi, p0, k):
        t = t_start + k.astype(zero.dtype) * dt
        u, phi, out = step(u, phi, t)
        q0, q1 = body.velocity(t), body.velocity(t + dt)
        p1 = out["mass"] @ q1
        raw = -out["impulse"] / dt
        inertia = (p1 - p0) / dt
        vm, pm = 0.5 * (q0 + q1), 0.5 * (p0 + p1)
        lever = vm[1] * pm[0] - vm[0] * pm[1]                   # change of the rotation mode with the pivot
        force = raw + inertia - jnp.stack([0.0, 0.0, 1.0]) * lever
        return u, phi, p1, {"force": force, "raw": raw, "iterations": out["iterations"]}

    setup = {"case": p["case"], "parameters": {k: v for k, v in p.items()}, "kinematics": asdict(kin),
             "f": kin.f, "period": kin.period, "re": p["re"], "nu": nu, "d_over_h": d_cells, "h": h,
             "box": {"up": up, "down": down, "half": half}, "pivot_rest": list(pivot_rest),
             "cells": list(grid.cells), "shape": list(grid.shape), "ghost": list(grid.ghost),
             "steps_per_cycle": spc, "dt": dt, "cycles": int(cycles), "t_start": t_start,
             "sigma": nu * dt / (h * h), "cfl_surface": (U + kin.surface_speed()) * dt / h, "cfl": cfl,
             "eps_cells": eps_cells, "tol": tol, "wall_shift": wall_shift, "convection": conv,
             "own_margin": own_margin(h), "steps_per_block": m, "blocks": n_blocks,
             "shape_window": {"block": [list(b) for b in shape_block], "far": far},
             "te_excursion": te_excursion(kin.heave, kin.pitch, kin.bias, kin.phase, kin.pivot),
             "strouhal_heave": 2.0 * kin.heave * kin.f / U,
             "strouhal_te": te_excursion(kin.heave, kin.pitch, kin.bias, kin.phase, kin.pivot) * kin.f / U,
             "k": 2.0 * math.pi * kin.f * CHORD / U}

    u = fill((jnp.full(grid.shape, U), zero))
    phi = zero
    p_prev = jax.jit(momentum)(jnp.asarray(t_start))
    done = 0
    parts = {"force": [], "raw": [], "iterations": []}
    seconds, resumed = 0.0, False
    if checkpoint is not None and Path(checkpoint).exists():
        z = np.load(checkpoint, allow_pickle=False)
        if int(z["spc"]) != spc or tuple(z["shape"]) != tuple(grid.shape):
            raise ValueError(f"checkpoint {checkpoint} belongs to another configuration")
        u = (jnp.asarray(z["u0"]), jnp.asarray(z["u1"]))
        phi, p_prev = jnp.asarray(z["phi"]), jnp.asarray(z["p_prev"])
        done, seconds, resumed = int(z["blocks"]), float(z["seconds"]), True
        for key in parts:
            parts[key] = [z[key]]

    start = time.perf_counter()
    run_one = jax.jit(one).lower(u, phi, p_prev, jnp.asarray(0, dtype=jnp.int32)).compile()
    compile_seconds = time.perf_counter() - start

    def run(u, phi, p_prev, k0):
        recs = []
        for j in range(m):
            u, phi, p_prev, rec = run_one(u, phi, p_prev, jnp.asarray(k0 + j, dtype=jnp.int32))
            recs.append(rec)
        return u, phi, p_prev, {key: jnp.stack([r[key] for r in recs]) for key in recs[0]}

    def save(elapsed):
        tmp = Path(str(checkpoint) + ".tmp.npz")
        np.savez(tmp, u0=np.asarray(u[0]), u1=np.asarray(u[1]), phi=np.asarray(phi), p_prev=np.asarray(p_prev),
                 blocks=done, spc=spc, shape=np.asarray(grid.shape), seconds=elapsed,
                 **{key: np.concatenate(v) for key, v in parts.items()})
        tmp.replace(checkpoint)

    finished = done >= n_blocks
    start = time.perf_counter()
    while done < n_blocks:
        u, phi, p_prev, hist = run(u, phi, p_prev, done * m)
        jax.block_until_ready(u)
        for key in parts:
            parts[key].append(np.asarray(hist[key]))
        done += 1
        if not np.all(np.isfinite(parts["force"][-1])):
            break
        if log is not None and (done % BLOCKS_PER_CYCLE == 0 or done == n_blocks):
            f = np.concatenate(parts["force"])[-spc:]
            log(f"  cycle {done / BLOCKS_PER_CYCLE:.0f}/{cycles} mean C_T={-2.0 * f[:, 0].mean():.4f} "
                f"C_L={2.0 * f[:, 1].mean():.4f} elapsed={seconds + time.perf_counter() - start:.0f}s")
        if done == n_blocks:
            finished = True
            break
        if budget is not None and seconds + time.perf_counter() - start > budget:
            break
    seconds += time.perf_counter() - start
    history = {key: np.concatenate(v) if v else np.zeros((0, 3)) for key, v in parts.items()}
    finite = bool(np.all(np.isfinite(history["force"])))
    if not finished and finite and checkpoint is not None:
        save(seconds)

    t_end = jnp.asarray(t_start + done * m * dt)
    imm = step.geometry(t_end)[0]
    live = np.asarray(jnp.logical_not(dead_cells(poisson_weights(imm, grid))))
    div = np.asarray(ops.divergence(u, h))[live]
    if snapshot and field_snapshots.enabled() and finite:
        pts = tuple(jnp.asarray(c) for c in grid.centres())
        xc = body.position(t_end)
        sdf = np.asarray(body.sdf(pts, xc, body.orientation(t_end))[0])
        field_snapshots.save("FOIL", run_name(p, d_cells, up, down, half, cycles, conv), grid,
                    tuple(np.asarray(c) for c in u), sdf=sdf, time=float(t_end), d_over_h=d_cells)
    return {"name": run_name(p, d_cells, up, down, half, cycles, conv), "setup": setup, "grid": grid,
            "history": history, "done": finished, "finite": finite, "resumed": resumed, "blocks_done": done,
            "seconds": seconds, "compile_seconds": compile_seconds,
            "max_div": float(np.max(np.abs(div))) * h / U if finite else float("nan"), "kin": kin}


# --------------------------------------------------------------------------- analysis

def coefficients(setup: dict, kin: Kinematics, history: dict) -> dict:
    """Per-step coefficients at the middle of each step: C_T, C_L, C_M (nose up), C_P (input power)."""
    force = np.asarray(history["force"])
    n = force.shape[0]
    dt = setup["dt"]
    tm = setup["t_start"] + (np.arange(n) + 0.5) * dt
    ydot = np.asarray(kin.ydot(jnp.asarray(tm)))
    omega_ccw = -np.asarray(kin.thetadot(jnp.asarray(tm)))
    q = 0.5 * U * U * CHORD
    heave, pitch = -force[:, 1] * ydot, -force[:, 2] * omega_ccw
    return {"t": tm, "c_t": -force[:, 0] / q, "c_l": force[:, 1] / q, "c_m": -force[:, 2] / (q * CHORD),
            "c_p": (heave + pitch) / (q * U), "c_p_heave": heave / (q * U), "c_p_pitch": pitch / (q * U),
            "c_t_raw": -np.asarray(history["raw"])[:, 0] / q,
            "c_l_raw": np.asarray(history["raw"])[:, 1] / q}


def _stats(c: dict, sel) -> dict:
    ct, cl, cm, cp = (c[k][sel] for k in ("c_t", "c_l", "c_m", "c_p"))
    out = {"c_t": float(ct.mean()), "c_l": float(cl.mean()), "c_l_rms": float(np.sqrt(np.mean(cl * cl))),
           "c_l_std": float(cl.std()), "c_m": float(cm.mean()), "c_m_rms": float(np.sqrt(np.mean(cm * cm))),
           "c_p": float(cp.mean()), "c_p_heave": float(c["c_p_heave"][sel].mean()),
           "c_p_pitch": float(c["c_p_pitch"][sel].mean()), "c_t_max": float(ct.max()), "c_t_min": float(ct.min()),
           "c_l_max": float(cl.max()), "c_l_min": float(cl.min()),
           "c_t_raw": float(c["c_t_raw"][sel].mean()), "c_l_raw": float(c["c_l_raw"][sel].mean())}
    out["eta"] = out["c_t"] / out["c_p"] if out["c_p"] != 0.0 else float("nan")
    return out


def analyse(setup: dict, kin: Kinematics, history: dict, avg: int) -> dict:
    spc = setup["steps_per_cycle"]
    c = coefficients(setup, kin, history)
    full = len(c["t"]) // spc
    rows = [dict(cycle=k + 1, **_stats(c, slice(k * spc, (k + 1) * spc))) for k in range(full)]
    out = {"steps": int(len(c["t"])), "full_cycles": int(full), "per_cycle": rows}
    if full == 0:
        return out
    w = max(1, min(int(avg), full))
    window = _stats(c, slice((full - w) * spc, full * spc))
    out["window_cycles"] = [full - w + 1, full]
    out["window"] = window
    last = rows[-1]
    conv = {"last_minus_window": {k: last[k] - window[k] for k in ("c_t", "c_l", "c_p", "eta", "c_l_rms")}}
    if full >= 2:
        prev = rows[-2]
        conv["last_minus_previous"] = {k: last[k] - prev[k] for k in ("c_t", "c_l", "c_p", "eta", "c_l_rms")}
    out["convergence"] = conv
    stride = max(1, spc // 200)
    sel = slice((full - 1) * spc, full * spc)
    out["last_cycle_series"] = {"t_over_T": [float(v) for v in ((c["t"][sel] - setup["t_start"]) / kin.period
                                                                 - (full - 1))[::stride]],
                                **{k: [float(v) for v in c[k][sel][::stride]] for k in ("c_t", "c_l", "c_m",
                                                                                         "c_p")}}
    return out


def senturk_fit(re: float, st: float, f_star: float) -> dict:
    """The fitted laws of Senturk & Smits (2019), eqs 3-6, at (Re, St); f* = f c / U."""
    s = re ** -0.5
    c_d = 0.0185 + 4.6 * s
    beta, eps = 2.9 - 24.0 * s, 7.1 - 24.0 * s
    c_t = beta * st * st - c_d
    c_p = eps * st * st * f_star
    return {"c_d": c_d, "beta": beta, "epsilon": eps, "c_t": c_t, "c_p": c_p,
            "eta": c_t / c_p if c_t > 0.0 else None}


def reference_for(setup: dict) -> dict:
    """The reference values that apply to this configuration (empty when none does)."""
    p = setup["parameters"]
    case = p["case"]
    preset = PRESETS[case]
    same = all(abs(float(p[k]) - float(preset[k])) < 1e-12 for k in ("thickness", "pivot", "pitch", "bias", "phase"))
    same = same and p["shape"] == preset["shape"]
    out = {}
    if case == "dong" and same and abs(p["heave"] - 0.5) < 1e-12 and abs(p["re"] - 200.0) < 1e-9:
        st = round(setup["strouhal_heave"], 6)
        ref = REFERENCE["dong"]
        out = {"source": ref["source"], "st_peak_eta": ref["st_peak_eta"], "note": ref["note"]}
        for key in ("c_t", "eta"):
            for s, v in ref[key].items():
                if abs(s - st) < 1e-6:
                    out[key] = v
    elif case == "senturk" and same and p["heave"] == 0.0:
        out = {"source": REFERENCE["senturk"]["source"], "fit": REFERENCE["senturk"]["fit"],
               **senturk_fit(p["re"], setup["strouhal_te"], setup["f"])}
    elif case == "lewin" and p["pitch"] == 0.0 and abs(p["re"] - 500.0) < 1e-9:
        kh = round(setup["k"] * p["heave"], 6)
        k = round(setup["k"], 3)
        ref = REFERENCE["lewin"]
        out = {"source": ref["source"], "note": ref["note"], "kh": kh, "k": k}
        for kh_ref, table in ref["eta"].items():
            if abs(kh - kh_ref) < 1e-6:
                for k_ref, v in table.items():
                    if abs(k - k_ref) < 2e-3:
                        out["eta"] = v
    return out


def report(sim: dict, avg: int) -> dict:
    setup = sim["setup"]
    a = analyse(setup, sim["kin"], sim["history"], avg)
    steps = max(a["steps"], 1)
    out = {"case": "FOIL", "impl": "ref", "name": sim["name"], "convection_default": convection_option.name(),
           "setup": setup, "analysis": a, "reference": reference_for(setup),
           "done": sim["done"], "finite": sim["finite"], "resumed": sim["resumed"],
           "seconds": sim["seconds"], "compile_seconds": sim["compile_seconds"],
           "ms_per_step": 1e3 * sim["seconds"] / steps,
           "ns_per_cell_step": 1e9 * sim["seconds"] / (steps * int(np.prod(setup["shape"]))),
           "cg_iterations_per_solve_mean": float(np.mean(sim["history"]["iterations"])) if a["steps"] else None,
           "max_div": sim["max_div"]}
    ref = out["reference"]
    if "window" in a and ref:
        dev = {}
        for key in ("c_t", "c_p", "eta"):
            if ref.get(key) is not None:
                dev[key] = {"reference": ref[key], "difference": a["window"][key] - ref[key],
                            "relative": (a["window"][key] - ref[key]) / ref[key]}
        out["deviation"] = dev
    return out


# --------------------------------------------------------------------------- harness entry

KNOBS = {"run": [
    Knob("case", "str", default="dong", choices=tuple(PRESETS), doc="preset of shape and kinematics"),
    Knob("shape", "str", default=None, optional=True, choices=SHAPES, doc="None: the preset's"),
    Knob("thickness", "float", default=None, optional=True, doc="thickness / chord (None: the preset's)"),
    Knob("pivot", "float", default=None, optional=True, doc="pivot in chords from the leading edge"),
    Knob("heave", "float", default=None, optional=True, doc="heave amplitude / chord"),
    Knob("pitch", "float", default=None, optional=True, doc="pitch amplitude, degrees"),
    Knob("bias", "float", default=None, optional=True, doc="mean pitch angle, degrees"),
    Knob("phase", "float", default=None, optional=True, doc="lead of pitch over heave, degrees"),
    Knob("st", "float", default=None, optional=True, doc="Strouhal number (None: the preset's)"),
    Knob("st_on", "str", default=None, optional=True, choices=ST_ON, doc="St on 2 heave or on the TE excursion"),
    Knob("k", "float", default=None, optional=True, doc="reduced frequency 2 pi f c / U, overrides st"),
    Knob("re", "float", default=None, optional=True, doc="U c / nu"),
    Knob("te", "str", default=None, optional=True, choices=tuple(NACA_A4), doc="NACA trailing edge"),
    Knob("t0", "float", default=None, optional=True, doc="start of the motion in periods"),
    Knob("d", "ints", default=(64, 128), quick=(16,), role="resolution", doc="cells per chord, one run each"),
    Knob("up", "float", default=5.0, quick=1.5, role="numerics", doc="chords from the inflow to the pivot"),
    Knob("down", "float", default=10.0, quick=2.5, role="numerics", doc="chords from the pivot to the outflow"),
    Knob("half", "float", default=5.0, quick=1.5, role="numerics", doc="chords from the pivot to each side"),
    Knob("cycles", "int", default=10, quick=1, role="numerics", doc="cycles to march"),
    Knob("avg", "int", default=4, quick=1, role="numerics", doc="last cycles averaged"),
    Knob("cfl", "float", default=CFL, role="numerics", doc="dt <= cfl h / (U + surface speed)"),
    Knob("eps", "float", default=EPS_CELLS, role="numerics", doc="half width of the BDIM band in cells"),
    Knob("shift", "bool", default=False, role="numerics", doc="the wall shift of BDIM"),
    Knob("tol", "float", default=1e-10, role="numerics", doc="pressure solver tolerance"),
    Knob("conv", "str", default=None, optional=True, choices=tuple(convection_option.NAMES), role="numerics",
         doc="convection scheme (None: the default of the reference layer)"),
]}

PHYSICS = ("case", "shape", "thickness", "pivot", "heave", "pitch", "bias", "phase", "st", "st_on", "k", "re",
           "te", "t0")


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """``fluidcraft score foil_pitch_heave_2d.run``: the preset (default Dong St 0.6) on c/h 64 and 128 (quick: c/h 16, a
    small box, one cycle). Reported, not judged."""
    k = knobs.values(KNOBS["run"], spec, quick)
    p = parameters({key: k[key] for key in PHYSICS})
    reports = []
    for d in k["d"]:
        sim = simulate(p, d, up=k["up"], down=k["down"], half=k["half"], cycles=k["cycles"], cfl=k["cfl"],
                       eps_cells=k["eps"], tol=k["tol"], wall_shift=k["shift"], conv=k["conv"])
        rep = report(sim, k["avg"])
        rep["analysis"].pop("last_cycle_series", None)
        reports.append(rep)
    checks = {"finite": all(r["finite"] for r in reports), "done": all(r["done"] for r in reports)}
    return {"case": "FOIL", "impl": "ref", "quick": quick, "results": reports, "checks": checks,
            "passed": all(checks.values())}


CASES = {"run": run}
