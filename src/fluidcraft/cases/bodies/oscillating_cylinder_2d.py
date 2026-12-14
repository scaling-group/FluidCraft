"""B3: a circular cylinder oscillating in line in a fluid at rest (Dütsch, Durst, Becker & Lienhart 1998).

Definition (J. Fluid Mech. 360, 249-271). The cylinder of diameter D moves as

    x(t) = -A sin(2 pi t / T),      Re = U_max D / nu,      KC = U_max T / D = 2 pi A / D,

in a fluid at rest. Here D = 1 and U_max = 1, so T = KC, A = KC / (2 pi), nu = 1 / Re, the fluid
density is 1 and forces are in units of rho U_max^2 D per unit length. The run starts a quarter
period early, at t = -T / 4, with the cylinder at rest at its largest displacement +A and the fluid
at rest, without any perturbation (paper p. 254). The phase is 360 deg * t / T.

The in-line force follows Morison's form (paper eq. 1.3),

    F = -(1/2) rho D c_d x' |x'| - (1/4) pi rho D^2 c_i x'',

and the coefficients are its Fourier projections over one period,

    c_d = 3 pi / (2 rho D U^2 T) * int F cos(w t) dt,
    c_i = -4 / (pi^2 rho D^2 U) * int F sin(w t) dt.

F is the force of the fluid on the cylinder in the inertial frame. It comes from the momentum the
immersion exchanges with the field (:mod:`fluidcraft.ref.prescribed_rigid`): F = -Q / dt + M dV / dt, with
M = pi D^2 / 4 the exact area of the cylinder (the field inside the body moves with it and its
inertia is not a fluid force; left out, c_i is larger by 1, times sin(w dt / 2) / (w dt / 2)
because dV / dt is the velocity difference of the step). ``c_i_discrete`` uses the discrete
inertia ``<e, (1 - mu0) e>`` instead and ``c_i_raw`` leaves the term out.

Domain. A square of side L (default 15.5 D) around the centre of the oscillation, on a uniform
grid; the paper computes in the frame of the cylinder on an O-grid of outer diameter 120 D. The
sides are no-slip walls at rest (``bc=wall``), free-slip walls (``slip``) or periodic
(``periodic``). The interior has ``L D/h`` cells per side and the stored size is a multiple of
``D/h`` cells so that the multigrid halves cleanly (15.5 D at D/h = 32: 496 cells and 8 dead ghost
layers per side, 512 stored).

Time step. ``STEPS[case]`` steps per period at D/h = 32, doubled with every halving of h (dt
proportional to h), so that sigma = nu dt / h^2 is 0.125 at D/h = 128; a multiple of 12, so that
the quarter-period start and the phases at multiples of 30 deg fall on step boundaries.

Velocity profiles (paper figure 8): u_1 and u_2 along x_2 at x_1 / D = -0.6, 0, 0.6, 1.2 in the
laboratory frame, at the phases 180, 210 and 330 deg of the last period (every 30 deg is stored).
At 210 and 330 deg the sections x_1 = 0 and 0.6 D cut the cylinder; the field there is the body's
velocity and the points are flagged.

Sources compared (values as extracted in the notes; none is taken as the truth):

* (Re, KC) = (100, 5): the paper's own computation, table 1, five sets of grid and time step
  (c_d 2.09 to 2.17, c_i 1.41 to 1.45; the finest, set C, 2.09 and 1.45); three later
  computations, all from table 2 of Yuan & Zhong (2016, arXiv:1611.01447): their compressible
  immersed-boundary scheme (2.10, 1.47) and, as quoted there, Yuan et al. (2015; 2.10, 1.45) and
  the boundary-element computation of Uzunoglu et al. (2001; 2.10, 1.45). The LDA measurements
  and the computed profiles and force histories exist only as curves in figures 8 to 10; no
  digitized data are in the repository, so they are not compared here.
* (35, 1): the paper's computation, table 2 (5.39, 1.36), and Wang's (1968) theory as the paper
  quotes it (c_d = 4.848 / KC, c_m = 2.382, so c_i = c_m - 1 = 1.382).
* (3.5, 0.1), not a case of the paper: the same beta = Re / KC = 35 at a tenth of the amplitude,
  where the theory for small KC applies; its only source is that theory (48.48, 1.382). It shows
  whether the difference between fluidcraft and the theory at KC = 1 belongs to KC or to fluidcraft.

Run one configuration per spec, each written as soon as it ends:

    python -m fluidcraft.cases.bodies.oscillating_cylinder_2d --out-dir DIR case=re100kc5,d=32[,L=..,bc=..,spp=..,periods=..,
                                             shift=1,scheme=..,eps=..,tol=..,snapshot=1]
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import bdim, ops
from fluidcraft.ref.boundary import Side, make_fill, poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells
from fluidcraft.ref.prescribed_rigid import PrescribedBody, make_prescribed_step
from fluidcraft.cases.common import convection_scheme as convection_option
from fluidcraft.cases.common import field_snapshots

DIAMETER = 1.0
U_MAX = 1.0
AREA = math.pi * DIAMETER**2 / 4.0
PARAMETERS = {"re100kc5": (100.0, 5.0), "re35kc1": (35.0, 1.0), "re3p5kc0p1": (3.5, 0.1)}     # (Re, KC)
STEPS = {"re100kc5": 1644, "re35kc1": 948, "re3p5kc0p1": 948}       # steps per period at D/h = BASE_CELLS
BASE_CELLS = 32
# Full periods after the quarter-period start. (100, 5): c_i still rises by 2.1e-3 from the fourth
# to the fifth period on every grid and domain, about half the rise before.
PERIODS = {"re100kc5": 10, "re35kc1": 10, "re3p5kc0p1": 10}
DOMAIN = 15.5
BCS = ("wall", "slip", "periodic")
SCHEMES = ("bdim", "hf", "hf_c1")
HF_SWITCH = {"hf": "c0", "hf_c1": "c1"}
EPS_CELLS = 1.0
OWN_MARGIN = 0.25                                # faces and cells this close to the cylinder are its own
STATIONS = (-0.6, 0.0, 0.6, 1.2)                 # x_1 / D of the profiles (paper figure 8)
PHASES = (180, 210, 330)                         # degrees (paper figures 7 and 8)
PROFILE_HALF_WIDTH = 2.0                         # the profiles cover |x_2| <= this
BLOCKS_PER_PERIOD = 12                           # the march is cut every 30 degrees

# The paper's fluid and cylinder (p. 252 and p. 254), to express results in its units.
PAPER = {"rho": 998.2, "mu": 1.00818e-3, "diameter": 0.01}

# Reference values. The paper's own
# (section 2.2, table 1; section 2.3, table 2; section 3, Wang's theory quoted on p. 268).
# The later computations of (100, 5): table 2 of Yuan &
# Zhong (2016, arXiv:1611.01447v1), read on 2026-11-11 from the text of the preprint; the rows of
# Yuan et al. (2015) and Uzunoglu et al. (2001) are that table's quotations, not read from those
# papers. ``independent`` marks one value per computation; the coarser sets of the paper's own grid
# and time-step study are listed but do not count as further sources.
REFERENCE = {
    "re100kc5": {
        "dutsch_set_C": {"c_d": 2.09, "c_i": 1.45, "independent": True,
                         "note": "Dutsch et al. (1998) table 1: body-fitted finite volumes, 384 cells around, "
                                 "dt = T/720 (finest)"},
        "uzunoglu_2001": {"c_d": 2.10, "c_i": 1.45, "independent": True,
                          "note": "Uzunoglu, Tan & Price (2001, Int. J. Numer. Meth. Engng 50, 2317): cell viscous "
                                  "boundary element method, finest mesh; as quoted in Yuan & Zhong (2016) table 2"},
        "yuan_2015": {"c_d": 2.10, "c_i": 1.45, "independent": True,
                      "note": "Yuan, Zhong & Zhang (2015, J. Comput. Phys. 296, 184): immersed boundary with a "
                              "gas-kinetic BGK scheme; as quoted in Yuan & Zhong (2016) table 2"},
        "yuan_zhong_2016": {"c_d": 2.10, "c_i": 1.47, "independent": True,
                            "note": "Yuan & Zhong (2016, arXiv:1611.01447v1) table 2, 'Present': compressible "
                                    "immersed boundary, Ma = 0.1, 70 D x 50 D, h = D/256 at the cylinder; same "
                                    "group as yuan_2015"},
        "dutsch_set_A": {"c_d": 2.15, "c_i": 1.42, "independent": False,
                         "note": "table 1: 96 cells around, dt = T/720"},
        "dutsch_set_B1": {"c_d": 2.10, "c_i": 1.45, "independent": False, "note": "table 1: 192 around, T/720"},
        "dutsch_set_B2": {"c_d": 2.15, "c_i": 1.42, "independent": False, "note": "table 1: 192 around, T/180"},
        "dutsch_set_B3": {"c_d": 2.17, "c_i": 1.41, "independent": False, "note": "table 1: 192 around, T/60"},
    },
    "re35kc1": {
        "dutsch_table_2": {"c_d": 5.39, "c_i": 1.36, "independent": True,
                           "note": "Dutsch et al. (1998) table 2, KC = 1: 192 around, T/180"},
        "wang_1968_theory": {"c_d": 4.848, "c_i": 1.382, "independent": True,
                             "note": "as quoted by Dutsch et al., p. 268: c_d = 4.848 / KC, c_m = 2.382"},
    },
    "re3p5kc0p1": {
        "wang_1968_theory": {"c_d": 48.48, "c_i": 1.382, "independent": True,
                             "note": "the same quotation at KC = 0.1 (beta = 35): c_d = 4.848 / KC, c_m = 2.382; "
                                     "the theory is the one for small KC"},
    },
}
# Read off the paper's figures by the extractor (approximate).
FIGURE_READINGS = {
    "re100kc5": {
        "force_extreme_mN_per_m": 1.65,          # figure 10: extremes of F_1 about +-1.65 mN/m
        "force_at_phase_0_mN_per_m": 1.0,        # figure 10: F_1(0) about 1.0
        "force_zero_crossings_t_over_T": (0.09, 0.59),
        "force_extreme_t_over_T": ((0.33, 0.36), (0.83, 0.86)),   # minimum, maximum
        "u1_max_at_180deg_x_-0.6_m_per_s": 0.011,                 # figure 8
    },
}


def omega(kc: float) -> float:
    return 2.0 * math.pi * U_MAX / (kc * DIAMETER)


def cylinder_sdf(points, xc):
    dx, dy = points[0] - xc[0], points[1] - xc[1]
    r = jnp.hypot(dx, dy)
    rs = jnp.where(r > 0.0, r, 1.0)
    return r - 0.5 * DIAMETER, (dx / rs, dy / rs)


def geometry_frame(centre) -> dict:
    """Where this case puts a geometry program's body: ``centre`` (the middle of the oscillation) and
    ``diameter``."""
    return {"centre": tuple(centre), "diameter": DIAMETER}


def body_shape(geometry: dict | None, centre):
    """``(sdf(points, xc), info)`` of the moving body: the cylinder of this module (``geometry=None``, ``info``
    None) or a case spec's ``[geometry]`` table. The program's ``centre`` parameter follows the prescribed motion,
    so a program needs one and its table cannot set it; the program's own surface velocity is not used (the body
    moves rigidly with the case's motion). Evaluated inside the compiled step, as the cylinder is."""
    if geometry is None:
        return cylinder_sdf, None
    from fluidcraft.geometry import from_block

    if "centre" in (geometry.get("params") or {}):
        raise ValueError("[geometry]: B3 moves its body, the centre follows the prescribed motion and cannot be set")
    prog, params, diff = from_block(geometry, None, geometry_frame(centre))
    if "centre" not in prog.params:
        raise ValueError(f"[geometry]: {prog.name} has no 'centre' parameter, which B3 moves")
    if prog.host:
        raise ValueError(f"[geometry]: {prog.name} is a host program; B3 evaluates its shape inside the compiled step")
    module = prog.module

    def sdf(points, xc):
        return module.sdf(points, dict(params, centre=xc))

    info = {"program": str(geometry["program"]), "name": prog.name, "sha256": prog.sha256,
            "params": {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()},
            "differentiable": list(diff), "host": prog.host, "dim": prog.dim,
            "motion": "centre follows the prescribed oscillation; params centre = its middle"}
    return sdf, info


def make_grid(d_cells: int, domain: float = DOMAIN, bc: str = "wall") -> Grid:
    """``domain * d_cells`` cells per side; bounded sides get dead ghost layers up to a multiple of ``d_cells``."""
    n = domain * d_cells
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"domain {domain} D is not a whole number of cells at D/h = {d_cells}")
    n = int(round(n))
    h = DIAMETER / d_cells
    if bc == "periodic":
        return Grid.bounded((n, n), h, periodic=(True, True))
    return Grid.bounded((n, n), h, align=int(d_cells))


def boundary_conditions(bc: str):
    if bc == "periodic":
        return (None, None)
    if bc not in ("wall", "slip"):
        raise ValueError(f"unknown boundary condition {bc!r}; have {BCS}")
    return ((Side(bc), Side(bc)), (Side(bc), Side(bc)))


def steps_per_period(case: str, d_cells: int) -> int:
    """``STEPS[case] * d_cells / 32``, rounded up to a multiple of 12."""
    raw = STEPS[case] * d_cells / BASE_CELLS
    return BLOCKS_PER_PERIOD * math.ceil(raw / BLOCKS_PER_PERIOD - 1e-12)


def slots(scheme: str, grid: Grid, eps_cells: float) -> dict:
    if scheme in HF_SWITCH:
        return bdim.history_free(eps_cells * grid.h, HF_SWITCH[scheme])
    if scheme == "bdim":
        return {}
    raise ValueError(f"unknown scheme {scheme!r}; have {SCHEMES}")


def run_name(case: str, d_cells: int, domain: float = DOMAIN, bc: str = "wall", spp: int | None = None,
             periods: int | None = None, scheme: str = "bdim", wall_shift: bool = False,
             eps_cells: float = EPS_CELLS, tol: float = 1e-10, conv: str | None = None) -> str:
    name = f"b3_{case}_d{d_cells:g}"
    if domain != DOMAIN:
        name += f"_L{domain:g}"
    if bc != "wall":
        name += f"_{bc}"
    if spp is not None and spp != steps_per_period(case, d_cells):
        name += f"_spp{spp}"
    if periods is not None and periods != PERIODS[case]:
        name += f"_p{periods}"
    if scheme != "bdim":
        name += f"_{scheme}"
    if eps_cells != EPS_CELLS:
        name += f"_eps{eps_cells:g}"
    if wall_shift:
        name += "_shift"
    if tol != 1e-10:
        name += f"_tol{tol:g}"
    return name + convection_option.suffix(conv)


# --------------------------------------------------------------------------- analysis

def coefficients(t, force, kc: float) -> tuple[float, float]:
    """``(c_d, c_i)`` of a force sampled at the middles of equal steps that cover whole periods.

    The midpoint sums are the Fourier projections of the module text, divided
    by the number of periods covered.
    """
    w = omega(kc)
    period = kc * DIAMETER / U_MAX
    dt = t[1] - t[0]
    span = dt * len(t)
    c_d = 3.0 * math.pi / (2.0 * DIAMETER * U_MAX**2 * span) * float(np.sum(force * np.cos(w * t)) * dt)
    c_i = -4.0 * period / (math.pi**2 * DIAMETER**2 * U_MAX * span) * float(np.sum(force * np.sin(w * t)) * dt)
    return c_d, c_i


def morison(t, c_d: float, c_i: float, kc: float):
    """The force of Morison's form for the motion of this benchmark."""
    w = omega(kc)
    v = -U_MAX * np.cos(w * t)
    a = U_MAX * w * np.sin(w * t)
    return -0.5 * DIAMETER * c_d * v * np.abs(v) - 0.25 * math.pi * DIAMETER**2 * c_i * a


def _crossings(x, y, rising: bool):
    s = np.where((y[:-1] < 0.0) & (y[1:] >= 0.0))[0] if rising else np.where((y[:-1] >= 0.0) & (y[1:] < 0.0))[0]
    return [float(x[k] - y[k] * (x[k + 1] - x[k]) / (y[k + 1] - y[k])) for k in s]


def analyse(setup: dict, hist: dict) -> dict:
    """Coefficients of every full period and the shape of the force over the last one."""
    kc, spp, dt = setup["kc"], setup["steps_per_period"], setup["dt"]
    period = setup["period"]
    w = omega(kc)
    k = np.arange(hist["impulse"].shape[0])
    t0 = (k - spp // 4) * dt                        # start of each step
    tm = t0 + 0.5 * dt
    accel = (-U_MAX * np.cos(w * (t0 + dt)) + U_MAX * np.cos(w * t0)) / dt   # (V(t + dt) - V(t)) / dt
    raw = -hist["impulse"] / dt                     # (steps, 3): x, y, torque
    fx = raw[:, 0] + AREA * accel
    fx_discrete = raw[:, 0] + hist["mass"][:, 0] * accel
    fy = raw[:, 1]
    full = (len(k) - spp // 4) // spp
    rows = []
    for p in range(full):
        sel = slice(spp // 4 + p * spp, spp // 4 + (p + 1) * spp)
        c_d, c_i = coefficients(tm[sel], fx[sel], kc)
        _, c_i_raw = coefficients(tm[sel], raw[sel, 0], kc)
        c_d_disc, c_i_disc = coefficients(tm[sel], fx_discrete[sel], kc)
        rows.append({"period": p + 1, "c_d": c_d, "c_i": c_i, "c_i_raw": c_i_raw,
                     "c_d_discrete": c_d_disc, "c_i_discrete": c_i_disc,
                     "fx_max": float(fx[sel].max()), "fx_min": float(fx[sel].min()),
                     "fy_max_abs": float(np.abs(fy[sel]).max()),
                     "torque_max_abs": float(np.abs(raw[sel, 2]).max())})
    out = {"steps": int(len(k)), "full_periods": int(full), "per_period": rows,
           "t_end": float(t0[-1] + dt) if len(k) else float("nan")}
    if full == 0:
        return out
    last = rows[-1]
    sel = slice(spp // 4 + (full - 1) * spp, spp // 4 + full * spp)
    phase = (tm[sel] - (full - 1) * period) / period                 # t / T in [0, 1)
    f = fx[sel]
    out.update({k_: last[k_] for k_ in ("c_d", "c_i", "c_i_raw", "c_d_discrete", "c_i_discrete")})
    out["mass_discrete_mean"] = float(np.mean(hist["mass"][sel, 0]))
    out["mass_discrete_range"] = [float(np.min(hist["mass"][sel, 0])), float(np.max(hist["mass"][sel, 0]))]
    scale = PAPER["rho"] * (setup["re"] * PAPER["mu"] / (PAPER["rho"] * PAPER["diameter"]))**2 * PAPER["diameter"]
    imax, imin = int(np.argmax(f)), int(np.argmin(f))
    out["last_period"] = {
        "fx_max": float(f[imax]), "fx_max_t_over_T": float(phase[imax]),
        "fx_min": float(f[imin]), "fx_min_t_over_T": float(phase[imin]),
        "fx_at_phase_0": float(0.5 * (fx[sel.start - 1] + fx[sel.start])),
        "zero_crossings_falling_t_over_T": _crossings(phase, f, rising=False),
        "zero_crossings_rising_t_over_T": _crossings(phase, f, rising=True),
        "fy_max_abs": last["fy_max_abs"],
        "morison_residual_rms": float(np.sqrt(np.mean((f - morison(tm[sel], last["c_d"], last["c_i"], kc))**2))),
        "fx_rms": float(np.sqrt(np.mean(f * f))),
        "paper_force_scale_mN_per_m": 1e3 * scale,
        "fx_max_mN_per_m": 1e3 * scale * float(f[imax]), "fx_min_mN_per_m": 1e3 * scale * float(f[imin]),
    }
    stride = max(1, spp // 120)
    out["last_period"]["series"] = {"t_over_T": [float(v) for v in phase[::stride]],
                                    "fx": [float(v) for v in f[::stride]],
                                    "fy": [float(v) for v in fy[sel][::stride]]}
    if full >= 2:
        prev = rows[-2]
        psel = slice(sel.start - spp, sel.start)
        out["periodicity"] = {
            "c_d_change": last["c_d"] - prev["c_d"], "c_i_change": last["c_i"] - prev["c_i"],
            "fx_max_change_over_period": float(np.max(np.abs(f - fx[psel]))),
        }
    return out


def profile(grid: Grid, u, centre, x_station: float) -> dict:
    """``u_1`` and ``u_2`` along ``x_2`` at ``x_1 = centre + x_station`` (linear interpolation in ``x_1``)."""
    h, (gx, gy) = grid.h, grid.ghost
    x = centre[0] + x_station
    out = {}
    # u_1: x-faces at (i - gx) h, y at the cell centres (j - gy + 1/2) h
    s = x / h + gx
    i = int(math.floor(s + 1e-12))
    a = s - i
    y1 = (np.arange(grid.shape[1]) - gy + 0.5) * h - centre[1]
    keep = np.abs(y1) <= PROFILE_HALF_WIDTH + 1e-12
    out["y_u1"] = y1[keep]
    out["u1"] = ((1.0 - a) * u[0][i] + a * u[0][i + 1])[keep]
    # u_2: x at the cell centres (i - gx + 1/2) h, y-faces at (j - gy) h
    s = x / h + gx - 0.5
    i = int(math.floor(s + 1e-12))
    a = s - i
    y2 = (np.arange(grid.shape[1]) - gy) * h - centre[1]
    keep = np.abs(y2) <= PROFILE_HALF_WIDTH + 1e-12
    out["y_u2"] = y2[keep]
    out["u2"] = ((1.0 - a) * u[1][i] + a * u[1][i + 1])[keep]
    return out


def _profiles(grid: Grid, u, centre, xc_now: float) -> dict:
    out = {}
    for s in STATIONS:
        p = profile(grid, u, centre, s)
        r1 = np.hypot(s - xc_now, p["y_u1"])
        r2 = np.hypot(s - xc_now, p["y_u2"])
        p["inside_u1"] = r1 < 0.5 * DIAMETER
        p["inside_u2"] = r2 < 0.5 * DIAMETER
        out[f"{s:g}"] = p
    return out


def _digest(prof: dict, re: float) -> dict:
    """Extremes of each profile, in units of U_max and in the paper's m/s."""
    u_paper = re * PAPER["mu"] / (PAPER["rho"] * PAPER["diameter"])
    out = {}
    for s, p in prof.items():
        i1, j1 = int(np.argmax(p["u1"])), int(np.argmin(p["u1"]))
        i2 = int(np.argmax(np.abs(p["u2"])))
        mirror = p["u1"][::-1]
        out[s] = {"u1_max": float(p["u1"][i1]), "u1_max_y": float(p["y_u1"][i1]),
                  "u1_min": float(p["u1"][j1]), "u1_min_y": float(p["y_u1"][j1]),
                  "u2_max_abs": float(abs(p["u2"][i2])), "u2_max_abs_y": float(p["y_u2"][i2]),
                  "u1_max_m_per_s": u_paper * float(p["u1"][i1]),
                  "u1_asymmetry_max": float(np.max(np.abs(p["u1"] - mirror))),
                  "points_inside_body": int(np.sum(p["inside_u1"]))}
    return out


# --------------------------------------------------------------------------- simulation

def simulate(case: str, d_cells: int, domain: float = DOMAIN, bc: str = "wall", spp: int | None = None,
             periods: int | None = None, scheme: str = "bdim", wall_shift: bool = False,
             eps_cells: float = EPS_CELLS, tol: float = 1e-10, snapshot: bool = False, log=None,
             budget: float | None = None, checkpoint: Path | None = None,
             checkpoint_every: float = 900.0, conv: str | None = None, geometry: dict | None = None) -> dict:
    """March one configuration; returns the setup, the per-step history, profiles and timings.

    ``conv`` names the convection scheme (:func:`fluidcraft.cases.common.convection_scheme.select`; ``None``: the default
    scheme, ``"central"``: the scheme of the runs recorded before QUICK became the default).

    The march is cut every 30 degrees of phase (one compiled block of ``spp / 12`` steps, called
    from Python), where profiles are read and snapshots saved. With ``budget`` (seconds of
    marching) and ``checkpoint`` an unfinished run saves its state and a later call resumes it;
    the saved state is the double-precision state, so the continuation is the same run. With a
    ``checkpoint`` the state is also saved every ``checkpoint_every`` seconds of marching, so
    that a run stopped from outside loses little.

    ``geometry`` (default ``None``: the cylinder of this module) is a case spec's ``[geometry]`` table
    (:func:`body_shape`); the coefficients keep the cylinder's diameter as the reference length.
    """
    re, kc = PARAMETERS[case]
    nu = U_MAX * DIAMETER / re
    period = kc * DIAMETER / U_MAX
    amplitude = kc * DIAMETER / (2.0 * math.pi)
    w = omega(kc)
    spp = steps_per_period(case, d_cells) if spp is None else int(spp)
    if spp % BLOCKS_PER_PERIOD:
        raise ValueError(f"steps per period must be a multiple of {BLOCKS_PER_PERIOD}, got {spp}")
    periods = PERIODS[case] if periods is None else int(periods)
    dt = period / spp
    m = spp // BLOCKS_PER_PERIOD
    quarter = spp // 4
    n_blocks = BLOCKS_PER_PERIOD // 4 + BLOCKS_PER_PERIOD * periods
    grid = make_grid(d_cells, domain, bc)
    h = grid.h
    centre = (0.5 * grid.lengths[0], 0.5 * grid.lengths[1])
    conditions = boundary_conditions(bc)

    shape, geometry_info = body_shape(geometry, centre)
    body = PrescribedBody(
        shape,
        position=lambda t: (centre[0] - amplitude * jnp.sin(w * t), jnp.asarray(centre[1])),
        velocity=lambda t: jnp.stack([-U_MAX * jnp.cos(w * t), jnp.zeros_like(t), jnp.zeros_like(t)]))
    conv = convection_option.name(conv)
    step = make_prescribed_step(grid, nu, dt, conditions, body, eps_cells=eps_cells, wall_shift=wall_shift,
                                own_margin=OWN_MARGIN, tol=tol, **slots(scheme, grid, eps_cells),
                                **convection_option.options(conv, grid))
    fill = make_fill(grid, conditions)
    zero = jnp.zeros(grid.shape)

    def block(u, phi, k0):
        def one(carry, k):
            u, phi, _ = carry
            t = (k - quarter).astype(zero.dtype) * dt
            u, phi, out = step(u, phi, t)
            return (u, phi, out["pressure"]), {"impulse": out["impulse"], "mass": jnp.diagonal(out["mass"]),
                                               "iterations": out["iterations"]}
        (u, phi, p), hist = jax.lax.scan(one, (u, phi, zero), k0 + jnp.arange(m, dtype=jnp.int32))
        return u, phi, p, hist

    setup = {"case": case, "re": re, "kc": kc, "nu": nu, "period": period, "amplitude": amplitude,
             "d_over_h": d_cells, "h": h, "domain": domain, "lengths": list(grid.lengths), "bc": bc,
             "cells": list(grid.cells), "shape": list(grid.shape), "ghost": list(grid.ghost),
             "centre": list(centre), "steps_per_period": spp, "dt": dt, "periods": periods,
             "sigma": nu * dt / (h * h), "cfl": U_MAX * dt / h, "scheme": scheme, "eps_cells": eps_cells,
             "wall_shift": wall_shift, "convection": conv,
             "wall_shift_cells": None if step.shift is None else step.shift / h,
             "tol": tol, "own_margin": OWN_MARGIN, "start": "t = -T/4, cylinder at +A at rest, fluid at rest",
             "blocks": n_blocks, "steps_per_block": m}

    u = fill((zero, zero))
    phi = zero
    done_blocks = 0
    parts = {"impulse": [], "mass": [], "iterations": []}
    profiles = {}
    seconds = 0.0
    resumed = False
    if checkpoint is not None and Path(checkpoint).exists():
        z = np.load(checkpoint, allow_pickle=False)
        if int(z["spp"]) != spp or tuple(z["shape"]) != tuple(grid.shape):
            raise ValueError(f"checkpoint {checkpoint} belongs to another configuration")
        u = (jnp.asarray(z["u0"]), jnp.asarray(z["u1"]))
        phi = jnp.asarray(z["phi"])
        done_blocks = int(z["blocks"])
        for key in parts:
            parts[key] = [z[key]]
        profiles = json.loads(str(z["profiles"]))
        seconds = float(z["seconds"])
        resumed = True

    start = time.perf_counter()
    run = jax.jit(block).lower(u, phi, jnp.asarray(0, dtype=jnp.int32)).compile()
    compile_seconds = time.perf_counter() - start

    def save_checkpoint(elapsed):
        # written beside the target and moved over it, so that a stop in the middle leaves the old one
        tmp = Path(str(checkpoint) + ".tmp.npz")
        np.savez(tmp, u0=np.asarray(u[0]), u1=np.asarray(u[1]), phi=np.asarray(phi),
                 blocks=done_blocks, spp=spp, shape=np.asarray(grid.shape), seconds=elapsed,
                 profiles=json.dumps(profiles), **{key: np.concatenate(v) for key, v in parts.items()})
        tmp.replace(checkpoint)

    last_period_start = n_blocks - BLOCKS_PER_PERIOD
    p_field = zero
    saved_at = seconds
    finished = done_blocks >= n_blocks
    start = time.perf_counter()
    while done_blocks < n_blocks:
        u, phi, p_field, hist = run(u, phi, jnp.asarray(done_blocks * m, dtype=jnp.int32))
        jax.block_until_ready(u)
        for key in parts:
            parts[key].append(np.asarray(hist[key]))
        done_blocks += 1
        if not np.all(np.isfinite(parts["impulse"][-1])):
            break
        if done_blocks > last_period_start:
            phase = (done_blocks - last_period_start) * (360 // BLOCKS_PER_PERIOD)
            t_now = (done_blocks * m - quarter) * dt
            xc_now = -amplitude * math.sin(w * t_now)
            un = tuple(np.asarray(c) for c in u)
            prof = _profiles(grid, un, centre, xc_now)
            profiles[str(phase)] = {s: {k_: np.asarray(v).tolist() for k_, v in p.items()}
                                    for s, p in prof.items()}
            if snapshot and field_snapshots.enabled() and (phase in PHASES or phase == 360):
                pts = tuple(np.asarray(c) for c in grid.centres())
                sdf = np.hypot(pts[0] - centre[0] - xc_now, pts[1] - centre[1]) - 0.5 * DIAMETER
                field_snapshots.save("B3", f"{setup_name(setup)}-phase{phase:03d}", grid, un, p=np.asarray(p_field),
                            sdf=sdf, time=t_now, scheme=scheme, d_over_h=d_cells, phase_deg=phase,
                            re=re, kc=kc, pressure="step potential of the last step")
        if log is not None and (done_blocks % BLOCKS_PER_PERIOD == BLOCKS_PER_PERIOD // 4
                                or done_blocks == n_blocks):
            elapsed = seconds + time.perf_counter() - start
            log(f"  block {done_blocks}/{n_blocks} t/T={(done_blocks * m - quarter) / spp:.2f} "
                f"elapsed={elapsed:.0f}s")
        if done_blocks == n_blocks:
            finished = True
            break
        elapsed = seconds + time.perf_counter() - start
        if budget is not None and elapsed > budget:
            break
        if checkpoint is not None and elapsed - saved_at > checkpoint_every:
            save_checkpoint(elapsed)
            saved_at = elapsed
    seconds += time.perf_counter() - start

    history = {key: np.concatenate(v) if v else np.zeros((0,)) for key, v in parts.items()}
    finite = bool(np.all(np.isfinite(history["impulse"])))
    if not finished and finite and checkpoint is not None:
        save_checkpoint(seconds)

    imm = step.geometry(jnp.asarray((done_blocks * m - quarter) * dt))[0]
    live = np.asarray(jnp.logical_not(dead_cells(poisson_weights(imm, grid))))
    div = np.asarray(ops.divergence(u, h))[live]
    return {"name": run_name(case, d_cells, domain, bc, spp, periods, scheme, wall_shift, eps_cells, tol, conv),
            "setup": setup, "grid": grid, "history": history, "profiles": profiles,
            "done": finished, "finite": finite, "resumed": resumed, "blocks_done": done_blocks,
            "seconds": seconds, "compile_seconds": compile_seconds,
            "max_div": float(np.max(np.abs(div))) * h / U_MAX if finite else float("nan"),
            **({"geometry": geometry_info} if geometry_info is not None else {})}


def setup_name(setup: dict) -> str:
    return run_name(setup["case"], setup["d_over_h"], setup["domain"], setup["bc"], setup["steps_per_period"],
                    setup["periods"], setup["scheme"], setup["wall_shift"], setup["eps_cells"], setup["tol"],
                    setup.get("convection", "central"))       # setups stored before the key existed are central


def report(sim: dict) -> dict:
    setup = sim["setup"]
    hist = sim["history"]
    a = analyse(setup, hist)
    steps = max(a["steps"], 1)
    out = {"case": "B3", "impl": "ref", "name": sim["name"], "convection_default": convection_option.name(),
           "setup": setup, "analysis": a,
           "reference": REFERENCE[setup["case"]],
           "figure_readings": FIGURE_READINGS.get(setup["case"], {}),
           "done": sim["done"], "finite": sim["finite"], "resumed": sim["resumed"],
           "seconds": sim["seconds"], "compile_seconds": sim["compile_seconds"],
           "ms_per_step": 1e3 * sim["seconds"] / steps,
           "ns_per_cell_step": 1e9 * sim["seconds"] / (steps * int(np.prod(setup["shape"]))),
           "cg_iterations_per_solve_mean": float(np.mean(hist["iterations"])) if a["steps"] else float("nan"),
           "cg_iterations_per_solve_max": int(np.max(hist["iterations"])) if a["steps"] else 0,
           "max_div": sim["max_div"]}
    if sim["profiles"]:
        out["profile_digest"] = {
            ph: _digest({s: {k_: np.asarray(v) for k_, v in p.items()} for s, p in prof.items()}, setup["re"])
            for ph, prof in sim["profiles"].items() if int(ph) in PHASES}
        out["profiles"] = {ph: prof for ph, prof in sim["profiles"].items() if int(ph) in PHASES}
    if a["full_periods"]:
        fine = {"c_d": a["c_d"], "c_i": a["c_i"]}
        out["deviation"] = {
            src: {k_: {"reference": ref[k_], "difference": fine[k_] - ref[k_],
                       "relative": (fine[k_] - ref[k_]) / ref[k_]} for k_ in ("c_d", "c_i")}
            for src, ref in REFERENCE[setup["case"]].items()}
    return out


def environment() -> dict:
    return {"jax": jax.__version__, "backend": jax.default_backend(),
            "devices": [str(d) for d in jax.devices()], "x64": jnp.zeros(()).dtype.name == "float64",
            "python": platform.python_version(), "host": platform.node()}


# The knobs of B3 (fluidcraft.harness.knobs). The catalogue judges (Re, KC) = (100, 5) with the wall shift and the
# central scheme on four grids up to D/h 128; the defaults are the values ``run`` always used.
KNOBS = {"run": [
    Knob("case", "str", default="re100kc5", choices=tuple(PARAMETERS), env="FLUIDCRAFT_OSCILLATING_CYLINDER_CASE",
         recorded=("re100kc5",), regime={k: {"Re": re, "KC": kc} for k, (re, kc) in PARAMETERS.items()},
         doc="(Re, KC) pair, a key of PARAMETERS"),
    Knob("d", "ints", default=(16, 32), quick=(16,), role="resolution", recorded_range=(16, 128),
         doc="cells per diameter D/h, one run per value"),
    Knob("L", "float", default=DOMAIN, quick=7.75, recorded=(DOMAIN,), role="numerics",
         doc="side of the square domain in diameters"),
    Knob("periods", "int", default=None, quick=1, optional=True, recorded=(None,), role="numerics",
         doc="full periods after the quarter-period start (None: PERIODS[case])"),
    Knob("bc", "str", default="wall", choices=BCS, recorded=("wall",), role="numerics"),
    Knob("scheme", "str", default="bdim", choices=SCHEMES, recorded=("bdim",), role="numerics"),
    Knob("shift", "bool", default=False, recorded=(True,), role="numerics", doc="the wall shift of BDIM"),
    Knob("eps", "float", default=EPS_CELLS, recorded=(EPS_CELLS,), role="numerics",
         doc="half width of the BDIM band in cells"),
    Knob("tol", "float", default=1e-10, recorded=(1e-10,), role="numerics", doc="pressure solver tolerance"),
    Knob("conv", "str", default=None, optional=True, choices=tuple(convection_option.NAMES), role="numerics",
         doc="convection scheme (None: the default of the reference layer)"),
]}


# Layout rules checked before anything is built (fluidcraft.harness.spec_gates, gate spec.layout).
LAYOUT = {"run": lambda v: [f"L D/h = {v['L']:g} x {d} is not a whole number of cells" for d in v["d"]
                           if abs(v["L"] * d - round(v["L"] * d)) > 1e-9]}


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """``fluidcraft score oscillating_cylinder_2d.run``: (100, 5) on D/h = 16 and 32 (quick: one short coarse run). Reported, not judged.

    ``spec``: values of ``KNOBS["run"]`` (``None``: ``FLUIDCRAFT_OSCILLATING_CYLINDER_CASE`` or the defaults) and an optional
    ``geometry`` table, which replaces the cylinder by a geometry program (:func:`body_shape`)."""
    k = knobs.values(KNOBS["run"], spec, quick)
    case = k["case"]
    geometry = (spec or {}).get("geometry")
    shape = {} if geometry is None else {"geometry": geometry}
    sims = [simulate(case, d, domain=k["L"], bc=k["bc"], periods=k["periods"], scheme=k["scheme"],
                     wall_shift=k["shift"], eps_cells=k["eps"], tol=k["tol"], conv=k["conv"], **shape)
            for d in k["d"]]
    reports = [report(s) for s in sims]
    for r in reports:
        r.pop("profiles", None)
    checks = {"finite": all(r["finite"] for r in reports)}
    out = {"case": "B3", "impl": "ref", "quick": quick, "results": reports,
           "reference": REFERENCE[case], "checks": checks, "passed": all(checks.values())}
    if geometry is not None:
        out["geometry"] = sims[0]["geometry"]
    return out


CASES = {"run": run}

KEYS = {"case", "d", "L", "bc", "spp", "periods", "scheme", "shift", "eps", "tol", "snapshot", "conv"}


def _parse(spec: str) -> dict:
    out = {}
    for item in spec.split(","):
        key, _, value = item.partition("=")
        out[key.strip()] = value.strip()
    return out


@convection_option.entry
def main(argv=None) -> int:
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="python -m fluidcraft.cases.bodies.oscillating_cylinder_2d")
    parser.add_argument("runs", nargs="+",
                        help="case=re100kc5,d=32[,L=..][,bc=..][,spp=..][,periods=..][,scheme=..]"
                             "[,shift=1][,eps=..][,tol=..][,snapshot=1][,conv=central|quick]")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=None,
                        help="seconds of marching per run; an unfinished run is saved to --checkpoint-dir")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.checkpoint_dir is not None:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for spec in args.runs:
        o = _parse(spec)
        unknown = set(o) - KEYS
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)} in {spec!r}")
        case, d_cells = o["case"], int(o["d"])
        options = {"domain": float(o.get("L", DOMAIN)), "bc": o.get("bc", "wall"),
                   "spp": int(o["spp"]) if "spp" in o else None,
                   "periods": int(o["periods"]) if "periods" in o else None,
                   "scheme": o.get("scheme", "bdim"), "wall_shift": o.get("shift", "0") == "1",
                   "eps_cells": float(o.get("eps", EPS_CELLS)), "tol": float(o.get("tol", 1e-10)),
                   "conv": o.get("conv")}
        name = run_name(case, d_cells, **options)
        checkpoint = None if args.checkpoint_dir is None else args.checkpoint_dir / f"{name}_checkpoint.npz"
        print(f"{name} start {time.strftime('%H:%M:%S')}"
              + (f" (resuming {checkpoint})" if checkpoint is not None and checkpoint.exists() else ""),
              flush=True)
        sim = simulate(case, d_cells, snapshot=o.get("snapshot", "0") == "1",
                       log=lambda s: print(s, flush=True), budget=args.budget, checkpoint=checkpoint,
                       **options)
        rep = report(sim)
        rep["spec"] = spec
        rep["environment"] = environment()
        stem = name if sim["done"] else f"{name}_partial{sim['blocks_done']}"
        np.savez_compressed(args.out_dir / f"{stem}_history.npz", dt=sim["setup"]["dt"],
                            steps_per_period=sim["setup"]["steps_per_period"], **sim["history"])
        (args.out_dir / f"{stem}.json").write_text(json.dumps(rep, indent=1, default=float) + chr(10),
                                                   encoding="utf-8")
        a = rep["analysis"]
        line = f"{stem} done={sim['done']} finite={sim['finite']} steps={a['steps']}"
        if a["full_periods"]:
            line += (f" c_d={a['c_d']:.4f} c_i={a['c_i']:.4f} c_i_raw={a['c_i_raw']:.4f}"
                     f" fy_max={a['last_period']['fy_max_abs']:.2e}")
            if "periodicity" in a:
                line += f" dc_d={a['periodicity']['c_d_change']:.1e} dc_i={a['periodicity']['c_i_change']:.1e}"
        line += (f" ms/step={rep['ms_per_step']:.2f} cg={rep['cg_iterations_per_solve_mean']:.1f}"
                 f" div={rep['max_div']:.1e} compile={rep['compile_seconds']:.1f}s")
        print(line, flush=True)
        if not sim["finite"]:
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
