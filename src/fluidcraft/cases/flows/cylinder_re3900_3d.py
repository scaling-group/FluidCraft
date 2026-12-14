"""A fixed circular cylinder in a uniform stream with a periodic span.

Two uses of one set-up:

* the 3D wake transition of Henderson (1997, J. Fluid Mech. 352:65-112): mode A near Re 190 with a span of
  3.96 D, mode B near Re 260 with a span of 0.822 D; whether the spanwise part of the wake grows or decays
  (Table 2, p. 106);
* the cylinder at Re 3900 (Parnaudeau, Carlier, Heitz & Lamballais 2008, Phys. Fluids 20:085101; Kravchenko &
  Moin 2000, Phys. Fluids 12:403-417): mean C_D, -C_pb, St, recirculation length. No turbulence model: a resolved
  run on the grid as given, central or QUICK convection.

Units: diameter D = 1, free stream U = 1, rho = 1, nu = U D / Re, time in D / U. Axes: x (axis 0) along the
stream, y (axis 1) across it, z (axis 2) along the cylinder axis. Uniform inflow u = (U, 0, 0) at x = 0,
convective outflow (speed U) at the far end, the y sides free-slip (``yside="slip"``) or periodic
(``yside="periodic"``, as Parnaudeau et al.), z periodic. The axis of the cylinder is ``up`` D behind the
inflow, on the box's centre line in y.

Grid: uniform, isotropic, spacing ``h = span / nz``, so the span is exact and ``D / h = nz / span`` follows
from the number of cells across the span (``nz``, or the multiple of ``align`` nearest to ``span d`` for a
requested ``d``). A bounded direction has one ghost layer on each side and its interior is lengthened to the
next stored size that is a multiple of ``align`` (32 by default: the CUDA core needs stored axes 1 and 2 to be
multiples of 32, and the multigrid halves every direction at least five times); the upstream distance stays
``up``, the extra length goes downstream and to the two y sides. A periodic direction has a multiple of
``align`` cells. The extensions are reported (``lengths``, ``downstream``, ``lateral``).

Immersion: BDIM (``fluidcraft.ref.bdim.mix``, half band one cell), optionally with the wall shift
(``shift=1``); the step is :func:`fluidcraft.ref.boundary.make_bounded_immersed_step` (reference layer) or the
same step on the 3D CUDA core (:class:`fluidcraft.cuda.step3d.Flow3D`, fp32 V-cycle with fp64 retry), the
prescribed boundary faces kept on both (``prescribed="kept"``).

Forces: the momentum exchange of :mod:`fluidcraft.cases.flows.sphere_3d` / :mod:`fluidcraft.cases.flows.schaefer_turek_3d_1z` over the flux-carrying
faces and the cells within D / 2 of the surface (Q = Q_1 / 2 + Q_2 of the two Heun stages, labelled at the
middle of the step); summed on the device on the CUDA path. Coefficients per unit span,
``C = F / (rho U^2 D L_z / 2)``; the lift is the y component.

Samples (every ``sample`` time units, from the full state): the pressure ``p = (phi_1 / 2 + phi_2) / dt``;

* base pressure: the span-averaged pressure extrapolated to the rear point (x_c + D / 2, y_c) along +x from
  2, 3 and 4 cells (``b2`` "q234"); reference pressure the mean over the first interior x-layer (inflow plane),
  ``C_pb = (p_b - p_in) / (rho U^2 / 2)``; the mean over the two outermost y rows at x = x_c is kept as a
  second reference (``p_side``);
* the centreline mean u: span-averaged cell-centred u on y = y_c, summed over the samples of the averaging
  window; the recirculation length is the distance from the base (x_c + D / 2) to the first zero crossing of
  its time mean downstream of its minimum;
* spanwise energy of the wake: cell-centred velocity in the box x_c + 0.5 D to x_c + 10.5 D, |y - y_c| <= 2 D,
  every z; ``e3`` = sum of (u - span mean)^2 h^3 over the three components, ``ek`` its part in the spanwise
  Fourier modes k = 1 .. 8 (wavelength span / k), ``ew`` the spanwise component's energy, ``ewake`` the energy
  of u - U e_x. The growth rate is the least-squares slope of ln e3 against t (energy; the amplitude grows at
  half of it).

Start: uniform stream; ``kick`` puts a Gaussian bump of v (amplitude ``kick`` U, radius D / 2, centred 1 D behind
the axis, uniform in z) that starts the shedding; ``p3`` seeds the 3D modes with a bump of u (radius D, 1.5 D
behind the axis) times ``sum_k cos(2 pi k z / L_z + k) / pk`` over k = 1 .. ``pk``. Without ``p3`` the start is
uniform in z and the flow stays uniform to the level of the pressure solver's tolerance (the multigrid smoother
is not symmetric in z; on the quick grid the spread after 16 steps is about 2e-13 U): an unstable span picks up
that level as its seed.

Runs continue from a saved state (``init``): on the same grid exactly (velocity, potential, time and the records),
or, from a state that is uniform in z on a grid with the same h and the same x-y layout (a ``twod=1`` precursor
on the shortest span), the span mean broadcast to the new span, with ``p3`` added when given.

Two routes: ``python -m fluidcraft.cases.flows.cylinder_re3900_3d`` with spec strings (unchanged), and ``fluidcraft score cylinder_re3900_3d.run`` /
``--spec case.toml`` through ``KNOBS["run"]`` (:func:`run`: one run from the start per value of ``nz``; the
defaults are the validated Re 3900 run on nz 96 to t = 300).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import ops
from fluidcraft.ref.bdim import measure, wall_offset_cells
from fluidcraft.ref.boundary import Side, make_bounded_immersed_step, make_fill, poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import make_preconditioner
from fluidcraft.cases.flows import schaefer_turek_2d, sphere_3d
from fluidcraft.cases.common import convection_scheme as convection_option

U = 1.0
DIAMETER = 1.0
SIGMA_MAX = 0.125            # explicit diffusion: Heun is stable to sigma = 1/6 in 3D
EPS_CELLS = 1.0
OWN_MARGIN = 0.5 * DIAMETER  # faces and cells within this distance of the surface belong to the cylinder
CUDA_ALIGN = 32
KICK = {"offset": 1.0, "radius": 0.5}
SEED = {"offset": 1.5, "radius": 1.0}
WAKE = {"start": 0.5, "length": 10.0, "half_width": 2.0}
MODES = 8
GROWTH_THRESHOLD = 2e-3      # |d ln e3 / dt| below this (per D / U) counts as neither growing nor decaying
SATURATED = 1e-3             # e3 / ewake above this with a flat e3: a saturated 3D wake
BROADCAST_TOL = 1e-6         # largest z spread (in U) of a state that may be broadcast to a longer span
EAGER_PRECOND_MAX = 1 << 20  # stored cells up to which the reference runner forms the multigrid hierarchy eagerly
UNIFORM_TOL = 1e-10          # z spread (in U) a spanwise-uniform start may reach: the CG tolerance's level (the
                             # multigrid smoother is not symmetric in z, so uniformity is not bitwise)

BOXES = {
    # Henderson's domain M1 has a blockage of 6.25% (half-height 8 D, Table 1 p. 72); upstream and downstream
    # lengths here are FluidCraft's choice (Henderson's Lo is defined in his Fig. 2, not read).
    "henderson": {"up": 10.0, "down": 25.0, "lat": 16.0, "yside": "slip"},
    # Parnaudeau et al. 2008: 20 D x 20 D x pi D, axis 5 D behind the inflow, periodic in y and z (p. 085101-4/-5).
    "parnaudeau": {"up": 5.0, "down": 15.0, "lat": 20.0, "yside": "periodic"},
}

# Henderson 1997, Table 2 (p. 106): final states of the 3D runs, (Re, span / D, state).
HENDERSON_TABLE2 = (
    (180, 3.960, "stable, decays to 2D"), (185, 3.960, "bi-stable 2D/3D"), (190, 3.960, "time-periodic mode A"),
    (195, 3.960, "time-periodic mode A"), (220, 14.780, "spatiotemporal chaos, mixed A-B"),
    (255, 0.822, "stable, decays to 2D"), (260, 0.822, "time-periodic mode B"), (265, 0.822, "time-periodic mode B"),
    (265, 3.288, "quasi-periodic, mixed A-B"), (265, 13.152, "spatiotemporal chaos"),
    (270, 0.822, "time-periodic mode B"),
)
# Thresholds (p. 67, Fig. 1): mode A Re about 190 (188.5 on p. 95), wavelength 3.96 D; mode B Re about 260, 0.822 D.
MODE_A = {"re": 188.5, "span": 3.96}
MODE_B = {"re_stable": 255.0, "re_unstable": 260.0, "span": 0.822}

REFERENCE_3900 = {
    "parnaudeau_2008_hr_les": {"st": 0.208, "l_r": 1.56, "u_min": -0.26,
                               "source": "Parnaudeau et al. 2008, Table II p. 085101-10"},
    "parnaudeau_2008_piv": {"l_r": 1.51, "u_min": -0.34, "source": "Parnaudeau et al. 2008, Table II"},
    "parnaudeau_2008_hwa": {"st": 0.208, "source": "Parnaudeau et al. 2008, Table II"},
    "kravchenko_moin_2000_case2": {"c_d": 1.04, "minus_c_pb": 0.94, "st": 0.210, "l_r": 1.35, "u_min": -0.37,
                                   "source": "Kravchenko & Moin 2000, Table II p. 404"},
    "experiment": {"c_d": [0.99, 0.05], "minus_c_pb": [0.88, 0.05], "st": [0.215, 0.005], "l_r": [1.4, 0.1],
                   "u_min": [-0.24, 0.1], "source": "Kravchenko & Moin 2000, Table II (value, +/-)"},
    "ong_wallace_1996": {"st": 0.21, "source": "Ong & Wallace 1996, p. 447"},
}

# Cost model of the run plan (estimates)
NS_PER_CELL_STEP = 2.32       # 3D CUDA core, fp32 V-cycle with fp64 retry, schaefer_turek_3d_1z at D/h 40 (catalogue, one H200)
BYTES_CORE = 225              # device bytes per stored cell of Flow3D (from its allocation list; not measured)
BYTES_TWIN = 205              # the fp64 twin built at the first stalled solve
BYTES_JAX_IMM = 176           # the JAX immersion arrays when the set-up runs on the GPU


def defaults(re: float) -> dict:
    """The run parameters that depend on the regime: the transition (Re < 1000) or Re 3900."""
    if re >= 1000.0:
        return {"box": "parnaudeau", "t_end": 300.0, "avg": 250.0, "kick": 0.3, "p3": 0.05, "pk": 4,
                "sample": 0.5}
    return {"box": "henderson", "t_end": 500.0, "avg": 200.0, "kick": 0.3, "p3": 1e-3, "pk": 1, "sample": 0.5}


# --------------------------------------------------------------------------- grid and geometry

def _bounded_cells(length: float, h: float, align: int) -> int:
    """Interior cells covering ``length`` with one ghost layer each side and a stored size that is a multiple of
    ``align``."""
    n = math.ceil(length / h - 1e-9)
    return int(math.ceil((n + 2) / align) * align - 2)


def _periodic_cells(length: float, h: float, align: int) -> int:
    return int(max(1, math.ceil(length / h / align - 1e-9)) * align)


def span_cells(span: float, d: float | None, nz: int | None, align: int) -> int:
    """Cells across the span: ``nz`` as given, else the multiple of ``align`` nearest to ``span d`` (at least one)."""
    if nz is not None:
        if nz % align:
            raise ValueError(f"nz = {nz} is not a multiple of align = {align}")
        return int(nz)
    if d is None:
        raise ValueError("give d (cells per diameter) or nz (cells across the span)")
    return int(max(1, round(span * d / align)) * align)


def make_grid(h: float, up: float, down: float, lat: float, yside: str, nz: int, align: int) -> Grid:
    if yside not in ("slip", "periodic"):
        raise ValueError(f"yside must be 'slip' or 'periodic', got {yside!r}")
    nx = _bounded_cells(up + down, h, align)
    if yside == "slip":
        ny = _bounded_cells(lat, h, align)
        return Grid.bounded((nx, ny, nz), h, periodic=(False, False, True), ghost=(1, 1, 0))
    ny = _periodic_cells(lat, h, align)
    return Grid.bounded((nx, ny, nz), h, periodic=(False, True, True), ghost=(1, 0, 0))


def centre(grid: Grid, up: float) -> tuple[float, float]:
    """The cylinder's axis: ``up`` behind the inflow, on the centre line of the box in y."""
    return (up, 0.5 * grid.lengths[1])


def make_sdf(c):
    def sdf(points):
        dx, dy = np.asarray(points[0]) - c[0], np.asarray(points[1]) - c[1]
        r = np.hypot(dx, dy)
        rs = np.where(r > 0.0, r, 1.0)
        return r - 0.5 * DIAMETER, (dx / rs, dy / rs, np.zeros_like(r))
    return sdf


def boundary_conditions(yside: str, backflow: bool = False):
    x = (Side("inflow", sphere_3d.uniform_inflow), Side("outflow", speed=U, backflow=bool(backflow)))
    y = (Side("slip"), Side("slip")) if yside == "slip" else None
    return (x, y, None)


def check_cuda_layout(grid: Grid) -> None:
    """The CUDA core's layout: stored axes 1 and 2 multiples of 32 (axis 0 is free)."""
    if grid.shape[1] % 32 or grid.shape[2] % 32:
        raise ValueError(f"the CUDA core needs stored axes 1 and 2 to be multiples of 32, got {grid.shape}")


# --------------------------------------------------------------------------- start

def kick_and_seed(grid: Grid, c, kick: float, p3: float, pk: int):
    """``(du_x, du_y)`` of the start: the v bump of ``kick`` (uniform in z) and the u seed of ``p3`` (modes 1..pk)."""
    dux = np.zeros(grid.shape)
    duy = np.zeros(grid.shape)
    if kick:
        x, y, _ = grid.faces(1)
        r2 = (x - c[0] - KICK["offset"]) ** 2 + (y - c[1]) ** 2
        duy = kick * U * np.exp(-r2 / KICK["radius"] ** 2)
    if p3:
        x, y, z = grid.faces(0)
        r2 = (x - c[0] - SEED["offset"]) ** 2 + (y - c[1]) ** 2
        lz = grid.lengths[2]
        mod = sum(np.cos(2.0 * math.pi * k * z / lz + k) for k in range(1, int(pk) + 1)) / max(int(pk), 1)
        dux = p3 * U * np.exp(-r2 / SEED["radius"] ** 2) * mod
    return dux, duy


def initial_velocity(grid: Grid, c, kick: float, p3: float, pk: int):
    dux, duy = kick_and_seed(grid, c, kick, p3, pk)
    return (U + dux, duy, np.zeros(grid.shape))


# --------------------------------------------------------------------------- forces

def force_setup(grid: Grid, sdf, mu):
    """``(own faces, block, weights)`` of the momentum exchange (as :func:`fluidcraft.cases.flows.schaefer_turek_3d_1z.make_force`), numpy."""
    own_f = [np.asarray(sdf(grid.faces(d))[0] < OWN_MARGIN) & grid.face_mask(d) for d in range(3)]
    own_c = np.asarray(sdf(grid.centres())[0] < OWN_MARGIN) & grid.cell_mask()
    block = sphere_3d._block(own_f + [own_c])
    vol = grid.h ** 3
    weights = []
    for j in range(3):
        m = np.asarray(mu[j], dtype=np.float64)
        dmu = (np.roll(m, -1, axis=j) - m) / grid.h
        weights.append(np.ascontiguousarray(vol * own_c[block] * dmu[block]))
    return own_f, block, tuple(weights)


def make_impulse(grid: Grid, own_f, block, weights):
    """``impulse(f, mixed, phi)`` of one stage on the reference layer (jnp)."""
    vol = grid.h ** 3
    of = [jnp.asarray(m[block], dtype=jnp.float64) for m in own_f]
    w = [jnp.asarray(a) for a in weights]

    def impulse(f, mixed, phi):
        mix = [vol * ops.fixed_sum(of[j] * (mixed[j][block] - f[j][block])) for j in range(3)]
        prs = [ops.fixed_sum(w[j] * phi[block]) for j in range(3)]
        return jnp.stack(mix) + jnp.stack(prs)

    return impulse


# --------------------------------------------------------------------------- readouts (host, numpy)

def centred(u, d: int) -> np.ndarray:
    a = np.asarray(u[d], dtype=np.float64)
    return 0.5 * (a + np.roll(a, -1, axis=d))


def _row_weights(grid: Grid, axis: int, coord: float):
    """``(i0, w)``: cell-centred values at ``coord`` along ``axis`` = (1 - w) [i0] + w [i0 + 1]."""
    xi = coord / grid.h + grid.ghost[axis] - 0.5
    i0 = int(math.floor(xi))
    return i0, xi - i0


def centreline_u(grid: Grid, c, u) -> tuple[np.ndarray, np.ndarray]:
    """``(x, u)``: the span-averaged cell-centred u_x on y = y_c at the interior cell centres."""
    ux = centred(u, 0).mean(axis=2)
    j0, w = _row_weights(grid, 1, c[1])
    line = (1.0 - w) * ux[:, j0] + w * ux[:, j0 + 1]
    g, n = grid.ghost[0], grid.cells[0]
    x = (np.arange(n) + 0.5) * grid.h
    return x, line[g:g + n]


def pressure_readouts(grid: Grid, c, p) -> dict:
    """Base pressure (q234 extrapolation of the span mean), inflow-plane and side reference pressures."""
    p = np.asarray(p, dtype=np.float64)
    pm = p.mean(axis=2)
    plane = Grid.bounded(grid.cells[:2], grid.h, periodic=grid.periodic[:2], ghost=grid.ghost[:2])
    terms = schaefer_turek_2d._extrapolation(plane, (c[0] + 0.5 * DIAMETER, c[1]), (1.0, 0.0), schaefer_turek_2d.PROBE_CELLS)
    pb = float(schaefer_turek_2d._interp(pm, terms))
    gx, gy = grid.ghost[0], grid.ghost[1]
    ny = grid.cells[1]
    p_in = float(pm[gx, gy:gy + ny].mean())
    i0, w = _row_weights(grid, 0, c[0])
    side = (1.0 - w) * pm[i0] + w * pm[i0 + 1]
    p_side = float(0.5 * (side[gy] + side[gy + ny - 1]))
    return {"p_base": pb, "p_in": p_in, "p_side": p_side}


def wake_box(grid: Grid, c) -> tuple[slice, slice]:
    """Interior cell ranges (x, y) of the spanwise-energy box."""
    h = grid.h
    gx, gy = grid.ghost[0], grid.ghost[1]
    i0 = gx + int(math.floor((c[0] + WAKE["start"]) / h))
    i1 = gx + min(grid.cells[0] - 1, int(math.ceil((c[0] + WAKE["start"] + WAKE["length"]) / h)))
    j0 = gy + max(0, int(math.floor((c[1] - WAKE["half_width"]) / h)))
    j1 = gy + min(grid.cells[1], int(math.ceil((c[1] + WAKE["half_width"]) / h)))
    return slice(i0, max(i1, i0 + 1)), slice(j0, max(j1, j0 + 1))


def spanwise_energy(comps, h: float, modes: int = MODES, free=(U, 0.0, 0.0)) -> dict:
    """Energies of cell-centred velocity components ``comps`` (each ``(nx, ny, nz)``, z last).

    ``e3``: sum of (u - span mean)^2 h^3; ``ek``: its part in the spanwise modes k = 1 .. ``modes`` (Parseval on the
    one-sided spectrum); ``ew``: the energy of the third component; ``ewake``: of u - ``free``.
    """
    nz = comps[0].shape[2]
    vol = h ** 3
    e3, ewake = 0.0, 0.0
    ek = np.zeros(modes)
    for a, f in zip(comps, free):
        a = np.asarray(a, dtype=np.float64)
        e3 += float(np.sum((a - a.mean(axis=2, keepdims=True)) ** 2)) * vol
        ewake += float(np.sum((a - f) ** 2)) * vol
        if nz > 1:
            spec = np.abs(np.fft.rfft(a, axis=2) / nz) ** 2
            for k in range(1, min(modes, nz // 2) + 1):
                weight = 1.0 if (nz % 2 == 0 and k == nz // 2) else 2.0
                ek[k - 1] += weight * nz * float(np.sum(spec[..., k])) * vol
    ew = float(np.sum(np.asarray(comps[2], dtype=np.float64) ** 2)) * vol
    return {"e3": e3, "ek": ek, "ew": ew, "ewake": ewake}


def sample(grid: Grid, c, u, p) -> dict:
    """Every readout of one state: pressures, the centreline u and the wake energies."""
    out = pressure_readouts(grid, c, p)
    x, line = centreline_u(grid, c, u)
    out["ucl"] = line
    sx, sy = wake_box(grid, c)
    comps = [centred(u, d)[sx, sy, :] for d in range(3)]
    out.update(spanwise_energy(comps, grid.h))
    return out


def recirculation_length(x, u, x_base: float):
    """``(L_r, U_min)``: from ``x_base`` to the first upward zero crossing of ``u`` downstream of its minimum."""
    x, u = np.asarray(x, dtype=np.float64), np.asarray(u, dtype=np.float64)
    sel = x > x_base
    xs, us = x[sel], u[sel]
    if xs.size < 2:
        return None, None
    i = int(np.argmin(us))
    umin = float(us[i])
    if umin >= 0.0:
        return None, umin
    for j in range(i, xs.size - 1):
        if us[j] < 0.0 <= us[j + 1]:
            x0 = xs[j] - us[j] * (xs[j + 1] - xs[j]) / (us[j + 1] - us[j])
            return float(x0 - x_base), umin
    return None, umin


def growth_rate(t, e, t0: float | None = None, t1: float | None = None) -> dict:
    """Least-squares slope of ln ``e`` over ``t0 <= t <= t1``: ``sigma_e`` (energy) and ``sigma_a = sigma_e / 2``."""
    t, e = np.asarray(t, dtype=np.float64), np.asarray(e, dtype=np.float64)
    sel = np.ones(t.shape, dtype=bool)
    if t0 is not None:
        sel &= t >= t0
    if t1 is not None:
        sel &= t <= t1
    sel &= e > 0.0
    if int(sel.sum()) < 3:
        return {"sigma_e": None, "sigma_a": None, "points": int(sel.sum())}
    tt, le = t[sel], np.log(e[sel])
    a, b = np.polyfit(tt, le, 1)
    fit = a * tt + b
    ss = float(np.sum((le - le.mean()) ** 2))
    r2 = 1.0 - float(np.sum((le - fit) ** 2)) / ss if ss > 0.0 else 1.0
    return {"sigma_e": float(a), "sigma_a": 0.5 * float(a), "r2": r2, "points": int(sel.sum()),
            "t0": float(tt[0]), "t1": float(tt[-1])}


def growth_blocks(t, e, block: float) -> list:
    """Slopes of ln e over consecutive blocks of ``block`` time units (the trend: decay, growth, saturation)."""
    t = np.asarray(t, dtype=np.float64)
    if t.size < 3:
        return []
    out, a = [], float(t[0])
    while a + 0.5 * block <= t[-1]:
        g = growth_rate(t, e, a, a + block)
        if g["sigma_e"] is not None:
            out.append({"t0": a, "t1": min(a + block, float(t[-1])), "sigma_e": g["sigma_e"]})
        a += block
    return out


def classify(sigma_e, rel: float | None, threshold: float = GROWTH_THRESHOLD) -> str:
    """``growing``, ``decaying``, ``saturated 3D`` or ``2D`` from the energy growth rate and e3 / ewake."""
    if sigma_e is None:
        return "undetermined"
    if sigma_e > threshold:
        return "growing"
    if sigma_e < -threshold:
        return "decaying"
    return "saturated 3D" if (rel is not None and rel > SATURATED) else "2D"


def expectation(re: float, span: float) -> dict:
    """What Henderson (1997) leads one to expect for this Re and span (Table 2 where it has the pair)."""
    for r, s, state in HENDERSON_TABLE2:
        if abs(r - re) < 1e-9 and abs(s - span) < 1e-3:
            grows = "decays" not in state and "bi-stable" not in state
            return {"expected": "grows" if grows else ("bi-stable" if "bi-stable" in state else "decays"),
                    "basis": f"Table 2: {state}"}
    if abs(span - MODE_A["span"]) < 1e-3:
        return {"expected": "grows" if re > MODE_A["re"] else "decays",
                "basis": "mode A threshold Re 188.5 at 3.96 D (pp. 67, 95); not a Table 2 pair"}
    if abs(span - MODE_B["span"]) < 1e-3:
        if re <= MODE_B["re_stable"]:
            return {"expected": "decays",
                    "basis": "below the mode B threshold (255 decays, Table 2) and mode A excluded by the span"}
        if re >= MODE_B["re_unstable"]:
            return {"expected": "grows", "basis": "above the mode B threshold (260 grows, Table 2)"}
        return {"expected": "undetermined", "basis": "between 255 (decays) and 260 (grows)"}
    return {"expected": "undetermined", "basis": "span not one of Henderson's 3.96 D or 0.822 D"}


def strouhal(t, cl) -> dict:
    """St from the mean period of upward zero crossings of C_L - mean (Henderson's rule, p. 75) and from the
    peak of the Hann-windowed periodogram (parabolic refinement)."""
    t, cl = np.asarray(t, dtype=np.float64), np.asarray(cl, dtype=np.float64)
    out = {"st": None, "st_spectrum": None, "periods": 0}
    if t.size < 8:
        return out
    y = cl - cl.mean()
    ups = sphere_3d._crossings(t, y)
    if ups.size >= 3:
        out["st"] = float(DIAMETER / (U * np.mean(np.diff(ups))))
        out["periods"] = int(ups.size - 1)
    dt = float(np.mean(np.diff(t)))
    spec = np.abs(np.fft.rfft(y * np.hanning(y.size))) ** 2
    freq = np.fft.rfftfreq(y.size, dt)
    if spec.size > 3:
        k = int(np.argmax(spec[1:])) + 1
        f = freq[k]
        if 1 <= k < spec.size - 1:
            a, b, cc = np.log(spec[k - 1:k + 2] + 1e-300)
            den = a - 2.0 * b + cc
            if den != 0.0:
                f = freq[k] + 0.5 * (a - cc) / den * (freq[1] - freq[0])
        out["st_spectrum"] = float(f * DIAMETER / U)
    return out


# --------------------------------------------------------------------------- configuration

def configure(re: float, d: float | None = None, span: float | None = None, nz: int | None = None,
              up: float | None = None, down: float | None = None, lat: float | None = None,
              yside: str | None = None, t_end: float | None = None, avg: float | None = None,
              sample_every: float | None = None, kick: float | None = None, p3: float | None = None,
              pk: int | None = None, twod: bool = False, wall_shift: bool = False, convection: str | None = None,
              path: str = "auto", init_from=None, save: bool = True, budget: float | None = None,
              coef: float = 0.25, tol: float = 1e-10, cg: str | None = None, backflow: bool = False,
              align: int | None = None, setup: str = "default", gwin: float | None = None,
              gblock: float = 50.0) -> dict:
    """All parameters of a run with the regime's defaults filled in, and the grid."""
    re = float(re)
    base = defaults(re)
    box = BOXES[base["box"]]
    if span is None:
        span = math.pi if re >= 1000.0 else MODE_A["span"]
    if path not in ("auto", "cuda", "ref"):
        raise ValueError(f"path must be auto, cuda or ref, got {path!r}")
    if path == "auto":
        from fluidcraft.cuda import step3d as c3

        path = "cuda" if c3.available() else "ref"
    align = int(align or CUDA_ALIGN)
    nz_full = span_cells(float(span), d, nz, align)
    h = float(span) / nz_full
    nz_run = align if twod else nz_full
    cfg = {
        "re": re, "nu": U * DIAMETER / re, "span_requested": float(span), "nz": nz_run, "nz_full": nz_full,
        "h": h, "d_over_h": DIAMETER / h, "twod": bool(twod),
        "up": float(box["up"] if up is None else up), "down": float(box["down"] if down is None else down),
        "lat": float(box["lat"] if lat is None else lat), "yside": box["yside"] if yside is None else yside,
        "t_end": float(base["t_end"] if t_end is None else t_end),
        "avg": float(base["avg"] if avg is None else avg),
        "sample": float(base["sample"] if sample_every is None else sample_every),
        "kick": float(base["kick"] if kick is None else kick),
        "p3_given": p3 is not None, "p3": float(base["p3"] if p3 is None else p3),
        "pk": int(base["pk"] if pk is None else pk),
        "wall_shift": bool(wall_shift), "convection": convection_option.name(convection), "path": path,
        "init_from": None if init_from is None else str(init_from), "save": bool(save),
        "budget": budget, "coef": float(coef), "tol": float(tol), "cg": cg, "backflow": bool(backflow),
        "align": align, "setup": setup, "gblock": float(gblock),
    }
    if twod:
        cfg["p3"] = 0.0
    cfg["gwin"] = float(0.5 * cfg["t_end"] if gwin is None else gwin)
    grid = make_grid(h, cfg["up"], cfg["down"], cfg["lat"], cfg["yside"], nz_run, align)
    cfg["grid"] = grid
    if path == "cuda":
        check_cuda_layout(grid)
    limit = min(cfg["coef"] * h / U, SIGMA_MAX * h * h / cfg["nu"])
    cfg["per_unit"] = int(math.ceil(1.0 / limit - 1e-9))
    cfg["dt"] = 1.0 / cfg["per_unit"]
    cfg["sps"] = max(1, int(round(cfg["sample"] * cfg["per_unit"])))
    return cfg


def run_name(cfg: dict) -> str:
    name = f"cyl3d_re{cfg['re']:g}_s{cfg['span_requested']:.4g}_nz{cfg['nz_full']}"
    if cfg["twod"]:
        name += "_2d"
    if cfg["yside"] != BOXES[defaults(cfg["re"])["box"]]["yside"]:
        name += f"_y{cfg['yside']}"
    if cfg["wall_shift"]:
        name += "_shift"
    name += f"_{cfg['convection']}_{cfg['path']}"
    return name


# --------------------------------------------------------------------------- runners (one per solver path)

class _RefRunner:
    """The reference layer's bounded step, one compiled step called ``sps`` times per sample."""

    def __init__(self, cfg, grid, bc, imm, own_f, block, weights):
        dt, sps = cfg["dt"], cfg["sps"]
        impulse = make_impulse(grid, own_f, block, weights)
        step = make_bounded_immersed_step(grid, cfg["nu"], dt, bc, tol=cfg["tol"], outflow="all",
                                          prescribed="kept", **convection_option.options(cfg["convection"], grid))

        # a small grid: the multigrid hierarchy is formed once, eagerly, and enters the compiled step as constants
        # (on the quick grid this cuts the CPU compile from about 4.8 min to under a minute); a large grid forms it
        # inside the step, as b22 and xc do
        eager = int(np.prod(grid.shape)) <= EAGER_PRECOND_MAX
        fixed = make_preconditioner(poisson_weights(imm, grid), grid.h, "mg", grid.periodic) if eager else None

        def one(u, phi, imm):
            precond = fixed if eager else make_preconditioner(poisson_weights(imm, grid), grid.h, "mg", grid.periodic)
            u, phi, st = step(u, phi, imm, precond)
            q = 0.5 * impulse(st["f1"], st["mixed1"], st["phi1"]) + impulse(st["w"], st["mixed2"], st["phi2"])
            p = (0.5 * st["phi1"] + st["phi2"]) / dt
            return u, phi, p, -q / dt, st["iterations"]

        self.imm, self.sps = imm, sps
        self.fn = jax.jit(one)
        self.u = self.phi = None

    def set_state(self, u, phi, t, step):
        self.u = tuple(jnp.asarray(a) for a in u)
        self.phi = jnp.zeros(self.u[0].shape) if phi is None else jnp.asarray(phi)

    def advance(self):
        forces, iters, p = [], [], None
        for _ in range(self.sps):
            self.u, self.phi, p, f, it = self.fn(self.u, self.phi, self.imm)
            forces.append(f)
            iters.append(it)
        jax.block_until_ready(self.u)
        return (np.stack([np.asarray(f) for f in forces]), tuple(np.asarray(a) for a in self.u),
                np.asarray(self.phi), np.asarray(p), float(np.mean([np.asarray(i) for i in iters])), [])


class _CudaRunner:
    """The same step on the 3D CUDA core with the forces summed on the device."""

    def __init__(self, cfg, grid, bc, imm, own_f, block, weights):
        from fluidcraft.cuda import step3d as c3

        self.dt, self.sps, self.shape = cfg["dt"], cfg["sps"], grid.shape
        self.vol = grid.h ** 3
        self.core = c3.Flow3D(grid, cfg["nu"], cfg["dt"], bc, convection=cfg["convection"], tol=cfg["tol"],
                              imm=imm, forces=(own_f, block, weights), outflow="all", cg_mode=cfg["cg"],
                              hist_cap=max(65536, 2 * cfg["sps"]))
        self.nfall = 0

    def set_state(self, u, phi, t, step):
        self.core.set_state(tuple(np.asarray(a, dtype=np.float64) for a in u),
                            None if phi is None else np.asarray(phi, dtype=np.float64), t=t, step=step)

    def advance(self):
        core, n = self.core, self.sps
        core.advance(n)
        hist = core.force_history(n)
        i1 = self.vol * hist[:, 0, 0:3] + hist[:, 0, 3:6]
        i2 = self.vol * hist[:, 1, 0:3] + hist[:, 1, 3:6]
        force = -(0.5 * i1 + i2) / self.dt
        u, phi = core.state()
        x1 = np.asarray(core.s.get_f64("x1", list(self.shape)))
        p = (0.5 * x1 + 0.5 * phi) / self.dt
        h = core.history(n)
        iters = float(np.mean(np.concatenate([h["iters1"], h["iters2"]])))
        new = core.fallbacks[self.nfall:]
        self.nfall = len(core.fallbacks)
        return force, u, phi, p, iters, list(new)


# --------------------------------------------------------------------------- the run

RECORD_KEYS = ("ft", "cd", "cy", "cz", "st", "p_base", "p_in", "p_side", "e3", "ew", "ewake", "cg")


def _empty_record(nx: int) -> dict:
    rec = {k: np.zeros(0) for k in RECORD_KEYS}
    rec["ek"] = np.zeros((0, MODES))
    rec["ucl"] = np.zeros((0, nx))
    return rec


def save_state(path, cfg: dict, grid: Grid, u, phi, t: float, step: int, rec: dict) -> None:
    np.savez(path, u0=np.asarray(u[0]), u1=np.asarray(u[1]), u2=np.asarray(u[2]), phi=np.asarray(phi),
             h=grid.h, ghost=np.asarray(grid.ghost), shape=np.asarray(grid.shape),
             periodic=np.asarray(grid.periodic), t=t, step=step, re=cfg["re"],
             **{f"rec_{k}": v for k, v in rec.items()})


def z_spread(u) -> float:
    """Largest |u - span mean| over the three components."""
    return max(float(np.max(np.abs(np.asarray(a) - np.asarray(a).mean(axis=2, keepdims=True)))) for a in u)


def load_state(path, grid: Grid):
    """``(u, phi, t, step, record or None, mode, spread)``: ``mode`` "exact" (same grid) or "broadcast" (the span
    mean of a state whose z spread is below ``BROADCAST_TOL``, on a grid with the same h and x-y layout)."""
    data = np.load(path)
    shape = tuple(int(v) for v in data["shape"])
    same_h = abs(float(data["h"]) - grid.h) < 1e-12 * grid.h
    same_xy = shape[:2] == grid.shape[:2] and tuple(int(v) for v in data["ghost"]) == grid.ghost
    if same_h and shape == grid.shape and same_xy:
        rec = {k[4:]: np.asarray(data[k]) for k in data.files if k.startswith("rec_")}
        u = tuple(np.asarray(data[f"u{d}"]) for d in range(3))
        return u, np.asarray(data["phi"]), float(data["t"]), int(data["step"]), rec, "exact", z_spread(u)
    if not (same_h and same_xy):
        raise ValueError(f"{path}: another grid (shape {shape}, h {float(data['h'])}); need the same h and x-y layout")
    saved = tuple(np.asarray(data[f"u{d}"]) for d in range(3))
    spread = z_spread(saved)
    if spread > BROADCAST_TOL * U:
        raise ValueError(f"{path}: the saved state is not uniform in z (spread {spread:.3e}); cannot broadcast")
    u = tuple(np.broadcast_to(a.mean(axis=2, keepdims=True), grid.shape).copy() for a in saved)
    phi = np.broadcast_to(np.asarray(data["phi"]).mean(axis=2, keepdims=True), grid.shape).copy()
    return u, phi, float(data["t"]), int(data["step"]), None, "broadcast", spread


def _max_divergence(grid: Grid, u, sdf) -> float:
    """Largest |div u| h / U over interior cells more than two cells from the surface."""
    h = grid.h
    div = sum((np.roll(np.asarray(u[d]), -1, axis=d) - np.asarray(u[d])) / h for d in range(3))
    far = (np.asarray(sdf(grid.centres())[0]) > 2.0 * h) & grid.cell_mask()
    return float(np.max(np.abs(div[far]))) * h / U


def _net_outflux(grid: Grid, u) -> float:
    g, n = grid.ghost[0], grid.cells[0]
    ys = grid.interior[1]
    inflow = float(np.sum(np.asarray(u[0])[g, ys, :]))
    outflow = float(np.sum(np.asarray(u[0])[g + n, ys, :]))
    return (outflow - inflow) / (grid.cells[1] * grid.cells[2])


def simulate(cfg: dict, log=None, out_dir: Path | None = None) -> dict:
    """March the run of ``cfg`` (from :func:`configure`) to ``t_end``; returns the record and diagnostics."""
    clock0 = time.perf_counter()
    grid = cfg["grid"]
    c = centre(grid, cfg["up"])
    sdf = make_sdf(c)
    bc = boundary_conditions(cfg["yside"], cfg["backflow"])
    fill = make_fill(grid, bc)
    sigma = cfg["nu"] * cfg["dt"] / grid.h ** 2

    def build():
        imm = measure(grid, sdf, sphere_3d.at_rest, EPS_CELLS, sigma if cfg["wall_shift"] else None)
        mu = poisson_weights(imm, grid)
        own_f, block, weights = force_setup(grid, sdf, mu)
        runner_cls = _CudaRunner if cfg["path"] == "cuda" else _RefRunner
        return runner_cls(cfg, grid, bc, imm, own_f, block, weights), block

    start = time.perf_counter()
    if cfg["setup"] == "cpu":
        with jax.default_device(jax.devices("cpu")[0]):
            runner, block = build()
    else:
        runner, block = build()
    setup_seconds = time.perf_counter() - start

    nx = grid.cells[0]
    init_mode, init_spread, rec = "fresh", None, _empty_record(nx)
    if cfg["init_from"] is None:
        u0 = initial_velocity(grid, c, cfg["kick"], cfg["p3"], cfg["pk"])
        phi0, t0, step0 = None, 0.0, 0
    else:
        u0, phi0, t0, step0, saved, init_mode, init_spread = load_state(cfg["init_from"], grid)
        if saved is not None:
            rec = saved
        if cfg["p3_given"] and cfg["p3"]:
            dux, _ = kick_and_seed(grid, c, 0.0, cfg["p3"], cfg["pk"])
            u0 = (u0[0] + dux, u0[1], u0[2])
    u0 = tuple(np.asarray(a) for a in fill(tuple(jnp.asarray(a) for a in u0)))
    runner.set_state(u0, phi0, t0, step0)

    per_unit, sps, dt = cfg["per_unit"], cfg["sps"], cfg["dt"]
    target = int(round(cfg["t_end"] * per_unit))
    segments = max(0, int(math.ceil((target - step0) / sps)))
    t_avg0 = cfg["t_end"] - cfg["avg"]
    scale = 1.0 / (0.5 * U * U * DIAMETER * grid.lengths[2])
    step, seconds, stopped, fallbacks = step0, 0.0, "t_end", []
    u = u0
    phi = phi0 if phi0 is not None else np.zeros(grid.shape)
    first_call = None
    for k in range(segments):
        a = time.perf_counter()
        force, u, phi, p, iters, falls = runner.advance()
        dur = time.perf_counter() - a
        if first_call is None:
            first_call = dur
        else:
            seconds += dur
        fallbacks.extend(falls)
        coeff = np.asarray(force) * scale
        ft = (step + np.arange(sps) + 0.5) * dt
        step += sps
        t = step * dt
        s = sample(grid, c, u, p)
        rec["ft"] = np.concatenate([rec["ft"], ft])
        for key, col in (("cd", 0), ("cy", 1), ("cz", 2)):
            rec[key] = np.concatenate([rec[key], coeff[:, col]])
        for key in ("p_base", "p_in", "p_side", "e3", "ew", "ewake"):
            rec[key] = np.append(rec[key], s[key])
        rec["st"] = np.append(rec["st"], t)
        rec["cg"] = np.append(rec["cg"], iters)
        rec["ek"] = np.concatenate([rec["ek"], s["ek"][None, :]], axis=0)
        rec["ucl"] = np.concatenate([rec["ucl"], s["ucl"][None, :]], axis=0)
        finite = bool(np.all(np.isfinite(coeff)))
        if log is not None and ((k + 1) % max(1, int(round(5.0 / cfg["sample"]))) == 0 or k + 1 == segments
                                or not finite):
            log(f"t={t:.2f} step={step} C_D={coeff[-1, 0]:.4f} C_L={coeff[-1, 1]:.4f} e3={s['e3']:.3e} "
                f"cg={iters:.1f} {dur:.2f}s/sample")
        if not finite:
            stopped = "not finite"
            break
        if cfg["budget"] is not None and time.perf_counter() - clock0 + 1.5 * dur > cfg["budget"]:
            stopped = "budget"
            break
    cells = int(np.prod(grid.cells))
    stored = int(np.prod(grid.shape))
    timed = max(step - step0 - (sps if first_call is not None else 0), 0)
    out = {
        "case": "cylinder_re3900_3d.run", "path": cfg["path"], "convection": cfg["convection"], "re": cfg["re"], "nu": cfg["nu"],
        "span": grid.lengths[2], "span_requested": cfg["span_requested"], "nz": grid.cells[2],
        "nz_full": cfg["nz_full"], "twod": cfg["twod"], "h": grid.h, "d_over_h": DIAMETER / grid.h,
        "stored": list(grid.shape), "cells": list(grid.cells), "ghost": list(grid.ghost),
        "cell_count": cells, "stored_count": stored, "lengths": list(grid.lengths),
        "upstream": cfg["up"], "downstream": grid.lengths[0] - cfg["up"], "lateral": grid.lengths[1],
        "yside": cfg["yside"], "backflow": cfg["backflow"], "centre": list(c),
        "blockage": DIAMETER / grid.lengths[1],
        "dt": dt, "steps_per_unit": per_unit, "steps_per_sample": sps, "cfl_u": dt * U / grid.h, "sigma": sigma,
        "wall_shift": cfg["wall_shift"],
        "wall_shift_cells": wall_offset_cells(sigma, EPS_CELLS) if cfg["wall_shift"] else None,
        "kick": cfg["kick"], "p3": cfg["p3"], "pk": cfg["pk"], "init_from": cfg["init_from"], "init_mode": init_mode,
        "init_z_spread": init_spread,
        "t_start": t0, "t_end": step * dt, "t_end_requested": cfg["t_end"], "avg": cfg["avg"], "t_avg0": t_avg0,
        "steps": step - step0, "stopped": stopped, "fallbacks": fallbacks,
        "setup_seconds": setup_seconds, "first_call_seconds": first_call, "seconds": seconds,
        "ms_per_step": 1e3 * seconds / max(timed, 1),
        "ns_per_stored_cell_step": 1e9 * seconds / max(timed * stored, 1),
        "force_block": [[b.start, b.stop] for b in block],
        "max_div": _max_divergence(grid, u, sdf), "net_outflux": _net_outflux(grid, u),
        "finite": stopped != "not finite",
    }
    x, _ = centreline_u(grid, c, u)
    out["ucl_x"] = x
    if cfg["save"] and out_dir is not None:
        path = Path(out_dir) / f"{run_name(cfg)}_state.npz"
        save_state(path, cfg, grid, u, phi, step * dt, step, rec)
        out["saved_to"] = str(path)
    out["record"] = rec
    out["final_u"] = u
    return out


# --------------------------------------------------------------------------- analysis

def analyse(sim: dict, gwin: float | None = None, gblock: float = 50.0) -> dict:
    """Means over the averaging window, St, -C_pb, L_r, and the growth of the spanwise energy."""
    rec = sim["record"]
    t0 = sim["t_avg0"]
    ft = rec["ft"]
    sel = ft >= t0
    out = {"window": [float(t0), float(ft[-1]) if ft.size else None]}
    if sel.sum() >= 2:
        cd, cl, cz = rec["cd"][sel], rec["cy"][sel], rec["cz"][sel]
        out.update({"c_d_mean": float(cd.mean()), "c_d_rms": float(cd.std()), "c_l_mean": float(cl.mean()),
                    "c_l_rms": float(np.sqrt(np.mean(cl ** 2))), "c_z_rms": float(np.sqrt(np.mean(cz ** 2)))})
        out.update(strouhal(ft[sel], cl))
    ssel = rec["st"] >= t0 - 1e-9
    if ssel.sum() >= 1:
        cpb = (rec["p_base"][ssel] - rec["p_in"][ssel]) / (0.5 * U * U)
        cpb_side = (rec["p_base"][ssel] - rec["p_side"][ssel]) / (0.5 * U * U)
        out.update({"minus_c_pb": float(-cpb.mean()), "minus_c_pb_side_reference": float(-cpb_side.mean()),
                    "samples_in_window": int(ssel.sum())})
    n = int(ssel.sum())
    if n:
        ubar = rec["ucl"][ssel].mean(axis=0)
        lr, umin = recirculation_length(sim["ucl_x"], ubar, sim["centre"][0] + 0.5 * DIAMETER)
        out.update({"l_r": lr, "u_min": umin, "centreline_samples": n})
        out["centreline_mean_u"] = {"x_minus_xc": [float(v) for v in np.asarray(sim["ucl_x"]) - sim["centre"][0]],
                                    "u": [float(v) for v in ubar]}
    st, e3 = rec["st"], rec["e3"]
    if st.size >= 3:
        gw = 0.5 * float(st[-1] - st[0]) if gwin is None else gwin
        g = growth_rate(st, e3, float(st[-1]) - gw, None)
        rel = float(e3[-1] / rec["ewake"][-1]) if rec["ewake"][-1] > 0.0 else None
        modes = {}
        for k in range(MODES):
            gk = growth_rate(st, rec["ek"][:, k], float(st[-1]) - gw, None)
            modes[str(k + 1)] = {"wavelength": sim["span"] / (k + 1), "e_final": float(rec["ek"][-1, k]),
                                 "sigma_e": gk["sigma_e"]}
        dominant = int(np.argmax(rec["ek"][-1])) + 1 if np.any(rec["ek"][-1] > 0.0) else None
        out["spanwise"] = {"growth": g, "blocks": growth_blocks(st, e3, gblock), "e3_final": float(e3[-1]),
                           "ew_final": float(rec["ew"][-1]), "e3_over_ewake": rel,
                           "state": classify(g["sigma_e"], rel), "modes": modes, "dominant_mode": dominant,
                           "expectation": expectation(sim["re"], sim["span_requested"])}
    if sim["re"] >= 1000.0:
        out["reference"] = REFERENCE_3900
    return out


def summarize(sim: dict, cfg: dict | None = None, every: float = 0.1) -> dict:
    """The report: settings, diagnostics, analysis and the histories (forces thinned to ``every``)."""
    out = {k: v for k, v in sim.items() if k not in ("record", "final_u", "ucl_x")}
    out["analysis"] = analyse(sim, None if cfg is None else cfg["gwin"], 50.0 if cfg is None else cfg["gblock"])
    rec = sim["record"]
    ft = rec["ft"]
    stride = max(1, int(round(every / sim["dt"])))
    out["history"] = {"t": ft[::stride].tolist(), "c_d": rec["cd"][::stride].tolist(),
                      "c_l": rec["cy"][::stride].tolist(), "c_z": rec["cz"][::stride].tolist()}
    out["samples"] = {"t": rec["st"].tolist(), "e3": rec["e3"].tolist(), "ew": rec["ew"].tolist(),
                      "ewake": rec["ewake"].tolist(), "ek": rec["ek"].tolist(), "p_base": rec["p_base"].tolist(),
                      "p_in": rec["p_in"].tolist(), "p_side": rec["p_side"].tolist(), "cg": rec["cg"].tolist()}
    return out


# --------------------------------------------------------------------------- plan and cases

PLAN = (
    # (label, spec): the runs of the plan
    *[(f"mode A precursor Re {r}", f"re={r},span=3.96,nz=96,twod=1,t=300") for r in (180, 190, 200, 230, 260, 280)],
    *[(f"mode A Re {r}", f"re={r},span=3.96,nz=96,t=700,p3=0.001,init=<precursor>")
      for r in (180, 190, 200, 230, 260, 280)],
    *[(f"mode B Re {r}", f"re={r},span=0.822,nz=32,t=500") for r in (180, 190, 200, 230, 260, 280)],
    *[(f"Re 3900 nz {n} {s}", f"re=3900,nz={n},conv={s},t=300") for n in (96, 160) for s in ("central", "quick")],
)


def cost(cfg: dict, t_start: float = 0.0) -> dict:
    """Estimate on one H200: stored cells, steps, hours at ``NS_PER_CELL_STEP``, device memory."""
    grid = cfg["grid"]
    stored = int(np.prod(grid.shape))
    steps = int(round((cfg["t_end"] - t_start) * cfg["per_unit"]))
    return {"stored": list(grid.shape), "stored_cells": stored, "d_over_h": cfg["d_over_h"],
            "lengths": [round(v, 3) for v in grid.lengths], "steps": steps, "dt": cfg["dt"],
            "hours_h200": stored * steps * NS_PER_CELL_STEP * 1e-9 / 3600.0,
            "memory_gb": stored * BYTES_CORE / 1e9,
            "memory_gb_with_twin": stored * (BYTES_CORE + BYTES_TWIN) / 1e9,
            "memory_gb_setup_on_gpu": stored * (BYTES_CORE + BYTES_TWIN + BYTES_JAX_IMM) / 1e9}


def plan() -> list:
    rows = []
    for label, spec in PLAN:
        opts = _parse_run(spec.replace(",init=<precursor>", ""))
        t_start = 300.0 if "precursor" not in label and "init=" in spec else 0.0
        cfg = configure(path="ref", **opts)
        rows.append({"label": label, "spec": spec, **cost(cfg, t_start)})
    return rows


QUICK = {"re": 200.0, "d": 4, "span": 2.0, "up": 3.0, "down": 6.0, "lat": 6.0, "t_end": 1.0, "avg": 0.5,
         "sample_every": 0.25, "align": 8, "path": "ref", "save": False, "convection": "central"}


def quick_run(p3: float = 0.0, **kw) -> dict:
    """A short run on a CPU (D/h 4, span 2 D, 1 time unit, central, reference layer): 16 steps in a few seconds
    after a compile of under a minute."""
    opts = dict(QUICK, p3=p3, **kw)
    cfg = configure(**opts)
    sim = simulate(cfg)
    return {"cfg": cfg, "sim": sim}


def coarsens_evenly(n: int) -> bool:
    """Whether a stored size on axis 2 stays even on every multigrid level but the last (the 3D CUDA pressure
    solver stops with "coarse axis 2 must be even" otherwise): it halves while even and at least 8
    (``fluidcraft.ref.multigrid._coarsen_flags``), so the size where it stops must be even. 96, 128, 192 and 256
    do; 160 does not (it stops at 5)."""
    s = int(n)
    while s % 2 == 0 and s >= 8:
        s //= 2
    return s % 2 == 0


def check_span_cells(nz: int, align: int = CUDA_ALIGN) -> None:
    """The cells across the span of a run on the CUDA core: a multiple of ``align`` that coarsens evenly."""
    if nz % align or not coarsens_evenly(nz):
        raise ValueError(f"nz = {nz}: the cells across the span must be a multiple of {align} whose multigrid "
                         "coarsens evenly (96, 128, 192, 256; not 160)")


def averaging_window(re: float, t_end: float) -> float:
    """The averaging window of a run to ``t_end``: the regime's share of its default run (Re 3900: the last 250 of
    300 time units, the recorded window [50, 300])."""
    base = defaults(re)
    return float(t_end) * base["avg"] / base["t_end"]


# The knobs of run (fluidcraft.harness.knobs), the route of ``fluidcraft score --spec``. The defaults are the
# validated run: Re 3900, span pi D, nz 96, the reference layer's scheme (QUICK; central diverges at nz 128), to
# t = 300 with the statistics over the last 250, the immersion set up on the CPU. The quick mode is the tiny box on
# the reference layer as before (Re 200, nz 8 across a 2 D span, central, one time unit, with and without a 3D seed).
KNOBS = {"run": [
    Knob("re", "float", default=3900.0, quick=QUICK["re"], recorded=(3900.0,), limits=(1.0, 1e5),
         regime=lambda v: {"Re": v},
         doc="Reynolds number U D / nu (from 1000 up the box of Parnaudeau et al., below it the box of the 3D "
             "transition)"),
    Knob("nz", "ints", default=(96,), quick=(8,), role="resolution", recorded=(96, 128), limits=(8, 4096),
         doc="cells across the span (D/h = nz / span), one run per value; on the CUDA core a multiple of 32 whose "
             "multigrid coarsens evenly (96, 128, 192, 256; not 160)"),
    Knob("conv", "str", default=None, quick=QUICK["convection"], optional=True,
         choices=tuple(convection_option.NAMES), role="numerics",
         doc="convection scheme (None: the default of the reference layer, QUICK; central diverges at nz 128)"),
    Knob("span", "float", default=math.pi, quick=QUICK["span"], recorded=(math.pi,), limits=(0.1, 100.0),
         doc="span L_z / D (periodic)"),
    Knob("t", "float", default=300.0, quick=QUICK["t_end"], role="run", limits=(0.01, 1e5),
         doc="end time in D / U (the statistics take the last 5/6 of the run, the last 250 of 300)"),
    Knob("setup", "str", default="cpu", choices=("cpu", "gpu"), role="run",
         doc="where the immersion is set up: cpu leaves the device memory to the step (nz 128 needs it), gpu is "
             "faster on small grids"),
]}


def _quick_rows(k: dict) -> list:
    rows = []
    for nz in k["nz"]:
        for p3 in (0.0, 1e-2):
            r = quick_run(p3, re=k["re"], d=None, nz=int(nz), span=k["span"], t_end=k["t"],
                          convection=k["conv"])
            sim, u = r["sim"], r["sim"]["final_u"]
            row = summarize(sim, r["cfg"])
            row["z_spread"] = z_spread(u)
            rows.append(row)
    return rows


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """``fluidcraft score cylinder_re3900_3d.run`` (or ``--spec case.toml``) with the values of ``KNOBS["run"]``.

    Quick: per value of ``nz``, two runs of ``t`` on the tiny box (spanwise-uniform start, then with a 3D seed) on
    the reference layer; checks finite forces, the divergence, a uniform span staying uniform, and that the seed is
    seen by the spanwise energy (``spec=None``: the case as before, Re 200, nz 8 across 2 D, one time unit).
    Full: one run from the start per value of ``nz`` (the CUDA core when it is there), averaged over the last 5/6
    of ``t``; the report's ``rows`` hold every grid (``rows.<i>.analysis.c_d_mean``, ``st``, ``minus_c_pb``,
    ``l_r``). The short timing probe of earlier is ``python -m fluidcraft.cases.flows.cylinder_re3900_3d
    re=3900,nz=96,conv=central,t=2,avg=1,save=0``."""
    k = knobs.values(KNOBS["run"], spec, quick)
    if quick:
        rows, checks = _quick_rows(k), {}
        checks["finite"] = all(r["finite"] for r in rows)
        checks["divergence"] = all(r["max_div"] < 1e-6 for r in rows)
        checks["uniform_span_stays_uniform"] = all(r["z_spread"] < UNIFORM_TOL * U for r in rows[0::2])
        checks["seed_seen"] = all(r["samples"]["e3"][-1] > 0.0 for r in rows[1::2])
        return {"case": "cylinder_re3900_3d.run", "impl": "ref", "quick": True, "rows": rows, "checks": checks,
                "passed": all(checks.values())}
    cfgs = [configure(k["re"], span=k["span"], nz=int(nz), t_end=k["t"], avg=averaging_window(k["re"], k["t"]),
                      convection=k["conv"], save=False, setup="cpu" if k["setup"] == "cpu" else "default")
            for nz in k["nz"]]
    for cfg in cfgs:                       # every grid checked before the first one runs
        if cfg["path"] == "cuda":
            check_span_cells(cfg["nz_full"], cfg["align"])
    rows = []
    for cfg in cfgs:
        sim = simulate(cfg)
        rows.append(summarize(sim, cfg))
    checks = {"finite": all(r["finite"] for r in rows), "divergence": all(r["max_div"] < 1e-6 for r in rows)}
    return {"case": "cylinder_re3900_3d.run", "impl": "cuda" if all(c["path"] == "cuda" for c in cfgs) else "ref", "quick": False,
            "rows": rows, "checks": checks, "passed": all(checks.values())}


CASES = {"run": run}


# --------------------------------------------------------------------------- command line

def _flag(v: str) -> bool:
    return v in ("1", "true", "True", "yes")


NAMES = {
    "re": ("re", float), "d": ("d", float), "span": ("span", float), "nz": ("nz", int), "up": ("up", float),
    "down": ("down", float), "lat": ("lat", float), "yside": ("yside", str), "t": ("t_end", float),
    "avg": ("avg", float), "sample": ("sample_every", float), "kick": ("kick", float), "p3": ("p3", float),
    "pk": ("pk", int), "twod": ("twod", _flag), "shift": ("wall_shift", _flag), "conv": ("convection", str),
    "path": ("path", str), "init": ("init_from", str), "save": ("save", _flag),
    "budget": ("budget", lambda v: 60.0 * float(v)), "coef": ("coef", float), "tol": ("tol", float),
    "cg": ("cg", str), "backflow": ("backflow", _flag), "align": ("align", int), "setup": ("setup", str),
    "gwin": ("gwin", float), "gblock": ("gblock", float),
}


def _parse_run(spec: str) -> dict:
    """``key=value,...``; keys: re, d (cells per D), span (D), nz, up, down, lat, yside (slip|periodic), t (end
    time), avg (averaging window, the last avg time units), sample (time units between samples), kick, p3, pk,
    twod, shift, conv (central|quick|...), path (auto|cuda|ref), init (state file), save, budget (minutes), coef,
    tol, cg (verify|compute), backflow, align, setup (default|cpu), gwin (growth-fit window), gblock."""
    out = {}
    for item in spec.split(","):
        key, value = item.split("=", 1)
        name, conv = NAMES[key]
        out[name] = conv(value)
    return out


@convection_option.entry
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="cylinder_re3900_3d: cylinder with a periodic span (3D transition, Re 3900)")
    parser.add_argument("runs", nargs="*", help="key=value,... (see _parse_run)")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--plan", action="store_true", help="print the sizes and cost estimates of the run plan")
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    if args.plan:
        print(json.dumps(plan(), indent=1))
        return 0
    if args.out_dir is None or not args.runs:
        parser.error("give --out-dir and at least one run")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for spec in args.runs:
        cfg = configure(**_parse_run(spec))
        name = run_name(cfg)
        sim = simulate(cfg, log=lambda s: print(s, flush=True), out_dir=args.out_dir)
        report = summarize(sim, cfg)
        report.update({"spec": spec, "name": name, "convection_default": convection_option.name()})
        report["environment"] = {"jax": jax.__version__, "backend": jax.default_backend(),
                                 "devices": [str(dv) for dv in jax.devices()], "host": platform.node()}
        rec = sim["record"]
        np.savez_compressed(args.out_dir / f"{name}_series.npz", **rec)
        (args.out_dir / f"{name}.json").write_text(json.dumps(report, indent=1, default=_json) + "\n",
                                                   encoding="utf-8")
        brief = {k: report[k] for k in ("name", "path", "convection", "re", "span", "d_over_h", "stored", "t_end",
                                        "steps", "stopped", "ms_per_step", "ns_per_stored_cell_step", "max_div")}
        brief["analysis"] = {k: v for k, v in report["analysis"].items() if k not in ("centreline_mean_u",
                                                                                     "reference")}
        print(json.dumps(brief, indent=1, default=_json), flush=True)
        status |= int(not sim["finite"])
    return status


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o).__name__)


if __name__ == "__main__":
    raise SystemExit(main())
