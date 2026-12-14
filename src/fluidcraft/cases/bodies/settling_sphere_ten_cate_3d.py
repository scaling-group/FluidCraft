"""B11b: a sphere settling under gravity in a closed box (ten Cate et al. 2002).

The experiment (A. ten Cate, C. H. Nieuwstad, J. J. Derksen, H. E. A. Van den
Akker, Phys. Fluids 14, 4012-4025, 2002, doi:10.1063/1.1512918), journal pages:

* a Nylon sphere, d_p = 15 mm, rho_p = 1120 kg/m^3, in a container of
  depth x width x height = 100 x 100 x 160 mm (p. 4013, Fig. 1);
* released from rest "hanging 120 mm from the bottom of the tank" (p. 4013);
  the trajectories of Figs. 5a and 8a start at h/d_p = 8 with h the gap
  between the sphere's bottom apex and the tank bottom (Fig. 6 caption,
  p. 4019), so the gap is 120 mm and the centre 127.5 mm above the bottom;
  horizontally the sphere hangs in the middle (Fig. 1; the text does not say);
* four silicone oils, Table I (p. 4013); the viscosity column is headed
  [Ns/m^2] but its numbers (373, 212, 113, 58) are mPa s, as Re = rho_f u_inf
  d_p / mu_f requires;
* u_inf is not measured: it is the settling speed in an unbounded fluid from
  Abraham's drag law, eq. (1) (p. 4013); g is not printed, g = 9.81 m/s^2
  reproduces Table I's u_inf;
* the measured u_max / u_inf, and the LBM's, Table II (p. 4018); the LBM's
  printed trajectory checkpoints (h/d_p, t) of S1 and S4, Fig. 6 (p. 4019);
* the monitor point of Figs. 10-12 (p. 4021): fixed, one diameter above the
  bottom and one diameter beside the sphere's vertical axis.

The model:

* a periodic MAC grid whose box walls are immersed BDIM walls
  (:class:`fluidcraft.ref.free_body.Walls`), the sphere a free rigid body with 6
  degrees of freedom and the Schur coupling of
  :func:`fluidcraft.ref.free_body.make_coupled_step` (standard BDIM, half band one
  cell, WaterLily's second stage), all six walls no-slip;
* weight minus buoyancy with the exact sphere volume
  (:class:`fluidcraft.ref.free_body.Gravity`), the fluid initially at rest;
* dt = SIGMA h^2 / nu on every grid: sigma fixes BDIM's wall offset in cells,
  so the grid levels differ only in h;
* the run stops when the gap falls to GAP_STOP_CELLS cells (fluidcraft has no
  lubrication or contact model; the LBM's own lubrication threshold was one
  grid spacing, p. 4017) or at T_MAX;
* ``wall_shift`` (off by default; spec key ``shift=1``, run names end in
  ``_ws``) adds BDIM's mean wall offset at this sigma,
  ``fluidcraft.ref.bdim.wall_offset_cells(sigma) h`` (negative: the surfaces grow
  into the fluid), to the signed distances of the sphere and of the box
  walls, as ``fluidcraft.cases.bodies.cylinder_added_mass_2d`` does. The weight minus buoyancy keeps the
  exact volume and the gap of the stop criterion the true surfaces.

Units are SI (m, s, kg); forces in the coupling are over rho_f.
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

from fluidcraft.ref import bdim, ops
from fluidcraft.ref.free_body import Gravity, RigidBody, Walls, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import convection_scheme as convection_option
from fluidcraft.cases.common import field_snapshots

# --------------------------------------------------------------------------- the experiment

DIAMETER = 0.015                          # m, p. 4013
RADIUS = 0.5 * DIAMETER
VOLUME = math.pi * DIAMETER ** 3 / 6.0
RHO_S = 1120.0                            # kg/m^3, p. 4013
BOX = (0.100, 0.100, 0.160)               # m, depth x width x height (x, y, z; z up), p. 4013
RELEASE_GAP = 0.120                       # m, gap below the sphere at release (p. 4013, Figs. 5a, 6)
G = 9.81                                  # m/s^2 (not printed; reproduces Table I's u_inf)

# Table I (p. 4013): rho_f [kg/m^3], mu_f [Pa s] (printed in mPa s), the printed u_inf [m/s], Re, St
FLUIDS = {
    "E1": {"rho_f": 970.0, "mu": 0.373, "u_inf_table": 0.038, "re": 1.5, "st": 0.19},
    "E2": {"rho_f": 965.0, "mu": 0.212, "u_inf_table": 0.060, "re": 4.1, "st": 0.53},
    "E3": {"rho_f": 962.0, "mu": 0.113, "u_inf_table": 0.091, "re": 11.6, "st": 1.50},
    "E4": {"rho_f": 960.0, "mu": 0.058, "u_inf_table": 0.128, "re": 31.9, "st": 4.13},
}
# Table II (p. 4018): measured u_max / u_inf
EXPERIMENT = {"E1": 0.947, "E2": 0.953, "E3": 0.959, "E4": 0.955}
# Table II (p. 4018): the calibrated LBM runs at each Re, (r_0 [lu], r_h [lu], u_max / u_inf);
# S1-S4 are the base cases, S5 and S6 the finest (r_0 = 8), S7 and S8 the coarsest (r_0 = 2);
# S9-S15 (uncalibrated r_h) and S18, S19 (same u_max as S16, S17, with lubrication) are left out
LBM = {
    "E1": {"S1": (4, 4.487, 0.894), "S5": (8, 8.084, 0.857), "S7": (2, 2.698, 0.889),
           "S16": (3, 3.559, 0.897)},
    "E2": {"S2": (4, 4.562, 0.950), "S17": (3, 3.650, 0.948)},
    "E3": {"S3": (4, 4.657, 0.955)},
    "E4": {"S4": (4, 4.810, 0.947), "S6": (8, 8.689, 0.947), "S8": (2, 3.003, 0.921)},
}
# Fig. 6 (p. 4019): (h/d_p, t [s]) printed under the snapshots of the LBM runs S1 (Re 1.5), S4 (Re 31.9)
CHECKPOINTS = {
    "E1": ((7.17, 0.57), (4.85, 1.60), (0.50, 3.56), (0.04, 4.08)),
    "E4": ((7.17, 0.27), (4.85, 0.60), (0.50, 1.14), (0.00, 2.00)),
}

# --------------------------------------------------------------------------- numerics

SIGMA = 0.1               # nu dt / h^2 on every grid (3D Heun's explicit diffusion limit is 1/6)
EPS_CELLS = 1.0           # BDIM half band
PAD_CELLS = 2.0           # dead cells at least this deep outside every box wall
GAP_STOP_CELLS = 1.0      # the run ends when the gap is one cell
SNAPSHOT_GAP = 0.5        # h/d_p of Fig. 9 (the flow-field comparison)
T_MAX = {"E1": 5.0, "E2": 3.5, "E3": 2.5, "E4": 2.0}
DENSE_MAX = 2048          # fluidcraft.ref.multigrid.DENSE_MAX: coarsest level solved densely up to this size
COARSEST_SIDE = 16        # every direction must coarsen to at most this many cells
COLUMNS = ("x", "y", "z", "vx", "vy", "vz", "wx", "wy", "wz", "ke_fluid", "mon_x", "mon_y", "mon_z")


def abraham_cd(re: float) -> float:
    """Abraham's drag coefficient, eq. (1) of the paper (p. 4013)."""
    return 24.0 / 9.06 ** 2 * (9.06 / math.sqrt(re) + 1.0) ** 2


def u_infinity(fluid: str) -> float:
    """Terminal speed in an unbounded fluid from eq. (1): C_d u^2 = (4/3) d g (rho_s - rho_f) / rho_f."""
    p = FLUIDS[fluid]
    rho, mu = p["rho_f"], p["mu"]
    target = 4.0 / 3.0 * DIAMETER * G * (RHO_S - rho) / rho

    def residual(u):
        return abraham_cd(rho * u * DIAMETER / mu) * u * u - target

    lo, hi = 1e-6, 10.0
    for _ in range(200):                   # bisection; the residual increases with u
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------- grid and geometry

def _coarsest(n: int) -> int:
    """Size of a direction after the multigrid halvings (even and at least 8, fluidcraft.ref.multigrid)."""
    while n % 2 == 0 and n >= 8:
        n //= 2
    return n


def stored_shape(d_cells: float, pad: float = PAD_CELLS) -> tuple[int, int, int]:
    """The smallest periodic grid that holds the box with ``pad`` cells outside every wall, whose
    directions all coarsen to at most COARSEST_SIDE cells and whose multigrid coarsest level is
    solved densely (at most DENSE_MAX cells)."""
    need = [b / DIAMETER * d_cells + 2.0 * pad for b in BOX]
    lo_xy, lo_z = math.ceil(need[0] - 1e-9), math.ceil(need[2] - 1e-9)
    best = None
    for nxy in range(lo_xy, lo_xy + 129):
        for nz in range(lo_z, lo_z + 129):
            sides = (_coarsest(nxy), _coarsest(nz))
            if max(sides) > COARSEST_SIDE or sides[0] ** 2 * sides[1] > DENSE_MAX:
                continue
            cells = nxy * nxy * nz
            if best is None or cells < best[0]:
                best = (cells, (nxy, nxy, nz))
    return best[1]


def configure(fluid: str, d_cells: float, sigma: float = SIGMA, shape=None) -> dict:
    """Grid, box placement, physical parameters and time step of one configuration."""
    if fluid not in FLUIDS:
        raise ValueError(f"unknown fluid {fluid!r}")
    h = DIAMETER / d_cells
    shape = stored_shape(d_cells) if shape is None else tuple(shape)
    grid = Grid(shape, h)
    origin = tuple(0.5 * (length - b) for length, b in zip(grid.lengths, BOX))   # box corner, centred
    pad = [o / h for o in origin]
    if min(pad) < 1.0 + EPS_CELLS - 1e-9:        # stored_shape pads to whole cells, within rounding
        raise ValueError(f"box padding {pad} cells is too thin for the BDIM band")
    p = FLUIDS[fluid]
    nu = p["mu"] / p["rho_f"]
    dt = sigma * h * h / nu
    centre = (origin[0] + 0.5 * BOX[0], origin[1] + 0.5 * BOX[1], origin[2] + RELEASE_GAP + RADIUS)
    return {"fluid": fluid, "d_cells": float(d_cells), "h": h, "grid": grid, "shape": shape,
            "origin": origin, "pad_cells": pad, "rho_f": p["rho_f"], "mu": p["mu"], "nu": nu,
            "density_ratio": RHO_S / p["rho_f"], "sigma": sigma, "dt": dt, "centre": centre,
            "z_floor": origin[2], "u_inf": u_infinity(fluid)}


def make_box_sdf(origin, box=BOX):
    """Signed distance to the inside of the box (positive in the fluid) and the inward normal of the nearest wall."""
    lo = tuple(float(o) for o in origin)
    hi = tuple(float(o + b) for o, b in zip(origin, box))

    def sdf(points):
        d, idx = None, None
        for k in range(6):
            a = k // 2
            dk = (points[a] - lo[a]) if k % 2 == 0 else (hi[a] - points[a])
            if d is None:
                d, idx = dk, jnp.zeros(jnp.shape(dk), dtype=jnp.int32)
            else:
                closer = dk < d
                d = jnp.where(closer, dk, d)
                idx = jnp.where(closer, k, idx)
        normal = tuple(jnp.where(idx == 2 * a, 1.0, jnp.where(idx == 2 * a + 1, -1.0, 0.0))
                       for a in range(3))
        return d, normal

    return sdf


def sphere_sdf(points, xc):
    dx = tuple(p - c for p, c in zip(points, xc))
    r = jnp.sqrt(dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2])
    rs = jnp.where(r > 0.0, r, 1.0)
    return r - RADIUS, tuple(c / rs for c in dx)


def shifted(sdf, shift: float):
    """``sdf`` with ``shift`` added to the distance (a negative shift grows the solid), as fluidcraft.cases.bodies.cylinder_added_mass_2d."""
    def moved(*args):
        d, n = sdf(*args)
        return d + shift, n
    return moved


def at_rest(points):
    return tuple(jnp.zeros_like(points[0]) for _ in points)


def make_probe(grid: Grid, point):
    """``u -> (u_0, u_1, u_2)`` at a fixed point: trilinear interpolation of each MAC component."""
    h = grid.h
    reads = []
    for d in range(3):
        offset = [0.0 if a == d else 0.5 for a in range(3)]
        f = [point[a] / h - offset[a] for a in range(3)]
        i0 = [int(math.floor(v)) for v in f]
        w = [v - i for v, i in zip(f, i0)]
        idx, wts = [], []
        for corner in range(8):
            bits = [(corner >> a) & 1 for a in range(3)]
            idx.append(tuple((i0[a] + bits[a]) % grid.shape[a] for a in range(3)))
            wts.append(math.prod(w[a] if bits[a] else 1.0 - w[a] for a in range(3)))
        reads.append((tuple(np.asarray(c) for c in zip(*idx)), jnp.asarray(wts)))

    def probe(u):
        return tuple(ops_sum(u[d][ix] * wt) for d, (ix, wt) in enumerate(reads))

    return probe


def ops_sum(v):
    """Sum of the 8 interpolation terms in a fixed order."""
    total = v[0]
    for k in range(1, v.shape[0]):
        total = total + v[k]
    return total


def make_fluid_energy(grid: Grid, setup: dict):
    """``(u, xc) -> (1/2) rho_f h^3 sum u^2`` over the faces inside the box and outside the sphere."""
    box = make_box_sdf(setup["origin"])
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(3)]
    inside = [jnp.asarray(box(f)[0] > 0.0) for f in faces]
    scale = 0.5 * setup["rho_f"] * grid.h ** 3

    def energy(u, xc):
        total = 0.0
        for d in range(3):
            fluid = inside[d] & (sphere_sdf(faces[d], xc)[0] > 0.0)
            total = total + ops.fixed_sum(jnp.where(fluid, u[d] * u[d], 0.0))
        return scale * total

    return energy


# --------------------------------------------------------------------------- running

def state_hash(state) -> str:
    """SHA-256 of every array of the coupled state (velocity, potential, centre, q, q_prev)."""
    m = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(state):
        m.update(np.ascontiguousarray(np.asarray(leaf, dtype=np.float64)).tobytes())
    return m.hexdigest()


def build(fluid: str, d_cells: float, sigma: float = SIGMA, tol: float = 1e-10,
          volume: str = "exact", shape=None, chunk: int = 100, maxiter: int = 500,
          wall_shift: bool = False, conv: str | None = None):
    """The configuration, the initial state and the compiled chunk runner of one run.

    ``conv`` names the convection scheme (:func:`fluidcraft.cases.common.convection_scheme.select`; ``None``: the default
    scheme, ``"central"``: the scheme of the runs recorded before QUICK became the default)."""
    conv = convection_option.name(conv)
    setup = configure(fluid, d_cells, sigma, shape)
    grid = setup["grid"]
    if volume not in ("exact", "discrete"):
        raise ValueError(f"volume must be exact or discrete, got {volume!r}")
    gravity = Gravity((0.0, 0.0, -G), volume=VOLUME if volume == "exact" else None)
    sphere, box = sphere_sdf, make_box_sdf(setup["origin"])
    if wall_shift:
        setup["wall_shift_cells"] = bdim.wall_offset_cells(sigma, EPS_CELLS)
        sphere = shifted(sphere, setup["wall_shift_cells"] * setup["h"])
        box = shifted(box, setup["wall_shift_cells"] * setup["h"])
    else:
        setup["wall_shift_cells"] = None
    body = RigidBody(sphere, setup["density_ratio"], (0.0,) * 6)
    walls = Walls(box, at_rest)
    step = make_coupled_step(grid, setup["nu"], setup["dt"], body, walls, eps_cells=EPS_CELLS,
                             tol=tol, maxiter=maxiter, gravity=gravity,
                             **convection_option.options(conv, grid))
    c = setup["centre"]
    monitor = (c[0] + DIAMETER, c[1], setup["z_floor"] + DIAMETER)      # Fig. 10
    probe = make_probe(grid, monitor)
    energy = make_fluid_energy(grid, setup)
    zeros = jnp.zeros(grid.shape)
    # strongly typed float64 centre (a weakly typed one would compile the runner a second time)
    init = ((zeros, zeros, zeros), zeros, tuple(jnp.asarray(np.float64(v)) for v in c), jnp.zeros(6),
            jnp.zeros(6))
    setup.update(monitor=monitor, tol=tol, volume=volume, chunk=chunk, maxiter=maxiter, convection=conv)
    return setup, init, make_runner(step, chunk, setup["z_floor"], energy, probe)


def make_runner(step, chunk: int, z_floor: float, energy, probe):
    """``runner(state, limit, stop_gap) -> (state, rows, k)``, compiled once.

    Up to ``limit`` (at most ``chunk``) steps in one ``while_loop``; it stops
    before a step once the gap below the sphere is at most ``stop_gap`` or
    ``q`` is not finite. ``rows`` holds one row of COLUMNS per step taken
    (NaN after ``k``): centre, ``q``, fluid kinetic energy, monitor velocity.
    """

    def run_chunk(state, limit, stop_gap):
        hist = jnp.full((chunk, len(COLUMNS)), jnp.nan)

        def cond(carry):
            k, st, _ = carry
            gap = st[2][2] - RADIUS - z_floor
            return (k < limit) & (gap > stop_gap) & jnp.all(jnp.isfinite(st[3]))

        def body_fn(carry):
            k, st, hist = carry
            st = step(st)
            row = jnp.concatenate([jnp.stack(st[2]), st[3], jnp.reshape(energy(st[0], st[2]), (1,)),
                                   jnp.stack(probe(st[0]))])
            return k + 1, st, jax.lax.dynamic_update_slice(hist, row[None, :], (k, jnp.zeros_like(k)))

        k, state, hist = jax.lax.while_loop(cond, body_fn, (jnp.asarray(0, jnp.int32), state, hist))
        return state, hist, k

    return jax.jit(run_chunk)


def _stops(setup: dict, gap_stop_cells: float, snapshot_gap: float | None):
    stops = []
    if snapshot_gap is not None:
        stops.append(("snapshot", snapshot_gap * DIAMETER))
    stops.append(("final", gap_stop_cells * setup["h"]))
    return stops


def fresh(init) -> dict:
    """Progress of a run before its first step."""
    return {"state": init, "rows": [], "total": 0, "events": [], "stop_index": 0, "seconds": 0.0,
            "done": False}


def march(setup: dict, progress: dict, runner, t_max: float, gap_stop_cells: float = GAP_STOP_CELLS,
          snapshot_gap: float | None = SNAPSHOT_GAP, on_stop=None, log=None,
          budget: float | None = None, until: int | None = None) -> dict:
    """Advance ``progress`` until the gap falls to ``gap_stop_cells`` cells or ``t_max``.

    The march stops once at the gap ``snapshot_gap d_p`` (if given) and calls
    ``on_stop(label, state, steps)`` there and at the end. It also returns
    early, with ``progress["done"]`` False, once the chunks have taken
    ``budget`` seconds of wall time, or at ``until`` steps in all (a repeat of
    a segment). ``progress["seconds"]`` accumulates the wall time of the
    chunks (compilation excluded: the runner is compiled by a call with zero
    steps before the clock starts). Returns a new progress dict.
    """
    dt, chunk = setup["dt"], setup["chunk"]
    max_steps = int(math.ceil(t_max / dt - 1e-9))
    limit_total = max_steps if until is None else min(max_steps, until)
    stops = _stops(setup, gap_stop_cells, snapshot_gap)
    p = dict(progress, rows=list(progress["rows"]), events=list(progress["events"]))
    state, total, spent = p["state"], p["total"], 0.0
    while p["stop_index"] < len(stops):
        label, stop_gap = stops[p["stop_index"]]
        hit = False
        while total < limit_total:
            limit = min(chunk, limit_total - total)
            start = time.perf_counter()
            state, hist, k = runner(state, limit, stop_gap)
            k = int(k)
            jax.block_until_ready(state)
            elapsed = time.perf_counter() - start
            spent += elapsed
            p["seconds"] += elapsed
            p["rows"].append(np.asarray(hist[:k]))
            total += k
            if log is not None and (total // chunk) % 20 == 0 and k == limit:
                last = p["rows"][-1][-1]
                log(f"  step {total} t={total * dt:.4f} s gap/d={(last[2] - RADIUS - setup['z_floor']) / DIAMETER:.3f} "
                    f"vz={last[5]:.5f} m/s ({p['seconds']:.0f} s)")
            if k < limit:
                hit = True
                break
            if budget is not None and spent >= budget:
                break                              # at least one chunk per call
        if not hit and total < max_steps:
            break                                  # budget or ``until`` reached inside this stop
        gap = float(state[2][2]) - RADIUS - setup["z_floor"]
        p["events"].append({"label": label, "steps": total, "t": total * dt, "gap_over_d": gap / DIAMETER,
                            "finite": bool(np.all(np.isfinite(np.asarray(state[3]))))})
        if on_stop is not None:
            on_stop(label, state, total)
        p["stop_index"] += 1
        if total >= max_steps:
            break
    p["state"], p["total"] = state, total
    p["done"] = p["stop_index"] >= len(stops) or total >= max_steps
    return p


def history_of(progress: dict):
    rows = progress["rows"]
    return np.concatenate(rows) if rows else np.zeros((0, len(COLUMNS)))


def save_checkpoint(path: Path, progress: dict) -> None:
    """The state, history and bookkeeping of an unfinished run (float64, exact), for the next job."""
    u, phi, xc, q, q_prev = progress["state"]
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, u0=np.asarray(u[0]), u1=np.asarray(u[1]), u2=np.asarray(u[2]), phi=np.asarray(phi),
             xc=np.asarray([float(c) for c in xc]), q=np.asarray(q), q_prev=np.asarray(q_prev),
             history=history_of(progress), total=progress["total"], stop_index=progress["stop_index"],
             seconds=progress["seconds"], events=json.dumps(progress["events"]),
             segments=json.dumps(progress.get("segments", [])))
    tmp.replace(path)


def load_checkpoint(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    state = (tuple(jnp.asarray(z[f"u{d}"]) for d in range(3)), jnp.asarray(z["phi"]),
             tuple(jnp.asarray(c) for c in z["xc"]), jnp.asarray(z["q"]), jnp.asarray(z["q_prev"]))
    hist = z["history"]
    return {"state": state, "rows": [hist] if hist.shape[0] else [], "total": int(z["total"]),
            "events": json.loads(str(z["events"])), "stop_index": int(z["stop_index"]),
            "seconds": float(z["seconds"]), "done": False, "segments": json.loads(str(z["segments"]))}


def simulate(fluid: str, d_cells: float, sigma: float = SIGMA, tol: float = 1e-10,
             volume: str = "exact", t_max: float | None = None, repeat: bool = False,
             snapshot: bool = False, gap_stop_cells: float = GAP_STOP_CELLS, chunk: int = 100,
             shape=None, log=None, budget: float | None = None, checkpoint: Path | None = None,
             repeat_steps: int | None = None, built=None, wall_shift: bool = False,
             conv: str | None = None) -> dict:
    """One configuration; returns the setup, history, events, timing and hashes.

    With ``repeat`` the segment run here is run again from the same start
    (its first ``repeat_steps`` steps only, if given) and compared bit for
    bit. With ``checkpoint`` the run resumes from that file if it exists, and
    an unfinished run (``budget`` seconds of marching spent) is saved there.
    ``built`` replaces :func:`build`'s ``(setup, init, runner)`` (the tests
    drive the bookkeeping with a stand-in runner).
    """
    t_max = T_MAX[fluid] if t_max is None else t_max
    start = time.perf_counter()
    setup, init, runner = (build(fluid, d_cells, sigma, tol, volume, shape, chunk, wall_shift=wall_shift,
                                 conv=conv)
                           if built is None else built)
    jax.block_until_ready(runner(init, 0, 0.0))          # compile (zero steps)
    compile_seconds = time.perf_counter() - start
    grid = setup["grid"]
    name = run_name(fluid, d_cells, sigma, tol, volume, t_max if t_max != T_MAX[fluid] else None,
                    wall_shift, conv)

    def keep(label, state, steps):
        if not (snapshot and field_snapshots.enabled()):
            return
        u, phi, xc = state[0], state[1], state[2]
        points = tuple(jnp.asarray(p) for p in grid.centres())
        dist = np.minimum(np.asarray(sphere_sdf(points, xc)[0]),
                          np.asarray(make_box_sdf(setup["origin"])(points)[0]))
        field_snapshots.save("B11B", f"{name}-{label}", grid, u, p=phi, sdf=dist, time=steps * setup["dt"],
                    fluid=fluid, d_cells=d_cells, length_unit="m", time_unit="s",
                    gap_over_d=f"{(float(xc[2]) - RADIUS - setup['z_floor']) / DIAMETER:.4f}")

    resumed = checkpoint is not None and Path(checkpoint).exists()
    begin = load_checkpoint(Path(checkpoint)) if resumed else fresh(init)
    segment_start = begin["total"]
    done = march(setup, begin, runner, t_max, gap_stop_cells, on_stop=keep, log=log, budget=budget)
    segment = {"start": segment_start, "end": done["total"], "seconds": done["seconds"] - begin["seconds"],
               "host": platform.node()}
    done["segments"] = list(begin.get("segments", [])) + [segment]
    if checkpoint is not None and not done["done"]:
        save_checkpoint(Path(checkpoint), done)
    history = history_of(done)
    out = {"setup": setup, "history": history, "events": done["events"], "seconds": done["seconds"],
           "compile_seconds": compile_seconds, "state_sha256": state_hash(done["state"]),
           "history_sha256": hashlib.sha256(np.ascontiguousarray(history).tobytes()).hexdigest(),
           "done": done["done"], "resumed": resumed, "segments": done["segments"], "name": name}
    if repeat:
        until = done["total"] if repeat_steps is None else min(done["total"], segment_start + repeat_steps)
        again = march(setup, begin, runner, t_max, gap_stop_cells, until=until)
        rows_a = history[segment_start:until]
        rows_b = history_of(again)[segment_start:until]
        same_rows = rows_a.shape == rows_b.shape and rows_a.tobytes() == rows_b.tobytes()
        same_state = until != done["total"] or state_hash(again["state"]) == out["state_sha256"]
        out["repeat"] = {"segment": [segment_start, until], "steps": until - segment_start,
                         "seconds": again["seconds"] - begin["seconds"],
                         "history_equal": bool(same_rows), "final_state_compared": until == done["total"],
                         "state_sha256": state_hash(again["state"]),
                         "bitwise_equal": bool(same_rows and same_state)}
    return out


# --------------------------------------------------------------------------- analysis

def _first_crossing(t, y, level):
    """First time ``y`` (decreasing) falls to ``level``, by linear interpolation; None if never."""
    below = np.nonzero(y <= level)[0]
    if below.size == 0:
        return None
    k = int(below[0])
    if k == 0:
        return float(t[0])
    y0, y1 = y[k - 1], y[k]
    w = (y0 - level) / (y0 - y1) if y0 != y1 else 0.0
    return float(t[k - 1] + w * (t[k] - t[k - 1]))


def _at_time(t, y, when):
    if when < t[0] or when > t[-1]:
        return None
    return float(np.interp(when, t, y))


def moving_average(y, width: int):
    if width <= 1 or y.size < width:
        return y.copy()
    c = np.cumsum(np.concatenate([[0.0], y]))
    return (c[width:] - c[:-width]) / width


def analyse(setup: dict, history) -> dict:
    """Scalars of one run: maximum speed, trajectory checkpoints, deceleration, energies, monitor point."""
    fluid, dt = setup["fluid"], setup["dt"]
    u_inf = setup["u_inf"]
    hist = np.asarray(history)
    n = hist.shape[0]
    t = dt * np.arange(1, n + 1)
    col = {c: hist[:, k] for k, c in enumerate(COLUMNS)}
    gap_d = (col["z"] - RADIUS - setup["z_floor"]) / DIAMETER
    speed = -col["vz"]
    k_max = int(np.argmax(speed))
    cross_steps = max(1, int(round(setup["h"] / max(float(speed[k_max]), 1e-12) / dt)))
    smooth = moving_average(speed, cross_steps)
    out = {
        "steps": n, "t_end": float(t[-1]) if n else 0.0,
        "gap_over_d_end": float(gap_d[-1]) if n else None,
        "u_inf": u_inf,
        "u_max": float(speed[k_max]), "t_u_max": float(t[k_max]), "gap_over_d_at_u_max": float(gap_d[k_max]),
        "u_max_over_u_inf": float(speed[k_max] / u_inf),
        "u_max_smooth": float(np.max(smooth)), "smooth_window_steps": cross_steps,
        "u_max_smooth_over_u_inf": float(np.max(smooth) / u_inf),
        "lateral_speed_max": float(np.max(np.abs(hist[:, 3:5]))) if n else None,
        "rotation_max": float(np.max(np.abs(hist[:, 6:9]))) if n else None,
    }
    # trajectory against the LBM's printed checkpoints (Fig. 6)
    rows = []
    for level, when in CHECKPOINTS.get(fluid, ()):
        rows.append({"gap_over_d_lbm": level, "t_lbm": when,
                     "t_fluidcraft": _first_crossing(t, gap_d, level),
                     "gap_over_d_fluidcraft": _at_time(t, gap_d, when)})
    out["checkpoints"] = rows
    out["t_at_gap"] = {str(g): _first_crossing(t, gap_d, g) for g in (7.0, 6.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1)}
    # deceleration before the bottom: the speed when the gap is 2, 1, 0.5, 0.25 and 0.1 d_p
    decel = {}
    for g in (2.0, 1.0, 0.5, 0.25, 0.1):
        tg = _first_crossing(t, gap_d, g)
        decel[str(g)] = None if tg is None else float(np.interp(tg, t, speed) / u_inf)
    out["speed_over_u_inf_at_gap"] = decel
    # kinetic energies (Fig. 7 of the paper shows them for S1 and S4)
    ke_p = 0.5 * RHO_S * VOLUME * (hist[:, 3] ** 2 + hist[:, 4] ** 2 + hist[:, 5] ** 2)
    ke_f = col["ke_fluid"]
    out["kinetic_energy"] = {"particle_at_u_max": float(ke_p[k_max]), "fluid_at_u_max": float(ke_f[k_max]),
                             "fluid_max": float(np.max(ke_f)), "t_fluid_max": float(t[int(np.argmax(ke_f))])}
    # monitor point (Figs. 10-12): x outward from the sphere's axis, z up (the paper's u_y)
    mx, mz = col["mon_x"] / u_inf, col["mon_z"] / u_inf
    mm = np.sqrt(mx * mx + mz * mz)
    out["monitor"] = {"point": list(setup["monitor"]),
                      "ux_max": float(np.max(mx)), "t_ux_max": float(t[int(np.argmax(mx))]),
                      "uz_min": float(np.min(mz)), "t_uz_min": float(t[int(np.argmin(mz))]),
                      "uz_max": float(np.max(mz)), "t_uz_max": float(t[int(np.argmax(mz))]),
                      "um_max": float(np.max(mm)), "t_um_max": float(t[int(np.argmax(mm))])}
    out["experiment_u_max_over_u_inf"] = EXPERIMENT[fluid]
    out["lbm_u_max_over_u_inf"] = {k: v[2] for k, v in LBM[fluid].items()}
    return out


def gci(values, spacings, safety: float = 1.25, iterations: int = 100) -> dict:
    """Grid convergence index of Celik et al. (2008, J. Fluids Eng. 130, 078001), eqs. (1)-(5).

    ``values`` and ``spacings`` are ordered fine, medium, coarse (h1 < h2 < h3).
    The apparent order p solves p = |ln|e32/e21| + q(p)| / ln r21 with
    q(p) = ln((r21^p - s)/(r32^p - s)), s = sign(e32/e21), by fixed-point
    iteration. Returns p, the extrapolated value, the approximate and
    extrapolated relative errors and GCI_fine (relative).
    """
    phi1, phi2, phi3 = (float(v) for v in values)
    h1, h2, h3 = (float(v) for v in spacings)
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = phi2 - phi1, phi3 - phi2
    out = {"values": [phi1, phi2, phi3], "spacings": [h1, h2, h3], "r21": r21, "r32": r32,
           "e21": e21, "e32": e32}
    if e21 == 0.0 or e32 == 0.0:
        out.update(p=None, note="a grid difference is zero")
        return out
    s = 1.0 if e32 / e21 > 0.0 else -1.0
    ratio = abs(e32 / e21)
    p = abs(math.log(ratio)) / math.log(r21)
    converged = False
    for _ in range(iterations):
        arg = (r21 ** p - s) / (r32 ** p - s)
        if arg <= 0.0:
            break
        p_new = abs(math.log(ratio) + math.log(arg)) / math.log(r21)
        if abs(p_new - p) < 1e-12:
            p, converged = p_new, True
            break
        p = p_new
    rp = r21 ** p
    ext = (rp * phi1 - phi2) / (rp - 1.0)
    ea = abs((phi1 - phi2) / phi1)
    out.update(p=p, p_converged=converged, oscillatory=s < 0.0, extrapolated=ext,
               e_a21=ea, e_ext21=abs((ext - phi1) / ext), gci_fine=safety * ea / (rp - 1.0))
    return out


# --------------------------------------------------------------------------- reports

def run_name(fluid: str, d_cells: float, sigma: float, tol: float, volume: str,
             t_max: float | None = None, wall_shift: bool = False, conv: str | None = None) -> str:
    name = f"b11_{fluid}_d{d_cells:g}"
    if sigma != SIGMA:
        name += f"_s{sigma:g}"
    if tol != 1e-10:
        name += f"_tol{tol:g}"
    if volume != "exact":
        name += f"_{volume}"
    if t_max is not None:
        name += f"_t{t_max:g}"
    if wall_shift:
        name += "_ws"
    return name + convection_option.suffix(conv)


def report(sim: dict) -> dict:
    setup = sim["setup"]
    keep = {k: v for k, v in setup.items() if k not in ("grid",)}
    keep["shape"] = list(setup["shape"])
    keep["cells"] = int(np.prod(setup["shape"]))
    a = analyse(setup, sim["history"])
    steps = a["steps"]
    out = {"case": "B11B", "impl": "ref", "name": sim["name"], "convection_default": convection_option.name(),
           "setup": keep, "events": sim["events"],
           "analysis": a, "done": sim["done"], "resumed": sim["resumed"], "segments": sim["segments"],
           "seconds": sim["seconds"], "compile_seconds": sim["compile_seconds"],
           "ms_per_step": 1e3 * sim["seconds"] / max(steps, 1),
           "ns_per_cell_step": 1e9 * sim["seconds"] / max(steps * keep["cells"], 1),
           "state_sha256": sim["state_sha256"], "history_sha256": sim["history_sha256"]}
    if "repeat" in sim:
        out["repeat"] = sim["repeat"]
    return out


def environment() -> dict:
    return {"jax": jax.__version__, "backend": jax.default_backend(),
            "devices": [str(d) for d in jax.devices()], "python": platform.python_version(),
            "host": platform.node(), "x64": jnp.zeros(()).dtype.name == "float64"}


def run(quick: bool = False) -> dict:
    """``fluidcraft score settling_sphere_ten_cate_3d.run``: one short run (E4 at D/h = 8 to 0.2 s; quick: D/h = 4, 0.02 s), twice."""
    d_cells, t_max = (4, 0.02) if quick else (8, 0.2)
    sim = simulate("E4", d_cells, t_max=t_max, repeat=True)
    rep = report(sim)
    a = rep["analysis"]
    checks = {"finite": all(e["finite"] for e in sim["events"]),
              "falls": a["u_max"] > 0.0,
              "no_lateral_drift": a["lateral_speed_max"] < 1e-6 * max(a["u_max"], 1e-12),
              "repeat_bitwise": sim["repeat"]["bitwise_equal"]}
    rep.update(quick=quick, checks=checks, passed=all(checks.values()))
    return rep


CASES = {"run": run}


def _parse(spec: str) -> dict:
    """``fluid=E1,d=8[,sigma=0.1][,tol=1e-10][,volume=exact][,t=5][,repeat=1][,snapshot=1][,shift=1]
    [,conv=central|quick]``."""
    opts = {}
    for item in spec.split(","):
        key, value = item.split("=")
        opts[key.strip()] = value.strip()
    return opts


@convection_option.entry
def main(argv=None) -> int:
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="python -m fluidcraft.cases.bodies.settling_sphere_ten_cate_3d")
    parser.add_argument("runs", nargs="+", help="fluid=E1,d=8[,sigma=..][,tol=..][,volume=..][,t=..]")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repeat", action="store_true", help="run every segment twice, compare bits")
    parser.add_argument("--repeat-steps", type=int, default=None, help="repeat only this many steps")
    parser.add_argument("--snapshot", action="store_true", help="save the 3D fields (FLUIDCRAFT_FIELDS_DIR)")
    parser.add_argument("--budget", type=float, default=None,
                        help="seconds of marching per run; an unfinished run is saved to --checkpoint-dir")
    parser.add_argument("--checkpoint-dir", type=Path, default=None,
                        help="resume from and save unfinished runs to <dir>/<run name>_checkpoint.npz")
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.checkpoint_dir is not None:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for spec in args.runs:
        o = _parse(spec)
        unknown = set(o) - {"fluid", "d", "sigma", "tol", "volume", "t", "repeat", "snapshot", "shift", "conv"}
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)} in {spec!r}")
        fluid, d_cells = o["fluid"], float(o["d"])
        sigma = float(o.get("sigma", SIGMA))
        tol = float(o.get("tol", 1e-10))
        volume = o.get("volume", "exact")
        t_max = float(o["t"]) if "t" in o else None
        repeat = args.repeat or o.get("repeat", "0") == "1"
        snapshot = args.snapshot or o.get("snapshot", "0") == "1"
        wall_shift = o.get("shift", "0") == "1"
        conv = convection_option.name(o.get("conv"))
        name = run_name(fluid, d_cells, sigma, tol, volume, t_max, wall_shift, conv)
        checkpoint = None if args.checkpoint_dir is None else args.checkpoint_dir / f"{name}_checkpoint.npz"
        print(f"{name} start {time.strftime('%H:%M:%S')}"
              + (f" (resuming {checkpoint})" if checkpoint is not None and checkpoint.exists() else ""),
              flush=True)
        sim = simulate(fluid, d_cells, sigma, tol, volume, t_max, repeat, snapshot,
                       log=lambda s: print(s, flush=True), budget=args.budget, checkpoint=checkpoint,
                       repeat_steps=args.repeat_steps, wall_shift=wall_shift, conv=conv)
        rep = report(sim)
        rep["spec"] = spec
        rep["options"] = {"repeat": repeat, "repeat_steps": args.repeat_steps, "snapshot": snapshot,
                          "budget": args.budget,
                          "checkpoint": None if checkpoint is None else str(checkpoint)}
        rep["environment"] = environment()
        stem = name if sim["done"] else f"{name}_partial{sim['history'].shape[0]}"
        np.savez_compressed(args.out_dir / f"{stem}_history.npz", history=sim["history"],
                            columns=np.asarray(COLUMNS), dt=sim["setup"]["dt"])
        text = json.dumps(rep, indent=2, default=float)
        (args.out_dir / f"{stem}.json").write_text(text + chr(10), encoding="utf-8")
        a = rep["analysis"]
        line = (f"{stem} done={sim['done']} steps={a['steps']} t_end={a['t_end']:.4f} "
                f"gap/d={a['gap_over_d_end']:.4f} u_max/u_inf={a['u_max_over_u_inf']:.5f} "
                f"smooth={a['u_max_smooth_over_u_inf']:.5f} ms/step={rep['ms_per_step']:.2f} "
                f"ns/cell/step={rep['ns_per_cell_step']:.2f} compile={rep['compile_seconds']:.1f}s")
        if "repeat" in rep:
            line += f" repeat_equal={rep['repeat']['bitwise_equal']} ({rep['repeat']['steps']} steps)"
            status |= int(not rep["repeat"]["bitwise_equal"])
        if not all(e["finite"] for e in sim["events"]):
            status = 1
        print(line, flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
