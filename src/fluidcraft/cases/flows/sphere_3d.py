"""A fixed sphere in a uniform stream, Re 100 (steady) and Re 300 (periodic shedding).

Units: sphere diameter D = 1, free stream U = 1, rho = 1, nu = U D / Re, time
in D / U. The box is about 16 D x 6 D x 6 D (``lateral`` D across): uniform
inflow u = (U, 0, 0) at x = 0, convective outflow at the far end (speed U),
free-slip side walls; the sphere's centre is 4 D behind the inflow, on the
box axis (WaterLily's default boundaries are the same: normal velocity U . n on the
sides, zero tangential gradient).

Grid family: ``d_cells`` cells per diameter (h = 1 / d_cells), stored sizes
16 d x (lateral d) x (lateral d) with one ghost layer, so the multigrid
halves them down to a few cells (16 d = 2^k 3 or 2^k, lateral d = 2^k 3); the
interior is two cells shorter than the stored size, 15.9 D x 5.9 D x 5.9 D at
d = 16. The centre sits on a grid vertex at every resolution.

Immersion: BDIM (``fluidcraft.ref.bdim.mix``, WaterLily's second stage), half
band ``eps_cells`` (1 cell); ``wall_shift`` measures the body with the
sigma-dependent shift of the signed distance (``measure(..., wall_sigma)``).

Forces: the momentum exchange of :mod:`fluidcraft.cases.flows.schaefer_turek_2d`, over the faces and
cells within D / 2 of the surface (Q = Q_1 / 2 + Q_2 of the two Heun stages,
the pressure part summed by parts), restricted to the block of cells that
holds that shell. Coefficients ``C = F / (rho U^2 pi D^2 / 8)``. For a steady
state, :func:`cv_force` is an independent check from the momentum balance on
a box around the sphere (momentum flux, the step pressure, viscous stress).

Time step policies: ``"fixed"``, dt = min(coef h / U, SIGMA_MAX h^2 / nu)
rounded down so that one time unit is a whole number of steps;
``"adaptive"``, WaterLily's rule dt = coef / (F / h + 5 nu / h^2), with F the
largest sum over a cell of its outflow face velocities. With
``wall_shift`` and the adaptive policy the body is re-measured at the start
of every time unit with the mean sigma of the previous one.

Reference values: Re 100, C_D 1.087 (Kim, Kim & Choi
2001; the careful results span 1.084 to 1.10); Re 300, mean C_D 0.656 to
0.671, mean C_L 0.065 to 0.069, St 0.134 to 0.137.
"""

from __future__ import annotations

import argparse
import hashlib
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
from fluidcraft.ref.boundary import Side, make_bounded_immersed_step, make_fill, net_outflux, poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft import frames as _frames
from fluidcraft import restart
from fluidcraft.ref.poisson import dead_cells, make_preconditioner
from fluidcraft.cases.common import field_snapshots
from fluidcraft.cases.common import convection_scheme as _conv

U = 1.0
DIAMETER = 1.0
LENGTH_D = 16
LATERAL_D = 6
UPSTREAM_D = 4.0
OWN_MARGIN = 0.5 * DIAMETER       # faces and cells within this distance of the surface belong to the sphere
SIGMA_MAX = 0.125                 # explicit diffusion: Heun is stable to sigma = 1/6 in 3D
EPS_CELLS = 1.0
AREA = math.pi * DIAMETER ** 2 / 4.0
PERTURB = {"offset": 0.75, "radius": 0.25, "amplitude": 0.2}   # Re 300: a v bump behind the sphere
REFERENCE = {
    100: {"c_d": 1.087, "c_d_range": (1.084, 1.10)},
    300: {"c_d": 0.6565, "c_d_range": (0.656, 0.671), "c_l": 0.067, "c_l_range": (0.065, 0.069),
          "st": 0.1355, "st_range": (0.134, 0.137)},
}
LEVELS = (16, 24, 32)
T_END = {100: 25.0, 300: 110.0}


def default_t_end(re: float) -> float:
    """The end time of a run at ``re``: that of Re 100 (steady) below 200, that of Re 300 (shedding) above."""
    return T_END[100] if float(re) < 200.0 else T_END[300]


# --------------------------------------------------------------------------- geometry

def make_grid(d_cells: int, lateral: float = LATERAL_D, length: float = LENGTH_D) -> Grid:
    """``d_cells`` cells per diameter; stored ``length d x lateral d x lateral d`` with one ghost layer."""
    nx, ny = length * d_cells, lateral * d_cells
    if abs(nx - round(nx)) > 1e-9 or abs(ny - round(ny)) > 1e-9:
        raise ValueError("length and lateral times d_cells must be whole numbers of cells")
    stored = (int(round(nx)), int(round(ny)), int(round(ny)))
    return Grid.bounded(tuple(n - 2 for n in stored), 1.0 / d_cells, ghost=(1, 1, 1))


def centre(grid: Grid, upstream: float = UPSTREAM_D) -> tuple[float, float, float]:
    """The sphere's centre: ``upstream`` (4) D behind the inflow, on the box axis (a grid vertex)."""
    return (upstream, 0.5 * grid.lengths[1], 0.5 * grid.lengths[2])


def geometry_frame(grid: Grid, upstream: float = UPSTREAM_D) -> dict:
    """Where this case puts a geometry program's body: its parameters ``centre`` and ``diameter``."""
    return {"centre": centre(grid, upstream), "diameter": DIAMETER}


def body_length(geometry: dict) -> float | None:
    """The reference length (``LENGTH``) of a ``[geometry]`` table's body in the case's units (``None`` when the
    program declares no ``LENGTH``)."""
    from fluidcraft.geometry import from_block

    prog, params, _ = from_block(geometry, None, {"diameter": DIAMETER})
    if getattr(prog.module, "LENGTH", None) is None:
        return None
    return prog.length(params)


def _in_unit(sdf, velocity, unit: float):
    """``sdf`` and ``velocity`` of a body given in the case's units, read in units of ``unit`` (distances divided
    by it, normals and velocities unchanged)."""
    def scaled_sdf(points):
        d, n = sdf(tuple(np.asarray(p) * unit for p in points))
        return np.asarray(d) / unit, n

    def scaled_velocity(points):
        return velocity(tuple(np.asarray(p) * unit for p in points))

    return scaled_sdf, scaled_velocity


def make_sdf(c):
    def sdf(points):
        dx, dy, dz = (np.asarray(p) - q for p, q in zip(points, c))
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        rs = np.where(r > 0.0, r, 1.0)
        return r - 0.5 * DIAMETER, (dx / rs, dy / rs, dz / rs)
    return sdf


def at_rest(points):
    return tuple(np.zeros_like(np.asarray(points[0])) for _ in points)


def uniform_inflow(points):
    x = np.asarray(points[0])
    return (np.full_like(x, U), np.zeros_like(x), np.zeros_like(x))


def boundary_conditions():
    return ((Side("inflow", uniform_inflow), Side("outflow", speed=U)),
            (Side("slip"), Side("slip")), (Side("slip"), Side("slip")))


def initial_velocity(grid: Grid, c, perturb: bool, dtype=jnp.float64):
    """Uniform U; with ``perturb`` a Gaussian bump of v behind the sphere breaks the symmetry in y."""
    ux = np.full(grid.shape, U)
    uy = np.zeros(grid.shape)
    if perturb:
        x, y, z = grid.faces(1)
        r2 = (x - c[0] - PERTURB["offset"]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2
        uy = PERTURB["amplitude"] * U * np.exp(-r2 / PERTURB["radius"] ** 2)
    return (jnp.asarray(ux, dtype), jnp.asarray(uy, dtype), jnp.zeros(grid.shape, dtype))


def _block(masks) -> tuple[slice, ...]:
    """The smallest block of stored cells that holds every True of ``masks``."""
    union = np.zeros(masks[0].shape, dtype=bool)
    for m in masks:
        union |= m
    out = []
    for d in range(union.ndim):
        axes = tuple(e for e in range(union.ndim) if e != d)
        idx = np.nonzero(union.any(axis=axes))[0]
        out.append(slice(int(idx[0]), int(idx[-1]) + 1))
    return tuple(out)


# --------------------------------------------------------------------------- forces

def make_force(grid: Grid, sdf):
    """``(prepare(mu) -> weights, impulse(weights, f, mixed, phi))`` of the momentum exchange.

    The pressure part ``<own D(mu e_j), phi> h^3`` is a fixed weight times
    ``phi`` on the block, prepared once per geometry.
    """
    own_f = [np.asarray(sdf(grid.faces(d))[0] < OWN_MARGIN) for d in range(grid.ndim)]
    own_c = np.asarray(sdf(grid.centres())[0] < OWN_MARGIN)
    block = _block(own_f + [own_c])
    vol = grid.h ** grid.ndim
    of = [jnp.asarray(m[block], dtype=jnp.float64) for m in own_f]
    oc = jnp.asarray(own_c[block], dtype=jnp.float64)

    def prepare(mu):
        out = []
        for j in range(grid.ndim):
            dmu = (jnp.roll(mu[j], -1, axis=j) - mu[j]) / grid.h
            out.append(vol * oc * dmu[block])
        return tuple(out)

    def impulse(weights, f, mixed, phi):
        mix = [vol * ops.fixed_sum(of[j] * (mixed[j][block] - f[j][block])) for j in range(grid.ndim)]
        prs = [ops.fixed_sum(weights[j] * phi[block]) for j in range(grid.ndim)]
        return jnp.stack(mix) + jnp.stack(prs)

    return prepare, impulse, block


def cv_force(u, p, grid: Grid, nu: float, box) -> np.ndarray:
    """Force on everything inside ``box`` from the steady momentum balance on its sides.

    ``box = ((X0, X1), (Y0, Y1), (Z0, Z1))``: face lines in interior cell
    units (the side ``x_a = X h``). ``F_b = -sum_sides s int Pi_ab dA`` with
    ``Pi_ab = u_a u_b + p delta_ab - nu (d_a u_b + d_b u_a)``, every term
    interpolated to the centres of the side's faces with second-order
    averages and central differences.
    """
    u = [np.asarray(c, dtype=np.float64) for c in u]
    p = np.asarray(p, dtype=np.float64)
    h, g = grid.h, grid.ghost
    lo = [box[e][0] + g[e] for e in range(3)]
    hi = [box[e][1] + g[e] for e in range(3)]
    force = np.zeros(3)
    for a in range(3):
        for side in (0, 1):
            s = 1.0 if side else -1.0
            ia = (box[a][1] if side else box[a][0]) + g[a]

            def plane(arr, shift=None):
                shift = shift or {}
                idx = []
                for e in range(3):
                    k = shift.get(e, 0)
                    idx.append(ia + k if e == a else slice(lo[e] + k, hi[e] + k))
                return arr[tuple(idx)]

            ua = plane(u[a])
            for b in range(3):
                if b == a:
                    pf = 0.5 * (plane(p, {a: -1}) + plane(p))
                    dadu = (plane(u[a], {a: 1}) - plane(u[a], {a: -1})) / (2.0 * h)
                    flux = ua * ua + pf - 2.0 * nu * dadu
                else:
                    ub = 0.25 * (plane(u[b]) + plane(u[b], {b: 1}) + plane(u[b], {a: -1})
                                 + plane(u[b], {a: -1, b: 1}))
                    dau_b = ((plane(u[b]) + plane(u[b], {b: 1}))
                             - (plane(u[b], {a: -1}) + plane(u[b], {a: -1, b: 1}))) / (2.0 * h)
                    dbu_a = (plane(u[a], {b: 1}) - plane(u[a], {b: -1})) / (2.0 * h)
                    flux = ua * ub - nu * (dau_b + dbu_a)
                force[b] -= s * float(np.sum(flux)) * h * h
    return force


def cv_box(grid: Grid, c, upstream: float = 1.0, downstream: float = 1.5, half: float = 1.0):
    """The momentum-balance box around the sphere in face lines (D units: x_c - 1 to x_c + 1.5, +-1 across)."""
    n = lambda v: int(round(v / grid.h))          # noqa: E731
    return ((n(c[0] - upstream), n(c[0] + downstream)), (n(c[1] - half), n(c[1] + half)),
            (n(c[2] - half), n(c[2] + half)))


# --------------------------------------------------------------------------- time stepping

def outflow_max(u):
    out = sum(jnp.maximum(jnp.roll(c, -1, axis=d), 0.0) - jnp.minimum(c, 0.0) for d, c in enumerate(u))
    return jnp.max(out)


def fixed_dt(grid: Grid, nu: float, coef: float) -> tuple[float, int]:
    """``(dt, steps per time unit)``: ``min(coef h / U, SIGMA_MAX h^2 / nu)`` rounded down to divide 1."""
    limit = min(coef * grid.h / U, SIGMA_MAX * grid.h ** 2 / nu)
    per_unit = int(math.ceil(1.0 / limit - 1e-9))
    return 1.0 / per_unit, per_unit


def save_state(path, grid: Grid, u, t: float) -> None:
    """The final velocity (float64) with its grid, so that a finer grid can start from it."""
    np.savez(path, u0=np.asarray(u[0]), u1=np.asarray(u[1]), u2=np.asarray(u[2]), h=grid.h,
             ghost=np.asarray(grid.ghost), shape=np.asarray(grid.shape), t=t)


def interpolate_state(path, grid: Grid):
    """Trilinear interpolation of a saved state onto the faces of ``grid`` (constant beyond its ends).

    Each component is interpolated from its own face positions on the saved
    grid; the result is not divergence-free, the first projection makes it so.
    """
    from scipy.interpolate import RegularGridInterpolator

    data = np.load(path)
    h0, g0, shape0 = float(data["h"]), data["ghost"], tuple(int(n) for n in data["shape"])
    out = []
    for d in range(3):
        axes = [(np.arange(n) - g + (0.0 if e == d else 0.5)) * h0 for e, (n, g) in enumerate(zip(shape0, g0))]
        f = RegularGridInterpolator(axes, data[f"u{d}"], bounds_error=False, fill_value=None)
        points = np.stack([np.clip(x, a[0], a[-1]) for x, a in zip(grid.faces(d), axes)], axis=-1)
        out.append(f(points.reshape(-1, 3)).reshape(grid.shape))
    return tuple(out)


def state_hash(u) -> str:
    m = hashlib.sha256()
    for c in u:
        m.update(np.ascontiguousarray(np.asarray(c)).tobytes())
    return m.hexdigest()


def simulate(d_cells: int, re: float, t_end: float | None = None, policy: str = "fixed",
             coef: float = 0.25, wall_shift: bool = False, eps_cells: float = EPS_CELLS,
             lateral: float = LATERAL_D, perturb: bool | None = None, tol: float = 1e-10,
             log=None, snapshot: bool = False, init_from=None, save_to=None,
             upstream: float = UPSTREAM_D, length: float = LENGTH_D, geometry: dict | None = None,
             length_unit: float = 1.0) -> dict:
    """March the sphere case to ``t_end`` (D / U); returns force histories and diagnostics.

    ``init_from`` starts from a state saved by ``save_to`` (another grid of the
    family, interpolated; the time restarts at 0) instead of the uniform stream.
    ``upstream`` and ``length`` (D) move the inflow away from the sphere and
    lengthen the box (the domain checks).

    ``geometry`` (default ``None``: the sphere of this module) is a case spec's ``[geometry]`` table: the body is
    that program (:mod:`fluidcraft.geometry`) with ``centre`` and ``diameter`` defaulting to this case's
    (:func:`geometry_frame`), measured once on the host with its surface velocity at t = 0. The force
    coefficients keep the sphere's reference area, the perturbation and the momentum-balance box its centre.

    ``length_unit`` (with ``geometry``; default 1, the case's diameter) is the length unit of the run in the
    case's units, the body's ``LENGTH`` for a run on the body's own length: the grid (``d_cells`` per unit), the
    box, the time, ``re`` and the coefficients are in this unit, while the program's parameters stay in the
    case's units (its default centre is the case's centre times ``length_unit``). The run is then the case
    scaled with the body.
    """
    re = float(re)
    if length_unit != 1.0 and geometry is None:
        raise ValueError("length_unit applies to a geometry program; the case's own sphere has the case's diameter")
    t_end = default_t_end(re) if t_end is None else float(t_end)
    perturb = (re > 200.0) if perturb is None else perturb
    nu = U * DIAMETER / re
    grid = make_grid(d_cells, lateral, length)
    h = grid.h
    c = centre(grid, upstream)
    if geometry is None:
        sdf, body_velocity, geometry_info = make_sdf(c), at_rest, None
    else:
        from fluidcraft.geometry import bind_block

        frame = geometry_frame(grid, upstream)
        if length_unit != 1.0:
            frame = {"centre": tuple(length_unit * x for x in frame["centre"]), "diameter": DIAMETER}
        sdf, body_velocity, geometry_info = bind_block(geometry, frame)
        if length_unit != 1.0:
            sdf, body_velocity = _in_unit(sdf, body_velocity, length_unit)
    bc = boundary_conditions()
    fill = make_fill(grid, bc)
    legacy = init_from is not None      # an explicit argument: as recorded (time from 0, no projection, no check)
    init_from = restart.init_path(init_from)
    box = {"lateral": lateral, "length": length, "upstream": upstream, "length_unit": length_unit}
    body = {"geometry": geometry} if geometry is not None else {"sphere": DIAMETER}
    t_begin = 0.0
    if init_from is None:
        u0 = fill(initial_velocity(grid, c, perturb))
    elif legacy:
        u0 = fill(tuple(jnp.asarray(a) for a in interpolate_state(init_from, grid)))
    else:
        saved, meta = restart.load(init_from)
        if meta:
            restart.check_same_case(meta, "sphere_3d.run", box, body, {"re": re})
        t_begin = restart.init_time(float(saved.get("t", 0.0)))
        u0 = fill(tuple(jnp.asarray(a) for a in restart.velocity_onto(saved, grid)))
    prepare, impulse, block = make_force(grid, sdf)
    units = int(math.ceil(t_end - 1e-9))

    if policy == "fixed":
        dt0, per_unit = fixed_dt(grid, nu, coef)
    elif policy == "adaptive":
        dt0 = coef / (1.0 / h + 5.0 * nu / h ** 2)        # the rule on the initial uniform stream
        per_unit = None
    else:
        raise ValueError(f"unknown policy {policy!r}")
    sigma = nu * dt0 / h ** 2

    def measure_at(sig):
        return measure(grid, sdf, body_velocity, eps_cells, sig if wall_shift else None)

    start = time.perf_counter()
    imm = measure_at(sigma)
    measure_seconds = time.perf_counter() - start
    if init_from is not None and not legacy:           # the interpolated start, made divergence-free once
        u0 = restart.project_start(u0, grid, bc, imm, tol=tol)

    def stage_force(weights, st, dt):
        q = 0.5 * impulse(weights, st["f1"], st["mixed1"], st["phi1"]) \
            + impulse(weights, st["w"], st["mixed2"], st["phi2"])
        return -q / dt

    if policy == "fixed":
        step = make_bounded_immersed_step(grid, nu, dt0, bc, tol=tol)

        def segment(u, phi, imm):
            mu = poisson_weights(imm, grid)
            precond = make_preconditioner(mu, h, "mg", grid.periodic)
            weights = prepare(mu)

            def body(carry, _):
                u, phi, _ = carry
                u, phi, st = step(u, phi, imm, precond)
                p = (0.5 * st["phi1"] + st["phi2"]) / dt0
                return (u, phi, p), {"force": stage_force(weights, st, dt0), "iterations": st["iterations"]}

            (u, phi, p), hist = jax.lax.scan(body, (u, phi, jnp.zeros_like(phi)), None, length=per_unit)
            return u, phi, p, hist
    else:
        def segment(u, phi, imm, t, t_next):
            mu = poisson_weights(imm, grid)
            precond = make_preconditioner(mu, h, "mg", grid.periodic)
            weights = prepare(mu)

            def body(s):
                dt = coef / (outflow_max(s["u"]) / h + 5.0 * nu / h ** 2)
                u, phi, st = make_bounded_immersed_step(grid, nu, dt, bc, tol=tol)(s["u"], s["phi"], imm, precond)
                return {"u": u, "phi": phi, "p": (0.5 * st["phi1"] + st["phi2"]) / dt, "t": s["t"] + dt,
                        "k": s["k"] + 1, "force": stage_force(weights, st, dt),
                        "cg": s["cg"] + jnp.sum(st["iterations"]).astype(jnp.int32),
                        "dt_min": jnp.minimum(s["dt_min"], dt), "dt_max": jnp.maximum(s["dt_max"], dt)}

            s0 = {"u": u, "phi": phi, "p": jnp.zeros_like(phi), "t": t, "k": jnp.asarray(0, jnp.int32),
                  "force": jnp.zeros(3, phi.dtype), "cg": jnp.asarray(0, jnp.int32),
                  "dt_min": jnp.asarray(np.inf, phi.dtype), "dt_max": jnp.asarray(0.0, phi.dtype)}
            return jax.lax.while_loop(lambda s: s["t"] < t_next, body, s0)

    phi = jnp.zeros(grid.shape, dtype=u0[0].dtype)
    start = time.perf_counter()
    if policy == "fixed":
        run = jax.jit(segment).lower(u0, phi, imm).compile()
    else:
        t0 = jnp.asarray(0.0, phi.dtype)
        run = jax.jit(segment).lower(u0, phi, imm, t0, t0).compile()
    compile_seconds = time.perf_counter() - start

    u, t = u0, 0.0
    ts, forces, iters, unit_rows = [], [], [], []
    seconds = 0.0
    steps = 0
    p = None
    live = _live_frames(grid, sdf, c, d_cells, re, wall_shift)
    saver = restart.Saver.from_env() if save_to is None else None      # save_to: the recorded save_state
    meta = {"case": "sphere_3d.run", "box": box, "body": body, "cells_per_length": d_cells, "re": re, "policy": policy,
            "wall_shift": wall_shift}

    def keep(u_, p_, t_):
        arrays = {f"u{d}": np.asarray(u_[d]) for d in range(3)}
        if p_ is not None:
            arrays["p"] = np.asarray(p_)
        saver.save(dict(arrays, **restart.grid_arrays(grid)), meta, t_begin + t_)

    for unit in range(units):
        t_next = float(min(unit + 1, t_end))
        if policy == "fixed":
            a = time.perf_counter()
            u, phi, p, hist = jax.block_until_ready(run(u, phi, imm))
            seconds += time.perf_counter() - a
            f = np.asarray(hist["force"])
            it = np.asarray(hist["iterations"])
            ts.extend((t + dt0 * (np.arange(per_unit) + 0.5)).tolist())   # forces belong to mid-step
            forces.append(f)
            iters.append(it)
            t = (unit + 1) * 1.0
            steps += per_unit
            unit_rows.append({"t": t, "force": f[-1].tolist(), "cg_mean": float(it.mean())})
        else:
            a = time.perf_counter()
            s = jax.block_until_ready(run(u, phi, imm, jnp.asarray(t, phi.dtype), jnp.asarray(t_next, phi.dtype)))
            seconds += time.perf_counter() - a
            u, phi, p = s["u"], s["phi"], s["p"]
            k = int(s["k"])
            dt_mean = (float(s["t"]) - t) / max(k, 1)
            t = float(s["t"])
            steps += k
            f = np.asarray(s["force"])
            ts.append(t)
            forces.append(f[None, :])
            unit_rows.append({"t": t, "force": f.tolist(), "steps": k, "dt_mean": dt_mean,
                              "dt_min": float(s["dt_min"]), "dt_max": float(s["dt_max"]),
                              "cg_per_step": int(s["cg"]) / max(k, 1)})
            new_sigma = nu * dt_mean / h ** 2
            if wall_shift and abs(new_sigma - sigma) > 0.01 * sigma:
                sigma = new_sigma
                a = time.perf_counter()
                imm = measure_at(sigma)
                measure_seconds += time.perf_counter() - a
        if live is not None:                           # every step's force, thinned to FLUIDCRAFT_HISTORY_DT
            if policy == "fixed":
                thin = max(1, int(round(_frames.history_dt() / dt0)))
                live[0].history_dt, live[0].duration = thin * dt0, float(units)
                for i in range(thin - 1, per_unit, thin):
                    live[0].record(t_begin + t - 1.0 + dt0 * (i + 0.5), C_D=f[i, 0] / (0.5 * U * U * AREA),
                                   C_L=f[i, 1] / (0.5 * U * U * AREA))
            else:
                live[0].history_dt, live[0].duration = None, float(units)
                live[0].record(t_begin + t, C_D=f[0] / (0.5 * U * U * AREA), C_L=f[1] / (0.5 * U * U * AREA))
            if live[0].due((unit + 1) / units, last=unit + 1 == units, t=t_begin + t):
                _add_frame(live, u, h, t_begin + t, steps, (unit + 1) / units)
        if saver is not None and saver.due(t) and unit + 1 < units:
            keep(u, p, t)
        if not np.all(np.isfinite(f)):
            break
        if log is not None and ((unit + 1) % 5 == 0 or unit + 1 == units):
            cd = f[-1, 0] / (0.5 * U * U * AREA) if f.ndim == 2 else f[0] / (0.5 * U * U * AREA)
            log(f"d={d_cells} Re={re:g} {policy}:{coef:g} shift={int(wall_shift)} t={t:.2f} steps={steps} "
                f"C_D={cd:.5f} {seconds:.1f}s")

    if live is not None:
        live[0].close()
    force = np.concatenate(forces, axis=0)
    coeff = force / (0.5 * U * U * AREA)
    mu = poisson_weights(imm, grid)
    live = np.asarray(jnp.logical_not(dead_cells(mu)))
    div = np.asarray(ops.divergence(u, h))[live]
    box = cv_box(grid, c)
    cv = cv_force(u, p, grid, nu, box) / (0.5 * U * U * AREA)
    out = {
        "d_cells": d_cells, "re": re, "nu": nu, "policy": policy, "coef": coef, "wall_shift": wall_shift,
        "eps_cells": eps_cells, "lateral": lateral, "upstream": upstream, "length": length,
        "perturb": perturb, "tol": tol,
        "stored": list(grid.shape), "cells": list(grid.cells), "cell_count": int(np.prod(grid.cells)),
        "lengths": list(grid.lengths), "centre": list(c), "h": h, "t_end": t, "steps": steps,
        "dt": dt0 if policy == "fixed" else None,
        "cfl": (dt0 * U / h) if policy == "fixed" else (t / max(steps, 1)) * U / h,
        "sigma": sigma, "wall_shift_cells": wall_offset_cells(sigma, eps_cells) if wall_shift else None,
        "seconds": seconds, "compile_seconds": compile_seconds, "measure_seconds": measure_seconds,
        "ms_per_step": 1e3 * seconds / max(steps, 1),
        "ns_per_cell_step": 1e9 * seconds / max(steps * int(np.prod(grid.cells)), 1),
        "force_block": [[s.start, s.stop] for s in block],
        "t": ts, "c_d": coeff[:, 0].tolist(), "c_y": coeff[:, 1].tolist(), "c_z": coeff[:, 2].tolist(),
        "units": unit_rows, "max_div": float(np.max(np.abs(div))) * h / U,
        "net_outflux": float(net_outflux(u, grid)) / (U * grid.lengths[1] * grid.lengths[2]),
        "cv_box": [list(b) for b in box], "cv_coefficients": cv.tolist(),
        "finite": bool(np.all(np.isfinite(coeff))), "state_sha256": state_hash(u),
    }
    if policy == "fixed":
        it = np.concatenate(iters, axis=0)
        out["cg_iterations_per_solve_mean"] = float(it.mean())
        out["cg_iterations_per_solve_max"] = int(it.max())
    if geometry_info is not None:
        out["geometry"] = geometry_info
    if length_unit != 1.0:
        out["length_unit"] = length_unit
    if t_begin:
        out["t_start"] = t_begin
        out["t"] = [x + t_begin for x in out["t"]]
        for r in out["units"]:
            r["t"] += t_begin
    if init_from is not None:
        out["init_from"] = str(init_from)
    if save_to is not None:
        save_state(save_to, grid, u, t)
        out["saved_to"] = str(save_to)
    if saver is not None:
        if all(bool(jnp.all(jnp.isfinite(x))) for x in u):
            keep(u, p, t)
            err = saver.close()
            out["saved_to"] = str(saver.path)
            if err:
                out["save_error"] = err
        else:                                          # a diverged run leaves no state to start from
            saver.close()
            out["save_error"] = "not saved: the run is not finite"
            try:
                Path(saver.path).unlink()
            except OSError:
                pass
    if snapshot:
        _snapshot(out, grid, u, p, c)
    return out


def _live_frames(grid: Grid, sdf, c, d_cells, re, wall_shift):
    """The live frames of a run (:mod:`fluidcraft.frames`): the vorticity normal to the mid-plane through the
    sphere's centre, with the body masked; ``None`` when frames are off."""
    from fluidcraft import frames as _frames

    if not _frames.enabled():
        return None
    k = int(grid.ghost[2] + c[2] // grid.h)
    pts = tuple(np.asarray(a)[:, :, k] for a in grid.centres())
    mask = np.asarray(sdf(tuple(jnp.asarray(a) for a in pts))[0]) < 0.0
    sub = f"d{d_cells:g}" + ("-shift" if wall_shift else "")
    fr = _frames.Frames.from_env("vorticity_z", f"sphere, {d_cells:g} cells per diameter, Re {re:g}: "
                                 "vorticity in the mid-plane", "diverging", vrange=(-2.0, 2.0), sub=sub)
    box = _frames.interior_corners(grid)
    z = (k - grid.ghost[2] + 0.5) * grid.h

    def plane(x, y):                                   # the body in the mid-plane, for a crisp outline
        return np.asarray(sdf((jnp.asarray(x), jnp.asarray(y), jnp.full(x.shape, z)))[0])

    return fr, k, mask[1:, 1:][box], _frames.box_extent(grid), box, plane


def _add_frame(live, u, h, t, steps, frac) -> None:
    from fluidcraft import frames as _frames

    fr, k, mask, extent, box, plane = live
    w = _frames.vorticity_2d(np.asarray(u[0][:, :, k]), np.asarray(u[1][:, :, k]), h)
    fr.add(w[box], mask, extent, t=t, step=steps, frac=frac, sdf=plane)


def _snapshot(sim: dict, grid: Grid, u, p, c) -> None:
    """The plane z = z_c (between two cell layers): u, v, p averaged over the two layers."""
    if not field_snapshots.enabled():
        return
    k = int(round(c[2] / grid.h)) + grid.ghost[2]          # first cell layer above the plane
    avg = lambda a: 0.5 * (np.asarray(a)[:, :, k - 1] + np.asarray(a)[:, :, k])   # noqa: E731
    plane = Grid.bounded(grid.cells[:2], grid.h, ghost=grid.ghost[:2])
    x, y = plane.centres()
    sdf = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2) - 0.5 * DIAMETER
    tag = f"re{sim['re']:g}-d{sim['d_cells']}-{sim['policy']}{sim['coef']:g}" + ("-shift" if sim["wall_shift"] else "")
    field_snapshots.save("sphere_3d.run", tag, plane, (avg(u[0]), avg(u[1])), p=avg(p), sdf=sdf, time=sim["t_end"],
                re=sim["re"], d_cells=sim["d_cells"], plane="z = z_c")


# --------------------------------------------------------------------------- analysis

def analyse_steady(sim: dict, last: float = 5.0) -> dict:
    """Final C_D and C_L, their drift over the last ``last`` time units, and an Aitken estimate of the limit."""
    t = np.asarray(sim["t"])
    cd = np.asarray(sim["c_d"])
    cl = np.hypot(np.asarray(sim["c_y"]), np.asarray(sim["c_z"]))
    T = t[-1]

    def at(time_):
        return float(np.interp(time_, t, cd))

    c1, c2, c3 = at(T - 2 * last), at(T - last), float(cd[-1])
    d1, d2 = c2 - c1, c3 - c2
    limit = None
    if d1 != 0.0 and d2 != 0.0 and d1 * d2 > 0.0 and abs(d2) < abs(d1):
        limit = c3 - d2 * d2 / (d2 - d1)
    out = {"c_d": c3, "c_l": float(cl[-1]), "c_d_drift_last": d2, "c_d_drift_before": d1,
           "c_d_limit_aitken": limit, "window": last}
    if "cv_coefficients" in sim:
        out["c_d_cv"] = sim["cv_coefficients"][0]
    return out


def _crossings(t, y):
    k = np.nonzero((y[:-1] < 0.0) & (y[1:] >= 0.0))[0]
    return t[k] - y[k] * (t[k + 1] - t[k]) / (y[k + 1] - y[k])


def analyse_periodic(sim: dict, window: float = 30.0) -> dict:
    """Means, amplitudes and St over the complete lift periods of the last ``window`` time units.

    The lift is the lateral force projected on its mean direction over the window.
    """
    t = np.asarray(sim["t"])
    sel = t >= t[-1] - window
    ts, cd = t[sel], np.asarray(sim["c_d"])[sel]
    cy, cz = np.asarray(sim["c_y"])[sel], np.asarray(sim["c_z"])[sel]
    theta = math.atan2(float(cz.mean()), float(cy.mean()))
    cl = math.cos(theta) * cy + math.sin(theta) * cz
    ups = _crossings(ts, cl - 0.5 * (cl.max() + cl.min()))
    out = {"lift_angle_deg": math.degrees(theta), "periods_in_window": int(max(len(ups) - 1, 0))}
    if len(ups) < 3:
        out.update({"periodic": False, "c_d_mean": float(cd.mean()), "c_l_mean": float(cl.mean()),
                    "c_d_amplitude": float(0.5 * np.ptp(cd)), "c_l_amplitude": float(0.5 * np.ptp(cl)),
                    "st": None})
        return out
    cycles = []
    for a, b in zip(ups[:-1], ups[1:]):
        c = (ts >= a) & (ts < b)
        cycles.append({"period": float(b - a), "c_d_mean": float(cd[c].mean()), "c_l_mean": float(cl[c].mean()),
                       "c_d_amplitude": float(0.5 * np.ptp(cd[c])), "c_l_amplitude": float(0.5 * np.ptp(cl[c]))})
    full = (ts >= ups[0]) & (ts < ups[-1])
    amps = [cy_["c_l_amplitude"] for cy_ in cycles]
    out.update({
        "c_d_mean": float(cd[full].mean()), "c_l_mean": float(cl[full].mean()),
        "c_d_amplitude": float(np.mean([cy_["c_d_amplitude"] for cy_ in cycles])),
        "c_l_amplitude": float(np.mean(amps)),
        "st": float(DIAMETER / (U * np.mean(np.diff(ups)))),
        "per_period": cycles,
        "periodic": bool(np.ptp(amps) < 0.02 * np.mean(amps)),
    })
    return out


def summarize(sim: dict, history_every: float = 0.1) -> dict:
    out = {k: v for k, v in sim.items() if k not in ("t", "c_d", "c_y", "c_z")}
    t = np.asarray(sim["t"])
    if sim["re"] < 200.0:
        out["steady"] = analyse_steady(sim) if sim["finite"] else None
    else:
        out["periodic"] = analyse_periodic(sim) if sim["finite"] else None
    stride = max(1, int(round(history_every / max(t[1] - t[0], 1e-12)))) if len(t) > 1 else 1
    out["history"] = {k: [float(v) for v in np.asarray(sim[k])[::stride]] for k in ("t", "c_d", "c_y", "c_z")}
    return out


# --------------------------------------------------------------------------- cases

REFERENCE_LENGTHS = ("case", "body")
WALLS = ("standard", "shift")


def _re_scaling(vals) -> dict:
    """Re is built on the case's diameter (``reference_length = "case"``): a body of another length runs at
    Re times the ratio of the lengths on its own length. On the body's length the number is the body's own."""
    return {"Re": 1} if vals.get("reference_length", "case") == "case" else {}


KNOBS = {"run": [
    Knob("re", "float", default=100.0, recorded=(100.0, 300.0), regime=lambda v: {"Re": v},
         scales_with_length=_re_scaling,
         doc="Reynolds number U L / nu on the reference length (reference_length); below 200 the run is steady "
             "(25 time units), from 200 on it is perturbed and runs 110 time units"),
    Knob("reference_length", "str", default="case", choices=REFERENCE_LENGTHS, recorded=REFERENCE_LENGTHS,
         doc="the length unit L of re, the box, the grid, the time and the coefficients: 'case', the case's "
             "diameter (1); 'body', the LENGTH of the [geometry] program's body (the case scaled with the "
             "body). The two are the same run for a body of the case's length"),
    Knob("lateral", "float", default=float(LATERAL_D), recorded=(float(LATERAL_D),), role="numerics",
         doc="side of the square cross-section of the box in L (lateral d a whole number of cells, 2^k 3 for the "
             "multigrid)"),
    Knob("length", "float", default=float(LENGTH_D), recorded=(float(LENGTH_D),), role="numerics",
         doc="length of the box in L (length d a whole number of cells, 2^k or 2^k 3 for the multigrid)"),
    Knob("upstream", "float", default=UPSTREAM_D, recorded=(UPSTREAM_D,), role="numerics",
         doc="distance of the body's centre behind the inflow in L"),
    Knob("d", "ints", default=LEVELS, quick=(8,), role="resolution", recorded=LEVELS, judged_min=16,
         doc="cells per L, one run per value (quick: 8 for 2 time units)"),
    Knob("walls", "strs", default=WALLS, choices=WALLS, recorded=WALLS, role="numerics",
         doc="BDIM variants, one run per value and grid: 'standard', 'shift' (the wall shift)"),
]}

def plan_runs(vals: dict, quick: bool = False) -> list:
    """The simulations a run of the case makes with the resolved knob values ``vals`` (``knobs.values``), each with
    its cell count and step count, for ``fluidcraft plan``; nothing is built or run."""
    levels = tuple(vals["d"])                  # resolved for the mode: (8,) in a quick run unless the spec sets d
    t_end = 2.0 if quick else default_t_end(vals["re"])
    nu = U * DIAMETER / float(vals["re"])
    out = []
    for walls in vals["walls"]:
        for d in levels:
            grid = make_grid(d, vals["lateral"], vals["length"])
            _, per_unit = fixed_dt(grid, nu, 0.25)
            cells = 1
            for n in grid.cells:
                cells *= int(n)
            out.append({"label": f"d {d}, {walls}", "cells": cells, "steps": int(round(t_end * per_unit))})
    return out


PLAN = {"run": plan_runs}


# Layout rules checked before anything is built (fluidcraft.harness.spec_gates, gate spec.layout).
LAYOUT = {"run": lambda v: [f"{name} x d = {v[name]:g} x {d} is not a whole number of cells"
                            for name in ("lateral", "length") for d in v["d"]
                            if abs(v[name] * d - round(v[name] * d)) > 1e-9]}


def run(quick: bool = False, spec: dict | None = None) -> dict:
    """Re 100 at d = 16, 24, 32, standard BDIM and with the wall shift (quick: d = 8 for 2 time units).

    Reported; the checks are only that every run is finite and divergence-free. ``spec``: values of
    ``KNOBS["run"]`` and an optional ``geometry`` table, which replaces the sphere by a geometry program;
    ``spec=None`` (or the spec of the defaults) is the case as recorded. When the program's ``LENGTH`` differs
    from the case's diameter, the report carries ``reference_length`` (the two lengths, their ratio and Re on
    each) and every row the drag coefficient on the body's own frontal area (the case's area times the squared
    ratio) beside the coefficients on the reference length.
    """
    vals = knobs.values(KNOBS["run"], spec, quick)
    geometry = (spec or {}).get("geometry")
    length = body_length(geometry) if geometry is not None else None
    ratio = 1.0 if length is None else length / DIAMETER
    on_body = vals["reference_length"] == "body"
    if on_body and geometry is not None and length is None:
        raise ValueError('reference_length = "body" needs a [geometry] program that declares LENGTH (the body\'s '
                         'reference length); this one declares none')
    opts = {name: vals[name] for name, default in (("lateral", LATERAL_D), ("length", LENGTH_D),
                                                ("upstream", UPSTREAM_D)) if vals[name] != default}
    if geometry is not None:
        opts["geometry"] = geometry
    if on_body and ratio != 1.0:
        opts["length_unit"] = ratio
    re = vals["re"]
    rows = []
    planned = plan_runs(vals, quick=quick)          # for the progress lines only (standard error)
    total = sum(r["cells"] * r["steps"] for r in planned) or 1
    done, k = 0, 0
    for shift in (w == "shift" for w in vals["walls"]):
        for d in vals["d"]:
            this = planned[k]

            def progress(msg, base=done, this=this, k=k):
                m = __import__("re").search(r"steps=(\d+)", msg)
                work = base + this["cells"] * (int(m.group(1)) if m else 0)
                print(f"sphere_3d run {k + 1} of {len(planned)} ({this['label']}): {msg}; "
                      f"work {round(1000 * work / total)}/1000", file=__import__("sys").stderr, flush=True)

            sim = simulate(d, re, 2.0 if quick else None, wall_shift=shift, log=progress, **opts)
            rows.append(summarize(sim))
            done += this["cells"] * this["steps"]
            k += 1
    checks = {"finite": all(r["finite"] for r in rows), "divergence": all(r["max_div"] < 1e-6 for r in rows)}
    out = {"case": "sphere_3d.run", "impl": "ref", "quick": quick, "reference": {str(k): v for k, v in REFERENCE.items()},
           "rows": rows, "checks": checks, "passed": all(checks.values())}
    if geometry is not None:
        out["geometry"] = rows[0]["geometry"]
    if ratio != 1.0:
        to_body = 1.0 if on_body else 1.0 / ratio ** 2     # coefficient on the reference area -> on the body's
        out["reference_length"] = {
            "mode": vals["reference_length"], "case_length": DIAMETER, "body_length": length, "ratio": ratio,
            "re_case_length": float(f"{re / ratio:.12g}") if on_body else re,
            "re_body_length": re if on_body else float(f"{re * ratio:.12g}"),
            "coefficients_on": "body" if on_body else "case",
            "body_area_factor": to_body}
        for r in rows:
            for key, name in (("steady", "c_d"), ("periodic", "c_d_mean")):
                a = r.get(key)
                if a and isinstance(a.get(name), float):
                    a[f"{name}_body_area"] = a[name] * to_body
    return out


LOOK_T_END = 12.0          # diameters over U: long enough for the wake behind the sphere to form


def look_runs(vals: dict) -> list:
    """The one simulation of the first look, for ``fluidcraft plan``: the coarsest grid of the quick mode, t = 12."""
    d = min(vals["d"])
    nu = U * DIAMETER / float(vals["re"])
    grid = make_grid(d, vals["lateral"], vals["length"])
    _, per_unit = fixed_dt(grid, nu, 0.25)
    cells = 1
    for n in grid.cells:
        cells *= int(n)
    return [{"label": f"first look, d {d}", "cells": cells, "steps": int(round(LOOK_T_END * per_unit))}]


def look(spec: dict | None = None) -> dict:
    """The first look: the coarsest grid (d = 8 unless the case.toml's quick d says otherwise) to t = 12 with the
    case's first wall treatment, frames on (``FLUIDCRAFT_FRAMES``). Not a certificate (``fluidcraft look``)."""
    vals = knobs.values(KNOBS["run"], spec, True)
    geometry = (spec or {}).get("geometry")
    length = body_length(geometry) if geometry is not None else None
    ratio = 1.0 if length is None else length / DIAMETER
    opts = {name: vals[name] for name, default in (("lateral", LATERAL_D), ("length", LENGTH_D),
                                                ("upstream", UPSTREAM_D)) if vals[name] != default}
    if geometry is not None:
        opts["geometry"] = geometry
    if vals["reference_length"] == "body" and ratio != 1.0:
        opts["length_unit"] = ratio
    planned = look_runs(vals)[0]

    def progress(msg):
        m = __import__("re").search(r"steps=(\d+)", msg)
        work = int(m.group(1)) if m else 0
        print(f"first look ({planned['label']}): {msg}; work {round(1000 * work / max(planned['steps'], 1))}/1000",
              file=__import__("sys").stderr, flush=True)

    sim = simulate(min(vals["d"]), vals["re"], LOOK_T_END, wall_shift=vals["walls"][0] == "shift", log=progress,
                   **opts)
    row = summarize(sim)
    return {"case": "sphere_3d.run", "impl": "ref", "look": True, "t_end": LOOK_T_END, "rows": [row],
            "checks": {"finite": row["finite"]}, "passed": bool(row["finite"])}


CASES = {"run": run}
LOOK = {"run": look}
LOOK_PLAN = {"run": look_runs}


def _parse_run(spec: str) -> dict:
    """``key=value,...`` with keys d, re, t, policy, coef, shift, eps, lat, tol, perturb, init, save, up, len.

    ``init`` and ``save`` are file names (``.npz``) of saved states.
    """
    names = {"d": ("d_cells", int), "re": ("re", float), "t": ("t_end", float), "policy": ("policy", str),
             "coef": ("coef", float), "shift": ("wall_shift", lambda v: v in ("1", "true", "True")),
             "eps": ("eps_cells", float), "lat": ("lateral", float), "tol": ("tol", float),
             "perturb": ("perturb", lambda v: v in ("1", "true", "True")),
             "init": ("init_from", str), "save": ("save_to", str),
             "up": ("upstream", float), "len": ("length", float)}
    out = {}
    for item in spec.split(","):
        key, value = item.split("=", 1)
        name, conv = names[key]
        out[name] = conv(value)
    return out


def run_name(opts: dict) -> str:
    name = f"b22_re{opts['re']:g}_d{opts['d_cells']}_{opts.get('policy', 'fixed')}{opts.get('coef', 0.25):g}"
    if opts.get("wall_shift"):
        name += "_shift"
    if opts.get("eps_cells", EPS_CELLS) != EPS_CELLS:
        name += f"_eps{opts['eps_cells']:g}"
    if opts.get("lateral", LATERAL_D) != LATERAL_D:
        name += f"_lat{opts['lateral']:g}"
    if opts.get("upstream", UPSTREAM_D) != UPSTREAM_D:
        name += f"_up{opts['upstream']:g}"
    if opts.get("length", LENGTH_D) != LENGTH_D:
        name += f"_len{opts['length']:g}"
    if "t_end" in opts:
        name += f"_t{opts['t_end']:g}"
    if "tol" in opts:
        name += f"_tol{opts['tol']:g}"
    if "init_from" in opts:
        name += "_restart"
    return name


@_conv.entry
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="sphere_3d runs for the job scripts")
    parser.add_argument("runs", nargs="+", help="key=value,... (see _parse_run)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repeat", action="store_true",
                        help="run each spec twice and record whether the final states are bitwise equal")
    args = parser.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for spec in args.runs:
        opts = _parse_run(spec)
        name = run_name(opts)
        sim = simulate(log=lambda s: print(s, flush=True), snapshot=True, **opts)
        report = {"case": "sphere_3d.run", "convection_default": _conv.name(), "spec": spec, **summarize(sim),
                  "series": {k: sim[k] for k in ("t", "c_d", "c_y", "c_z")}}
        if args.repeat:
            again = simulate(**opts)
            report["repeat"] = {"state_sha256": again["state_sha256"],
                                "bitwise_equal": again["state_sha256"] == sim["state_sha256"],
                                "seconds": again["seconds"]}
            status |= int(not report["repeat"]["bitwise_equal"])
        report["environment"] = {"jax": jax.__version__, "backend": jax.default_backend(),
                                 "devices": [str(d) for d in jax.devices()], "host": platform.node()}
        (args.out_dir / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        s = report.get("steady") or report.get("periodic") or {}
        print(f"{name}: steps={sim['steps']} {sim['ms_per_step']:.1f} ms/step "
              + " ".join(f"{k}={v:.5f}" for k, v in s.items() if isinstance(v, float))
              + (f" repeat_equal={report['repeat']['bitwise_equal']}" if args.repeat else ""), flush=True)
        status |= int(not sim["finite"])
    return status


if __name__ == "__main__":
    raise SystemExit(main())
