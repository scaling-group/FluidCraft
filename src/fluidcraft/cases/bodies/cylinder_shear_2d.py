"""V1: a torque-free circular cylinder in simple shear between two moving walls, 2D.

Two parallel walls a distance H apart move in opposite directions and shear the
fluid at the rate G. A neutrally buoyant cylinder of radius a sits midway; its
translation is held and its rotation is free. The quantity is the steady
rotation rate over the shear rate, Omega / G, against Re_G = G a^2 / nu and the
confinement kappa = 2 a / H.

Sources:

* D&A: E.-J. Ding, C. K. Aidun, J. Fluid Mech. 423, 317-344, 2000. Lattice
  Boltzmann, density ratio 1. Their Reynolds number is G d^2 / nu with d the
  diameter, four times Re_G, and their confinement is H / r = 4 / kappa
  (p. 320). Numbers printed in the text (pp. 322-323): Omega / G = 0.4982 at
  Re = 0.08, H / r = 20; 0.4820 at Re = 0.187, H / r = 8; 0.4192 at Re = 0.192,
  H / r = 4; at Re = 39.168, H / r = 4, five parameter sets (relaxation time,
  radius in lattice units) give 0.3816, 0.3829, 0.3796, 0.3790, 0.3790; the
  results at H / r = 4 follow a power law of exponent -0.28 (figure 2).
  Domains (pp. 322-323): L x H = 640 x 320 lattice nodes with r = 16, and
  2224 x 256 with r = 64 (L / H = 8.69). The text does not say which condition
  closes the domain in the flow direction.
* Z&Y: C. M. Zettner, M. Yoda, Exp. Fluids 30, 346-353, 2001. Experiment,
  kappa = 0.39 and 0.5, Re_G = 8 to 25, steady throughout. No table: the
  rotation rates are in figure 7 (p. 350). At kappa = 0.5 they fall as
  Re_G^-0.25 and lie about 6 % below D&A's computation (p. 350); D&A put the
  difference at 9 % at Re_G = 9.8 and 5 % at Re_G = 27 and attribute it to
  friction at the ends of the cylinder (p. 323).
* Pan et al.: T.-W. Pan, S.-L. Huang, S.-D. Chen, C.-C. Chu, C.-C. Chang,
  arXiv:1209.0805v1. Distributed Lagrange multipliers on a domain
  [0, L] x [0, 1] that is periodic in the flow direction (p. 4), with
  L = 16 a, which is L = 4 H at kappa = 0.5 (p. 13). Omega / G is about 0.420
  for Re_G <= 2 at kappa = 0.5, about 0.482 for Re_G <= 0.2 at kappa = 0.25
  and 0.496 for Re_G <= 0.05 at kappa = 0.125 (p. 13); it falls as
  Re_G^-0.2771 for 10 <= Re_G <= 29 at kappa = 0.5 (p. 14). The paper has no
  table: its rotation rates are in figure 7 (p. 13).

The model: a MAC grid that is periodic in the flow direction x and bounded by
the two walls in y (:mod:`fluidcraft.ref.boundary`, no-slip sides with the wall
velocities -G H / 2 and +G H / 2), the cylinder a rigid body of
:func:`fluidcraft.ref.free_body.make_coupled_step` (BDIM, half band one cell) with
the :class:`fluidcraft.ref.free_body.Mount` option locking both translations and
leaving the rotation free, density ratio 1. The periodic length L is a
parameter (default L = 8 H, close to D&A's 8.69 H); runs at L / H = 4 and 16
measure its influence.

Units: a = 1, G = 1, rho_f = 1, so nu = 1 / Re_G, H = 2 / kappa and the walls
move at -+ H / 2. The undisturbed flow is u_x = y - H / 2, whose vorticity is
-1, so the cylinder turns clockwise and Omega / G is minus the body's angular
velocity. The run starts from the undisturbed shear with the cylinder at
``omega0`` (default -1/2, the rotation rate of the fluid) and is advanced in
windows of ``WINDOW`` viscous times H^2 / nu. After each window the change of
the rotation rate (relative) and the largest change of a velocity value (over
the wall speed) since the window before are recorded; the run ends when both
are below ``STEADY`` (after at least ``MIN_WINDOWS`` windows) or at
``MAX_WINDOWS``.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import ops
from fluidcraft.ref.boundary import Side, make_fill
from fluidcraft.ref.free_body import Mount, RigidBody, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import convection_scheme as convection_option
from fluidcraft.cases.common import field_snapshots

# --------------------------------------------------------------------------- the published values

# D&A pp. 322-323, converted: Re_G = Re / 4, kappa = 4 / (H / r)
DA_LOW = {0.1: (0.02, 0.4982), 0.25: (0.04675, 0.4820), 0.5: (0.048, 0.4192)}   # kappa: (Re_G, Omega / G)
DA_RE = 9.792                    # Re = 39.168
DA_FIVE = {"tau 1.0, r 64": 0.3816, "tau 0.625, r 32": 0.3829, "tau 0.5625, r 16": 0.3796,
           "tau 0.75, r 16": 0.3790, "tau 0.5625, r 8": 0.3790}
# Pan et al., arXiv:1209.0805v1, pp. 13-14: the plateau and the Re_G up to which it is stated
PAN_PLATEAU = {0.5: 0.420, 0.25: 0.482, 0.125: 0.496}
PAN_PLATEAU_UP_TO = {0.5: 2.0, 0.25: 0.2, 0.125: 0.05}

# --------------------------------------------------------------------------- numerics

KAPPA = 0.5
LH = 8.0                    # periodic length over the wall distance
DIFFUSION_SAFETY = 0.5      # dt <= safety h^2 / (4 nu), as B2 and B18
CFL = 0.25                  # dt <= CFL h / (wall speed)
EPS_CELLS = 1.0             # BDIM half band
TOL = 1e-8                  # relative residual of the Poisson solves
COARSEST_SIDE = 32          # the bounded direction coarsens to at most this many cells
DENSE_MAX = 2048            # fluidcraft.ref.multigrid.DENSE_MAX
OMEGA0 = -0.5               # the cylinder's angular velocity at the start, over G
WINDOW = 0.1                # a window, in viscous times H^2 / nu
STEADY = 1e-6               # both changes over a window below this: steady
MIN_WINDOWS = 3
MAX_WINDOWS = 80
CHUNK = 500
HISTORY_PER_WINDOW = 400    # stored samples per window
COLUMNS = ("omega", "tz", "fx", "fy", "cg_first", "cg_second", "cg_max", "res_max")
HISTORY = ("step",) + COLUMNS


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


def _whole(value: float, what: str) -> int:
    if abs(value - round(value)) > 1e-9:
        raise ValueError(f"{what} = {value} is not a whole number of cells")
    return int(round(value))


def make_grid(n: int, kappa: float = KAPPA, lh: float = LH, coarsest_side: int = COARSEST_SIDE) -> Grid:
    """``n`` cells per radius; H = 2 / kappa and L = lh H are whole, even numbers of cells.

    The cylinder's centre (L / 2, H / 2) is then a grid node on every level.
    x is periodic; y carries the dead ghost cells that let the stored size
    coarsen (they only set the multigrid hierarchy).
    """
    ny = _whole(2.0 * n / kappa, "H / h")
    nx = _whole(lh * ny, "L / h")
    if nx % 2 or ny % 2:
        raise ValueError(f"need even cell counts, got {nx} x {ny}")
    g = _ghost(ny, coarsest_side)
    if _coarsest(nx) * _coarsest(ny + 2 * g) > DENSE_MAX:
        raise ValueError(f"the coarsest multigrid level of {(nx, ny + 2 * g)} is too large")
    return Grid.bounded((nx, ny), 1.0 / n, periodic=(True, False), ghost=(0, g))


def cylinder_sdf(points, xc):
    dx, dy = points[0] - xc[0], points[1] - xc[1]
    r = jnp.hypot(dx, dy)
    rs = jnp.where(r > 0.0, r, 1.0)
    return r - 1.0, (dx / rs, dy / rs)


def boundary_conditions(wall: float):
    """Periodic in x; no-slip walls at y = 0 (moving at ``-wall``) and y = H (``+wall``)."""

    def lower(points):
        return (np.full_like(points[0], -wall), np.zeros_like(points[0]))

    def upper(points):
        return (np.full_like(points[0], wall), np.zeros_like(points[0]))

    return (None, (Side("wall", lower), Side("wall", upper)))


def shear_flow(grid: Grid, height: float):
    """The undisturbed flow u_x = y - H / 2 on the faces."""
    return (jnp.asarray(grid.faces(0)[1] - 0.5 * height), jnp.zeros(grid.shape))


def configure(re_g: float, n: int, kappa: float = KAPPA, lh: float = LH, cfl: float = CFL,
              sigma: float | None = None, tol: float = TOL, conv: str | None = None,
              omega0: float = OMEGA0, coarse: int = COARSEST_SIDE) -> dict:
    """Grid, time step and parameters of one configuration.

    The step is ``min(DIFFUSION_SAFETY h^2 / (4 nu), cfl h / (H / 2))``; with
    ``sigma`` it is ``sigma h^2 / nu`` (and must respect both limits), so that
    grid levels at one ``sigma`` differ only in ``h`` (BDIM's effective wall
    position depends on ``nu dt / h^2``). ``conv`` names the convection scheme
    (``None``: the default scheme).
    """
    conv = convection_option.name(conv)
    n = int(n)
    grid = make_grid(n, kappa, lh, int(coarse))
    h = grid.h
    height = 2.0 / kappa
    wall = 0.5 * height
    nu = 1.0 / re_g
    limit = min(DIFFUSION_SAFETY * h * h / (4.0 * nu), cfl * h / wall)
    sigma_fixed = None if sigma is None else float(sigma)
    if sigma_fixed is None:
        dt = limit
    else:
        dt = sigma_fixed * h * h / nu
        if dt > limit * (1.0 + 1e-12):
            raise ValueError(f"sigma = {sigma_fixed} gives dt = {dt}, beyond the step limit {limit}")
    viscous = height * height / nu
    window_steps = int(math.ceil(WINDOW * viscous / dt - 1e-9))
    return {"re_g": float(re_g), "n": n, "kappa": float(kappa), "lh": float(lh), "h": h, "grid": grid,
            "shape": tuple(grid.shape), "cells": tuple(grid.cells), "ghost": tuple(grid.ghost),
            "height": height, "length": lh * height, "wall_speed": wall,
            "centre": (0.5 * lh * height, 0.5 * height), "nu": nu, "cfl": cfl, "dt": dt,
            "sigma": nu * dt / (h * h), "sigma_fixed": sigma_fixed, "tol": tol, "eps_cells": EPS_CELLS,
            "convection": conv, "omega0": float(omega0), "coarse": int(coarse),
            "density_ratio": 1.0, "viscous_time": viscous, "window_steps": window_steps,
            "history_stride": max(1, window_steps // HISTORY_PER_WINDOW)}


# --------------------------------------------------------------------------- running

def state_hash(state) -> str:
    """SHA-256 of the velocity, potential, centre and body velocities of a state."""
    m = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(state[:5]):
        m.update(np.ascontiguousarray(np.asarray(leaf, dtype=np.float64)).tobytes())
    return m.hexdigest()


def make_runner(step, chunk: int):
    """``runner(state, limit) -> (state, rows, k)``: up to ``limit`` (at most ``chunk``) steps, compiled once.

    It stops before a step once the body velocity is not finite. ``rows``
    holds one row of COLUMNS per step taken (NaN after ``k``).
    """

    def run_chunk(state, limit):
        hist = jnp.full((chunk, len(COLUMNS)), jnp.nan)

        def cond(carry):
            k, st, _ = carry
            return (k < limit) & jnp.all(jnp.isfinite(st[3]))

        def body_fn(carry):
            k, st, hist = carry
            st = step(st)
            ext = st[5]
            cg = ext["cg"].astype(hist.dtype)
            force = ext["force"]
            row = jnp.stack([st[3][2], force[2], force[0], force[1], cg[0, 0], cg[1, 0], jnp.max(cg),
                             jnp.max(ext["res"])])
            return k + 1, st, jax.lax.dynamic_update_slice(hist, row[None, :], (k, jnp.zeros_like(k)))

        k, state, hist = jax.lax.while_loop(cond, body_fn, (jnp.asarray(0, jnp.int32), state, hist))
        return state, hist, k

    return jax.jit(run_chunk)


def build(setup: dict, chunk: int = CHUNK, maxiter: int = 500):
    """``(init, runner, change)`` of a configuration.

    ``change(u, v)`` is the largest difference of two velocity fields over the wall speed.
    """
    grid, dt, nu = setup["grid"], setup["dt"], setup["nu"]
    bc = boundary_conditions(setup["wall_speed"])
    centre = setup["centre"]
    body = RigidBody(cylinder_sdf, setup["density_ratio"], (0.0, 0.0, 0.0))
    mount = Mount((0.0, 0.0), (0.0, 0.0), centre, (False, False, True))
    step = make_coupled_step(grid, nu, dt, body, None, eps_cells=EPS_CELLS, tol=setup["tol"],
                             maxiter=maxiter, mount=mount, bc=bc,
                             **convection_option.options(setup["convection"], grid))
    u0 = make_fill(grid, bc)(shear_flow(grid, setup["height"]))
    q0 = jnp.asarray([0.0, 0.0, setup["omega0"]])
    init = (u0, jnp.zeros(grid.shape), tuple(jnp.asarray(np.float64(v)) for v in centre), q0, q0)
    wall = setup["wall_speed"]
    change = jax.jit(lambda u, v: jnp.max(jnp.stack([jnp.max(jnp.abs(a - b)) for a, b in zip(u, v)])) / wall)
    return init, make_runner(step, chunk), change


def with_extra(state, grid: Grid, steps: int, dt: float):
    """The five-entry state with the sixth entry of the step (one free degree of freedom)."""
    ext = initial_extra(grid, 3, solved=1)
    ext["k"] = jnp.asarray(steps, dtype=jnp.int32)
    ext["t"] = jnp.asarray(steps * dt)
    return tuple(state[:5]) + (ext,)


def is_steady(windows, min_windows: int = MIN_WINDOWS, steady: float = STEADY) -> bool:
    """Whether the last window's changes of the rotation rate and of the field are both below ``steady``."""
    if len(windows) < min_windows:
        return False
    last = windows[-1]
    return bool(last[2] < steady and last[3] < steady)


def save_state(path: Path, state, ref_u, ref_omega: float, windows, history, sums, steps: int) -> None:
    """The state (float64, exact), the last window's reference and the records of a run, for a later job."""
    u, phi, _, q, q_prev = state[:5]
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, u0=np.asarray(u[0]), u1=np.asarray(u[1]), phi=np.asarray(phi), q=np.asarray(q),
             q_prev=np.asarray(q_prev), ref0=np.asarray(ref_u[0]), ref1=np.asarray(ref_u[1]),
             ref_omega=np.float64(ref_omega), windows=np.asarray(windows, dtype=np.float64).reshape(-1, 4),
             history=history, sums=np.asarray(sums, dtype=np.float64), steps=steps)
    tmp.replace(path)


def load_state(path: Path, centre):
    z = np.load(path, allow_pickle=False)
    state = ((jnp.asarray(z["u0"]), jnp.asarray(z["u1"])), jnp.asarray(z["phi"]),
             tuple(jnp.asarray(np.float64(v)) for v in centre), jnp.asarray(z["q"]), jnp.asarray(z["q_prev"]))
    ref_u = (jnp.asarray(z["ref0"]), jnp.asarray(z["ref1"]))
    return (state, ref_u, float(z["ref_omega"]), [tuple(r) for r in z["windows"]], np.asarray(z["history"]),
            [float(v) for v in z["sums"]], int(z["steps"]))


def simulate(setup: dict, max_windows: int = MAX_WINDOWS, min_windows: int = MIN_WINDOWS,
             steady: float = STEADY, chunk: int = CHUNK, log=None, state_file: Path | None = None,
             budget: float | None = None, snapshot: bool = True, name: str = "v1", built=None) -> dict:
    """Advance a configuration window by window until it is steady or ``max_windows`` are done.

    ``windows`` of the result has one row per window: the step count at its
    end, the body's angular velocity, the relative change of the angular
    velocity since the window before and the largest change of a velocity
    value over the wall speed. With ``state_file`` the run resumes from that
    file if it exists and saves its state there, so a run cut by ``budget``
    (seconds of marching) is continued by a later call. ``built`` replaces
    :func:`build`'s result (a repeat with the same compiled runner).
    """
    grid, dt, n_w, stride = setup["grid"], setup["dt"], setup["window_steps"], setup["history_stride"]
    start = time.perf_counter()
    init, runner, change = build(setup, chunk) if built is None else built
    resumed = state_file is not None and Path(state_file).exists()
    if resumed:
        state, ref_u, ref_omega, windows, old, sums, done = load_state(Path(state_file), setup["centre"])
        kept = [old]
    else:
        state, ref_u, ref_omega, windows, kept, done = init, init[0], setup["omega0"], [], [], 0
        sums = [0.0, 0.0, 0.0, 0.0]            # steps, sum of pressure iterations, max iterations, max residual
    state = with_extra(state, grid, done, dt)
    t0 = time.perf_counter()
    jax.block_until_ready(runner(state, 0))                      # compile (zero steps)
    compile_seconds = time.perf_counter() - t0
    seconds, finite, taken = 0.0, True, 0
    ended = "steady" if is_steady(windows, min_windows, steady) else None
    while ended is None and len(windows) < max_windows:
        limit = min(chunk, n_w - done % n_w)
        tick = time.perf_counter()
        state, hist, k = runner(state, limit)
        k = int(k)
        jax.block_until_ready(state)
        seconds += time.perf_counter() - tick
        rows = np.asarray(hist[:k])
        if k:
            steps = done + 1 + np.arange(k)
            keep = steps % stride == 0
            kept.append(np.concatenate([steps[keep, None].astype(np.float64), rows[keep]], axis=1))
            sums = [sums[0] + k, sums[1] + float(np.sum(0.5 * (rows[:, 4] + rows[:, 5]))),
                    max(sums[2], float(np.max(rows[:, 6]))), max(sums[3], float(np.max(rows[:, 7])))]
        done += k
        taken += k
        if k < limit:
            finite, ended = False, "not finite"
            break
        if done % n_w == 0:
            omega = float(state[3][2])
            d_field = float(change(state[0], ref_u))
            d_omega = abs(omega - ref_omega) / abs(omega) if omega != 0.0 else float("inf")
            windows.append((float(done), omega, d_omega, d_field))
            ref_u, ref_omega = state[0], omega
            if log is not None:
                log(f"  {name} window {len(windows)} step {done} t={done * dt:.4g} Omega/G={-omega:.6f} "
                    f"change={d_omega:.2e} field={d_field:.2e} ({seconds:.0f} s)")
            if is_steady(windows, min_windows, steady):
                ended = "steady"
                break
        if budget is not None and seconds >= budget:
            ended = "budget"
            break
    if ended is None:
        ended = "window limit"
    history = np.concatenate(kept) if kept else np.zeros((0, len(HISTORY)))
    if state_file is not None and finite:
        save_state(Path(state_file), state, ref_u, ref_omega, windows, history, sums, done)
    u, phi, xc = state[0], state[1], state[2]
    if snapshot and field_snapshots.enabled():
        points = tuple(jnp.asarray(p) for p in grid.centres())
        field_snapshots.save("V1", name, grid, u, p=phi, sdf=np.asarray(cylinder_sdf(points, xc)[0]), time=done * dt,
                    re_g=setup["re_g"], kappa=setup["kappa"], lh=setup["lh"], n=setup["n"],
                    omega_over_g=-float(state[3][2]), convection=setup["convection"])
    ext = state[5]
    return {"setup": setup, "history": history, "windows": windows, "steps": done, "taken": taken,
            "ended": ended, "steady": ended == "steady", "finite": bool(finite), "resumed": bool(resumed),
            "omega": float(state[3][2]), "force": [float(v) for v in np.asarray(ext["force"])],
            "sums": sums, "seconds": seconds, "compile_seconds": compile_seconds,
            "wall_seconds": time.perf_counter() - start, "max_div_interior": _max_divergence(u, grid, xc),
            "state_sha256": state_hash(state),
            "history_sha256": hashlib.sha256(np.ascontiguousarray(history).tobytes()).hexdigest()}


def _max_divergence(u, grid: Grid, xc) -> float:
    """Largest |div u| / G over the interior cells more than two cells outside the cylinder."""
    points = tuple(jnp.asarray(p) for p in grid.centres())
    fluid = np.asarray(cylinder_sdf(points, xc)[0]) > 2.0 * grid.h
    div = np.asarray(ops.divergence(u, grid.h))
    return float(np.max(np.abs(div[fluid & grid.cell_mask()])))


# --------------------------------------------------------------------------- reports

def remaining_change(windows) -> dict:
    """The change still to come if the last two windows' changes continue as a geometric series.

    An extrapolation, not a measurement: with ``c`` the last relative change
    of the rotation rate and ``rho`` its ratio to the one before, the sum of
    the later changes is ``c rho / (1 - rho)``. ``None`` when ``rho >= 1``.
    """
    if len(windows) < 2 or windows[-2][2] <= 0.0:
        return {"ratio": None, "remaining": None}
    rho = windows[-1][2] / windows[-2][2]
    return {"ratio": rho, "remaining": windows[-1][2] * rho / (1.0 - rho) if rho < 1.0 else None}


def compare(setup: dict, omega_over_g: float) -> dict:
    """fluidcraft's deviation from every printed number of the sources at this point; nothing is judged."""
    out = {}
    kappa, re_g = setup["kappa"], setup["re_g"]

    def deviation(reference):
        return {"reference": reference, "relative": omega_over_g / reference - 1.0}

    for k, (re_low, value) in DA_LOW.items():
        if abs(kappa - k) < 1e-9 and abs(re_g - re_low) <= 0.02 * re_low:
            out["D&A low Reynolds number"] = deviation(value)
    for k, value in PAN_PLATEAU.items():
        if abs(kappa - k) < 1e-9 and re_g <= PAN_PLATEAU_UP_TO[k]:
            out["Pan et al. plateau"] = deviation(value)
    if abs(kappa - 0.5) < 1e-9 and abs(re_g - DA_RE) <= 0.02 * DA_RE:
        for label, value in DA_FIVE.items():
            out[f"D&A Re = 39.168 ({label})"] = deviation(value)
    return out


DEFAULTS = {"kappa": KAPPA, "lh": LH, "cfl": CFL, "tol": TOL, "omega0": OMEGA0, "coarse": COARSEST_SIDE}


def run_name(re_g: float, n: int, options: dict) -> str:
    name = f"v1_k{options.get('kappa', KAPPA):g}_re{re_g:g}_n{int(n)}"
    for key, tag in (("lh", "lh"), ("cfl", "cfl"), ("sigma", "s"), ("tol", "tol"), ("omega0", "w"),
                     ("coarse", "c")):
        value = options.get(key)
        if value is not None and value != DEFAULTS.get(key):
            name += f"_{tag}{value:g}"
    return name + convection_option.suffix(options.get("conv"))


def report(sim: dict, name: str) -> dict:
    setup = sim["setup"]
    keep = {k: (list(v) if isinstance(v, tuple) else v) for k, v in setup.items() if k != "grid"}
    keep["stored_cells"] = int(np.prod(setup["shape"]))
    dt, viscous = setup["dt"], setup["viscous_time"]
    omega_over_g = -sim["omega"]
    windows = [{"step": int(w[0]), "time": w[0] * dt, "viscous_times": w[0] * dt / viscous,
                "omega_over_g": -w[1], "change_omega": w[2], "change_field": w[3]} for w in sim["windows"]]
    steps, sums = sim["steps"], sim["sums"]
    torque = sim["force"][2]
    result = {"omega_over_g": omega_over_g, "time": steps * dt, "viscous_times": steps * dt / viscous,
              "windows": len(windows),
              "change_omega": windows[-1]["change_omega"] if windows else None,
              "change_field": windows[-1]["change_field"] if windows else None,
              "remaining": remaining_change(sim["windows"]),
              # the fluid's torque over the Stokes torque on a held cylinder in unbounded shear, 2 pi nu G a^2
              "torque_over_held": torque / (2.0 * math.pi * setup["nu"]),
              "force_x": sim["force"][0], "force_y": sim["force"][1]}
    cg = {"max": int(sums[2]), "pressure_mean": sums[1] / sums[0] if sums[0] else 0.0, "residual_max": sums[3]}
    return {"case": "V1", "impl": "ref", "name": name, "convection_default": convection_option.name(),
            "setup": keep, "steps": steps, "ended": sim["ended"], "steady": sim["steady"],
            "finite": sim["finite"], "resumed": sim["resumed"], "result": result, "window_table": windows,
            "compare": compare(setup, omega_over_g), "cg": cg,
            "timing": {"seconds": sim["seconds"], "compile_seconds": sim["compile_seconds"],
                       "wall_seconds": sim["wall_seconds"], "steps_timed": sim["taken"],
                       "ms_per_step": 1e3 * sim["seconds"] / sim["taken"] if sim["taken"] else None},
            "max_div_interior": sim["max_div_interior"], "state_sha256": sim["state_sha256"],
            "history_sha256": sim["history_sha256"]}


def run(quick: bool = False) -> dict:
    """``fluidcraft score cylinder_shear_2d.run``: a short smoke run, twice (bit for bit).

    Four cells per radius in a domain 2 H long for two windows (quick), or
    eight cells per radius in a domain 4 H long for three. The checks say only
    that the run stays finite and that the repeat gives the same bits; the
    benchmark itself is run on the GPU.
    """
    n, lh, count = (4, 2.0, 2) if quick else (8, 4.0, 3)
    setup = configure(1.0, n, lh=lh)
    built = build(setup, 100)
    sims = [simulate(setup, max_windows=count, min_windows=count + 1, chunk=100, snapshot=False, built=built)
            for _ in range(2)]
    sim = sims[0]
    rep = report(sim, f"v1_k0.5_re1_n{n}_smoke")
    checks = {"finite": sim["finite"] and bool(np.all(np.isfinite(sim["history"]))),
              "repeat_bitwise": sims[0]["history_sha256"] == sims[1]["history_sha256"]
              and sims[0]["state_sha256"] == sims[1]["state_sha256"]}
    rep.update(quick=quick, checks=checks, passed=all(checks.values()))
    return rep


CASES = {"run": run}

FLOAT_KEYS = ("kappa", "lh", "cfl", "sigma", "tol", "omega0")


def parse(spec: str) -> dict:
    """``re=9.792,n=32[,kappa=0.5][,lh=8][,cfl=..][,sigma=..][,tol=..][,omega0=..][,coarse=32]
    [,conv=central|quick][,maxw=80]``."""
    opts = {}
    for item in spec.split(","):
        key, value = item.split("=")
        opts[key.strip()] = value.strip()
    unknown = set(opts) - {"re", "n", "coarse", "conv", "maxw", *FLOAT_KEYS}
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)} in {spec!r}")
    out = {"re": float(opts["re"]), "n": int(opts["n"]), "max_windows": int(opts.get("maxw", MAX_WINDOWS)),
           "options": {}}
    for key in FLOAT_KEYS:
        if key in opts:
            out["options"][key] = float(opts[key])
    if "coarse" in opts:
        out["options"]["coarse"] = int(opts["coarse"])
    if "conv" in opts:
        out["options"]["conv"] = opts["conv"]
    return out
