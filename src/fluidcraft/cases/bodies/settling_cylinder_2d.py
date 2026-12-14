"""B11a: a cylinder settling between two parallel walls at low Reynolds number (Pianet & Arquis 2008).

The case (G. Pianet, E. Arquis, Eur. J. Mech. B/Fluids 27 (2008) 309-321,
doi:10.1016/j.euromechflu.2007.07.001), journal pages:

* the channel of Sec. 3 (Fig. 1a, p. 311): two walls 2 l apart, a cylinder of
  radius a = k l released from rest, the domain 2 L = 40 d_p high (L / a = 40,
  p. 312), no-slip on all four sides;
* the parameters of Fig. 6 (p. 315): l = 0.1 m, rho_p = 3000, rho_f = 1000
  kg/m^3, mu_f = 17.52 Pa s, 1/k = 2, 4, 6, 8, 10, 20; g is not printed,
  9.81 m/s^2 reproduces the figure's U_c from eq. (4);
* the initial height of the cylinder is not given: here it starts at mid
  height, 20 d_p from either end.

Sources of the terminal speed U_c, per 1/k (all printed, none read off a plot):

* Faxen's 4th-order formula, eq. (4) (p. 311):
  U_c = (rho_p - rho_f) g a^2 f(k) / (4 mu_f),
  f(k) = -0.9157 - ln k + 1.7244 k^2 - 1.7302 k^4;
* Faxen's 8th-order approximation, Table 2 (p. 315), printed as the
  normalized drag F_N^8 = 6 pi / f_8(k) (the F_N^4 column equals 6 pi / f(k));
* the authors' 1-fluid simulation, U_c printed in Fig. 6 (p. 315);
* Liu et al. (1998) and Zisis & Mitsoulis (2002), numerical solutions for a
  fixed cylinder between moving plates: Table 2 prints only their "% diff."
  from F_N^8, without a sign, so each is a pair of possible values,
  U_8 / (1 + p) and U_8 / (1 - p).

The model: as B11b (:mod:`fluidcraft.cases.bodies.settling_sphere_ten_cate_3d`), in 2D.
A periodic MAC grid whose four channel walls are immersed BDIM walls
(:class:`fluidcraft.ref.free_body.Walls`), the cylinder a free rigid body with 3
degrees of freedom under the Schur coupling, weight minus buoyancy with the
exact area (:class:`fluidcraft.ref.free_body.Gravity`), dt = SIGMA h^2 / nu on every
grid. The walls lie on cell faces on every grid. ``wall_shift`` (off by
default; names end in ``_ws``) adds BDIM's mean wall
offset ``fluidcraft.ref.bdim.wall_offset_cells(sigma) h`` to the signed distances
of the cylinder and of the walls.

The terminal speed is the mean settling speed over the last cell crossing
(the speed ripples as the cylinder crosses the grid; the window is at most
the last fifth of the run, ``window_full_cell`` says whether it covers a
whole crossing); the report also gives the change of that mean over the
last fifth of the run and Aitken's extrapolation of the transient.

Units are SI; forces in the coupling are over rho_f. x is across the channel,
y up.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import bdim
from fluidcraft.ref.free_body import Gravity, RigidBody, Walls, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import convection_scheme as convection_option
from fluidcraft.cases.common import field_snapshots
from fluidcraft.cases.bodies.settling_sphere_ten_cate_3d import shifted, state_hash

# --------------------------------------------------------------------------- the case

HALF_WIDTH = 0.1                 # l [m], Fig. 6
RHO_P, RHO_F = 3000.0, 1000.0    # kg/m^3, Fig. 6
MU = 17.52                       # Pa s, Fig. 6
NU = MU / RHO_F
G = 9.81                         # m/s^2 (not printed; reproduces Fig. 6's U_c from eq. 4)
HEIGHT_DIAMETERS = 40            # 2 L / d_p (p. 312)
K_INVERSE = (2, 4, 6, 8, 10, 20)

# Table 2 (p. 315), per 1/k: normalized drag of Faxen's 8th-order approximation
F_N8 = {2: 138.49, 4: 31.943, 6: 20.148, 8: 15.713, 10: 13.359, 20: 9.0321}
# Table 2: "% diff." of the normalized drag from F_N^8 (no sign printed); None where the table has a dash
LIU_PERCENT = {2: 4.44, 4: 0.002, 6: 0.007, 8: 0.002, 10: 0.007, 20: 0.001}
ZISIS_PERCENT = {2: 4.46, 4: 0.04, 6: None, 8: 0.06, 10: 0.07, 20: 0.07}
# Fig. 6 (p. 315): the 1-fluid terminal speed [m/s] printed beside each curve (downward)
ONE_FLUID_UC = {20: 0.0146, 10: 0.039, 8: 0.0517, 6: 0.0718, 4: 0.0996, 2: 0.0873}

# --------------------------------------------------------------------------- numerics

SIGMA = 0.1               # nu dt / h^2 on every grid, as B11b
EPS_CELLS = 1.0           # BDIM half band
PAD_CELLS = 2             # dead cells at least this deep outside every wall
T_END = 0.5               # s; Fig. 6 reaches 95% of U_c within 0.075 to 0.18 s
DENSE_MAX = 2048          # fluidcraft.ref.multigrid.DENSE_MAX
COARSEST_SIDE = 16
COLUMNS = ("x", "y", "vx", "vy", "omega")


def faxen4(k: float) -> float:
    """f(k) of eq. (4), Faxen's 4th-order wall correction."""
    return -0.9157 - math.log(k) + 1.7244 * k ** 2 - 1.7302 * k ** 4


def speed_from_factor(k: float, f: float) -> float:
    """Terminal settling speed (positive downward) from a wall factor f: eq. (4)."""
    a = k * HALF_WIDTH
    return (RHO_P - RHO_F) * G * a * a * f / (4.0 * MU)


def factor_from_speed(k: float, speed: float) -> float:
    a = k * HALF_WIDTH
    return 4.0 * MU * speed / ((RHO_P - RHO_F) * G * a * a)


def source_speeds(k_inv: int) -> dict:
    """Terminal speed [m/s] of every source at 1/k. Liu and Zisis are pairs: the sign of their
    difference from F_N^8 is not printed (higher drag first)."""
    k = 1.0 / k_inv
    u8 = speed_from_factor(k, 6.0 * math.pi / F_N8[k_inv])
    out = {"Faxen 4th order (eq. 4)": speed_from_factor(k, faxen4(k)),
           "Faxen 8th order (Table 2)": u8,
           "1-fluid, Pianet & Arquis (Fig. 6)": ONE_FLUID_UC[k_inv]}
    for name, table in (("Liu et al. 1998 (Table 2)", LIU_PERCENT),
                        ("Zisis & Mitsoulis 2002 (Table 2)", ZISIS_PERCENT)):
        p = table[k_inv]
        out[name] = None if p is None else (u8 / (1.0 + 0.01 * p), u8 / (1.0 - 0.01 * p))
    return out


def sources(k_inv: int, value: float) -> dict:
    """Deviation of a terminal speed from every source, and the spread among the sources.

    No verdict. For the two sources
    printed without a sign both possible values are compared.
    """
    speeds = source_speeds(k_inv)
    deviation, every = {}, []
    for name, s in speeds.items():
        if s is None:
            deviation[name] = None
        elif isinstance(s, tuple):
            every += list(s)
            deviation[name] = {"source_if_drag_higher": s[0], "source_if_drag_lower": s[1],
                               "relative_if_drag_higher": value / s[0] - 1.0,
                               "relative_if_drag_lower": value / s[1] - 1.0}
        else:
            every.append(s)
            deviation[name] = {"source": s, "absolute": value - s, "relative": value / s - 1.0}
    lo, hi = min(every), max(every)
    u8 = speeds["Faxen 8th order (Table 2)"]
    return {"value": value, "deviation": deviation,
            "spread": {"min": lo, "max": hi, "range": hi - lo, "range_over_faxen8": (hi - lo) / u8}}


# --------------------------------------------------------------------------- grid and geometry

def _coarsest(n: int) -> int:
    while n % 2 == 0 and n >= 8:
        n //= 2
    return n


def stored_shape(box_cells, pad: int = PAD_CELLS) -> tuple[int, int]:
    """The smallest periodic grid that holds the box with ``pad`` cells outside every wall, with
    an even number of spare cells per direction (so that the walls lie on faces with the box
    centred), whose directions coarsen to at most COARSEST_SIDE cells and whose multigrid
    coarsest level is solved densely."""
    best = None
    for nx in range(box_cells[0] + 2 * pad, box_cells[0] + 2 * pad + 257, 2):
        for ny in range(box_cells[1] + 2 * pad, box_cells[1] + 2 * pad + 257, 2):
            sides = (_coarsest(nx), _coarsest(ny))
            if max(sides) > COARSEST_SIDE or sides[0] * sides[1] > DENSE_MAX:
                continue
            if best is None or nx * ny < best[0]:
                best = (nx * ny, (nx, ny))
    return best[1]


def configure(k_inv: int, n: int, sigma: float = SIGMA, shape=None) -> dict:
    """Grid, channel placement, physical parameters and time step of one configuration."""
    if k_inv not in F_N8:
        raise ValueError(f"1/k must be one of {K_INVERSE}, got {k_inv}")
    k = 1.0 / k_inv
    a = k * HALF_WIDTH
    h = 2.0 * a / n
    box_cells = (int(n) * int(k_inv), HEIGHT_DIAMETERS * int(n))
    shape = stored_shape(box_cells) if shape is None else tuple(shape)
    spare = [s - b for s, b in zip(shape, box_cells)]
    if any(s % 2 for s in spare) or min(spare) < 2 * (1 + int(EPS_CELLS)):
        raise ValueError(f"grid {shape} leaves {spare} spare cells around the box {box_cells}")
    grid = Grid(shape, h)
    origin = tuple(0.5 * s * h for s in spare)
    box = (box_cells[0] * h, box_cells[1] * h)
    centre = (origin[0] + 0.5 * box[0], origin[1] + 0.5 * box[1])
    return {"k_inv": int(k_inv), "k": k, "n": int(n), "radius": a, "h": h, "grid": grid, "shape": shape,
            "box_cells": box_cells, "origin": origin, "box": box, "pad_cells": [0.5 * s for s in spare],
            "rho_p": RHO_P, "rho_f": RHO_F, "mu": MU, "nu": NU, "density_ratio": RHO_P / RHO_F,
            "sigma": sigma, "dt": sigma * h * h / NU, "centre": centre}


def make_box_sdf(origin, box):
    """Signed distance to the inside of the channel (positive in the fluid) and the inward normal
    of the nearest wall; any number of dimensions."""
    lo = tuple(float(o) for o in origin)
    hi = tuple(float(o + b) for o, b in zip(origin, box))
    ndim = len(lo)

    def sdf(points):
        d, idx = None, None
        for k in range(2 * ndim):
            a = k // 2
            dk = (points[a] - lo[a]) if k % 2 == 0 else (hi[a] - points[a])
            if d is None:
                d, idx = dk, jnp.zeros(jnp.shape(dk), dtype=jnp.int32)
            else:
                closer = dk < d
                d = jnp.where(closer, dk, d)
                idx = jnp.where(closer, k, idx)
        normal = tuple(jnp.where(idx == 2 * a, 1.0, jnp.where(idx == 2 * a + 1, -1.0, 0.0))
                       for a in range(ndim))
        return d, normal

    return sdf


def make_cylinder_sdf(radius: float):
    def sdf(points, xc):
        dx, dy = points[0] - xc[0], points[1] - xc[1]
        r = jnp.hypot(dx, dy)
        rs = jnp.where(r > 0.0, r, 1.0)
        return r - radius, (dx / rs, dy / rs)

    return sdf


def at_rest(points):
    return tuple(jnp.zeros_like(points[0]) for _ in points)


# --------------------------------------------------------------------------- running

def build(k_inv: int, n: int, sigma: float = SIGMA, tol: float = 1e-10, wall_shift: bool = False,
          shape=None, chunk: int = 500, maxiter: int = 500, conv: str | None = None):
    """The configuration, the initial state and the compiled chunk runner of one run.

    ``conv`` names the convection scheme (:func:`fluidcraft.cases.common.convection_scheme.select`; ``None``: the default
    scheme, ``"central"``: the scheme of the runs recorded before QUICK became the default)."""
    conv = convection_option.name(conv)
    setup = configure(k_inv, n, sigma, shape)
    grid, a = setup["grid"], setup["radius"]
    cylinder, box = make_cylinder_sdf(a), make_box_sdf(setup["origin"], setup["box"])
    if wall_shift:
        setup["wall_shift_cells"] = bdim.wall_offset_cells(sigma, EPS_CELLS)
        cylinder = shifted(cylinder, setup["wall_shift_cells"] * setup["h"])
        box = shifted(box, setup["wall_shift_cells"] * setup["h"])
    else:
        setup["wall_shift_cells"] = None
    gravity = Gravity((0.0, -G), volume=math.pi * a * a)
    body = RigidBody(cylinder, setup["density_ratio"], (0.0, 0.0, 0.0))
    step = make_coupled_step(grid, NU, setup["dt"], body, Walls(box, at_rest), eps_cells=EPS_CELLS,
                             tol=tol, maxiter=maxiter, gravity=gravity,
                             **convection_option.options(conv, grid))
    zeros = jnp.zeros(grid.shape)
    init = ((zeros, zeros), zeros, tuple(jnp.asarray(np.float64(v)) for v in setup["centre"]),
            jnp.zeros(3), jnp.zeros(3))
    setup.update(tol=tol, chunk=chunk, maxiter=maxiter, convection=conv)
    return setup, init, make_runner(step, chunk)


def make_runner(step, chunk: int):
    """``runner(state, limit) -> (state, rows, k)``, compiled once: up to ``limit`` (at most
    ``chunk``) steps, one row of COLUMNS per step (NaN after ``k``); stops if ``q`` is not finite."""

    def run_chunk(state, limit):
        hist = jnp.full((chunk, len(COLUMNS)), jnp.nan)

        def cond(carry):
            k, st, _ = carry
            return (k < limit) & jnp.all(jnp.isfinite(st[3]))

        def body_fn(carry):
            k, st, hist = carry
            st = step(st)
            row = jnp.concatenate([jnp.stack(st[2]), st[3]])
            return k + 1, st, jax.lax.dynamic_update_slice(hist, row[None, :], (k, jnp.zeros_like(k)))

        k, state, hist = jax.lax.while_loop(cond, body_fn, (jnp.asarray(0, jnp.int32), state, hist))
        return state, hist, k

    return jax.jit(run_chunk)


def march(setup: dict, init, runner, steps: int, budget: float | None = None, log=None, resume=None):
    """``steps`` steps from ``init`` in chunks; returns (state, history, seconds, finite).

    ``resume`` is ``(state, history, seconds)`` of a checkpoint: the march continues from it
    (``seconds`` accumulates over the segments, ``budget`` counts this call's marching only)."""
    chunk = setup["chunk"]
    state, rows, total, seconds = init, [], 0, 0.0
    if resume is not None:
        state, seconds = resume[0], float(resume[2])
        rows, total = [np.asarray(resume[1])], int(resume[1].shape[0])
    before = seconds
    finite = True
    while total < steps:
        limit = min(chunk, steps - total)
        start = time.perf_counter()
        state, hist, k = runner(state, limit)
        k = int(k)
        jax.block_until_ready(state)
        seconds += time.perf_counter() - start
        rows.append(np.asarray(hist[:k]))
        total += k
        if k < limit:
            finite = False
            break
        if log is not None and (total // chunk) % 20 == 0:
            log(f"  step {total}/{steps} t={total * setup['dt']:.4f} s vy={rows[-1][-1][3]:.6f} m/s ({seconds:.0f} s)")
        if budget is not None and seconds - before >= budget:
            break
    history = np.concatenate(rows) if rows else np.zeros((0, len(COLUMNS)))
    return state, history, seconds, finite


def save_checkpoint(path: Path, state, history, seconds: float, segments) -> None:
    """The state and history of an unfinished run (float64, exact), for the next job."""
    u, phi, xc, q, q_prev = state
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, u0=np.asarray(u[0]), u1=np.asarray(u[1]), phi=np.asarray(phi),
             xc=np.asarray([float(c) for c in xc]), q=np.asarray(q), q_prev=np.asarray(q_prev),
             history=np.asarray(history), seconds=seconds, segments=json.dumps(segments))
    tmp.replace(path)


def load_checkpoint(path: Path):
    """``(state, history, seconds), segments`` of :func:`save_checkpoint`."""
    z = np.load(path, allow_pickle=False)
    state = ((jnp.asarray(z["u0"]), jnp.asarray(z["u1"])), jnp.asarray(z["phi"]),
             tuple(jnp.asarray(c) for c in z["xc"]), jnp.asarray(z["q"]), jnp.asarray(z["q_prev"]))
    return (state, z["history"], float(z["seconds"])), json.loads(str(z["segments"]))


def run_name(k_inv: int, n: int, sigma: float = SIGMA, tol: float = 1e-10, t_end: float | None = None,
             wall_shift: bool = False, conv: str | None = None) -> str:
    name = f"b11a_k{k_inv:g}_n{n:g}"
    if sigma != SIGMA:
        name += f"_s{sigma:g}"
    if tol != 1e-10:
        name += f"_tol{tol:g}"
    if t_end is not None and t_end != T_END:
        name += f"_t{t_end:g}"
    if wall_shift:
        name += "_ws"
    return name + convection_option.suffix(conv)


def simulate(k_inv: int, n: int, sigma: float = SIGMA, tol: float = 1e-10, t_end: float = T_END,
             wall_shift: bool = False, repeat_steps: int = 0, snapshot: bool = False, chunk: int = 500,
             budget: float | None = None, log=None, shape=None, checkpoint: Path | None = None,
             conv: str | None = None) -> dict:
    """One configuration to ``t_end``; with ``repeat_steps`` its first steps are run again from
    the same start and compared bit for bit. A run that ``budget`` seconds of marching cut short
    is returned with ``done`` False. With ``checkpoint`` the run resumes from that file if it
    exists, an unfinished run is saved there, and a finished run removes the file."""
    start = time.perf_counter()
    setup, init, runner = build(k_inv, n, sigma, tol, wall_shift, shape, chunk, conv=conv)
    jax.block_until_ready(runner(init, 0))
    compile_seconds = time.perf_counter() - start
    steps = int(math.ceil(t_end / setup["dt"] - 1e-9))
    resume, segments = None, []
    if checkpoint is not None and Path(checkpoint).exists():
        resume, segments = load_checkpoint(Path(checkpoint))
    first = 0 if resume is None else int(resume[1].shape[0])
    earlier = 0.0 if resume is None else resume[2]
    state, history, seconds, finite = march(setup, init, runner, steps, budget, log, resume)
    name = run_name(k_inv, n, sigma, tol, t_end, wall_shift, setup["convection"])
    out = {"setup": setup, "history": history, "seconds": seconds, "compile_seconds": compile_seconds,
           "steps_planned": steps, "done": history.shape[0] == steps, "finite": finite, "name": name,
           "t_end": t_end, "state_sha256": state_hash(state),
           "history_sha256": hashlib.sha256(np.ascontiguousarray(history).tobytes()).hexdigest()}
    if checkpoint is not None:
        segments = segments + [{"start": first, "end": int(history.shape[0]), "seconds": seconds - earlier,
                                "host": platform.node()}]
        out.update(resumed=resume is not None, segments=segments, seconds_this_call=seconds - earlier)
        if finite and not out["done"]:
            save_checkpoint(Path(checkpoint), state, history, seconds, segments)
        elif out["done"] and Path(checkpoint).exists():
            Path(checkpoint).unlink()
    if repeat_steps:
        m = min(repeat_steps, history.shape[0])
        _, again, _, _ = march(setup, init, runner, m)
        out["repeat"] = {"steps": m, "bitwise_equal": bool(again.tobytes() == history[:m].tobytes())}
    if snapshot and field_snapshots.enabled() and out["done"]:
        grid = setup["grid"]
        points = tuple(jnp.asarray(p) for p in grid.centres())
        dist = np.minimum(np.asarray(make_cylinder_sdf(setup["radius"])(points, state[2])[0]),
                          np.asarray(make_box_sdf(setup["origin"], setup["box"])(points)[0]))
        field_snapshots.save("B11A", name, grid, state[0], p=state[1], sdf=dist, time=steps * setup["dt"],
                    k_inv=k_inv, n=n, wall_shift=wall_shift, length_unit="m", time_unit="s")
    return out


# --------------------------------------------------------------------------- analysis

def analyse(setup: dict, history) -> dict:
    """Scalars of one run: the terminal speed and how settled it is."""
    hist = np.asarray(history)
    n, dt, h = hist.shape[0], setup["dt"], setup["h"]
    t = dt * np.arange(1, n + 1)
    speed = -hist[:, 3]
    last = float(speed[-1])
    crossing = int(max(1, round(h / max(last, 1e-300) / dt)))     # steps of one cell crossing
    window = min(crossing, max(1, n // 5))

    def mean_ending(end: int) -> float:
        return float(np.mean(speed[max(0, end - window):end]))

    u = mean_ending(n)
    lag = max(1, n // 5)
    u1, u2 = mean_ending(n - 2 * lag), mean_ending(n - lag)
    d1, d2 = u2 - u1, u - u2
    aitken = None
    if d1 != 0.0 and 0.0 < d2 / d1 < 1.0:          # a decaying, monotone tail
        aitken = u + d2 * (d2 / d1) / (1.0 - d2 / d1)
    tail = speed[max(0, n - window):]
    above = np.nonzero(speed >= 0.95 * u)[0]
    k, a = setup["k"], setup["radius"]
    return {
        "steps": n, "t_end": float(t[-1]),
        "u_terminal": u, "u_last": last, "window_steps": window, "window_full_cell": window == crossing,
        "ripple_in_window": float((np.max(tail) - np.min(tail)) / u),
        "change_over_last_fifth": float((u - u2) / u),
        "u_aitken": aitken,
        "transient_left_aitken": None if aitken is None else float((aitken - u) / u),
        "t_95": float(t[int(above[0])]) if above.size else None,
        "wall_factor": factor_from_speed(k, u),
        "reynolds": u * 2.0 * a / setup["nu"],
        "travel_over_d": float((setup["centre"][1] - hist[-1, 1]) / (2.0 * a)),
        "cells_crossed": float((setup["centre"][1] - hist[-1, 1]) / h),
        "lateral_speed_max": float(np.max(np.abs(hist[:, 2]))),
        "lateral_drift_over_h": float(np.max(np.abs(hist[:, 0] - setup["centre"][0])) / h),
        "rotation_max": float(np.max(np.abs(hist[:, 4]))),
    }


def report(sim: dict) -> dict:
    setup = sim["setup"]
    keep = {k: v for k, v in setup.items() if k != "grid"}
    keep["shape"] = list(setup["shape"])
    keep["cells"] = int(np.prod(setup["shape"]))
    a = analyse(setup, sim["history"])
    out = {"case": "B11A", "impl": "ref", "name": sim["name"], "convection_default": convection_option.name(),
           "setup": keep, "analysis": a,
           "sources": sources(setup["k_inv"], a["u_terminal"]),
           "done": sim["done"], "finite": sim["finite"], "steps_planned": sim["steps_planned"],
           "seconds": sim["seconds"], "compile_seconds": sim["compile_seconds"],
           "ms_per_step": 1e3 * sim["seconds"] / max(a["steps"], 1),
           "ns_per_cell_step": 1e9 * sim["seconds"] / max(a["steps"] * keep["cells"], 1),
           "state_sha256": sim["state_sha256"], "history_sha256": sim["history_sha256"]}
    if "repeat" in sim:
        out["repeat"] = sim["repeat"]
    if "segments" in sim:
        out.update(resumed=sim["resumed"], segments=sim["segments"])
    return out
