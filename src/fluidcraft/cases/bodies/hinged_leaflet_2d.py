"""V3: a rigid leaflet hinged at the upper wall of a pulsatile channel with a cavity.

The case of Stijnen, de Hart, Bovendeerd & van de Vosse (2004), J. Fluids Struct. 19:835-850, in two
dimensions. Lengths over the channel height H, velocities over the peak mean velocity V, so the
viscosity is 1 / Re and the period 1 / Sr. x runs downstream from the hinge at (0, 1); the lower wall
is y = 0. The fluid is the channel 0 <= y <= 1 from x = -4 to the outlet, the half disc of radius 1
about (1, 1) above it (the cavity), and the fillet between the cavity and the upper wall (a circle of
radius 0.25 about (2.225, 1.25), tangent to both). The leaflet is a rectangle 1.07 long and 0.05
thick, hinged at its upper downstream corner; its opening angle alpha is measured from the downward
vertical, positive downstream, and a stop keeps alpha >= 22 degrees. Its density is the fluid's.

Walls, cavity and fillet are one fixed immersed boundary in a bounded box; inlet and outlet prescribe
the same plug flow g(t) (the measured pulse of the experiment, or two half sines), so the step is
:func:`fluidcraft.ref.free_body.make_coupled_step` with ``walls``, ``bc``, ``inflow_factor``, a ``Mount``
that locks the translations and a ``Stop``.

Modes of one run (:func:`configure`): ``pulse`` (V3 itself), ``steady`` (G2: the leaflet locked open
in a constant inflow), ``backflow`` (F3: a constant reversed flow closes the leaflet onto the stop).

Keys of the options :func:`configure` takes: ``n`` (cells per H: a multiple of 40), ``case`` (1 to 4), ``mode``, ``periods``,
``beta``, ``t0`` (over T), ``pulse`` (``measured``, the default: the measured pulse of figure 12(b), digitised; ``sines``: the two
half sines), ``back`` (factor on the negative part of the measured pulse),
``thick``, ``stop`` (degrees), ``angle0`` (degrees), ``out`` (outlet
length), ``outlet`` (plug or parabola), ``conv``, ``frames`` (1: a snapshot at every fortieth of the
last period), ``time`` (duration of a steady or backflow run), ``re``, ``umax`` (the velocity the time step is sized for).
"""

from __future__ import annotations

import functools
import json
import math
import time as clock
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref.boundary import Side, make_fill
from fluidcraft.ref.free_body import Mount, RigidBody, AngleStop, Walls, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import convection_scheme as convection_option
from fluidcraft.cases.common import field_snapshots
from fluidcraft.cases.bodies import cylinder_shear_2d

TABLE = {1: (500.0, 0.055), 2: (750.0, 0.03), 3: (750.0, 0.055), 4: (750.0, 0.08)}   # (Re, Sr), table 1 (p. 838)
X_IN = -4.0
OUTLET = 10.03               # outlet section behind the fillet's end at x = 2.22: the box ends at x = 12.25
FILLET_END = 2.22
MARGIN = 0.1                 # wall thickness inside the box, below y = 0 and above y = 2
CAVITY = ((1.0, 1.0), 1.0)
FILLET = ((2.225, 1.25), 0.25)
TANGENT_Y = 1.2              # the two circles touch at (1.98, 1.2)
LENGTH, THICK = 1.07, 0.05
STOP_DEG = 22.0
OPEN_DEG = 85.0              # the largest opening of the experiment (figure 11a, digitised): the locked leaflet of G2
U_OPEN = 2.5                 # estimate of the largest velocity while the leaflet is open, for the time step
RECORDS, CHUNKS = 400, 40    # per period (or per time unit): records of the history, chunks (snapshots, saves)
DATA = Path(__file__).parents[1] / "data" / "v3_digitised.json"


@functools.lru_cache(maxsize=None)
def digitised() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def pulse(case: int) -> dict:
    """The two half sines of a case from the digitised figures 12(b) and 13.

    The measured pulse (figure 12b) crosses zero downwards at ``down`` and upwards at ``up`` (over T).
    The negative half sine lasts ``up - down``, the positive one the rest of the period; the
    amplitude ``beta`` of the negative one gives the ratio of backward to forward volume the paper
    states for the pulse of its computation (figure 13, dark bars): ``beta (T - t0) / t0``. The
    paper's time axis starts ``1 - up`` after the start of the positive half sine.
    """
    d = digitised()
    zeros = {z["direction"]: z["x"] for z in d["figure_12b"]["cases"][str(case)]["zero_crossings"]}
    ratio = d["figure_13"]["computations"][str(case)]
    t0 = 1.0 - (zeros["up"] - zeros["down"])
    return {"t0": t0, "beta": ratio * t0 / (1.0 - t0), "down": zeros["down"], "up": zeros["up"], "ratio": ratio,
            "measured_minimum": d["figure_12b"]["cases"][str(case)]["minimum"]["y"]}


# --------------------------------------------------------------------------- geometry

def wall_sdf(points, x_in: float = X_IN, y_low: float = -MARGIN):
    """Signed distance to the walls (positive in the fluid) of the union of channel, cavity and fillet wedge.

    ``points`` are box coordinates (origin at the lower left corner of the box).
    """
    x, y = points[0] + x_in, points[1] + y_low
    strip = jnp.minimum(y, 1.0 - y)
    strip_n = jnp.where(y < 1.0 - y, 1.0, -1.0)
    dx, dy = x - CAVITY[0][0], y - CAVITY[0][1]
    r = jnp.hypot(dx, dy)
    rs = jnp.where(r > 0.0, r, 1.0)
    disc = CAVITY[1] - r
    fx, fy = x - FILLET[0][0], y - FILLET[0][1]
    rf = jnp.hypot(fx, fy)
    rfs = jnp.where(rf > 0.0, rf, 1.0)
    # the wedge between the cavity and the fillet: outside the fillet's circle, below the tangent point
    # (cut off at x = 1.9, at the fillet's centre line and at y = 0.5, inside the channel and the cavity)
    parts = jnp.stack([rf - FILLET[1], FILLET[0][0] - x, TANGENT_Y - y, x - 1.9, y - 0.5])
    k = jnp.argmin(parts, axis=0)
    wedge = jnp.min(parts, axis=0)
    one, nil = jnp.ones_like(x), jnp.zeros_like(x)
    wedge_nx = jnp.choose(k, [fx / rfs, -one, nil, one, nil], mode="clip")
    wedge_ny = jnp.choose(k, [fy / rfs, nil, -one, nil, one], mode="clip")
    d = jnp.maximum(jnp.maximum(strip, disc), wedge)
    use_strip = (strip >= disc) & (strip >= wedge)
    use_disc = jnp.logical_not(use_strip) & (disc >= wedge)
    nx = jnp.where(use_strip, 0.0, jnp.where(use_disc, -dx / rs, wedge_nx))
    ny = jnp.where(use_strip, strip_n, jnp.where(use_disc, -dy / rs, wedge_ny))
    return d, (nx, ny)


def make_leaflet_sdf(thick: float = THICK, length: float = LENGTH):
    """The rectangle hinged at its upper downstream corner; the orientation is the opening angle [rad]."""
    hs, hn = 0.5 * length, 0.5 * thick

    def sdf(points, xc, angle):
        c, s = jnp.cos(angle), jnp.sin(angle)
        dx, dy = points[0] - xc[0], points[1] - xc[1]
        along = dx * s - dy * c - hs               # from the middle of the leaflet towards the tip
        across = dx * c + dy * s + hn              # towards downstream
        qa, qb = jnp.abs(along) - hs, jnp.abs(across) - hn
        oa, ob = jnp.maximum(qa, 0.0), jnp.maximum(qb, 0.0)
        outside = jnp.hypot(oa, ob)
        d = outside + jnp.minimum(jnp.maximum(qa, qb), 0.0)
        safe = jnp.where(outside > 0.0, outside, 1.0)
        na = jnp.where(outside > 0.0, oa / safe, jnp.where(qa > qb, 1.0, 0.0)) * jnp.sign(along)
        nb = jnp.where(outside > 0.0, ob / safe, jnp.where(qa > qb, 0.0, 1.0)) * jnp.sign(across)
        return d, (na * s + nb * c, -na * c + nb * s)

    return sdf


def _at_rest(points):
    return tuple(jnp.zeros_like(points[0]) for _ in points)


# --------------------------------------------------------------------------- configuration


def run_name(o: dict) -> str:
    keys = ("mode", "case", "re", "n", "periods", "time", "pulse", "back", "beta", "t0", "thick", "stop", "angle0", "out", "outlet", "conv", "umax")
    short = {"mode": "", "case": "c", "re": "re", "n": "n", "periods": "p", "time": "t", "beta": "b", "t0": "t0",
             "thick": "th", "stop": "st", "angle0": "a", "out": "out", "outlet": "", "conv": "", "pulse": "", "back": "back", "umax": "u"}
    return "v3_" + "_".join(f"{short[k]}{o[k]:g}" if not isinstance(o[k], str) else o[k] for k in keys if k in o)


def configure(o: dict) -> dict:
    n = int(o["n"])
    mode = o.get("mode", "pulse")
    case = int(o.get("case", 3))
    re, sr = TABLE[case]
    re = float(o.get("re", re))
    nu = 1.0 / re
    p = pulse(case)
    t0, beta = float(o.get("t0", p["t0"])), float(o.get("beta", p["beta"]))
    shape = o.get("pulse", "measured")
    if shape not in ("sines", "measured"):
        raise ValueError(shape)
    back = float(o.get("back", 1.0))
    if shape == "measured":                                     # the time step's estimate of the backflow
        beta = -p["measured_minimum"] * back
    thick, stop_deg = float(o.get("thick", THICK)), float(o.get("stop", STOP_DEG))
    outlet_length = float(o.get("out", OUTLET))
    length = -X_IN + FILLET_END + outlet_length
    height = 2.0 + 2.0 * MARGIN
    nx, ny = length * n, height * n
    if abs(nx - round(nx)) > 1e-9 or abs(ny - round(ny)) > 1e-9:
        raise ValueError(f"the box {length} x {height} is not a whole number of cells at n = {n}")
    nx, ny = int(round(nx)), int(round(ny))
    grid = Grid.bounded((nx, ny), 1.0 / n, ghost=(cylinder_shear_2d._ghost(nx), cylinder_shear_2d._ghost(ny)))
    h = grid.h
    gap = max(1.0 - LENGTH * math.cos(math.radians(stop_deg)), 2.0 * h)
    if mode == "pulse":
        unit, total = 1.0 / sr, float(o.get("periods", 3.0))
        u_max = max(U_OPEN, beta / gap)
        angle0, locked = float(o.get("angle0", stop_deg)), False
    elif mode == "steady":
        unit, total = 1.0, float(o.get("time", 30.0))
        u_max, angle0, locked = U_OPEN, float(o.get("angle0", OPEN_DEG)), True
    elif mode == "backflow":
        unit, total = 1.0, float(o.get("time", 8.0))
        u_max, angle0, locked = max(U_OPEN * beta, beta / gap), float(o.get("angle0", 30.0)), False
    else:
        raise ValueError(mode)
    u_max = float(o.get("umax", u_max))                         # a run voided by its CFL number is repeated with this
    dt_max = min(0.125 * h * h / nu, 0.25 * h / u_max)
    stride = int(math.ceil(unit / dt_max / RECORDS))
    per = RECORDS * stride
    return {"options": dict(o), "name": run_name(o), "n": n, "mode": mode, "case": case, "re": re, "sr": sr, "nu": nu,
            "t0": t0, "beta": beta, "pulse": p, "pulse_shape": shape, "back": back, "thick": thick, "stop_deg": stop_deg, "angle0_deg": angle0,
            "locked": locked, "outlet_length": outlet_length, "outlet": o.get("outlet", "plug"),
            "conv": o.get("conv"), "grid": grid, "h": h, "nx": nx, "ny": ny, "length": length, "gap": gap,
            "u_max_estimate": u_max, "unit": unit, "total": total, "dt": unit / per, "per": per, "stride": stride,
            "tol": 1e-8, "maxiter": 500, "frames": int(o.get("frames", 0))}


def outlet_scale(cfg: dict, inlet, outlet) -> float:
    """The factor that gives ``outlet`` the mixed boundary flux of ``inlet`` (see :func:`build`).

    Two coupled steps with the leaflet locked at ``angle0`` and a unit inflow factor, from rest: the first
    stage's projection right-hand side summed over the live cells is the net mixed boundary flux.
    """
    grid, dt, nu = cfg["grid"], cfg["dt"], cfg["nu"]
    hinge = (-X_IN, 1.0 + MARGIN)
    body = RigidBody(make_leaflet_sdf(cfg["thick"]), 1.0, (0.0, 0.0, 0.0), oriented=True)
    mount = Mount((0.0, 0.0), (0.0, 0.0), hinge, (False, False, False))

    def nothing(points):
        return np.zeros_like(points[1]), np.zeros_like(points[1])

    sums = []
    for left, right in ((inlet, nothing), (nothing, outlet)):
        bc = ((Side("inflow", left), Side("inflow", right)), (Side("wall"), Side("wall")))
        step = make_coupled_step(grid, nu, dt, body, Walls(wall_sdf, _at_rest), mount=mount, bc=bc, tol=cfg["tol"],
                                 maxiter=cfg["maxiter"], inflow_factor=lambda t: 1.0 + 0.0 * t,
                                 **convection_option.options(cfg["conv"], grid))
        zeros = jnp.zeros(grid.shape)
        ext = initial_extra(grid, 3, solved=0, orientation=math.radians(cfg["angle0_deg"]), flux=True)
        state = ((zeros, zeros), zeros, tuple(jnp.asarray(np.float64(c)) for c in hinge), jnp.zeros(3), jnp.zeros(3), ext)
        out = jax.jit(step)(state)
        sums.append(float(out[5]["rhs_sum"][0]))
    return -sums[0] / sums[1]


def build(cfg: dict):
    """``(step, state, union)``: the coupled step, the state at rest, and the union's signed distance at the centres."""
    grid, h, dt, nu = cfg["grid"], cfg["h"], cfg["dt"], cfg["nu"]
    hinge = (-X_IN, 1.0 + MARGIN)                                   # box coordinates
    leaflet = make_leaflet_sdf(cfg["thick"])
    body = RigidBody(leaflet, 1.0, (0.0, 0.0, 0.0), oriented=True)
    mount = Mount((0.0, 0.0), (0.0, 0.0), hinge, (False, False, not cfg["locked"]))

    def plug(points):
        y = np.asarray(points[1]) - MARGIN
        return np.where((y > 0.0) & (y < 1.0), 1.0, 0.0), np.zeros_like(points[1])

    def raw_parabola(points):
        y = np.asarray(points[1]) - MARGIN
        return np.where((y > 0.0) & (y < 1.0), 6.0 * y * (1.0 - y), 0.0), np.zeros_like(points[1])

    if cfg["outlet"] == "parabola":
        # The pressure problem needs the same flux in and out, and the flux it sees is that of the boundary
        # values after the immersed walls have mixed them (the faces next to the walls lie in the walls'
        # band), not the plain sum of the profile. A parabola scaled only to the plug's plain flux diverged
        # in the first chunk. So the parabola is scaled to the plug by the mixed fluxes
        # themselves, measured with the coupled step: one step from rest with the plug at the inlet and
        # nothing at the outlet, one with nothing at the inlet and the parabola at the outlet; the ratio of
        # their projection right-hand sides is the scale (the mixing is linear in the boundary values).
        k = outlet_scale(cfg, plug, raw_parabola)
        cfg["outlet_scale"] = k

        def parabola(points):
            u, v = raw_parabola(points)
            return k * u, v
    else:
        parabola = None
    bc = ((Side("inflow", plug), Side("inflow", parabola if cfg["outlet"] == "parabola" else plug)),
          (Side("wall"), Side("wall")))
    period, t0, beta = cfg["unit"], cfg["t0"] * cfg["unit"], cfg["beta"]
    if cfg["mode"] == "pulse" and cfg["pulse_shape"] == "measured":
        # the measured pulse (figure 12b, digitised), linear between its vertices, periodic; the model
        # clock starts at its upward zero crossing, where the leaflet is closed
        curve = digitised()["figure_12b"]["cases"][str(cfg["case"])]
        order = np.argsort(np.asarray(curve["x"]))
        xs, ys = np.asarray(curve["x"])[order], np.asarray(curve["y"])[order]
        up = cfg["pulse"]["up"]
        scale = 1.0 / float(np.max(ys))                         # the peak of the mean velocity is V
        ys = np.where(ys < 0.0, cfg["back"] * ys, ys)
        xs_j, ys_j = jnp.asarray(xs), jnp.asarray(ys * scale)

        def factor(t):
            return jnp.interp(jnp.mod(t / period + up, 1.0), xs_j, ys_j)
    elif cfg["mode"] == "pulse":
        def factor(t):
            tau = jnp.mod(t, period)
            return jnp.where(tau < t0, jnp.sin(jnp.pi * tau / t0), -beta * jnp.sin(jnp.pi * (tau - t0) / (period - t0)))
    elif cfg["mode"] == "steady":
        factor = lambda t: 1.0 + 0.0 * t
    else:
        factor = lambda t: -beta + 0.0 * t
    stop = None if cfg["locked"] else AngleStop(lower=math.radians(cfg["stop_deg"]))
    step = make_coupled_step(grid, nu, dt, body, Walls(wall_sdf, _at_rest), mount=mount, bc=bc, tol=cfg["tol"],
                             maxiter=cfg["maxiter"], stop=stop, inflow_factor=factor,
                             **convection_option.options(cfg["conv"], grid))
    zeros = jnp.zeros(grid.shape)
    u0 = make_fill(grid, bc)((zeros, zeros), factor(0.0))
    ext = initial_extra(grid, 3, solved=0 if cfg["locked"] else 1, orientation=math.radians(cfg["angle0_deg"]),
                        stop=not cfg["locked"], flux=True)
    state = (u0, zeros, tuple(jnp.asarray(np.float64(c)) for c in hinge), jnp.zeros(3), jnp.zeros(3), ext)
    centres = tuple(jnp.asarray(c) for c in grid.centres())
    wall_c = wall_sdf(centres)[0]

    @jax.jit
    def union(xc, angle):
        return jnp.minimum(wall_c, leaflet(centres, xc, angle)[0])

    return step, state, union


COLUMNS = ("time", "angle", "omega", "stop", "side", "fluid_torque", "pressure_drop", "cfl", "cg", "residual", "rhs_sum")


def make_chunk(cfg: dict, step):
    grid, h, dt, stride = cfg["grid"], cfg["h"], cfg["dt"], cfg["stride"]
    records = RECORDS // CHUNKS
    gx, gy = grid.ghost
    n = cfg["n"]
    rows_y = slice(gy + int(round(MARGIN * n)) + 2, gy + int(round((MARGIN + 1.0) * n)) - 2)
    i_up, i_down = gx + int(round(2.0 * n)), gx + int(round((-X_IN + 4.0) * n))      # x = -2 and x = 4
    mask = tuple(jnp.asarray(grid.face_mask(d)) for d in range(2))
    locked = cfg["locked"]

    def record(st, _):
        def one(carry, _):
            st, m = carry
            st = step(st)
            e = st[5]
            speed = jnp.maximum(jnp.max(jnp.abs(jnp.where(mask[0], st[0][0], 0.0))),
                                jnp.max(jnp.abs(jnp.where(mask[1], st[0][1], 0.0))))
            now = jnp.stack([speed * dt / h, jnp.max(e["cg"]).astype(speed.dtype), jnp.max(e["res"]),
                             jnp.max(jnp.abs(e["rhs_sum"])) * h * h])
            return (st, jnp.maximum(m, now)), None

        (st, m), _ = jax.lax.scan(one, (st, jnp.zeros(4)), None, length=stride)
        e = st[5]
        p = st[1] / dt
        drop = jnp.mean(p[i_up, rows_y]) - jnp.mean(p[i_down, rows_y])
        zero = jnp.zeros(())
        row = jnp.stack([e["t"], e["orientation"], st[3][2], zero if locked else e["stop"],
                         zero if locked else e["stop_side"].astype(zero.dtype), e["force"][2], drop, m[0], m[1], m[2], m[3]])
        return st, row

    return jax.jit(lambda st: jax.lax.scan(record, st, None, length=records))


# --------------------------------------------------------------------------- running

def _pack(state):
    e = state[5]
    out = {"u0": state[0][0], "u1": state[0][1], "phi": state[1], "q": state[3], "q_prev": state[4]}
    out.update({f"ext_{k}": v for k, v in e.items()})
    return {k: np.asarray(v) for k, v in out.items()}


def _unpack(z, state):
    ext = {k: jnp.asarray(z[f"ext_{k}"], dtype=v.dtype) for k, v in state[5].items()}
    return ((jnp.asarray(z["u0"]), jnp.asarray(z["u1"])), jnp.asarray(z["phi"]), state[2], jnp.asarray(z["q"]),
            jnp.asarray(z["q_prev"]), ext)


def simulate(cfg: dict, out_dir=None, state_dir=None, budget: float | None = None, log=print) -> dict:
    step, state, union = build(cfg)
    chunk = make_chunk(cfg, step)
    name = cfg["name"]
    chunks_total = int(round(cfg["total"] * CHUNKS))
    rows, done = [], 0
    state_file = None if state_dir is None else Path(state_dir) / f"{name}.npz"
    if state_file is not None and state_file.exists():
        z = np.load(state_file)
        state, rows, done = _unpack(z, state), [np.asarray(z["rows"])], int(z["chunks"])
        log(f"{name} resumed at chunk {done} of {chunks_total}")
    start, seconds, steps_run = clock.perf_counter(), 0.0, 0
    last_unit = chunks_total - CHUNKS if cfg["mode"] == "pulse" else 0
    while done < chunks_total:
        a = clock.perf_counter()
        state, block = jax.block_until_ready(chunk(state))
        if steps_run:                                           # the first chunk includes the compilation
            seconds += clock.perf_counter() - a
        steps_run += block.shape[0] * cfg["stride"]
        rows.append(np.asarray(block))
        done += 1
        finite = bool(np.all(np.isfinite(rows[-1])))
        phase = done % CHUNKS
        if cfg["mode"] == "pulse":                              # the last period: ten snapshots, forty with frames
            wanted = done == chunks_total or (done > last_unit and (cfg["frames"] or phase % 4 == 0))
        else:
            wanted = done == chunks_total or phase == 0 or (cfg["frames"] and phase % 4 == 0)
        if field_snapshots.enabled() and wanted and finite:
            e = state[5]
            field_snapshots.save("V3", f"{name}_k{done:05d}", cfg["grid"], state[0], p=np.asarray(state[1]) / cfg["dt"],
                        sdf=np.asarray(union(state[2], e["orientation"])), time=float(e["t"]), n=cfg["n"],
                        angle=float(e["orientation"]), chunk=done, chunks_per_unit=CHUNKS, unit=cfg["unit"],
                        x_in=X_IN, y_low=-MARGIN, mode=cfg["mode"])
        if done % 10 == 0 or not finite:
            r = rows[-1][-1]
            log(f"{name} chunk {done}/{chunks_total} t={r[0]:.4f} angle={math.degrees(r[1]):.3f} cfl={np.max(rows[-1][:, 7]):.3f} "
                f"cg={int(np.max(rows[-1][:, 8]))} ms/step={1e3 * seconds / max(steps_run - block.shape[0] * cfg['stride'], 1):.1f}")
        if not finite:
            break
        out_of_time = budget is not None and clock.perf_counter() - start > budget
        if state_file is not None and (out_of_time or done % CHUNKS == 0 or done == chunks_total):
            np.savez(state_file.with_suffix(".tmp.npz"), rows=np.concatenate(rows), chunks=done, **_pack(state))
            state_file.with_suffix(".tmp.npz").replace(state_file)
        if out_of_time:
            break
    rows = np.concatenate(rows)
    return {"cfg": cfg, "rows": rows, "chunks_done": done, "chunks_total": chunks_total,
            "complete": done == chunks_total and bool(np.all(np.isfinite(rows))),
            "ms_per_step": 1e3 * seconds / max(steps_run - RECORDS // CHUNKS * cfg["stride"], 1) if steps_run else None,
            "steps_this_job": steps_run}


def cycle_measures(angle_deg, side, shift: float) -> list:
    """Per period: the extremes of the opening angle and their times (over T, model clock and the paper's axis).

    A period is ``RECORDS`` records; record ``k`` of a period is the state at ``(k + 1) / RECORDS`` of it.
    A period of the model clock starts with the leaflet still on the stop, so its closing (the smallest
    angle, the landing on the stop) is looked for after its largest opening.
    """
    out = []
    for c in range(len(angle_deg) // RECORDS):
        sel = slice(c * RECORDS, (c + 1) * RECORDS)
        t, a, s = np.arange(1, RECORDS + 1) / RECORDS, angle_deg[sel], side[sel]
        kmax = int(np.argmax(a))
        amin = float(np.min(a[kmax:]))
        kmin = kmax + int(np.argmax(a[kmax:] <= amin + 0.1))   # the first record within 0.1 degree of the minimum
        on = np.nonzero(s[kmax:] != 0.0)[0]
        item = {"period": c + 1, "angle_max": float(a[kmax]), "t_max": float(t[kmax]), "angle_min": amin,
                "t_min": float(t[kmin]), "t_landing": float(t[kmax + on[0]]) if on.size else None,
                "on_stop_fraction": float(np.count_nonzero(s != 0.0)) / float(RECORDS)}
        item["t_max_paper"] = (item["t_max"] + shift) % 1.0
        item["t_min_paper"] = (item["t_min"] + shift) % 1.0
        out.append(item)
    for k in range(1, len(out)):                               # closing of one period to full opening of the next
        out[k]["opening_duration"] = out[k]["t_max"] + 1.0 - out[k - 1]["t_min"]
    return out


def report(sim: dict) -> dict:
    cfg, rows = sim["cfg"], sim["rows"]
    col = {k: rows[:, i] for i, k in enumerate(COLUMNS)}
    angle = np.degrees(col["angle"])
    rep = {"case": "V3", "impl": "ref", "name": cfg["name"], "complete": sim["complete"],
           "chunks_done": sim["chunks_done"], "chunks_total": sim["chunks_total"],
           "setup": {k: cfg[k] for k in ("n", "mode", "case", "re", "sr", "nu", "t0", "beta", "pulse", "thick", "stop_deg",
                                         "angle0_deg", "locked", "pulse_shape", "back", "outlet_length", "outlet", "h", "nx", "ny", "length",
                                         "gap", "u_max_estimate", "unit", "total", "dt", "per", "stride", "tol",
                                         "maxiter")},
           "convection": convection_option.name(cfg["conv"]),
           "outlet_scale": cfg.get("outlet_scale"),
           "finite": bool(np.all(np.isfinite(rows))), "cfl_max": float(np.max(col["cfl"])),
           "cg_max": int(np.max(col["cg"])), "residual_max": float(np.max(col["residual"])),
           "rhs_sum_over_peak_flux_max": float(np.max(col["rhs_sum"])), "ms_per_step": sim["ms_per_step"],
           "angle_max": float(np.max(angle)), "angle_min": float(np.min(angle)), "angle_end": float(angle[-1]),
           "stop_torque_max": float(np.max(col["stop"])), "pressure_drop_max": float(np.max(col["pressure_drop"])),
           "pressure_drop_min": float(np.min(col["pressure_drop"]))}
    rep["checks"] = {"finite": rep["finite"], "cfl_at_most_half": rep["cfl_max"] <= 0.5,
                     "solves_converge": rep["cg_max"] < cfg["maxiter"]}
    if cfg["mode"] == "pulse":
        shift = cfg["pulse"]["up"]                             # the paper's axis: the positive half sine starts at t / T = up
        rep["cycles"] = cycle_measures(angle, col["side"], shift)
        per = RECORDS
        if rows.shape[0] >= 3 * per:
            a2, a3 = angle[per:2 * per], angle[2 * per:3 * per]
            rep["period_3_minus_2"] = {"angle_max_abs": float(np.max(np.abs(a3 - a2))),
                                       "angle_rms": float(np.sqrt(np.mean((a3 - a2) ** 2)))}
    else:
        tail = col["time"] > col["time"][-1] - min(5.0, 0.25 * cfg["total"])
        on = np.nonzero(col["side"] != 0.0)[0]
        rep["tail"] = {"fluid_torque_mean": float(np.mean(col["fluid_torque"][tail])),
                       "fluid_torque_min": float(np.min(col["fluid_torque"][tail])),
                       "fluid_torque_max": float(np.max(col["fluid_torque"][tail])),
                       "pressure_drop_mean": float(np.mean(col["pressure_drop"][tail])),
                       "stop_torque_mean": float(np.mean(col["stop"][tail]))}
        rep["landing_time"] = float(col["time"][on[0]]) if on.size else None
    rep["series"] = {k: col[k].tolist() for k in COLUMNS}
    rep["series"]["angle_deg"] = angle.tolist()
    return convection_option.stamp(rep)


def run(quick: bool = False) -> dict:
    """``fluidcraft score hinged_leaflet_2d.run``: quick only, a coarse grid for a twentieth of a period, checked for finite values."""
    cfg = configure({"n": 40, "case": 3, "periods": 0.05})
    rep = report(simulate(cfg, log=lambda *_: None))
    rep["quick"] = True
    rep["checks"] = {"finite": rep["finite"]}
    rep["passed"] = rep["finite"]
    rep.pop("series")
    return rep


CASES = {"run": run}
