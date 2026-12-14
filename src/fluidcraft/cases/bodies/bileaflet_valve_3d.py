"""V4: the bileaflet mechanical heart valve of de Tullio, Cristallo, Balaras & Verzicco (2009) on the
3D core.

Two curved leaflets hinged about fixed axes (:func:`fluidcraft.cuda.rigid3d.hinged_leaflet`) in a valve housing at the
inlet of an aortic root with three sinuses of Valsalva (:func:`fluidcraft.cuda.rigid3d.root`), a pulsatile inflow with
the flow rate of the paper's figure 3(b) (digitised, ``data/v4_detullio2009_digitised.json``) and a hyperbolic
tangent profile (stretching 60), Re = 7200 on the inlet diameter d and the bulk velocity at the peak flow rate U.
Lengths over d, velocities over U, time over t_b = d / U (33.33 ms); the cycle is 866 ms = 25.98 t_b. Every
dimension the paper does not give is a stated assumption; the constants below are those.

Axes: 0 the flow (inlet plane x = 0, outlet x = 5), 1 the plane AA of the paper (perpendicular to the hinges), 2 the
hinge axes (plane BB). Leaflet 1 is the one on the +1 side, facing a sinus; leaflet 2 faces the commissure between
the two other sinuses (the paper's asymmetric mounting, figure 2b). Both leaflets' angles ``alpha`` are measured
from the flow direction: 10 degrees fully open, 68 degrees closed (the stops); Lambda = (alpha - 10) / (68 - 10).

``python -m fluidcraft.cases.bodies.bileaflet_valve_3d run --level coarse --cycles 4 --out <dir>``: the run (history of the angles every step,
plane slices for pictures and the movie, a checkpoint per cycle); ``python -m fluidcraft.cases.bodies.bileaflet_valve_3d summary <dir> ...``:
the phase-averaged Lambda, the events and the comparison with the sources.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- the paper's numbers (section 2, figure 3a)
D_MM = 27.0                      # inlet diameter d
U_PEAK = 0.81                    # bulk velocity at the peak flow rate (m/s)
RE = 7200.0
T_B_MS = 1000.0 * D_MM * 1e-3 / U_PEAK     # 33.33 ms
T_CYCLE_MS = 866.0
T_CYCLE = T_CYCLE_MS / T_B_MS              # 25.98 t_b
GAMMA = 60.0                     # stretching of the tanh inflow profile
R_INLET = 0.5                    # d / 2
R_ROOT = 0.63                    # D / 2, D = 1.26 d
SINUS_H = 0.26                   # h, the sinuses' bulge
SINUS_L = 1.14                   # H, the sinuses' length
LENGTH = 5.0                     # L, inlet to outlet
X_HINGE = 1.0                    # l = d: inlet to the hinge axes
RHO_RATIO = 2000.0 / 1060.0      # leaflet over blood
LEAFLET_MASS_KG = 4.086e-4
ALPHA_OPEN, ALPHA_STOP, ALPHA_FIT = 10.0, 68.0, 70.0   # degrees from the flow: open, closed (stop), housing contact

# ---------------------------------------------------------------- assumptions
R_BORE = 0.42                    # housing bore radius (figure 1a: bore 0.845 of the housing's outer diameter d)
X_HOUSING = (0.922, 1.144)       # housing faces (figure 1a: 0.22 d long, hinge 0.078 d after its upstream face)
Y_HINGE = 0.08                   # hinge axes from the valve axis (figure 1a: 0.16 d apart)
R_CURV = 1.0                     # leaflet curvature radius about its chord direction (figure 2b)
GAP_CENTRE = 0.02                # between the inner edges at ALPHA_FIT
GAP_BORE = 0.01                  # between the outer edge and the bore at ALPHA_FIT
CHORD_FAR = 0.6                  # a bound beyond the outer edge (the bore clips first)
GAP_SPAN = 0.06                  # revision 3: between the leaflet's span ends and the bore at the hinge
PHI_SINUS = 0.0                  # a sinus centred on the +1 side (leaflet 1), the commissure on the -1 side

LEVELS = {"coarse": (160, 64), "medium": (240, 96), "fine": (320, 128)}   # stored cells along 0 and across


def lobe():
    """The sinus lobe circle (offset e, radius rho) through r = rD at 60 degrees from its centre and r = rD + h at it."""
    rd, hs = R_ROOT, SINUS_H
    e = ((rd + hs) ** 2 - rd ** 2) / (rd + 2.0 * hs)
    return e, rd + hs - e


def grid_for(level: str):
    from fluidcraft.ref.grid import Grid

    n0, n1 = LEVELS[level]
    h = LENGTH / (n0 - 2)
    return Grid.bounded((n0 - 2, n1 - 2, n1 - 2), h, ghost=(1, 1, 1))


def centre(grid):
    """(y, z) of the valve axis: the middle of the cross-section."""
    return 0.5 * grid.lengths[1], 0.5 * grid.lengths[2]


def root_par(grid) -> list:
    yc, zc = centre(grid)
    e, rho = lobe()
    return [X_HOUSING[0], X_HOUSING[1], R_INLET, R_BORE, R_ROOT, SINUS_H, SINUS_L, e, rho, PHI_SINUS,
            0.0, yc, zc, 0.0, 1.0, 0.0]


def _rot_z(v, ang, sign):
    """v turned by ang about sign * e_2 (Rodrigues for an axis along 2)."""
    c, s = math.cos(ang), sign * math.sin(ang)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def leaflet_frames(which: int):
    """Hinge axis sign and the frame rows e0 at alpha = 0 of leaflet 1 (+1 side) or 2 (-1 side): chord, span,
    outward normal."""
    side = 1.0 if which == 1 else -1.0
    return side, ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, side, 0.0))


def thickness() -> float:
    """The leaflet thickness that gives the paper's mass at the leaflet density: volume over mid-surface area."""
    vol = LEAFLET_MASS_KG / 2000.0 / (D_MM * 1e-3) ** 3
    return vol / leaflet_area()


def _clip_terms(which: int, yc: float = 0.0):
    """The half space of the inner edge and the bore in the leaflet frame (origin at the hinge), from the leaflet at
    ALPHA_FIT: inner edge GAP_CENTRE / 2 off the symmetry plane, outer edge GAP_BORE inside the bore."""
    side, e0 = leaflet_frames(which)
    ang = math.radians(ALPHA_FIT)
    ax = [_rot_z(r, ang, side) for r in e0]
    hy = side * Y_HINGE                      # hinge position relative to the axis, along 1
    # inner edge: side * (y_hinge + sum l_i ax_i,y) >= GAP_CENTRE / 2
    n1 = [side * ax[i][1] for i in range(3)]
    c1 = 0.5 * GAP_CENTRE - side * hy
    # bore: the valve axis (through (X_HINGE, 0, 0) relative to the axis point) in the frame
    rel = (0.0, -hy, 0.0)
    pb = [rel[0] * ax[i][0] + rel[1] * ax[i][1] + rel[2] * ax[i][2] for i in range(3)]
    ub = [ax[i][0] for i in range(3)]
    return n1, c1, pb, ub, R_BORE - GAP_BORE


def half_span() -> float:
    """The leaflet's half span: the bore's half chord at the hinge less GAP_SPAN."""
    return math.sqrt(R_BORE ** 2 - Y_HINGE ** 2) - GAP_SPAN


def leaflet_par(which: int, th: float | None = None) -> list:
    th = 0.5 * thickness() if th is None else th
    n1, c1, pb, ub, rb = _clip_terms(which)
    return [R_CURV, th] + n1 + [c1] + [-1.0, 0.0, 0.0, -CHORD_FAR] + pb + ub + [rb, half_span()]


def leaflet_area(n: int = 801) -> float:
    """The mid-surface area of a leaflet inside its clips (numerical, on an n x n parameter grid)."""
    n1, c1, pb, ub, rb = _clip_terms(1)
    l0 = np.linspace(-0.3, CHORD_FAR, n)
    l1 = np.linspace(-0.55, 0.55, n)
    a0, a1 = np.meshgrid(l0, l1, indexing="ij")
    a2 = -R_CURV + np.sqrt(R_CURV ** 2 - a1 ** 2)
    loc = (a0, a1, a2)
    inside = (n1[0] * a0 + n1[1] * a1 + n1[2] * a2 >= c1) & (a0 <= CHORD_FAR)
    v = [loc[i] - pb[i] for i in range(3)]
    along = v[0] * ub[0] + v[1] * ub[1] + v[2] * ub[2]
    q = np.sqrt(sum((v[i] - along * ub[i]) ** 2 for i in range(3)))
    inside &= (q <= rb) & (np.abs(a1) <= half_span())
    metric = R_CURV / np.sqrt(R_CURV ** 2 - a1 ** 2)
    return float(np.sum(inside * metric) * (l0[1] - l0[0]) * (l1[1] - l1[0]))


FIXED_OPEN = False     # diagnosis V4e: both leaflets held at the open angle (both stops at ALPHA_OPEN)


def specs(grid) -> list:
    """The root (walls, first) and the two leaflets at the closed stop (FIXED_OPEN: held at the open angle)."""
    from fluidcraft.cuda.rigid3d import hinged_leaflet, root

    yc, zc = centre(grid)
    out = [root(root_par(grid))]
    lo, hi = math.radians(ALPHA_OPEN), math.radians(ALPHA_STOP)
    if FIXED_OPEN:
        hi = lo
    th = 0.5 * thickness()
    for which in (1, 2):
        side, e0 = leaflet_frames(which)
        out.append(hinged_leaflet(leaflet_par(which, th), (X_HINGE, yc + side * Y_HINGE, zc), (0.0, 0.0, side),
                                  RHO_RATIO, e0=e0, lower=lo, upper=hi, angle=hi))
    return out


# ---------------------------------------------------------------- the inflow

def digitised() -> dict:
    with open(Path(__file__).parents[1] / "data" / "v4_detullio2009_digitised.json", encoding="utf-8") as f:
        return json.load(f)


def flow_rate_nd() -> tuple:
    """Figure 3(b) as (t over t_b, flow rate over U d^2) on the 1 ms grid of one cycle."""
    q = np.asarray(digitised()["fig3b_flow_l_per_min"], dtype=np.float64)
    t_ms = np.arange(q.size, dtype=np.float64)
    q_si = q / 60000.0                                  # m^3/s
    return t_ms / T_B_MS, q_si / ((D_MM * 1e-3) ** 2 * U_PEAK)


def profile(grid):
    """The inflow side's velocity: tanh(gamma (1/2 - r)) inside the inlet, zero outside (scaled by the factor)."""
    yc, zc = centre(grid)

    def vel(p):
        r = np.sqrt((np.asarray(p[1]) - yc) ** 2 + (np.asarray(p[2]) - zc) ** 2)
        return (np.where(r < R_INLET, np.tanh(GAMMA * (R_INLET - r)), 0.0), 0.0 * p[0], 0.0 * p[0])

    return vel


def profile_flux(grid) -> float:
    """The discrete flow rate of the unscaled profile through the inlet plane (sum over its faces times h^2)."""
    pts = grid.faces(0)
    k = grid.boundary_index(0, 0)
    plane = tuple(np.take(np.asarray(p), k, axis=0) for p in pts)
    lo, hi = grid.ghost[1], grid.ghost[1] + grid.cells[1]
    lo2, hi2 = grid.ghost[2], grid.ghost[2] + grid.cells[2]
    f = profile(grid)(plane)[0][lo:hi, lo2:hi2]
    return float(np.sum(f) * grid.h ** 2)


def factor_table(grid, cycles: int):
    """Knots (t over t_b) and factors over ``cycles`` cycles: the digitised flow rate over the profile's flux."""
    t1, q1 = flow_rate_nd()
    flux = profile_flux(grid)
    knots = np.concatenate([t1[:-1] + c * T_CYCLE for c in range(cycles)] + [t1[-1:] + (cycles - 1) * T_CYCLE])
    vals = np.concatenate([q1[:-1] for _ in range(cycles)] + [q1[-1:]]) / flux
    return knots, vals


OUTLET = "backflow"    # revision 2: the outlet's backflow option; "convective" before


def bc_for(grid, outlet: str = OUTLET):
    from fluidcraft.ref import boundary as bd

    out_speed = (R_INLET / R_ROOT) ** 2       # the bulk velocity of the peak flow in the root
    return ((bd.Side("inflow", profile(grid)), bd.Side("outflow", speed=out_speed, backflow=outlet == "backflow")),
            (bd.Side("wall"), bd.Side("wall")), (bd.Side("wall"), bd.Side("wall")))


def lam(alpha):
    """Lambda of angles in radians."""
    return (np.degrees(alpha) - ALPHA_OPEN) / (ALPHA_STOP - ALPHA_OPEN)


# ---------------------------------------------------------------- slices

def _centred(u, d):
    return 0.5 * (u + np.roll(u, -1, axis=d))


def slices(grid, u):
    """The plane AA (normal 2, through the axis) and BB (normal 1): cell-centred u0, u1 / u2 and the normal vorticity,
    float32, interior cells only."""
    g, n, h = grid.ghost, grid.cells, grid.h
    c = [_centred(np.asarray(u[d]), d) for d in range(3)]
    k2 = g[2] + n[2] // 2
    k1 = g[1] + n[1] // 2
    out = {}
    aa = [0.5 * (c[d][:, :, k2 - 1] + c[d][:, :, k2]) for d in (0, 1)]
    w = np.gradient(aa[1], h, axis=0) - np.gradient(aa[0], h, axis=1)
    out["aa_u0"], out["aa_u1"], out["aa_w2"] = aa[0], aa[1], w
    bb = [0.5 * (c[d][:, k1 - 1, :] + c[d][:, k1, :]) for d in (0, 2)]
    w = np.gradient(bb[0], h, axis=1) - np.gradient(bb[1], h, axis=0)   # omega_1 = d u0 / d x2 - d u2 / d x0
    out["bb_u0"], out["bb_u2"], out["bb_w1"] = bb[0], bb[1], w
    sl = (slice(g[0], g[0] + n[0]),)
    return {k: np.asarray(v[sl[0], g[1]:g[1] + n[1]] if k.startswith("aa") else v[sl[0], g[2]:g[2] + n[2]],
                          dtype=np.float32) for k, v in out.items()}


def outline(grid, spec_list, angles):
    """The signed distance of the walls and the leaflets on the planes AA and BB (cell centres, interior)."""
    import jax.numpy as jnp

    from fluidcraft.cuda.rigid3d import body_sdf

    g, n, h = grid.ghost, grid.cells, grid.h
    x = (np.arange(n[0]) + 0.5) * h
    yc, zc = centre(grid)
    y = (np.arange(n[1]) + 0.5) * h
    z = (np.arange(n[2]) + 0.5) * h
    res = {}
    for name, (a, b) in (("aa", (y, None)), ("bb", (None, z))):
        if a is not None:
            X, Y = np.meshgrid(x, a, indexing="ij")
            pts = (jnp.asarray(X), jnp.asarray(Y), jnp.full(X.shape, zc))
        else:
            X, Z = np.meshgrid(x, b, indexing="ij")
            pts = (jnp.asarray(X), jnp.full(X.shape, yc), jnp.asarray(Z))
        walls = np.asarray(body_sdf(spec_list[0])(pts, None)[0])
        leaves = np.minimum(*[np.asarray(body_sdf(s)(pts, ang)[0]) for s, ang in zip(spec_list[1:], angles)])
        res[name + "_walls"] = walls.astype(np.float32)
        res[name + "_leaflets"] = leaves.astype(np.float32)
    return res


# ---------------------------------------------------------------- the run

def mass_of(grid, spec_list, angles) -> list:
    """The discrete fluid moment of inertia of each leaflet about its hinge, <e, (1 - mu0) e> over its owned faces
    (fluidcraft.ref.hinged), at the given angles."""
    import jax.numpy as jnp

    from fluidcraft.cuda.rigid3d import body_sdf, immersion_of
    from fluidcraft.ref.hinged import rotation_mode

    imm = immersion_of(grid, spec_list, [None] + list(angles))
    faces = [tuple(jnp.asarray(p) for p in grid.faces(d)) for d in range(3)]
    fw = grid.face_weights()
    out = []
    for k, s in enumerate(spec_list[1:]):
        mode = rotation_mode(faces, s["hinge"], s["axis"])
        tot = 0.0
        for d in range(3):
            best, owner = None, None
            for j, sj in enumerate(spec_list):
                dd = body_sdf(sj)(faces[d], None if j == 0 else angles[j - 1])[0]
                if best is None:
                    best, owner = dd, jnp.zeros(dd.shape, dtype=jnp.int32)
                else:
                    o = dd < best
                    best = jnp.where(o, dd, best)
                    owner = jnp.where(o, j, owner)
            own = (owner == k + 1).astype(jnp.float64) * jnp.asarray(fw[d])
            e = own * mode[d]
            tot += float(jnp.sum(e * (1.0 - imm.mu0[d]) * e)) * grid.h ** 3
        out.append(tot)
    return out


DT_CELLS = 0.0625     # the largest step, h / 16 (Courant number 0.25 at |u| = 4 U)
DT_LEVELS = 5         # steps h / 16, h / 32, ..., h / 256
CFL_DOWN, CFL_UP = 0.25, 0.1
FRAME_MS = 2.0        # slices every 2 ms for the movie and the pictures
TOL = 1e-8
SNAP_MS = None        # (start, end, step) in ms of the cycle-1 snapshots of the potential (diagnosis V4e)
MG = "float64"        # revision 4: the V-cycle in fp64; fp32 before


def run(level: str, cycles: int, out: str, budget: float = 1e9, mg: str = MG, resume: str | None = None,
        outlet: str = OUTLET, stop_ms: float | None = None) -> dict:
    """The run with a step chosen from DT_LEVELS by the Courant number at every frame (the paper keeps CFL = 0.25 with
    a variable step): one device solver per step size, built when first needed; the state moves between them at
    a frame (u, phi, q, q_prev, angles, t, step). Down a level when the Courant number passes CFL_DOWN, up when the
    larger step would stay below CFL_UP."""
    import jax.numpy as jnp

    from fluidcraft.cuda.rigid3d import Rigid3D
    from fluidcraft.ref import boundary as bd
    from fluidcraft.cases.common import field_snapshots

    os.makedirs(out, exist_ok=True)
    grid = grid_for(level)
    bc = bc_for(grid, outlet)
    sp = specs(grid)
    nu = 1.0 / RE
    h = grid.h
    steps_dt = [DT_CELLS * h / 2 ** k for k in range(DT_LEVELS)]
    knots, vals = factor_table(grid, cycles + 1)
    t0 = time.perf_counter()
    devs = {}

    def solver(k):
        if k not in devs:
            devs[k] = Rigid3D(grid, nu, steps_dt[k], bc, bodies=sp, convection="quick", tol=TOL,
                              mg_dtype=np.float32 if mg == "float32" else np.float64, factor_table=(knots, vals),
                              hist_cap=4096, check_clear=False)
        return devs[k]

    th0 = [s["angle"] for s in sp[1:]]
    masses = mass_of(grid, sp, th0)
    cur = 0
    if resume:
        ck = np.load(resume)
        cur = int(ck["dt_level"]) if "dt_level" in ck else 0
        dev = solver(cur)
        dev.set_state(tuple(ck[f"u{d}"] for d in range(3)), ck["phi"], q=ck["q"].tolist(), q_prev=ck["q_prev"].tolist(),
                      theta=ck["theta"].tolist(), t=float(ck["t"]), step=int(ck["step"]))
    else:
        dev = solver(0)
        u = bd.make_fill(grid, bc)(tuple(jnp.zeros(grid.shape) for _ in range(3)), vals[0])
        dev.set_state(tuple(np.asarray(a) for a in u), theta=[0.0] + th0)
    setup_s = time.perf_counter() - t0
    frame_t = FRAME_MS / T_B_MS
    t_end = cycles * T_CYCLE if stop_ms is None else min(cycles * T_CYCLE, stop_ms / T_B_MS)
    b = dev.body()
    start = int(b["step"])
    hist = {"t": [], "theta": [], "q": [], "torque": [], "side": [], "iters": [], "relres": []}
    hpath = os.path.join(out, f"v4_{level}_history.json")
    if resume and os.path.exists(hpath):
        with open(hpath, encoding="utf-8") as f:
            old = json.load(f)
        keep = [i for i, tt in enumerate(old["t"]) if tt <= float(b["t"]) + 1e-12]
        hist = {k: [old[k][i] for i in keep] if k in old else [] for k in hist}
    frames_dir = os.path.join(out, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    status, cfl_max, t_run, umax_hist, switches = "done", 0.0, time.perf_counter(), [], []
    t_now = float(b["t"])
    cycle_done = int(t_now / T_CYCLE + 1e-9)
    while t_now < t_end - 1e-9:
        dt = steps_dt[cur]
        nxt = min((math.floor(t_now / frame_t + 1e-9) + 1) * frame_t, t_end)
        n = max(1, int(round((nxt - t_now) / dt)))
        dev.advance(n)
        hh = dev.history(n)
        hist["t"] += hh["t"].tolist()
        hist["theta"] += hh["theta"][:, 1:].tolist()
        hist["q"] += hh["q"].tolist()
        hist["torque"] += hh["force"].tolist()
        hist["side"] += hh["side"].tolist()
        hist["iters"] += hh["iters"][:, :, 0].tolist()
        hist["relres"] += hh["relres"][:, :, 0].tolist()
        b = dev.body()
        t_now = float(b["t"])
        if not np.all(np.isfinite(b["q"])) or not np.all(np.isfinite(b["theta"])):
            status = "nonfinite"
            break
        u, phi = dev.state()
        umax = max(float(np.max(np.abs(c))) for c in u)
        if not math.isfinite(umax):
            status = "nonfinite"
            break
        cfl = umax * dt / h
        cfl_max = max(cfl_max, cfl)
        umax_hist.append([t_now, umax, cur])
        if SNAP_MS and SNAP_MS[0] - 1e-6 <= t_now * T_B_MS <= SNAP_MS[1] + 1e-6 and                 abs((t_now * T_B_MS - SNAP_MS[0]) / SNAP_MS[2] - round((t_now * T_B_MS - SNAP_MS[0]) / SNAP_MS[2]))                 < 0.5 * FRAME_MS / SNAP_MS[2]:          # V4e: the potential (p ~ phi / dt) for the torque split
            os.makedirs(os.path.join(out, "snaps"), exist_ok=True)
            np.savez_compressed(os.path.join(out, "snaps", f"s{int(round(t_now * T_B_MS)):04d}ms.npz"), t=t_now,
                                dt=dt, phi=np.asarray(phi, dtype=np.float32), theta=b["theta"][1:],
                                torque=b["force"])
        if t_now >= (cycles - 1) * T_CYCLE - 1e-9:       # the last cycle: slices for the pictures and the movie
            sl = slices(grid, u)
            sl.update(outline(grid, sp, b["theta"][1:].tolist()))
            np.savez_compressed(os.path.join(frames_dir, f"f{int(round(t_now / frame_t)):06d}.npz"), t=t_now,
                                theta=b["theta"][1:], umax=umax, h=h, dt=dt, **sl)
        # the step for the next frame
        k = cur
        while k < DT_LEVELS - 1 and umax * steps_dt[k] / h > CFL_DOWN:
            k += 1
        while k > 0 and umax * steps_dt[k - 1] / h < CFL_UP:
            k -= 1
        if k != cur:
            new = solver(k)
            new.set_state(u, phi, q=b["q"].tolist(), q_prev=b["q_prev"].tolist(), theta=b["theta"].tolist(), t=t_now,
                          step=int(b["step"]))
            switches.append([t_now, cur, k])
            dev, cur = new, k
        c_now = int(t_now / T_CYCLE + 1e-9)
        if c_now > cycle_done or t_now >= t_end - 1e-9:
            cycle_done = c_now
            np.savez(os.path.join(out, "checkpoint.npz"), u0=u[0], u1=u[1], u2=u[2], phi=phi, q=b["q"],
                     q_prev=b["q_prev"], theta=b["theta"], t=t_now, step=b["step"], dt_level=cur)
            _write_history(out, level, hist)
        if time.perf_counter() - t_run > budget:
            status = "budget"
            np.savez(os.path.join(out, "checkpoint.npz"), u0=u[0], u1=u[1], u2=u[2], phi=phi, q=b["q"],
                     q_prev=b["q_prev"], theta=b["theta"], t=t_now, step=b["step"], dt_level=cur)
            break
    run_s = time.perf_counter() - t_run
    _write_history(out, level, hist)
    done = int(dev.body()["step"])
    if status == "done":
        u, phi = dev.state()
        field_snapshots.save("V4", f"{level}_t{t_now:.2f}", grid, u, phi, time=t_now, level=level)
    summary = {"level": level, "status": status, "outlet": outlet, "fixed_open": FIXED_OPEN, "mg": mg, "tol": TOL, "gap_span": GAP_SPAN, "half_span": half_span(), "cells": list(grid.shape), "h": h, "dt_levels": steps_dt, "nu": nu,
               "steps": done, "t_end": t_now, "cycles": cycles, "cfl_max": cfl_max, "umax": umax_hist,
               "dt_switches": switches, "setup_s": setup_s, "run_s": run_s,
               "s_per_step": run_s / max(done - start, 1), "resumed_from_step": start,
               "fluid_inertia": masses, "leaflet_inertia": [RHO_RATIO * m for m in masses],
               "thickness": thickness(), "leaflet_area": leaflet_area(), "profile_flux": profile_flux(grid),
               "root_par": root_par(grid), "leaflet_par": [s["par"] for s in sp[1:]],
               "hinges": [s["hinge"] for s in sp[1:]]}
    with open(os.path.join(out, f"v4_{level}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary


def _write_history(out, level, hist):
    with open(os.path.join(out, f"v4_{level}_history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f)


# ---------------------------------------------------------------- the comparison

EVENTS = ("SO", "O13", "EO", "SC", "C23", "EC")


def events(t_ms, lam_v) -> dict:
    """The events of one cycle of Lambda(t): start of opening (first below 0.98), 1/3 (first below), end of opening
    (first below 0.02), start of closing (first above 0.02 after it), 2/3 (first above), end of closing (first above
    0.98); linear between samples. None where a level is not crossed."""
    t, v = np.asarray(t_ms, dtype=np.float64), np.asarray(lam_v, dtype=np.float64)

    def cross(level, down, start):
        if start is None:
            return None
        for i in range(len(v) - 1):
            if t[i] < start:
                continue
            a, b = v[i], v[i + 1]
            if (down and a > level >= b) or (not down and a < level <= b):
                return float(t[i] + (level - a) / (b - a) * (t[i + 1] - t[i]))
        return None

    so = cross(0.98, True, 0.0)
    o13 = cross(1.0 / 3.0, True, 0.0)
    eo = cross(0.02, True, 0.0)
    sc = cross(0.02, False, None if eo is None else eo + 1.0)
    c23 = cross(2.0 / 3.0, False, sc)
    ec = cross(0.98, False, sc)
    return {"SO": so, "O13": o13, "EO": eo, "SC": sc, "C23": c23, "EC": ec}


def sources() -> dict:
    """Per leaflet and event: the experiment (figure 8 symbols) and the two simulations (figure 8, with the axial
    translation; figure 12 dashed, without), in ms."""
    D = digitised()
    t = np.arange(867.0)
    t4 = np.arange(401.0)
    res = {}
    for k in (1, 2):
        sym = D["fig8_exp_leaflet1_squares" if k == 1 else "fig8_exp_leaflet2_circles"]
        st = [s["t_ms"] for s in sym]
        exp = {"SO": st[0], "O13": st[2], "EO": st[3], "SC": st[4], "C23": st[6], "EC": st[7]}
        res[k] = {"experiment": exp,
                  "dns_axial": events(t, D[f"fig8_dns_leaflet{k}"]),
                  "dns_no_axial": events(t4, D[f"fig12_dns_no_axial_leaflet{k}"])}
    return res


def verdict(value, lo, hi, period=T_CYCLE_MS) -> dict:
    """The accuracy bar: inside the sources' range; else the distance to the nearest source over the period."""
    if value is None:
        return {"value": None, "class": "missing"}
    if lo <= value <= hi:
        return {"value": value, "range": [lo, hi], "class": "inside"}
    dist = (lo - value) if value < lo else (value - hi)
    frac = dist / period
    cls = "below 1%" if frac < 0.01 else ("1-5% (listed)" if frac <= 0.05 else "> 5% (stated)")
    return {"value": value, "range": [lo, hi], "off_ms": dist, "off_of_T": frac, "class": cls}


def summarize(run_dirs, out: str) -> dict:
    src = sources()
    res = {"sources": src, "levels": {}}
    for rd in run_dirs:
        for name in os.listdir(rd):
            if not (name.startswith("v4_") and name.endswith("_history.json")):
                continue
            level = name[3:-len("_history.json")]
            with open(os.path.join(rd, name), encoding="utf-8") as f:
                hist = json.load(f)
            t = np.asarray(hist["t"]) * T_B_MS
            th = np.asarray(hist["theta"])
            lv = lam(th)
            ncyc = int(t[-1] / T_CYCLE_MS + 1e-9)
            per = {}
            grid_ms = np.arange(0.0, T_CYCLE_MS + 0.25, 0.5)
            avg = {1: [], 2: []}
            t_all = np.concatenate([[0.0], t])
            for c in range(ncyc):
                m = (t_all >= c * T_CYCLE_MS - 1e-9) & (t_all <= (c + 1) * T_CYCLE_MS + 1e-9)
                tc = t_all[m] - c * T_CYCLE_MS
                for k in (1, 2):
                    lk = np.concatenate([[1.0], lv[:, k - 1]])[m]      # the run starts closed (Lambda = 1)
                    per.setdefault(k, []).append(events(tc, lk))
                    avg[k].append(np.interp(grid_ms, tc, lk))
            lev = {"cycles": ncyc, "per_cycle_events": per, "alpha_min_deg": float(np.degrees(th.min())),
                   "lambda_min": [float(lv[:, 0].min()), float(lv[:, 1].min())]}
            if ncyc >= 2:
                for k in (1, 2):
                    mean = np.mean(avg[k][1:], axis=0)
                    lev[f"phase_avg_leaflet{k}"] = mean.tolist()
                    ev = events(grid_ms, mean)
                    lev[f"events_leaflet{k}"] = ev
                    rng = {e: (min(src[k][s][e] for s in src[k]), max(src[k][s][e] for s in src[k])) for e in EVENTS}
                    lev[f"verdict_leaflet{k}"] = {e: verdict(ev[e], *rng[e]) for e in EVENTS}
                    lev[f"lambda_min_leaflet{k}"] = float(mean.min())
                    spread = {e: [p[e] for p in per[k][1:]] for e in EVENTS}
                    lev[f"cycle_spread_ms_leaflet{k}"] = {
                        e: (max(v) - min(v)) if all(x is not None for x in v) and v else None for e, v in spread.items()}
                e1, e2 = lev["events_leaflet1"]["EC"], lev["events_leaflet2"]["EC"]
                delays = [src[1][s]["EC"] - src[2][s]["EC"] for s in src[1]]
                lev["closing_delay"] = verdict(None if e1 is None or e2 is None else e1 - e2, min(delays), max(delays))
            res["levels"][level] = lev
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return res


def main(argv=None) -> int:
    global GAP_SPAN, FIXED_OPEN, SNAP_MS
    import jax

    jax.config.update("jax_enable_x64", True)
    p = argparse.ArgumentParser(prog="fluidcraft.cases.bodies.bileaflet_valve_3d")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--level", choices=sorted(LEVELS), required=True)
    r.add_argument("--cycles", type=int, default=4)
    r.add_argument("--out", required=True)
    r.add_argument("--budget", type=float, default=1e9)
    r.add_argument("--resume")
    r.add_argument("--outlet", choices=("convective", "backflow"), default=OUTLET)
    r.add_argument("--gap-span", type=float, default=GAP_SPAN)
    r.add_argument("--mg", choices=("float32", "float64"), default=MG)
    r.add_argument("--stop-ms", type=float)
    r.add_argument("--fixed-open", action="store_true")
    r.add_argument("--snap-ms", help="start:end:step in ms")
    s = sub.add_parser("summary")
    s.add_argument("dirs", nargs="+")
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "run":
        GAP_SPAN = float(a.gap_span)
        FIXED_OPEN = bool(a.fixed_open)
        SNAP_MS = tuple(float(v) for v in a.snap_ms.split(":")) if a.snap_ms else None
        res = run(a.level, a.cycles, a.out, a.budget, mg=a.mg, resume=a.resume, outlet=a.outlet, stop_ms=a.stop_ms)
        print(json.dumps({k: res[k] for k in ("level", "status", "steps", "t_end", "cfl_max", "s_per_step")}))
        return 0 if res["status"] == "done" else 1
    summarize(a.dirs, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
