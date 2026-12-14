"""Flow and temperature in one recipe on the 3D core in CUDA.

The case ``cube_natural_convection_3d.run``: the differentially heated cube of Wakashima & Saitoh (2004), below.
The lockstep of the coupled step on the device against the reference, on boxes of their own, is the check
:mod:`tests.checks.cube_natural_convection_lockstep`.
"""

from __future__ import annotations

import os
import socket
import time

import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import boundary as bd
from fluidcraft.ref import heat
from fluidcraft.ref.grid import Grid

GHOST = 2   # the temperature fills two ghost layers; 28 + 2 * 2 = 32


# --------------------------------------------------------------------------- the differentially heated cube
#
# Wakashima & Saitoh (2004)'s cube: [0, 1]^3, T = 1 at x = 0, T = 0 at x = 1, the other walls adiabatic, gravity along
# -z (axis 2), Pr = 0.71; lengths in H, velocities in the free-fall speed U = (g beta H dT)^(1/2), times in H / U, so
# that nu = (Pr / Ra)^(1/2), kappa = (Ra Pr)^(-1/2) and the Boussinesq force is a_z = T - 1/2 (g beta dT = 1).
# Quantities (the paper's Table 2): Nu_mean on the hot wall, Nu on the mid-plane x = 0.5, u1 max on the line
# x = y = 0.5 (along z) and its z, u3 max on the line y = z = 0.5 (along x) and its x; plus the largest local Nu on
# the hot wall.

PR = 0.71
H2_COURANT_U = 0.35   # the velocity bound of the step rule (the paper's largest velocity is 0.26)


def cube_grid(n: int) -> Grid:
    return Grid.bounded((n, n, n), 1.0 / n, periodic=(False,) * 3, ghost=(GHOST,) * 3)


def cube_parts(n: int, ra: float):
    grid = cube_grid(n)
    walls = tuple((bd.Side("wall"), bd.Side("wall")) for _ in range(3))
    tbc = ((heat.Side("dirichlet", 1.0), heat.Side("dirichlet", 0.0)),
           (heat.Side("flux", 0.0), heat.Side("flux", 0.0)), (heat.Side("flux", 0.0), heat.Side("flux", 0.0)))
    nu = (PR / ra) ** 0.5
    kappa = (ra * PR) ** -0.5
    th = heat.coefficients(grid, tbc, kf=kappa, cf=1.0)
    return grid, walls, tbc, th, nu, kappa


def cube_dt(grid: Grid, nu: float, coef: float = 0.6) -> float:
    """Fixed step: coef / (3 U / h + 6 nu / h^2), U = H2_COURANT_U (explicit momentum; the conduction is implicit)."""
    h = grid.h
    return coef / (3.0 * H2_COURANT_U / h + 6.0 * nu / h**2)


def _sample(grid: Grid, a, points, stagger: int | None):
    """Multilinear interpolation of a stored array at physical points (cell centres; stagger = d: d-faces)."""
    a = np.asarray(a)
    points = np.broadcast_arrays(*[np.asarray(p, dtype=np.float64) for p in points])
    index, weight = [], []
    for e in range(3):
        x = np.asarray(points[e], dtype=np.float64) / grid.h + grid.ghost[e] - (0.0 if stagger == e else 0.5)
        i0 = np.clip(np.floor(x).astype(np.int64), 0, grid.shape[e] - 2)
        index.append(i0)
        weight.append(np.clip(x - i0, 0.0, 1.0))
    out = np.zeros(np.shape(index[0]))
    for corner in np.ndindex(2, 2, 2):
        w = np.ones_like(out)
        idx = []
        for e, c in enumerate(corner):
            w = w * (weight[e] if c else 1.0 - weight[e])
            idx.append(index[e] + c)
        out = out + w * a[tuple(idx)]
    return out


def cube_initial(grid: Grid, walls, previous=None):
    """Quiescent with the conduction profile T = 1 - x, or the state of a coarser grid interpolated."""
    interior = np.asarray(grid.cell_mask())
    xc = grid.centres()
    if previous is None:
        t = np.where(interior, 1.0 - np.asarray(xc[0]) + 0.0 * np.asarray(xc[1]), 0.0)
        u = tuple(np.zeros(grid.shape) for _ in range(3))
    else:
        pg, pu, pt = previous
        t = np.where(interior, _sample(pg, pt, xc, None), 0.0)
        u = tuple(_sample(pg, pu[d], grid.faces(d), d) for d in range(3))
    u = bd.make_fill(grid, walls)(tuple(jnp.asarray(a) for a in u))
    return tuple(np.asarray(a) for a in u), t


def _peak(x, v):
    """Largest value of samples v(x) and its position from the parabola through the largest sample and its two
    neighbours."""
    k = int(np.argmax(v))
    if 0 < k < len(v) - 1:
        a, b, c = v[k - 1], v[k], v[k + 1]
        den = a - 2.0 * b + c
        s = 0.5 * (a - c) / den if den != 0.0 else 0.0
        return float(b - 0.25 * (a - c) * s), float(x[k] + s * (x[1] - x[0]))
    return float(v[k]), float(x[k])


def cube_measure(grid: Grid, u, t, kappa: float) -> dict:
    """The quantities of Wakashima & Saitoh's Table 2 on the stored state (t: cell temperatures, interior valid)."""
    g, n, h = grid.ghost[0], grid.cells[0], grid.h
    t = np.asarray(t)
    s = slice(g, g + n)
    t1, t2 = t[g, s, s], t[g + 1, s, s]
    tn = t[g + n - 1, s, s]
    nu_hot_local = 2.0 * (1.0 - t1) / h                    # the discrete flux of the ghost mirror (the scheme's)
    nu_hot_2 = (8.0 - 9.0 * t1 + t2) / (3.0 * h)           # second-order one-sided gradient at the wall
    nu_cold_local = 2.0 * tn / h
    m = g + n // 2                                         # the face plane x = 0.5
    ux = np.asarray(u[0])[m, s, s]
    tm = 0.5 * (t[m - 1, s, s] + t[m, s, s])
    nu_mid = (ux * tm) / kappa - (t[m, s, s] - t[m - 1, s, s]) / h
    # u1 on x = 0.5, y = 0.5 along z (faces of axis 0 at x = 0.5; y between the two middle cell rows)
    j0, j1 = g + n // 2 - 1, g + n // 2
    zc = (np.arange(n) + 0.5) * h
    line1 = 0.5 * (np.asarray(u[0])[m, j0, s] + np.asarray(u[0])[m, j1, s])
    u1max, z1 = _peak(zc, line1)
    # u3 on y = 0.5, z = 0.5 along x (faces of axis 2 at z = 0.5)
    line3 = 0.5 * (np.asarray(u[2])[s, j0, m] + np.asarray(u[2])[s, j1, m])
    u3max, x3 = _peak(zc, line3)
    return {"nu_hot": float(nu_hot_local.mean()), "nu_cold": float(nu_cold_local.mean()),
            "nu_mid": float(nu_mid.mean()), "nu_hot_2nd": float(nu_hot_2.mean()),
            "nu_hot_max": float(nu_hot_local.max()), "nu_hot_max_2nd": float(nu_hot_2.max()),
            "u1max": u1max, "z_u1max": z1, "u3max": u3max, "x_u3max": x3}


def cube_planes(grid: Grid, u, t) -> dict:
    """The mid-plane y = 0.5 (between the two middle rows): T, u1, u3 at the cell centres of (x, z)."""
    g, n = grid.ghost[0], grid.cells[0]
    s = slice(g, g + n)
    j0, j1 = g + n // 2 - 1, g + n // 2
    t = np.asarray(t)
    u0, u2 = np.asarray(u[0]), np.asarray(u[2])
    tp = 0.5 * (t[s, j0, s] + t[s, j1, s])
    a = 0.5 * (u0[:, j0, :] + u0[:, j1, :])
    b = 0.5 * (u2[:, j0, :] + u2[:, j1, :])
    u1c = 0.5 * (a[g:g + n, s] + a[g + 1:g + n + 1, s])
    u3c = 0.5 * (b[s, g:g + n] + b[s, g + 1:g + n + 1])
    return {"T": tp, "u1": u1c, "u3": u3c}


def run_cube(ra: float, n: int, previous=None, t_max: float = 400.0, t_min: float = 20.0, chunk_time: float = 5.0,
             rtol: float = 1e-5, budget_s: float = 3600.0, tol: float = 1e-9) -> dict:
    """The cube on the device to a steady state: chunks of ``chunk_time``; steady when every quantity changed by
    less than ``rtol`` (relative) over the last chunk and the hot and cold Nu agree to 10 rtol."""
    from fluidcraft.cuda import step3d as c3
    from fluidcraft.cuda import heat3d as h3d

    grid, walls, tbc, th, nu, kappa = cube_parts(n, ra)
    dt = cube_dt(grid, nu)
    core = c3.Flow3D(grid, nu, dt, walls, convection="quick", outflow="weighted", force="fields", tol=tol,
                     prepare=False, mg_dtype=np.float64)
    temp = h3d.Heat3D(grid, tbc, th, dt, flow=core, scheme="quick", buoyancy=((0.0, 0.0, -1.0), 1.0, 0.5), tol=tol)
    u, t = cube_initial(grid, walls, previous)
    core.set_state(u)
    temp.set_state(t)
    steps = max(1, int(round(chunk_time / dt)))
    history, last, steady = [], None, False
    tic = time.perf_counter()
    t_now = 0.0
    while t_now < t_max:
        core.advance(steps)
        t_now += steps * dt
        u, _ = core.state()
        tt = temp.state()
        q = cube_measure(grid, u, tt, kappa)
        q["t"] = t_now
        q["wall_s"] = time.perf_counter() - tic
        hh = core.history(1)
        q["iters"] = [int(hh["iters1"][0]), int(hh["iters2"][0])]
        q["heat_iters"] = [int(x) for x in temp.history()[-1][[0, 3]]]
        history.append(q)
        print("H2", ra, n, {k: (round(v, 7) if isinstance(v, float) else v) for k, v in q.items()}, flush=True)
        if not all(np.isfinite([q["nu_hot"], q["u1max"]])):
            break
        if last is not None and t_now >= t_min:
            keys = ("nu_hot", "nu_cold", "nu_mid", "u1max", "u3max", "nu_hot_max")
            change = max(abs(q[k] - last[k]) / max(abs(q[k]), 1e-300) for k in keys)
            q["change"] = change
            if change < rtol and abs(q["nu_hot"] - q["nu_cold"]) / q["nu_hot"] < 10 * rtol:
                steady = True
                break
        last = q
        if time.perf_counter() - tic > budget_s:
            break
    toc = time.perf_counter() - tic
    u, _ = core.state()
    tt = temp.state()
    total = int(round(t_now / dt))
    out = {"ra": ra, "n": n, "shape": list(grid.shape), "h": grid.h, "dt": dt, "nu": nu, "kappa": kappa,
           "steps": total, "t": t_now, "steady": steady, "wall_s": toc, "ms_per_step": 1e3 * toc / max(total, 1),
           "final": history[-1] if history else None, "history": history}
    return out, (grid, u, tt)


# The knobs of cube_natural_convection_3d.run (fluidcraft.harness.knobs), with the environment variables the case always read. A run is "Ra:n"
# (n cells per side); the catalogue has Ra 1e4, 1e5, 1e6 on 28, 60 and 124 cells per side (and 252).
KNOBS = {"run": [
    Knob("runs", "strs", default=("1e4:28", "1e4:60", "1e4:124"), quick=("1e4:28",), env="FLUIDCRAFT_CUBE_RUNS",
         role="resolution", recorded=("1e4:28", "1e4:60", "1e4:124", "1e5:28", "1e5:60", "1e5:124", "1e6:28", "1e6:60", "1e6:124"), recorded_range=(28, 252), judged_min=28,
         measure=lambda runs: [int(r.split(":")[1]) for r in runs],
         regime=lambda runs: {"Ra": [float(r.split(":")[0]) for r in runs]}, doc="Ra:n items, run in order"),
    Knob("tmax", "float", default=400.0, quick=40.0, env="FLUIDCRAFT_CUBE_TMAX", recorded=(400.0,), role="numerics",
         doc="largest time of a run (it stops earlier when steady)"),
    Knob("budget", "float", default=3600.0, env="FLUIDCRAFT_CUBE_BUDGET", role="run", doc="seconds per run"),
    Knob("dir", "str", default=".", env="FLUIDCRAFT_CUBE_DIR", role="io", doc="final states and mid-plane fields"),
    Knob("init", "strs", default=None, optional=True, env="FLUIDCRAFT_CUBE_INIT", role="numerics",
         doc="Ra:n:path start states from earlier runs"),
]}


def run_h2(quick: bool = False, spec: dict | None = None) -> dict:
    """``FLUIDCRAFT_CUBE_RUNS``: "Ra:n" items run in order (a run starts from the last finished grid of the same Ra);
    ``FLUIDCRAFT_CUBE_TMAX``, ``FLUIDCRAFT_CUBE_BUDGET`` (seconds per run), ``FLUIDCRAFT_CUBE_DIR`` (where the final states and the
    mid-plane fields go, npz), ``FLUIDCRAFT_CUBE_INIT`` ("Ra:n:path" items: start states from earlier jobs). ``spec``:
    values of ``KNOBS["run"]`` (``None``: the environment variables or the defaults, as before)."""
    if spec is None:
        items = os.environ.get("FLUIDCRAFT_CUBE_RUNS", "1e4:28" if quick else "1e4:28 1e4:60 1e4:124")
        items = [s for s in items.replace(",", " ").replace("+", " ").split() if s]
        t_max = float(os.environ.get("FLUIDCRAFT_CUBE_TMAX", "40" if quick else "400"))
        budget = float(os.environ.get("FLUIDCRAFT_CUBE_BUDGET", "3600"))
        out_dir = os.environ.get("FLUIDCRAFT_CUBE_DIR", ".")
        inits = [s for s in os.environ.get("FLUIDCRAFT_CUBE_INIT", "").replace(",", " ").replace("+", " ").split() if s]
    else:
        k = knobs.values(KNOBS["run"], spec, quick)
        items, t_max, budget, out_dir = list(k["runs"]), k["tmax"], k["budget"], k["dir"]
        inits = list(k["init"] or ())
    os.makedirs(out_dir, exist_ok=True)
    start = {}
    for spec in inits:
        ra_s, n_s, path = spec.split(":", 2)
        z = np.load(path)
        start[float(ra_s)] = (cube_grid(int(n_s)), tuple(z[f"u{d}"] for d in range(3)), z["T"])
    runs = []
    for spec in items:
        ra_s, n_s = spec.split(":")
        ra, n = float(ra_s), int(n_s)
        try:
            r, state = run_cube(ra, n, start.get(ra), t_max=t_max, budget_s=budget)
            grid, u, tt = state
            tag = f"h2_ra{ra_s}_n{n}"
            np.savez(os.path.join(out_dir, tag + "_state.npz"), u0=u[0], u1=u[1], u2=u[2], T=tt)
            np.savez(os.path.join(out_dir, tag + "_plane.npz"), **cube_planes(grid, u, tt))
            start[ra] = state
        except Exception as ex:
            import traceback
            r = {"ra": ra, "n": n, "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()}
        runs.append(r)
        print("H2 done", {k: r.get(k) for k in ("ra", "n", "steps", "t", "steady", "ms_per_step", "error")},
              {k: v for k, v in (r.get("final") or {}).items()}, flush=True)
    return {"case": "H2", "host": socket.gethostname(), "pr": PR, "runs": runs,
            "passed": all(r.get("steady", False) for r in runs)}


CASES = {"run": run_h2}

