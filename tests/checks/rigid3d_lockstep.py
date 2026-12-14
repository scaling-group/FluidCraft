"""V3D: moving rigid bodies on the bounded flow of the 3D step in CUDA (valve case).

Cases (``python -m tests.checks.rigid3d_lockstep <case> --out <file>``):

* ``V1``: the device step (:class:`fluidcraft.cuda.rigid3d.Rigid3D`) against the reference's bounded coupled step
  (:func:`fluidcraft.ref.free_body.make_coupled_step` with ``bc``, one free rigid sphere, six degrees of freedom),
  step by step: per step the largest velocity difference over the reference's largest velocity, the potential
  on the live cells with both means removed, the body's centre, velocity and fluid force, and the CG iterations
  of the fourteen solves; the device run repeated bit for bit, and the host-driven step against the graph.

Variables: ``FLUIDCRAFT_V1_STEPS`` (default 10), ``FLUIDCRAFT_V1_CASES`` (default every case of ``V1_CASES``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import boundary as bd
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells
from fluidcraft.cases.common import convection_scheme as _conv

FP64_TOL = 1e-12
NU = 0.01
DT = 0.005


def _env_list(name, default):
    v = os.environ.get(name)
    return default if not v else [s for s in v.replace(",", " ").split() if s]


def state_hash(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    return h.hexdigest()


def _inflow(p):
    return (1.0 + 0.2 * np.sin(2.0 * p[1]) * np.cos(p[2]), 0.05 * np.cos(p[2]) + 0.0 * p[0], 0.03 * np.sin(p[1]))


def factor_scalar(t):
    return 1.0 + 0.5 * jnp.sin(2.0 * np.pi * t)


# name: (interior cells, bc, radius, centre, density ratio, gravity (lab frame), initial noise, convection, factor)
V1_CASES = {
    # a heavy sphere falling in a closed box (the settling setting of V2), random initial flow
    "box_heavy": ((30, 30, 30), lambda: ((bd.Side("wall"), bd.Side("wall")),) * 3, 0.2,
                  (0.55, 0.5, 0.48), 1.5, (-1.0, 0.0, 0.0), 0.02, "central", None),
    # a light sphere (s = 0.05: the added mass is ten times the body's) rising in the box
    "box_light": ((30, 30, 30), lambda: ((bd.Side("wall"), bd.Side("wall")),) * 3, 0.2,
                  (0.45, 0.52, 0.5), 0.05, (-1.0, 0.0, 0.0), 0.02, "central", None),
    # a free sphere in a channel: inflow along 0, convective outflow, walls along 1, slip along 2
    "channel": ((62, 30, 30), lambda: ((bd.Side("inflow", _inflow), bd.Side("outflow", speed=1.0)),
                                       (bd.Side("wall"), bd.Side("wall")), (bd.Side("slip"), bd.Side("slip"))),
                0.18, (0.7, 0.45, 0.52), 1.2, (0.0, 0.0, 0.0), 0.02, "quick", None),
    # the same with a time-dependent inflow (scalar factor)
    "channel_factor": ((62, 30, 30), lambda: ((bd.Side("inflow", _inflow), bd.Side("outflow", speed=1.0)),
                                              (bd.Side("wall"), bd.Side("wall")), (bd.Side("slip"), bd.Side("slip"))),
                       0.18, (0.7, 0.45, 0.52), 1.2, (0.0, -0.5, 0.0), 0.02, "quick", "scalar"),
}

H = 1.0 / 30.0


def case_setup(name: str):
    cells, bcf, radius, xc, s, grav, noise, conv, factor = V1_CASES[name]
    grid = Grid.bounded(cells, H, ghost=(1, 1, 1))
    bc = bcf()
    vol = 4.0 / 3.0 * np.pi * radius ** 3
    force = tuple((s - 1.0) * vol * g for g in grav) + (0.0, 0.0, 0.0)
    g = factor_scalar if factor == "scalar" else None
    rng = np.random.default_rng(7)
    inflow = any(sd is not None and sd[0].kind == "inflow" for sd in bc)
    u = [(np.ones(grid.shape) if (inflow and d == 0) else np.zeros(grid.shape)) for d in range(3)]
    for d in range(3):
        u[d] = u[d] + noise * rng.standard_normal(grid.shape)
    u0 = bd.make_fill(grid, bc)(tuple(jnp.asarray(a) for a in u), None if g is None else g(0.0))
    return grid, bc, radius, xc, s, force, g, conv, u0


def reference_run(name: str, steps: int):
    from fluidcraft.cuda.rigid3d import sphere_sdf
    from fluidcraft.ref.free_body import RigidBody, initial_extra, make_coupled_step

    grid, bc, radius, xc, s, force, g, conv, u0 = case_setup(name)
    body = RigidBody(sdf=sphere_sdf(radius), density_ratio=s, force=force)
    step = jax.jit(make_coupled_step(grid, NU, DT, body, None, eps_cells=1.0, tol=1e-10, bc=bc, convection=conv,
                                     inflow_factor=g))
    state = (u0, jnp.zeros(grid.shape), tuple(jnp.asarray(v) for v in xc), jnp.zeros(6), jnp.zeros(6),
             initial_extra(grid, 6, solved=6))
    rows = []
    for _ in range(steps):
        state = step(state)
        u, phi, xcn, q, _, ext = state
        rows.append({"u": tuple(np.asarray(a) for a in u), "phi": np.asarray(phi),
                     "xc": np.asarray([float(v) for v in xcn]), "q": np.asarray(q), "force": np.asarray(ext["force"]),
                     "iters": np.asarray(ext["cg"]).astype(int)})
    return rows


def _rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) / max(float(np.max(np.abs(np.asarray(b)))), 1e-300)


def device_run(name: str, steps: int, host: bool = False):
    from fluidcraft.cuda.rigid3d import Rigid3D

    grid, bc, radius, xc, s, force, g, conv, u0 = case_setup(name)
    dev = Rigid3D(grid, NU, DT, bc, radius=radius, xc=xc, density_ratio=s, force=force, convection=conv,
                  inflow_factor=g, factor_steps=steps if g else 0, host=host, mg_dtype=np.float64)
    return dev, u0, xc


def lockstep(name: str, steps: int) -> dict:
    grid = case_setup(name)[0]
    t0 = time.perf_counter()
    ref = reference_run(name, steps)
    t_ref = time.perf_counter() - t0
    dev, u0, xc = device_run(name, steps)
    dev.set_state(tuple(np.asarray(a) for a in u0), xc=xc)
    rows = []
    t0 = time.perf_counter()
    for n in range(steps):
        dev.advance(1)
        u, phi = dev.state()
        b = dev.body()
        r = ref[n]
        # the potential is that of stage 2, at the predicted centre xc_n + dt q_n
        prev_xc = np.asarray(xc, dtype=np.float64) if n == 0 else ref[n - 1]["xc"]
        prev_q = np.zeros(6) if n == 0 else ref[n - 1]["q"]
        mu = bd.poisson_weights(_immersion_at(grid, name, tuple(prev_xc + DT * prev_q[:3])), grid)
        live = ~np.asarray(dead_cells(mu))
        a = phi[live] - phi[live].mean()
        c = r["phi"][live] - r["phi"][live].mean()
        # diagnostics (reported only): the face-weight sum of the cell with the largest potential difference, and
        # the difference over the cells whose largest face weight is at least 1e-6 (not weakly linked)
        m = [np.asarray(x) for x in mu]
        wsum = sum(x + np.roll(x, -1, axis=d) for d, x in enumerate(m))[live]
        wmax = np.maximum.reduce([np.maximum(x, np.roll(x, -1, axis=d)) for d, x in enumerate(m)])[live]
        worst = int(np.argmax(np.abs(a - c)))
        strong = wmax >= 1e-6
        a_s, c_s = a[strong] - a[strong].mean(), c[strong] - c[strong].mean()
        hist = dev.history(1)
        its = hist["iters"][0]
        rows.append({"step": n + 1,
                     "u_rel": max(float(np.max(np.abs(x - y))) for x, y in zip(u, r["u"]))
                     / max(float(np.max(np.abs(y))) for y in r["u"]),
                     "phi_rel": _rel(a, c), "phi_worst_wsum": float(wsum[worst]),
                     "phi_worst_value": float(c[worst]), "phi_rel_linked": _rel(a_s, c_s), "xc_rel": _rel(b["xc"], r["xc"]), "q_rel": _rel(b["q"], r["q"]),
                     "force_rel": _rel(b["force"], r["force"]),
                     "iters": its.tolist(), "ref_iters": r["iters"].tolist(),
                     "q": b["q"].tolist(), "xc": b["xc"].tolist(), "clearance_cells": dev.clear()})
    t_dev = time.perf_counter() - t0
    u_end, phi_end = dev.state()
    first = state_hash(*u_end, phi_end, dev.body()["q"])
    dev.set_state(tuple(np.asarray(a) for a in u0), xc=xc)
    dev.advance(steps)
    again = state_hash(*dev.state(), dev.body()["q"])
    host, u0h, _ = device_run(name, steps, host=True)
    host.set_state(tuple(np.asarray(a) for a in u0h), xc=xc)
    host.advance(steps)
    hashed = state_hash(*host.state(), host.body()["q"])
    keys = ("u_rel", "phi_rel", "xc_rel", "q_rel", "force_rel")
    out = {"case": name, "steps": steps, "rows": rows, **{k + "_max": max(r[k] for r in rows) for k in keys},
           "iterations_equal": all(r["iters"] == r["ref_iters"] for r in rows),
           "repeat_bitwise": first == again, "host_bitwise": first == hashed, "hash": first,
           "clearance_min_cells": min(r["clearance_cells"] for r in rows), "ref_s": t_ref, "dev_s": t_dev,
           "recipe_lines": len(dev.recipe())}
    out["passed"] = bool(all(out[k + "_max"] <= FP64_TOL for k in keys) and out["iterations_equal"]
                         and out["repeat_bitwise"] and out["host_bitwise"] and out["clearance_min_cells"] > 0.0)
    return out


def _immersion_at(grid, name, xc):
    from fluidcraft.cuda.rigid3d import sphere_immersion

    return sphere_immersion(grid, V1_CASES[name][2], xc)


def run_v1(quick: bool = False) -> dict:
    steps = int(os.environ.get("FLUIDCRAFT_V1_STEPS", "3" if quick else "10"))
    names = _env_list("FLUIDCRAFT_V1_CASES", list(V1_CASES))
    results = [lockstep(n, steps) for n in names]
    return {"cases": results, "passed": all(r["passed"] for r in results)}


# --------------------------------------------------------------------------- V3: hinged leaflets

LEAF_L, LEAF_T, LEAF_W = 0.25, 0.06, 0.3   # length, thickness, half span


def leaflets(case: str):
    """Two boxes hinged about axes along 2 in a channel (inflow along 0): the upper one hangs down from (0.7, 0.85),
    the lower one stands up from (0.7, 0.15); positive angles turn about +e_2. ``case``: "free" (stops far away),
    "stop" (the upper leaflet's upper stop at 0.004 rad, reached within the run)."""
    from fluidcraft.cuda.rigid3d import hinged_box

    up_hi = 0.004 if case == "stop" else 1.0
    e_down = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    e_up = ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    hs = (0.5 * LEAF_L, 0.5 * LEAF_T, LEAF_W)
    return [hinged_box(hs, (0.0, -0.5 * LEAF_L, 0.0), (0.7, 0.85, 0.5), (0.0, 0.0, 1.0), 1.0, e_down,
                       lower=-0.1, upper=up_hi),
            hinged_box(hs, (0.0, 0.5 * LEAF_L, 0.0), (0.7, 0.15, 0.5), (0.0, 0.0, 1.0), 1.3, e_up,
                       lower=-1.0, upper=0.1)]


def leaflet_setup(case: str = "free"):
    grid = Grid.bounded((62, 30, 30), H, ghost=(1, 1, 1))
    bc = ((bd.Side("inflow", _inflow), bd.Side("outflow", speed=1.0)),
          (bd.Side("wall"), bd.Side("wall")), (bd.Side("slip"), bd.Side("slip")))
    rng = np.random.default_rng(11)
    u = [np.ones(grid.shape) if d == 0 else np.zeros(grid.shape) for d in range(3)]
    for d in range(3):
        u[d] = u[d] + 0.02 * rng.standard_normal(grid.shape)
    u0 = bd.make_fill(grid, bc)(tuple(jnp.asarray(a) for a in u))
    return grid, bc, u0


def lockstep_leaflets(case: str, steps: int) -> dict:
    from fluidcraft.cuda.rigid3d import Rigid3D, body_sdf, immersion_of
    from fluidcraft.ref.hinged import Hinge, initial_state, make_hinged_step

    from fluidcraft.ref.free_body import Walls
    from fluidcraft.ref.hinged import root_sdf

    if case.startswith("valve"):
        grid, bc, u0, specs, th0 = valve_setup(case)
        leaves = specs[1:]
        walled = True
        walls = Walls(*root_sdf(specs[0]["axis"], specs[0]["par"]))
    else:
        leaves = leaflets(case)
        walled = False
        specs = leaves
        grid, bc, u0 = leaflet_setup(case)
        walls = None
        th0 = [0.0, 0.0]
    off = 1 if walled else 0
    hinges = [Hinge(body_sdf(s), tuple(s["hinge"]), tuple(s["axis"]), s["density_ratio"],
                    lower=s["lower"] if s["lower"] > -1e299 else None, upper=s["upper"] if s["upper"] < 1e299 else None)
              for s in leaves]
    step = jax.jit(make_hinged_step(grid, NU, DT, hinges, walls, bc, convection="quick", outflow="weighted",
                                    prescribed="kept"))
    t0 = time.perf_counter()
    st = initial_state(grid, th0, u0)
    ref = []
    for _ in range(steps):
        st = step(st)
        ref.append({"u": tuple(np.asarray(a) for a in st[0]), "phi": np.asarray(st[1]), "theta": np.asarray(st[2]),
                    "q": np.asarray(st[3]), "torque": np.asarray(st[4]["torque"]),
                    "side": np.asarray(st[4]["stop_side"]).tolist(), "iters": np.asarray(st[4]["cg"]).astype(int)})
    t_ref = time.perf_counter() - t0

    def device(host=False):
        dev = Rigid3D(grid, NU, DT, bc, bodies=specs, convection="quick", host=host, check_clear=not walled, mg_dtype=np.float64)
        dev.set_state(tuple(np.asarray(a) for a in u0), theta=[0.0] * off + list(th0))
        return dev

    dev = device()
    rows = []
    for n in range(steps):
        dev.advance(1)
        u, phi = dev.state()
        b = dev.body()
        r = ref[n]
        prev = np.asarray(th0) if n == 0 else ref[n - 1]["theta"]
        prevq = np.zeros(2) if n == 0 else ref[n - 1]["q"]
        th1 = [min(max(prev[i] + DT * prevq[i], leaves[i]["lower"]), leaves[i]["upper"]) for i in range(2)]
        mu = bd.poisson_weights(immersion_of(grid, specs, [None] * off + th1), grid)
        live = ~np.asarray(dead_cells(mu))
        a = phi[live] - phi[live].mean()
        c = r["phi"][live] - r["phi"][live].mean()
        m = [np.asarray(x) for x in mu]
        wmax = np.maximum.reduce([np.maximum(x, np.roll(x, -1, axis=d)) for d, x in enumerate(m)])[live]
        strong = wmax >= 1e-6
        a_s, c_s = a[strong] - a[strong].mean(), c[strong] - c[strong].mean()
        its = dev.history(1)["iters"][0]
        rows.append({"step": n + 1,
                     "u_rel": max(float(np.max(np.abs(x - y))) for x, y in zip(u, r["u"]))
                     / max(float(np.max(np.abs(y))) for y in r["u"]),
                     "phi_rel": _rel(a, c), "phi_rel_linked": _rel(a_s, c_s),
                     "theta_rel": (_rel(b["theta"][off:], r["theta"]) if np.any(r["theta"] != np.asarray(th0))
                                   else float(np.max(np.abs(b["theta"][off:] - r["theta"])))),
                     "q_rel": _rel(b["q"], r["q"]), "torque_rel": _rel(b["force"], r["torque"]),
                     "side": b["side"].tolist(), "ref_side": r["side"], "theta": b["theta"][off:].tolist(),
                     "q": b["q"].tolist(), "iters": its.tolist(), "ref_iters": r["iters"].tolist(),
                     "clearance_cells": float("inf") if walled else dev.clear()})
    u_end, phi_end = dev.state()
    first = state_hash(*u_end, phi_end, dev.body()["q"])
    dev.set_state(tuple(np.asarray(a) for a in u0), theta=[0.0] * off + list(th0))
    dev.advance(steps)
    again = state_hash(*dev.state(), dev.body()["q"])
    host = device(True)
    host.advance(steps)
    hashed = state_hash(*host.state(), host.body()["q"])
    keys = ("u_rel", "theta_rel", "q_rel", "torque_rel")
    out = {"case": case, "steps": steps, "rows": rows, **{k + "_max": max(r[k] for r in rows) for k in keys},
           "phi_rel_max": max(r["phi_rel"] for r in rows), "phi_rel_linked_max": max(r["phi_rel_linked"] for r in rows),
           "iterations_equal": all(r["iters"] == r["ref_iters"] for r in rows),
           "sides_equal": all(r["side"] == r["ref_side"] for r in rows),
           "stop_reached": any(any(sd != 0 for sd in r["ref_side"]) for r in rows),
           "repeat_bitwise": first == again, "host_bitwise": first == hashed, "hash": first,
           "clearance_min_cells": min(r["clearance_cells"] for r in rows), "ref_s": t_ref}
    out["passed"] = bool(all(out[k + "_max"] <= FP64_TOL for k in keys) and out["phi_rel_linked_max"] <= 1e-8
                         and out["iterations_equal"] and out["sides_equal"] and out["repeat_bitwise"]
                         and out["host_bitwise"] and out["clearance_min_cells"] > 0.0
                         and (case not in ("stop", "valve_stop", "valve_stop_bf") or out["stop_reached"]))
    return out


def valve_setup(case: str):
    """The valve of fluidcraft.cases.bodies.bileaflet_valve_3d (aortic root with housing and sinuses, two curved leaflets) on a small grid
    (64 x 32 x 32 stored cells, h = 2/30), quick, the tanh inflow plus noise. "valve": both leaflets at 0.6 rad,
    forward flow; "valve_stop": both at the closed stop (68 degrees) with the inflow reversed (factor -0.5), so that
    they stay pressed on it; "valve_stop_bf": the same with the backflow option of the outlet (flow enters there)."""
    from fluidcraft.cases.bodies import bileaflet_valve_3d

    grid = Grid.bounded((62, 30, 30), 2.0 / 30.0, ghost=(1, 1, 1))
    specs = bileaflet_valve_3d.specs(grid)
    if case == "valve":
        th0 = [0.6, 0.6]
        scale = 1.0
    else:
        th0 = [math.radians(bileaflet_valve_3d.ALPHA_STOP)] * 2
        scale = -0.5
    prof = bileaflet_valve_3d.profile(grid)

    def inflow(p):
        a, b, c = prof(p)
        return (scale * a, b, c)

    bc = ((bd.Side("inflow", inflow), bd.Side("outflow", speed=0.63, backflow=case == "valve_stop_bf")),
          (bd.Side("wall"), bd.Side("wall")), (bd.Side("wall"), bd.Side("wall")))
    rng = np.random.default_rng(13)
    u = [scale * np.ones(grid.shape) if d == 0 else np.zeros(grid.shape) for d in range(3)]
    for d in range(3):
        u[d] = u[d] + 0.02 * rng.standard_normal(grid.shape)
    u0 = bd.make_fill(grid, bc)(tuple(jnp.asarray(a) for a in u))
    return grid, bc, u0, specs, th0


def run_v3(quick: bool = False) -> dict:
    steps = int(os.environ.get("FLUIDCRAFT_V3_STEPS", "4" if quick else "12"))
    results = [lockstep_leaflets(c, steps) for c in _env_list("FLUIDCRAFT_V3_CASES", ["free", "stop"])]
    return {"cases": results, "passed": all(r["passed"] for r in results)}


CASES = {"V1": run_v1, "V3": run_v3}


@_conv.entry
def main(argv=None) -> int:
    import argparse

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.rigid3d_lockstep")
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = _conv.stamp(CASES[args.case](quick=args.quick))
    text = json.dumps(report, indent=1, default=float)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if report.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
