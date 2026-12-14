"""The bounded 3D boxes of the operator gate: the 3D core in CUDA against the reference step on them (the momentum right-hand side and a short lockstep), used by :mod:`.measure`."""

from __future__ import annotations

import time
import jax.numpy as jnp
import numpy as np
from fluidcraft.ref import boundary as bd
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells
from fluidcraft.cases.common.box_flow_3d import _at_rest, _sphere, no_body, state_hash


NU = 0.01


DT = 0.01


FP64_TOL = 1e-12


def _inflow(p):
    """A smooth inflow along axis 0 with a small cross flow (values at the side's face positions)."""
    return (1.0 + 0.2 * np.sin(2.0 * p[1]) * np.cos(p[2]), 0.05 * np.cos(p[2]) + 0.0 * p[0], 0.03 * np.sin(p[1]))


def _lid(p):
    return (0.5 + 0.0 * p[0], 0.0 * p[0], 0.2 + 0.0 * p[0])


def _prof_a(p):
    return (1.0 + 0.0 * p[0], 0.0 * p[0], 0.0 * p[0])


def _prof_b(p):
    return (np.sin(p[1]) * np.sin(p[2]), 0.1 + 0.0 * p[0], 0.0 * p[0])


BOXES = {
    # inflow / outflow along 0, walls (one moving) along 1, slip along 2
    "channel": ((32, 32, 32), (1, 1, 1), lambda: (
        (bd.Side("inflow", _inflow), bd.Side("outflow", speed=1.0)),
        (bd.Side("wall"), bd.Side("wall", _lid)),
        (bd.Side("slip"), bd.Side("slip")))),
    # periodic along 0 (a channel), two ghost layers in the bounded directions, an outflow at a low side
    "periodic0": ((32, 32, 32), (0, 2, 2), lambda: (
        None,
        (bd.Side("wall"), bd.Side("inflow", _inflow)),
        (bd.Side("outflow", speed=0.7), bd.Side("wall", _lid)))),
    # two outflow sides
    "two_outflows": ((32, 32, 32), (1, 1, 1), lambda: (
        (bd.Side("inflow", _inflow), bd.Side("outflow", speed=1.0)),
        (bd.Side("slip"), bd.Side("outflow", speed=0.5)),
        (bd.Side("wall"), bd.Side("wall")))),
    # a closed box with a moving lid (D3-1 g)
    "cavity": ((32, 32, 32), (1, 1, 1), lambda: (
        (bd.Side("wall"), bd.Side("wall")),
        (bd.Side("wall"), bd.Side("wall", _lid)),
        (bd.Side("wall"), bd.Side("wall")))),
}


def box_grid(name: str) -> Grid:
    shape, ghost, _ = BOXES[name]
    periodic = tuple(g == 0 for g in ghost)
    cells = tuple(n - 2 * g for n, g in zip(shape, ghost))
    return Grid.bounded(cells, 1.0 / 30.0, periodic=periodic, ghost=ghost)


def box_bc(name: str, profiles: bool = False):
    bc = list(BOXES[name][2]())
    if profiles:
        sides = list(bc[0])
        sides[0] = bd.Side("inflow", (_prof_a, _prof_b))
        bc[0] = tuple(sides)
    return tuple(bc)


def factor_scalar(t):
    return 1.0 + 0.5 * np.sin(2.0 * np.pi * t)


def factor_profiles(t):
    return np.array([1.0 + 0.5 * np.sin(2.0 * np.pi * t), 0.3 * np.cos(np.pi * t)])


FACTORS = {None: None, "scalar": factor_scalar, "profiles": factor_profiles}


def _cylinder2(cx, cy, r):
    """A cylinder along axis 2 (through the whole box in that direction)."""
    def sdf(points):
        dx, dy = np.asarray(points[0]) - cx, np.asarray(points[1]) - cy
        q = np.hypot(dx, dy)
        qs = np.where(q > 0.0, q, 1.0)
        return q - r, (dx / qs, dy / qs, np.zeros_like(q))
    return sdf


BODIES = {
    "sphere": _sphere(0.5, 0.5, 0.5, 0.15),           # in the middle of the box
    "cylinder": _cylinder2(0.4, 0.3, 0.12),           # through both sides along axis 2 (the band reaches them)
    "outlet": _sphere(0.97, 0.5, 0.5, 0.12),          # across the outflow side (live outflow faces only)
    "inlet": _sphere(0.02, 0.45, 0.5, 0.1),           # across the inflow side (mixing changes prescribed faces)
}


def body_immersion(grid, body: str):
    from fluidcraft.ref.bdim import measure

    return measure(grid, BODIES[body], _at_rest, 1.0)


def random_field(grid, seed=0):
    rng = np.random.default_rng(seed)
    return tuple(rng.standard_normal(grid.shape) for _ in range(3))


def _jnp(u):
    return tuple(jnp.asarray(a) for a in u)


def _live(grid):
    return ~np.asarray(dead_cells(_jnp(grid.face_weights())))


def check_rhs(box: str, convection: str) -> dict:
    from fluidcraft.cuda import step3d as c3

    grid, bc = box_grid(box), box_bc(box)
    core = c3.Flow3D(grid, NU, DT, bc, convection=convection, mg_dtype=np.float64)
    fill, _, rhs = bd._momentum_parts(grid, NU, bc, convection, None)
    u = fill(_jnp(random_field(grid, 2)))
    ref = rhs(u, None)
    dev = core.rhs(tuple(np.asarray(a) for a in u))
    scale = max(float(np.max(np.abs(np.asarray(r)))) for r in ref)
    rel = max(float(np.max(np.abs(dev[d] - np.asarray(ref[d])))) for d in range(3)) / scale
    return {"box": box, "convection": convection, "rel": rel, "passed": bool(rel <= 1e-13)}


def initial_state(grid, bc, factor=None):
    """The inflow value along axis 0 inside plus a small random perturbation, filled (factor at t = 0)."""
    rng = np.random.default_rng(5)
    u = [np.ones(grid.shape), np.zeros(grid.shape), np.zeros(grid.shape)]
    for d in range(3):
        u[d] = u[d] + 0.05 * rng.standard_normal(grid.shape)
    return bd.make_fill(grid, bc)(_jnp(u), None if factor is None else factor(0.0))


def reference_run(grid, bc, steps, convection, factor, u0, outflow="all", imm=None):
    step = bd.make_bounded_immersed_step(grid, NU, DT, bc, convection=convection, tol=1e-10,
                                         inflow_factor=factor, outflow=outflow, prescribed="kept")
    imm = no_body(grid.shape, grid.h) if imm is None else imm
    u, phi = u0, jnp.zeros(grid.shape)
    rows = []
    for n in range(steps):
        u, phi, st = step(u, phi, imm) if factor is None else step(u, phi, imm, t=n * DT)
        rows.append((tuple(np.asarray(a) for a in u), np.asarray(phi), [int(k) for k in np.asarray(st["iterations"])]))
    return rows


def lockstep(box: str, convection: str, factor=None, steps: int = 10, outflow: str = "all",
             host: bool = False, body: str | None = None) -> dict:
    """Device against reference, step by step (fp64 V-cycles).
    ``body``: a fixed body of BODIES in the box (C3)."""
    from fluidcraft.cuda import step3d as c3

    grid, bc = box_grid(box), box_bc(box, profiles=factor == "profiles")
    g = FACTORS[factor]
    imm = None if body is None else body_immersion(grid, body)
    u0 = initial_state(grid, bc, g)
    t0 = time.perf_counter()
    ref = reference_run(grid, bc, steps, convection, g, u0, outflow, imm)
    t_ref = time.perf_counter() - t0
    core = c3.Flow3D(grid, NU, DT, bc, convection=convection, inflow_factor=g, factor_steps=steps if g else 0,
                     outflow=outflow, host=host, imm=imm, mg_dtype=np.float64)
    core.set_state(tuple(np.asarray(a) for a in u0))
    live = _live(grid) if imm is None else ~np.asarray(dead_cells(bd.poisson_weights(imm, grid)))
    rows = []
    for n in range(steps):
        core.advance(1)
        u, phi = core.state()
        ru, rphi, rits = ref[n]
        scale = max(float(np.max(np.abs(a))) for a in ru)
        du = max(float(np.max(np.abs(a - b))) for a, b in zip(u, ru)) / scale
        a = phi[live] - phi[live].mean()
        b = rphi[live] - rphi[live].mean()
        dphi = float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)
        hist = core.history(1)
        its = [int(hist["iters1"][0]), int(hist["iters2"][0])]
        rows.append({"step": n + 1, "u_rel": du, "phi_rel": dphi, "iters": its, "ref_iters": rits,
                     "relres": [float(hist["relres1"][0]), float(hist["relres2"][0])]})
    u_end, phi_end = core.state()
    first = state_hash(u_end, phi_end)
    hist1 = core.history(steps)
    core.set_state(tuple(np.asarray(a) for a in u0))
    core.advance(steps)
    hist2 = core.history(steps)
    again = state_hash(*core.state())
    repeat = first == again and all(np.asarray(hist1[k]).tobytes() == np.asarray(hist2[k]).tobytes() for k in hist1)
    out = {"box": box, "convection": convection, "factor": factor, "outflow": outflow, "host": host, "body": body,
           "steps": steps, "rows": rows, "u_rel_max": max(r["u_rel"] for r in rows),
           "phi_rel_max": max(r["phi_rel"] for r in rows),
           "iterations_equal": all(r["iters"] == r["ref_iters"] for r in rows),
           "repeat_bitwise": bool(repeat), "hash": first, "ref_s": t_ref}
    out["passed"] = bool(out["u_rel_max"] <= FP64_TOL and out["phi_rel_max"] <= FP64_TOL
                         and out["iterations_equal"] and repeat)
    return out
