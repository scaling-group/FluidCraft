"""Lockstep of the coupled flow and temperature step on the 3D core (CUDA) against the reference, on small boxes.

The boxes use the ghost layers (``GHOST``) of :mod:`fluidcraft.cases.heat.cube_natural_convection_3d`.

* :func:`lockstep_coupled` and :func:`lockstep_frozen`: the coupled step on the device
  (:class:`fluidcraft.cuda.step3d.Flow3D` with the temperature module of
  :class:`fluidcraft.cuda.heat3d.Heat3D` in its recipe) against the reference's coupled step
  :func:`fluidcraft.ref.buoyancy.make_step` (the bounded flow step of :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`
  with ``outflow="weighted"``, ``prescribed="kept"``, and :func:`fluidcraft.ref.heat.make_stages` with convection), step
  by step: per step the largest velocity difference over the reference's largest velocity, the potential on the
  live cells with both means removed, the temperature on the interior cells over the reference's largest
  interior temperature, and the CG iterations of the two flow solves and the two temperature solves; then the
  run repeated and compared bit for bit. Variants: a differentially heated cavity; a channel with an isothermal
  sphere, a heated wall, a temperature inflow and outflow; a channel periodic along the gravity; the same channel
  without buoyancy (a passive temperature), whose flow must equal the uncoupled device flow bit for bit; the
  temperature-only step with a frozen velocity and with two stage velocities; the explicit operator alone.
* the same checks with conjugate coefficients (:func:`fluidcraft.ref.conjugate_heat.coefficients`, one temperature
  through fluid and a conducting solid that the flow sees as an immersed body): a channel over a solid slab
  heated from below that runs through the inflow and the outflow side (conductivity ratios 10 and 400, the
  outflow correction "weighted", the prescribed faces kept), with and without buoyancy; a solid sphere in the
  heated cavity (ratio 50).

``python -m tests.checks.cube_natural_convection_lockstep --box cavity [--frozen] [--out <file>]`` (needs the CUDA
extension ``_fluidcraft_step3d``); the tests call :func:`lockstep_coupled` and :func:`lockstep_frozen`.
"""

from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from fluidcraft.cases.common.box_flow_3d import _sphere, no_body, state_hash  # noqa: E402
from fluidcraft.cases.heat.cube_natural_convection_3d import GHOST  # noqa: E402
from fluidcraft.ref import boundary as bd  # noqa: E402
from fluidcraft.ref import buoyancy as by  # noqa: E402
from fluidcraft.ref import heat  # noqa: E402
from fluidcraft.ref.grid import Grid  # noqa: E402
from fluidcraft.ref.poisson import dead_cells  # noqa: E402

NU = 0.01
DT = 0.01
KAPPA = 0.02
FP64_TOL = 1e-12


# --------------------------------------------------------------------------- the boxes

def _inflow(p):
    return (1.0 + 0.2 * np.sin(2.0 * np.pi * p[1]) * np.cos(np.pi * p[2]), 0.05 * np.cos(np.pi * p[2]) + 0.0 * p[0],
            0.03 * np.sin(np.pi * p[1]))


def _inlet_temperature(p):
    return 0.2 * np.sin(np.pi * p[1]) + 0.0 * p[0]


def _wall_temperature(p):
    return 1.0 + 0.3 * np.cos(np.pi * p[2]) + 0.0 * p[0]


# name: (cells, periodic, flow sides, temperature sides, gravity, body)
BOXES = {
    # hot wall x = 0, cold wall x = 1, adiabatic elsewhere; gravity along -axis 1
    "cavity": ((28, 28, 28), (False, False, False),
               lambda: ((bd.Side("wall"), bd.Side("wall")), (bd.Side("wall"), bd.Side("wall")),
                        (bd.Side("wall"), bd.Side("wall"))),
               lambda: ((heat.Side("dirichlet", 1.0), heat.Side("dirichlet", 0.0)),
                        (heat.Side("flux", 0.0), heat.Side("flux", 0.0)),
                        (heat.Side("flux", 0.0), heat.Side("flux", 0.0))),
               (0.0, -1.0, 0.0), None),
    # inflow / outflow along 0, a heated wall (lower) and an adiabatic wall along 1, slip along 2; an isothermal sphere
    "channel": ((28, 28, 28), (False, False, False),
                lambda: ((bd.Side("inflow", _inflow), bd.Side("outflow", speed=1.0)),
                         (bd.Side("wall"), bd.Side("wall")), (bd.Side("slip"), bd.Side("slip"))),
                lambda: ((heat.Side("dirichlet", _inlet_temperature), heat.Side("outflow")),
                         (heat.Side("dirichlet", _wall_temperature), heat.Side("flux", 0.0)),
                         (heat.Side("flux", 0.0), heat.Side("flux", 0.0))),
                (0.0, -1.0, 0.0), "sphere"),
    # periodic along 0 (and gravity along 0), walls at given temperatures along 1, an inflow and an outflow along 2
    "periodic0": ((32, 28, 28), (True, False, False),
                  lambda: (None, (bd.Side("wall"), bd.Side("wall")),
                           (bd.Side("inflow", lambda p: (0.0 * p[0], 0.0 * p[0], 0.5 + 0.2 * np.sin(np.pi * p[1]))),
                            bd.Side("outflow", speed=0.5))),
                  lambda: (None, (heat.Side("dirichlet", 1.0), heat.Side("dirichlet", -0.5)),
                           (heat.Side("dirichlet", 0.0), heat.Side("outflow"))),
                  (-0.7, 0.0, 0.0), None),
}


def _slab_sdf(points):
    """A solid slab y < 0.25 (positive in the fluid)."""
    y = np.asarray(points[1])
    return y - 0.25, (np.zeros_like(y), np.ones_like(y), np.zeros_like(y))


def _slab_inflow(p):
    """Poiseuille between the slab (y = 0.25) and the wall (y = 1), zero in the solid."""
    y = np.asarray(p[1])
    s = np.clip((y - 0.25) / 0.75, 0.0, 1.0)
    return (6.0 * s * (1.0 - s) * (1.0 + 0.1 * np.cos(np.pi * p[2])), 0.0 * y, 0.0 * y)


def _slab_boxes(ratio: float):
    return ((28, 28, 28), (False, False, False),
            lambda: ((bd.Side("inflow", _slab_inflow), bd.Side("outflow", speed=1.0)),
                     (bd.Side("wall"), bd.Side("wall")), (bd.Side("slip"), bd.Side("slip"))),
            lambda: ((heat.Side("dirichlet", 0.0, where=lambda p: np.asarray(p[1]) > 0.25), heat.Side("outflow")),
                     (heat.Side("flux", 1.0), heat.Side("flux", 0.0)),
                     (heat.Side("flux", 0.0), heat.Side("flux", 0.0))),
            (0.0, -1.0, 0.0), ("conjugate", _slab_sdf, ratio, 2.0))


def _hot_flux(p):
    """A heat flux into the slab's bottom that varies over the plane: 1 everywhere, 6 on a patch (coldplate_hotspot_3d's hot spot
    in miniature), plus a smooth ripple."""
    x, z = np.asarray(p[0]), np.asarray(p[2])
    patch = (x > 0.3) & (x < 0.6) & (z > 0.5) & (z < 0.8)
    return 1.0 + 5.0 * patch + 0.2 * np.cos(2.0 * np.pi * x) * np.sin(np.pi * z)


def _solid_source(p):
    """A heat source per volume in the slab (zero in the fluid), varying in all three directions."""
    x, y, z = (np.asarray(c) for c in p)
    return np.where(y < 0.25, 3.0 * (1.0 + np.sin(np.pi * x) * np.cos(np.pi * z)) * (0.25 - y), 0.0)


def _hotspot_box(ratio: float):
    """slab400 with a field-valued bottom flux and a volumetric source in the solid."""
    cells, periodic, fbc, _, gravity, body = _slab_boxes(ratio)
    tbc = lambda: ((heat.Side("dirichlet", 0.0, where=lambda p: np.asarray(p[1]) > 0.25), heat.Side("outflow")),  # noqa: E731
                   (heat.Side("flux", _hot_flux), heat.Side("flux", 0.0)),
                   (heat.Side("flux", 0.0), heat.Side("flux", 0.0)))
    return cells, periodic, fbc, tbc, gravity, body + (_solid_source,)


# conjugate boxes: (..., body = ("conjugate", sdf, k_s / k_f, c_s[, source(points)]))
BOXES["slab10"] = _slab_boxes(10.0)
BOXES["slab400"] = _slab_boxes(400.0)
BOXES["hotspot"] = _hotspot_box(400.0)
BOXES["cavity_solid"] = BOXES["cavity"][:5] + (("conjugate", _sphere(0.5, 0.5, 0.5, 0.2), 50.0, 3.0),)


def _stack_flux(p):
    """H7's die face in miniature: flux on a 'die' patch with a hotter spot, zero elsewhere on the bottom."""
    x, z = np.asarray(p[0]), np.asarray(p[2])
    die = (x > 4 / 28) & (x < 20 / 28) & (z > 6 / 28) & (z < 22 / 28)
    hot = (x > 9 / 28) & (x < 13 / 28) & (z > 12 / 28) & (z < 16 / 28)
    return np.where(hot, 8.0, np.where(die, 2.0, 0.0))


def _stack_source(p):
    """A source per volume in an 'HBM' block of the lowest layer."""
    x, y, z = (np.asarray(c) for c in p)
    return np.where((x > 21 / 28) & (x < 26 / 28) & (y < 2 / 28) & (z > 6 / 28) & (z < 14 / 28), 5.0, 0.0)


def _stack_materials(grid, th):
    """H7's layered solid in miniature (``h7.with_materials``): below the slab's copper, a die/HBM/mould layer
    (cells 0-1), an interface layer (cell 2); conductivity ratios to the fluid 200, 30, 2, 60 and 400 (copper),
    heat capacities 1.5, 1.5, 1.8, 1.7, 2."""
    from fluidcraft.cases.common import coldplate_3d

    x, y, z = grid.centres()
    xi, yi, zi = (np.floor(np.asarray(c) / grid.h + 1e-9).astype(int) for c in (x, y, z))
    die = (xi >= 4) & (xi < 20) & (zi >= 6) & (zi < 22)
    hbm = (xi >= 21) & (xi < 26) & (zi >= 6) & (zi < 14)
    k = np.full(grid.shape, 400.0)
    c = np.full(grid.shape, 2.0)
    low = yi < 2
    k = np.where(low, np.where(die, 200.0, np.where(hbm, 30.0, 2.0)), k)
    c = np.where(low, np.where(die | hbm, 1.5, 1.8), c)
    k = np.where(yi == 2, 60.0, k)
    c = np.where(yi == 2, 1.7, c)
    return coldplate_3d.with_materials(grid, th, KAPPA * 400.0, KAPPA * k, c, yi < 5)


BOXES["stack"] = (BOXES["hotspot"][:3]
                  + (lambda: ((heat.Side("dirichlet", 0.0, where=lambda p: np.asarray(p[1]) > 0.25),
                               heat.Side("outflow")),
                              (heat.Side("flux", _stack_flux), heat.Side("flux", 0.0)),
                              (heat.Side("flux", 0.0), heat.Side("flux", 0.0))),)
                  + BOXES["hotspot"][4:5] + (("conjugate", _slab_sdf, 400.0, 2.0, _stack_source, _stack_materials),))


def box_grid(name: str) -> Grid:
    cells, periodic = BOXES[name][0], BOXES[name][1]
    ghost = tuple(0 if p else GHOST for p in periodic)
    return Grid.bounded(cells, 1.0 / 28.0, periodic=periodic, ghost=ghost)


def box_parts(name: str):
    """``grid, flow bc, temperature bc, thermal coefficients, gravity, immersion (or None)``."""
    from fluidcraft.ref.bdim import measure
    from fluidcraft.cases.common.box_flow_3d import _at_rest

    _, _, fbc, tbc, gravity, body = BOXES[name]
    grid = box_grid(name)
    fbc, tbc = fbc(), tbc()
    bodies, imm = (), None
    if isinstance(body, tuple) and body[0] == "conjugate":
        from fluidcraft.ref import conjugate_heat

        _, sdf, ratio, cs = body[:4]
        source = body[4](grid.centres()) if len(body) > 4 else None
        th = conjugate_heat.coefficients(grid, tbc, sdf, kf=KAPPA, ks=KAPPA * ratio, cf=1.0, cs=cs, source=source)
        if len(body) > 5:            # several solid materials (H7)
            th = body[5](grid, th)
        imm = measure(grid, sdf, _at_rest, 1.0)
        return grid, fbc, tbc, th, gravity, imm
    if body == "sphere":
        sdf = _sphere(0.5, 0.5, 0.5, 0.15)
        bodies = (heat.Body("isothermal", sdf, 1.5),)
        imm = measure(grid, sdf, _at_rest, 1.0)
    th = heat.coefficients(grid, tbc, kf=KAPPA, cf=1.0, bodies=bodies)
    return grid, fbc, tbc, th, gravity, imm


def initial_fields(grid, fbc, th, seed=3):
    """A perturbed velocity (0.5 along axis 0 inside where the box has an inflow, else zero), filled; a
    temperature varying in space plus noise on the interior cells, held cells set."""
    rng = np.random.default_rng(seed)
    base = 0.5 if any(s is not None and s[0].kind == "inflow" for s in fbc[:1]) else 0.0
    u = [np.full(grid.shape, base), np.zeros(grid.shape), np.zeros(grid.shape)]
    for d in range(3):
        u[d] = u[d] + 0.1 * rng.standard_normal(grid.shape)
    u = bd.make_fill(grid, fbc)(tuple(jnp.asarray(a) for a in u))
    x = grid.centres()
    t = 0.5 + 0.3 * np.cos(np.pi * np.asarray(x[0])) * np.sin(np.pi * np.asarray(x[1])) \
        + 0.05 * rng.standard_normal(grid.shape)
    t = np.where(np.asarray(grid.cell_mask()), t, 0.0)
    t = np.where(np.asarray(th.held), np.asarray(th.value), t)
    return tuple(np.asarray(a) for a in u), np.asarray(t)


def _rel(a, b, mask=None):
    a, b = np.asarray(a), np.asarray(b)
    if mask is not None:
        a, b = a[mask], b[mask]
    return float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)


# --------------------------------------------------------------------------- the coupled step

def lockstep_coupled(box: str, steps: int = 8, convection: str = "quick", tscheme: str = "limited",
                     buoyant: bool = True) -> dict:
    """The coupled device step against the reference's, step by step (general criterion plus the temperature)."""
    from fluidcraft.cuda import step3d as c3
    from fluidcraft.cuda import heat3d as h3d

    grid, fbc, tbc, th, gravity, imm = box_parts(box)
    beta, t_ref = 1.0, 0.5
    u0, t0 = initial_fields(grid, fbc, th)
    flow = bd.make_bounded_immersed_step(grid, NU, DT, fbc, convection=convection, tol=1e-10, outflow="weighted",
                                         prescribed="kept")
    stages = heat.make_stages(grid, tbc, th, DT, scheme=tscheme, tol=1e-10, maxiter=200)
    imm_r = no_body(grid.shape, grid.h) if imm is None else imm
    tic = time.perf_counter()
    ref = []
    u, phi, t = tuple(jnp.asarray(a) for a in u0), jnp.zeros(grid.shape), jnp.asarray(t0)
    if buoyant:
        step = by.make_step(flow, stages, by.face_force(grid, gravity, beta, t_ref))
        for _ in range(steps):
            u, phi, t, info = step(u, phi, t, imm_r)
            ref.append((tuple(np.asarray(a) for a in u), np.asarray(phi), np.asarray(t),
                        [int(k) for k in np.asarray(info["flow"]["iterations"])],
                        [int(k) for k in np.asarray(info["heat_iterations"])]))
    else:  # a passive temperature: the flow step without a force, the temperature stages around it
        for _ in range(steps):
            _, carry = stages["first"](t, u)
            u, phi, st = flow(u, phi, imm_r)
            t, hits = stages["second"](carry, st["u1"])
            ref.append((tuple(np.asarray(a) for a in u), np.asarray(phi), np.asarray(t),
                        [int(k) for k in np.asarray(st["iterations"])], [int(k) for k in np.asarray(hits)]))
    t_ref_s = time.perf_counter() - tic

    def build():
        core = c3.Flow3D(grid, NU, DT, fbc, convection=convection, outflow="weighted", imm=imm,
                         force="fields" if buoyant else None, prepare=False, mg_dtype=np.float64)
        temp = h3d.Heat3D(grid, tbc, th, DT, flow=core, scheme=tscheme,
                          buoyancy=(gravity, beta, t_ref) if buoyant else None)
        core.set_state(u0)
        temp.set_state(t0)
        return core, temp

    core, temp = build()
    live = ~np.asarray(dead_cells(bd.poisson_weights(imm_r, grid)))
    interior = np.asarray(grid.cell_mask())
    rows = []
    for k in range(steps):
        core.advance(1)
        du, dp = core.state()
        dt_ = temp.state()
        ru, rp, rt, rits, rhits = ref[k]
        scale = max(float(np.max(np.abs(a))) for a in ru)
        a_, b_ = dp[live] - dp[live].mean(), rp[live] - rp[live].mean()
        hist = core.history(1)
        th_ = temp.history()[-1]
        rows.append({"step": k + 1, "u_rel": max(float(np.max(np.abs(x - y))) for x, y in zip(du, ru)) / scale,
                     "phi_rel": float(np.max(np.abs(a_ - b_))) / max(float(np.max(np.abs(b_))), 1e-300),
                     "T_rel": _rel(dt_, rt, interior),
                     "iters": [int(hist["iters1"][0]), int(hist["iters2"][0])], "ref_iters": rits,
                     "heat_iters": [int(th_[0]), int(th_[3])], "ref_heat_iters": rhits})
    first = state_hash(*core.state()) + state_hash((temp.state(),), np.zeros(1))
    recipe = core.recipe()
    del core, temp
    core, temp = build()
    core.advance(steps)
    again = state_hash(*core.state()) + state_hash((temp.state(),), np.zeros(1))
    out = {"box": box, "convection": convection, "tscheme": tscheme, "buoyant": buoyant, "steps": steps,
           "shape": list(grid.shape), "ghost": list(grid.ghost), "rows": rows,
           "u_rel_max": max(r["u_rel"] for r in rows), "phi_rel_max": max(r["phi_rel"] for r in rows),
           "T_rel_max": max(r["T_rel"] for r in rows),
           "iterations_equal": all(r["iters"] == r["ref_iters"] for r in rows),
           "heat_iterations_equal": all(r["heat_iters"] == r["ref_heat_iters"] for r in rows),
           "repeat_bitwise": first == again, "hash": first, "ref_s": t_ref_s, "recipe": recipe}
    if not buoyant:
        # the passive temperature leaves the flow alone: the uncoupled device flow gives the same bits
        plain = c3.Flow3D(grid, NU, DT, fbc, convection=convection, outflow="weighted", imm=imm, mg_dtype=np.float64)
        plain.set_state(u0)
        plain.advance(steps)
        out["flow_equals_uncoupled"] = state_hash(*plain.state()) == first[:64]
    out["passed"] = bool(out["u_rel_max"] <= FP64_TOL and out["phi_rel_max"] <= FP64_TOL
                         and out["T_rel_max"] <= FP64_TOL and out["iterations_equal"]
                         and out["heat_iterations_equal"] and out["repeat_bitwise"]
                         and out.get("flow_equals_uncoupled", True))
    return out


def lockstep_frozen(box: str, steps: int = 8, tscheme: str = "limited", pair: bool = False) -> dict:
    """The temperature-only device step with uploaded velocities against ``make_stages`` with the same ones."""
    from fluidcraft.cuda import heat3d as h3d

    grid, fbc, tbc, th, _, _ = box_parts(box)
    u0, t0 = initial_fields(grid, fbc, th)
    u1 = tuple(np.asarray(a) for a in initial_fields(grid, fbc, th, seed=9)[0]) if pair else u0
    stages = heat.make_stages(grid, tbc, th, DT, scheme=tscheme, tol=1e-10, maxiter=200)
    t, ref = jnp.asarray(t0), []
    for _ in range(steps):
        _, carry = stages["first"](t, tuple(jnp.asarray(a) for a in u0))
        t, hits = stages["second"](carry, tuple(jnp.asarray(a) for a in u1))
        ref.append((np.asarray(t), [int(k) for k in np.asarray(hits)]))
    dev = h3d.Heat3D(grid, tbc, th, DT, scheme=tscheme, velocity=(u0, u1) if pair else u0)
    dev.set_state(t0)
    interior = np.asarray(grid.cell_mask())
    rows = []
    for k in range(steps):
        dev.step(1)
        hr = dev.history()[-1]
        rows.append({"step": k + 1, "T_rel": _rel(dev.state(), ref[k][0], interior),
                     "heat_iters": [int(hr[0]), int(hr[3])], "ref_heat_iters": ref[k][1]})
    # the explicit operator alone, on a random temperature
    rng = np.random.default_rng(21)
    tr = np.where(interior, rng.standard_normal(grid.shape), 0.0)
    op = heat.make_operators(grid, tbc, th, tscheme)
    e_ref = np.asarray(op["explicit"](op["state"](jnp.asarray(tr)), tuple(jnp.asarray(a) for a in u0)))
    e_dev = dev.op_explicit(tr)
    out = {"box": box, "tscheme": tscheme, "pair": pair, "steps": steps, "rows": rows,
           "T_rel_max": max(r["T_rel"] for r in rows),
           "heat_iterations_equal": all(r["heat_iters"] == r["ref_heat_iters"] for r in rows),
           "explicit_rel": _rel(e_dev, e_ref, interior)}
    out["passed"] = bool(out["T_rel_max"] <= FP64_TOL and out["heat_iterations_equal"]
                         and out["explicit_rel"] <= FP64_TOL)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tests.checks.cube_natural_convection_lockstep")
    ap.add_argument("--box", default="cavity", choices=sorted(BOXES))
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--frozen", action="store_true", help="the temperature-only step with uploaded velocities")
    ap.add_argument("--passive", action="store_true", help="coupled step without buoyancy (a passive temperature)")
    ap.add_argument("--out", default=None, help="write the result as JSON")
    a = ap.parse_args(argv)
    if a.frozen:
        r = lockstep_frozen(a.box, a.steps)
    else:
        r = lockstep_coupled(a.box, a.steps, buoyant=not a.passive)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in r.items() if k not in ("rows", "recipe")}, default=str))
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
