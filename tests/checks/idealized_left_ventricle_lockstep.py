"""Lockstep of the idealized left ventricle's device step against the reference (heart stage 1, L2-S).

:func:`lockstep` runs :class:`fluidcraft.cuda.deform3d.Deform3D` of :mod:`fluidcraft.cases.bodies.idealized_left_ventricle_3d`
and the reference's bounded immersed step from rest at each phase, step by step: the largest velocity difference over
the reference's largest velocity, the potential on the live (and linked) cells with the means removed, the CG
iterations, the volume balance, the host-driven device step against the graph, and a repeat bit for bit.

``python -m tests.checks.idealized_left_ventricle_lockstep --out <file>`` (needs the CUDA extension with ``Deform``).
"""

from __future__ import annotations

import argparse
import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.bodies import idealized_left_ventricle_3d as lv
from fluidcraft.ref import boundary as bd
from fluidcraft.ref import prescribed_deforming as dfm


def balance_rows(out, grid) -> list:
    """The volume balance of both stages' corrected fields (criterion (a))."""
    rows = []
    for k, name in ((1, "mixed1"), (2, "mixed2")):
        c = dfm.compatibility(out[name], out["imm"], grid)
        rows.append({k2: float(v) for k2, v in c.items()})
    return rows


def _rel(a, b):
    scale = max(float(np.max(np.abs(np.asarray(c)))) for c in b)
    return max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in zip(a, b)) / max(scale, 1e-300)


def lockstep(level="dev", steps=20, phases=(0.145, 0.655, 0.835)) -> dict:
    """L2-S: the device step against the reference's, with the same geometry (the reference's function, compiled
    once and used by both), from rest at each phase."""
    from fluidcraft.ref.poisson import dead_cells

    geo = lv.geometry(level)
    grid, dt = geo["grid"], lv.time_step(geo["h"])
    step0 = bd.make_bounded_immersed_step(grid, lv.NU, dt, lv.conditions(), convection=lv.CONVECTION, tol=lv.TOL,
                                          outflow="balance", prescribed="kept")
    rows = []
    hashes = {}
    for ph in phases:
        t = ph * lv.T
        _, dev = lv.device_solver(level, t0=t + dt)
        _, host = lv.device_solver(level, t0=t + dt, host=True)
        zero = tuple(np.zeros(grid.shape) for _ in range(3))
        for s in (dev, host):
            s.set_state(zero, None, t, 0)
        u = tuple(jnp.zeros(grid.shape) for _ in range(3))
        phi = jnp.zeros(grid.shape)
        for n in range(steps):
            imm = dev.measure(t + dt)
            u, phi, out = step0(u, phi, imm)
            out = dict(out, imm=imm)
            for s in (dev, host):
                s.set_geometry(imm)
                s.s.advance(1)
                s.t += dt
            t += dt
            du, dphi = dev.state()
            hu, hphi = host.state()
            mu = bd.poisson_weights(imm, grid)
            live = ~np.asarray(dead_cells(mu))
            wmax = np.max(np.stack([np.asarray(m) for m in mu] + [np.roll(np.asarray(m), -1, axis=d)
                                                                   for d, m in enumerate(mu)]), axis=0)
            pr, pd = np.asarray(phi), np.asarray(dphi)
            a, b = pr[live] - pr[live].mean(), pd[live] - pd[live].mean()
            sc = max(float(np.max(np.abs(a))), 1e-300)
            linked = live & (wmax >= 1e-6)
            a2, b2 = pr[linked] - pr[live].mean(), pd[linked] - pd[live].mean()
            hist = dev.history(1)
            ref_its = [int(v) for v in np.asarray(out["iterations"])]
            dev_its = [int(hist["iters1"][-1]), int(hist["iters2"][-1])]
            bal = balance_rows(out, grid)
            ex = [abs(float(hist[f"excess{k}"][-1])) / max(abs(float(hist[f"side{k}"][-1])), lv.Q_REF) for k in (1, 2)]
            rows.append({"phase": ph, "step": n, "u_rel": _rel(du, u), "phi_rel": float(np.max(np.abs(a - b)) / sc),
                         "phi_rel_linked": float(np.max(np.abs(a2 - b2)) / sc), "iters_ref": ref_its,
                         "iters_dev": dev_its, "dev_excess_rel": ex,
                         "dev_excess_before": [float(hist[f"excess_before{k}"][-1]) for k in (1, 2)],
                         "ref_excess": [r["excess"] for r in bal], "ref_side": [r["side"] for r in bal],
                         "dev_side": [float(hist[f"side{k}"][-1]) for k in (1, 2)],
                         "host_bitwise": bool(all(np.array_equal(x, y) for x, y in zip(du, hu))
                                              and np.array_equal(dphi, hphi))})
        hashes[str(ph)] = state_hash(*dev.state()[0], dev.state()[1])
    # repeat the first phase: bit for bit
    ph = phases[0]
    t = ph * lv.T
    _, rep = lv.device_solver(level, t0=t + dt)
    rep.set_state(tuple(np.zeros(grid.shape) for _ in range(3)), None, t, 0)
    rep.advance(steps)
    repeat = state_hash(*rep.state()[0], rep.state()[1])
    out = {"level": level, "steps": steps, "phases": list(phases), "rows": rows}
    for key in ("u_rel", "phi_rel", "phi_rel_linked"):
        out[key + "_max"] = max(r[key] for r in rows)
    out["dev_excess_rel_max"] = max(max(r["dev_excess_rel"]) for r in rows)
    out["iterations_equal"] = all(r["iters_ref"] == r["iters_dev"] for r in rows)
    out["host_bitwise"] = all(r["host_bitwise"] for r in rows)
    out["repeat_bitwise"] = bool(repeat == hashes[str(phases[0])])
    out["hashes"] = hashes
    out["recipe"] = rep.recipe()
    return out


def state_hash(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tests.checks.idealized_left_ventricle_lockstep")
    ap.add_argument("--level", default="dev", choices=sorted(lv.LEVELS))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    res = lockstep(args.level, args.steps)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("u_rel_max", "phi_rel_max", "phi_rel_linked_max", "dev_excess_rel_max",
                                          "iterations_equal", "host_bitwise", "repeat_bitwise")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
