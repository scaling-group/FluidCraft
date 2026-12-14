"""The nested 2D eel (:mod:`fluidcraft.cases.bodies.eel_2d`) with one level against the uniform coupled step.

One level against ``free_body.make_coupled_step`` wrapped by ``fringe.with_fringe``, step by step: with the uniform
CG, with the composite FGMRES, and with the whole-cell shifts switched on (a relabelling).

``python -m tests.checks.eel_2d_lockstep [--quick] [--out file.json]`` or ``fluidcraft score eel_2d_lockstep.run``.
"""

from __future__ import annotations

import os
import socket

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import swimmer2d
from fluidcraft.ref.fringe import Fringe, with_fringe
from fluidcraft.ref.free_body import DeformingBody, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.bodies import eel_2d, eel_uniform_2d

NEAR_FRINGE = Fringe(ahead=(-0.75, 0.41), width=(0.6, 0.4), tau=0.05)     # reaches the body's near field


def _reference_march(h: float, box, nsteps: int, fringe):
    """``nsteps`` of the uniform-grid step (the uniform runs' operations, ``arcsin`` midline); per-step centre, q,
    yaw."""
    grid = Grid((int(round(box[0] / h)), int(round(box[1] / h))), h)
    sw = eel_uniform_2d.eel(h, "inextensible")
    measure = swimmer2d.make_measure(grid, sw, eps=h)
    dt = eel_uniform_2d.PERIOD / eel_uniform_2d.steps_per_period(h)
    dbody = DeformingBody(measure, 1.0, (0.0, 0.0, 0.0), sigma=True, weak_link=eel_uniform_2d.WEAK_LINK)
    step = make_coupled_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=True)
    if fringe is not None:
        step = with_fringe(step, grid, fringe, dt)
    zeros = jnp.zeros(grid.shape)
    x0 = (box[0] - eel_uniform_2d.START_FROM_RIGHT, 0.5 * box[1])
    state = ((zeros, zeros), zeros, tuple(jnp.asarray(c) for c in x0), jnp.zeros(3), jnp.zeros(3), jnp.asarray(0.0),
             jnp.asarray(0.0))

    def body_fn(carry, _):
        carry, info = step(carry)
        return carry, {"xc": jnp.stack(carry[2]), "q": carry[3], "alpha": carry[5], "cg": info["cg_iterations"]}

    final, hist = jax.jit(lambda st: jax.lax.scan(body_fn, st, None, length=nsteps))(state)
    return final, {k: np.asarray(v) for k, v in hist.items()}


def _diff(a, b) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    return {"max_abs": float(np.max(np.abs(a - b))), "bitwise": bool(np.array_equal(a, b)),
            "scale": float(np.max(np.abs(b)))}


def lockstep(h: float, box, nsteps: int, fringe, variants=("uniform", "composite", "uniform+shift", "composite+shift")) -> dict:
    ref_final, ref_hist = _reference_march(h, box, nsteps, fringe)
    out = {"h": h, "box": list(box), "steps": nsteps, "fringe": None if fringe is None else fringe.label(),
           "reference_cg_mean": float(np.mean(ref_hist["cg"])), "variants": {}}
    for variant in variants:
        solver, _, shift = variant.partition("+")
        run = eel_2d.make_run(h, 0, box=box, solver=solver, follow_nest=bool(shift), fringe=fringe)
        final, hist, _, _ = eel_2d.march(run, nsteps)
        k = np.asarray(final[7])
        u = [np.roll(np.asarray(c), tuple(int(v) for v in k), axis=(0, 1)) for c in final[0][0]]
        phi = np.roll(np.asarray(final[1][0]), tuple(int(v) for v in k), axis=(0, 1))
        res = {"u": _diff(np.stack(u), np.stack([np.asarray(c) for c in ref_final[0]])),
               "phi": _diff(phi, ref_final[1]),
               "xc_history": _diff(hist["xc"], ref_hist["xc"]), "q_history": _diff(hist["q"], ref_hist["q"]),
               "alpha_history": _diff(hist["alpha"], ref_hist["alpha"]),
               "shifts": [int(v) for v in np.abs(hist["shift"]).sum(axis=0)],
               "iterations_mean": float(np.mean(hist["cg"]))}
        out["variants"][variant] = res
        print(f"B5N0 h={h:g} {variant}: u {res['u']['max_abs']:.3e} (bitwise {res['u']['bitwise']}) "
              f"xc {res['xc_history']['max_abs']:.3e} q {res['q_history']['max_abs']:.3e} shifts {res['shifts']}",
              flush=True)
    return out


def run_lockstep(quick: bool = False, out: str | None = None) -> dict:
    """``FLUIDCRAFT_EEL_2D_LOCKSTEP_CASES``: ``h:boxx x boxy:steps:near|window|none`` per case."""
    text = os.environ.get("FLUIDCRAFT_EEL_2D_LOCKSTEP_CASES", "0.04:2.56x1.28:20:near" if quick else
                          "0.04:2.56x1.28:60:near 0.02:10.24x3.84:300:window")
    cases = []
    for spec in text.split():
        hs, bs, ns, fs = spec.split(":")
        fringe = {"near": NEAR_FRINGE, "window": eel_2d.FRINGE, "none": None}[fs]
        cases.append(lockstep(float(hs), tuple(float(v) for v in bs.split("x")), int(ns), fringe))
    worst = lambda variant, key: max(c["variants"][variant][key]["max_abs"] for c in cases)
    checks = {
        "uniform_solver_matches_to_round_off": worst("uniform", "u") < 1e-12 and worst("uniform", "xc_history") < 1e-13,
        "composite_solver_matches_to_tolerance": worst("composite", "u") < 1e-7 and worst("composite", "xc_history") < 1e-9,
        "shifts_are_a_relabelling": worst("uniform+shift", "u") < 1e-10 and worst("uniform+shift", "xc_history") < 1e-12,
        "shifts_happened": quick or any(sum(c["variants"]["uniform+shift"]["shifts"]) > 0 for c in cases),
    }
    return {"case": "B5N0", "host": socket.gethostname(), "cases": cases,
            "uniform_bitwise": all(c["variants"]["uniform"][k]["bitwise"] for c in cases
                                   for k in ("u", "phi", "xc_history", "q_history", "alpha_history")),
            "checks": checks, "passed": all(checks.values())}


CASES = {"run": run_lockstep}


def main(argv=None) -> int:
    import argparse
    import json

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.eel_2d_lockstep")
    parser.add_argument("case", nargs="?", default="run", choices=sorted(CASES))
    parser.add_argument("--out", default=None)
    parser.add_argument("--quick", action="store_true")
    a = parser.parse_args(argv)
    report = CASES[a.case](quick=a.quick, out=a.out)
    text = json.dumps(report, indent=1, default=float)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
    print(f"{a.case} passed={report['passed']} checks={report['checks']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
