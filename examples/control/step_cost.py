"""The cost of a control input on the CUDA layer: time per step without a control, with the steps launched one by one
(what a controller that acts every step does), and with a new control before every step.

Cases: the free sphere of V1 (``box_heavy``, ``Rigid3D``) and K4's eel at 32 cells per length (``Swim3D``). Every timing is the best of ``--repeats`` runs of ``--steps`` steps after ``--warm`` warm-up steps.

    python examples/control/step_cost.py --steps 50 --repeats 3 --out control_cost.json
"""

from __future__ import annotations

import argparse
import json
import time

import jax
import numpy as np


def _best(run, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - t0)
    return best


def _three(dev, k: int, steps: int, repeats: int, sync) -> dict:
    # zero controls: the same arithmetic as no control, so the three timings differ only by the control's cost
    controls = [np.zeros(k) for _ in range(steps)]

    def batch():
        dev.advance(steps)
        sync()

    def one_by_one():
        for _ in range(steps):
            dev.advance(1)
        sync()

    def controlled():
        for c in controls:
            dev.set_control(c)
            dev.advance(1)
        sync()

    out = {name: _best(f, repeats) / steps for name, f in
           (("advance_n", batch), ("advance_1", one_by_one), ("control_every_step", controlled))}
    out["control_over_advance_1"] = out["control_every_step"] / out["advance_1"]
    out["control_over_advance_n"] = out["control_every_step"] / out["advance_n"]
    return out


def rigid(steps: int, repeats: int, warm: int) -> dict:
    from tests.checks import rigid3d_lockstep
    from fluidcraft.cuda.rigid3d import Rigid3D

    grid, bc, radius, xc, s, force, g, conv, u0 = rigid3d_lockstep.case_setup("box_heavy")
    total = warm + 3 * repeats * steps + 1
    dev = Rigid3D(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, bc, radius=radius, xc=xc, density_ratio=s, force=force, convection=conv,
                  inflow_factor=g, factor_steps=total if g else 0, mg_dtype=np.float64)
    dev.set_state(tuple(np.asarray(a) for a in u0), xc=xc)
    dev.advance(warm)
    out = _three(dev, dev.K, steps, repeats, lambda: dev.body())
    out.update(case="V1 box_heavy sphere, Rigid3D float64", cells=int(np.prod(grid.shape)))
    return out


def eel(steps: int, repeats: int, warm: int) -> dict:
    from fluidcraft.cases.common import eel_setup_3d
    from fluidcraft.cuda import swim3d

    gait, t0, frac, yaw = eel_setup_3d.STARTS[1]
    s = eel_setup_3d.setup(gait, 32)                  # the core stores y and z in multiples of 32 cells
    total = warm + 3 * repeats * steps + 1
    dev = swim3d.Swim3D(s["grid"], s["sw"], s["measure"], eel_setup_3d.NU, s["dt"], total, dofs=4, influence="full",
                        weak_link=eel_setup_3d.WEAK, tol=1e-10, t0=t0, mg_dtype=np.float64)
    dev.set_state(u=eel_setup_3d.flow_3d(s["grid"]), xc=[f * b for f, b in zip(frac, s["box"])], yaw=yaw, step=0)
    dev.advance(warm)
    out = _three(dev, dev.m, steps, repeats, lambda: dev.state())
    out.update(case="K4 eel 32 cells per length, Swim3D float64", cells=int(np.prod(s["grid"].shape)))
    return out


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--out", default="control_cost.json")
    a = ap.parse_args()
    res = {"rigid": rigid(a.steps, a.repeats, a.warm), "eel": eel(a.steps, a.repeats, a.warm),
           "steps": a.steps, "repeats": a.repeats}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
