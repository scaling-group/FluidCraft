"""The work of each swimmer on the fluid in a school of 3D eels (:mod:`fluidcraft.cases.bodies.eel_school_3d`).

The work of each body per step (``power``) of the 3D core's ``Swim`` beside the reference's
(:func:`fluidcraft.ref.school3d.make_school_step`), the step with ``power`` on the same bits as with it off, and the
host-driven step's work the graph's bit for bit.

Environment: ``FLUIDCRAFT_EEL_SCHOOL_RES`` (cells per body length, default 32: the core's grid needs y and z in multiples
of 32 cells), ``FLUIDCRAFT_EEL_SCHOOL_STEPS`` (16), ``FLUIDCRAFT_EEL_SCHOOL_STARTS`` (names of :data:`STARTS`).

``python -m tests.checks.eel_school_3d_work [--quick] [--out file.json]`` or ``fluidcraft score eel_school_3d_work.run``.
"""

from __future__ import annotations

import os
import socket

import jax
import numpy as np

from fluidcraft.cases.bodies import eel_school_3d
from fluidcraft.cases.common import eel_setup_3d

STARTS = {  # name: (gait, t0, centres in units of the box, yaws)
    # 1 L apart across y and 1.5 L along x: at L/h = 16 the contact distance eps + 2 h is 0.19 L, and the first
    # starts (0.5 L, 1.25 L apart) put the bands within it
    "side": ("kern_fast", 1.25, [(0.5, 0.25, 0.5), (0.5, 0.75, 0.5)], [0.3, 0.25]),
    "tandem": ("carling", 0.0, [(0.3125, 0.5, 0.5), (0.6875, 0.5, 0.5)], [0.0, 0.0]),
}


def _centres(frac, box=eel_school_3d.BOX):
    return [[f * b for f, b in zip(c, box)] for c in frac]


def work_case(start: str, res: int, nsteps: int) -> dict:
    """Criterion e: the work of each body per step (``power``) beside the reference's, the step with ``power`` on the
    same bits as with it off, and the host-driven step's work the graph's bit for bit."""
    dofs, influence, tol = eel_setup_3d.VARIANTS["c4_full_1e-10"]
    gait, t0, frac, yaws = STARTS[start]
    s = eel_setup_3d.setup(gait, res, eel_school_3d.BOX)
    xcs = _centres(frac)
    nb = len(xcs)
    host = eel_school_3d.make_solver(s, xcs, dofs, influence, tol, np.float64, nsteps, t0, host=True, power=True)
    on = eel_school_3d.make_solver(s, xcs, dofs, influence, tol, np.float64, nsteps, t0, power=True)
    off = eel_school_3d.make_solver(s, xcs, dofs, influence, tol, np.float64, nsteps, t0)
    for st in (host, on, off):
        st.set_state(xc=xcs, yaw=yaws, step=0)
    rows, same, host_same = [], [], []
    for ref in eel_school_3d.reference_steps(s, nb, dofs, influence, tol, xcs, yaws, t0, nsteps, power=True):
        for st in (host, on, off):
            st.advance(1)
        w_ref = np.asarray(ref["work"])
        w_on = on.history(1)["work"][0]
        w_host = host.history(1)["work"][0]
        scale = float(np.max(np.abs(w_ref)))
        rows.append({"work_ref": w_ref.tolist(), "work_device": w_on.tolist(),
                     "device_rel": float(np.max(np.abs(w_on - w_ref)) / scale) if scale > 0 else 0.0})
        a_, b_ = on.state(), off.state()
        same.append(all(np.array_equal(x, y) for x, y in zip(a_["u"], b_["u"])) and np.array_equal(a_["phi"], b_["phi"])
                    and np.array_equal(a_["xc"], b_["xc"]) and np.array_equal(a_["q"], b_["q"]))
        host_same.append(np.array_equal(w_on, w_host))
    out = {"start": start, "res": res, "steps": nsteps, "rows": rows,
           "device_rel": [r["device_rel"] for r in rows], "device_rel_max": max(r["device_rel"] for r in rows),
           "power_on_off_same_bits": all(same), "host_graph_same_work": all(host_same)}
    print(f"MBW {start}: device {out['device_rel_max']:.2e} same bits {out['power_on_off_same_bits']} "
          f"host==graph {out['host_graph_same_work']}", flush=True)
    return out


def run_work(quick: bool = False) -> dict:
    res = int(os.environ.get("FLUIDCRAFT_EEL_SCHOOL_RES", 32))
    nsteps = int(os.environ.get("FLUIDCRAFT_EEL_SCHOOL_STEPS", 4 if quick else 16))
    cases = [work_case(name, res, nsteps) for name in eel_school_3d._env("FLUIDCRAFT_EEL_SCHOOL_STARTS", "side tandem")]
    checks = {"e_device_work_within_1e-9_first_4_steps": all(max(c["device_rel"][:4]) <= 1e-9 for c in cases),
              "e_power_on_off_same_bits": all(c["power_on_off_same_bits"] for c in cases),
              "e_host_graph_same_work": all(c["host_graph_same_work"] for c in cases)}
    return {"case": "MBW", "host": socket.gethostname(), "cases": cases, "checks": checks, "passed": all(checks.values())}


CASES = {"run": run_work}


def main(argv=None) -> int:
    import argparse
    import json

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.eel_school_3d_work")
    parser.add_argument("case", nargs="?", default="run", choices=sorted(CASES))
    parser.add_argument("--out", default=None)
    parser.add_argument("--quick", action="store_true")
    a = parser.parse_args(argv)
    report = CASES[a.case](quick=a.quick)
    text = json.dumps(report, indent=1, default=float)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
    print(f"{a.case} passed={report['passed']} checks={report['checks']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
