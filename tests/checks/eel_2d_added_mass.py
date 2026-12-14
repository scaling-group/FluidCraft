"""The added mass of the nested 2D eel (:mod:`fluidcraft.cases.bodies.eel_2d`).

The coupling's Jacobian (mass of the body region plus added mass) at fixed poses, nested against uniform at the
same finest spacing, and the patch-local Neumann solve for several box sizes.

``python -m tests.checks.eel_2d_added_mass [--quick] [--out file.json]`` or ``fluidcraft score eel_2d_added_mass.run``.
"""

from __future__ import annotations

import os
import socket

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import nested
from fluidcraft.cases.bodies import eel_2d

def jacobian_at(run: dict, t: float, alpha: float, offset=(0.0, 0.0)):
    """``(jacobian, mass, iterations)`` of the coupling at one pose: the centre at the anchor plus ``offset``."""
    nb = run["nb"]
    if "jacobian_fn" not in run:                 # one compilation per run, the pose is an argument
        def fn(weights, x, y, alpha, t):
            pre = nb.prepare(weights)
            shp = nb.shape(nb.local((x, y), jnp.zeros(2, jnp.int32)), alpha, t)
            u, phi = nested.zeros(nb.nst)
            zq = jnp.zeros(3)
            res = nb.stage(u, u, None, 1.0, zq, shp, zq, zq, shp.mass, zq, phi, pre)
            return res[5], shp.mass, res[4][0]

        run["jacobian_fn"] = jax.jit(fn)
    jac, mass, iters = run["jacobian_fn"](nb.static_weights(), jnp.asarray(run["x0"][0] + offset[0]),
                                          jnp.asarray(run["x0"][1] + offset[1]), jnp.asarray(alpha), jnp.asarray(t))
    return np.asarray(jac), np.asarray(mass), np.asarray(iters)


def run_added_mass(quick: bool = False, out: str | None = None) -> dict:
    """``FLUIDCRAFT_EEL_2D_ADDED_MASS_CASES``: ``base_h:levels`` per comparison (the uniform grid has the finest spacing);
    ``FLUIDCRAFT_EEL_2D_ADDED_MASS_PADS``: the pads (cells of the finest spacing) of the patch-local solves."""
    text = os.environ.get("FLUIDCRAFT_EEL_2D_ADDED_MASS_CASES", "0.04:1" if quick else "0.02:1 0.02:2")
    pads = [float(v) for v in os.environ.get("FLUIDCRAFT_EEL_2D_ADDED_MASS_PADS", "8 16" if quick else "8 16 32 64 128").split()]
    box = (5.12, 1.92) if quick else eel_2d.BOX
    centre = (0.5 * box[0], 0.5 * box[1])              # the periodic box has no preferred place: room for wide boxes
    # poses off the grid lines: with the centre exactly on a line the measured geometry depends on how a
    # floor at a tie is compiled, which is not what this case compares
    poses = [{"t": 0.0, "alpha": 0.0, "offset": (0.0031, 0.0047)}, {"t": 1.3, "alpha": 0.07, "offset": (0.003, -0.004)}]
    scale = lambda j: np.sqrt(np.outer(np.abs(np.diag(j)), np.abs(np.diag(j))))
    rows = []
    for spec in text.split():
        base_h, levels = float(spec.split(":")[0]), int(spec.split(":")[1])
        h0 = base_h / 2 ** levels
        runs = {"uniform": eel_2d.make_run(h0, 0, box=box, fringe=None, anchor=centre),
                "nested": eel_2d.make_run(base_h, levels, box=box, fringe=None, anchor=centre)}
        unfit = []
        for pad in pads:
            try:
                runs[f"local_pad{pad:g}"] = eel_2d.make_run(base_h, levels, box=box, fringe=None, solver="local", pad=pad,
                                                     behind=1.0, anchor=centre)
            except ValueError:                      # the box does not fit into the domain
                unfit.append(pad)
        for pose in poses:
            ref, mass_ref, it_ref = jacobian_at(runs["uniform"], **pose)
            row = {"base_h": base_h, "levels": levels, "h_near": h0, "local_pads_that_do_not_fit": unfit, "pose": {k: list(v) if isinstance(v, tuple) else v
                                                                             for k, v in pose.items()},
                   "uniform": {"jacobian": ref.tolist(), "mass": mass_ref.tolist(), "iterations": it_ref.tolist(),
                               "added_over_mass_diag": (np.diag(ref - mass_ref) / np.diag(mass_ref)).tolist()}}
            for key, run in runs.items():
                if key == "uniform":
                    continue
                jac, mass, iters = jacobian_at(run, **pose)
                added_rel = np.diag(jac - mass) / np.diag(ref - mass_ref) - 1.0
                finest = run["layout"]["levels"][0]
                row[key] = {"jacobian": jac.tolist(), "mass": mass.tolist(), "iterations": iters.tolist(),
                            "rel_diff_max": float(np.max(np.abs(jac - ref) / scale(ref))),
                            "rel_diff_diag": (np.diag(jac) / np.diag(ref) - 1.0).tolist(),
                            "added_mass_rel_diff_diag": added_rel.tolist(),
                            "mass_rel_diff_max": float(np.max(np.abs(mass - mass_ref) / scale(mass_ref))),
                            "finest_box": finest.get("box_rel_anchor"), "finest_beyond_envelope": finest.get("beyond_envelope")}
                print(f"B5NC {spec} t={pose['t']} {key}: jacobian rel diff max {row[key]['rel_diff_max']:.3e}, "
                      f"added mass diag {['%.3e' % v for v in added_rel]}", flush=True)
            rows.append(row)
    worst_nested = max(r["nested"]["rel_diff_max"] for r in rows)
    checks = {"nested_matches_uniform_within_2pc": worst_nested < 0.02,
              "body_mass_identical": max(r["nested"]["mass_rel_diff_max"] for r in rows) < 1e-9}
    return {"case": "B5NC", "host": socket.gethostname(), "box": list(box), "rows": rows,
            "nested_rel_diff_max": worst_nested, "checks": checks, "passed": all(checks.values())}


CASES = {"run": run_added_mass}


def main(argv=None) -> int:
    import argparse
    import json

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.eel_2d_added_mass")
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
