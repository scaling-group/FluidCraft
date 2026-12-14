"""HC-0 (b): the temperature step on the CUDA layer against the reference.

Conduction only (``u = None``). The device is :class:`fluidcraft.cuda.heat3d.Heat3D` and
:func:`fluidcraft.cuda.heat3d.solve_steady`; the reference :func:`fluidcraft.ref.heat.make_stages` and
:func:`fluidcraft.ref.heat.solve_steady` on the same 3D grid, coefficients and start.

Judging (written before the runs): the float64 V-cycle gives at every step a
maximum difference of the temperature over the interior cells below 1e-10 of the reference's range
there and the same CG count in every solve; the float32 V-cycle (where run) a difference at most
max(1e-9, 10 tol) and every solve's scaled residual at most tol; two device runs give the same bits
(final temperature and the whole history). Each case's own criteria are evaluated on the device's
numbers:

* ``HC0B``: fill, conduct and residual against ``heat.make_operators`` on random fields, a periodic
  grid and a bounded one with all side kinds (dirichlet with ``where``, a given function, flux,
  outflow) and held cells; relative to the reference's maximum, at most 1e-13.

The tests also use the three decaying Fourier modes of HC-1 (a) (:func:`a_exact`, kappa :data:`A_KAPPA`) and the
C0 slab of HC-1 (b) (:func:`c0_setup`, :mod:`fluidcraft.cases.heat.conduction_slab_2d`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from fluidcraft.ref import conjugate_heat, heat  # noqa: E402
from fluidcraft.ref.grid import Grid  # noqa: E402
from fluidcraft.cases.heat import conduction_slab_2d, conduction_inclusion_3d

TOL = 1e-10
MAXITER = 200
FP64_TOL = 1e-10


def _sha(x) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()).hexdigest()


def _rel_range(dev, ref, mask) -> float:
    d, r = np.asarray(dev)[mask], np.asarray(ref)[mask]
    span = float(r.max() - r.min()) if r.size else 0.0
    if span <= 0.0:
        span = float(np.max(np.abs(r))) if r.size else 0.0
    return float(np.max(np.abs(d - r)) / (span if span > 0.0 else 1.0)) if r.size else 0.0


def _dev(grid, bc, th, dt, conduction, cycle, tol=TOL, maxiter=MAXITER, hist=1024):
    from fluidcraft.cuda.heat3d import Heat3D

    return Heat3D(grid, bc, th, dt, conduction=conduction, tol=tol, maxiter=maxiter,
                  mg_dtype=np.float64 if cycle == "f64" else np.float32, hist=hist)


# ----------------------------------------------------------------------------- step-by-step march


def march_compare(grid, bc, th, dt, steps: int, conduction: str, t0, cycles=("f64",), tol=TOL,
                  maxiter=MAXITER, times=None):
    """March the device and the reference side by side; ``times``: step counts at which to keep both fields.

    Returns ``(row, fields)``: ``fields[k] = (device T, reference T)`` at each kept step count
    (default: the last).
    """
    keep = {steps} if times is None else set(times)
    stages = heat.make_stages(grid, bc, th, dt, conduction=conduction, tol=tol, maxiter=maxiter)
    first = jax.jit(lambda t: stages["first"](t, None)[1])
    second = jax.jit(lambda c: stages["second"](c, None))
    mask = np.asarray(grid.cell_mask())
    row = {"steps": steps, "dt": dt, "conduction": conduction, "cycles": {}}
    fields = {}
    for cyc in cycles:
        dev = _dev(grid, bc, th, dt, conduction, cyc, tol, maxiter, hist=max(steps, 1))
        dev.set_state(np.asarray(t0))
        t = jnp.asarray(dev.hold(t0))
        worst, it_equal, worst_res, ref_its = 0.0, True, 0.0, []
        for k in range(1, steps + 1):
            t, its = second(first(t))
            dev.step(1)
            td = dev.state()
            rel = _rel_range(td, t, mask)
            worst = max(worst, rel)
            hrow = dev.history()[-1]
            its = [int(v) for v in np.asarray(its)]
            ref_its.append(its)
            if conduction == "implicit":
                it_equal = it_equal and [int(hrow[0]), int(hrow[3])] == its
                for q in (0, 3):
                    bb = hrow[q + 2]
                    worst_res = max(worst_res, math.sqrt(hrow[q + 1] / bb) if bb > 0.0 else 0.0)
            if k in keep and cyc == cycles[0]:
                fields[k] = (td, np.asarray(t))
        hist_a = dev.history()
        final_a = dev.state()
        # second device run from the same start: the same bits
        dev.set_state(np.asarray(t0))
        dev.step(steps)
        repeat = bool(np.array_equal(final_a, dev.state()) and np.array_equal(hist_a, dev.history()))
        r = {"max_rel": worst, "iterations_equal": bool(it_equal), "max_residual": worst_res,
             "repeat_bitwise": repeat, "hash": _sha(final_a),
             "iterations_max": int(hist_a[:, [0, 3]].max()) if len(hist_a) else 0,
             "ref_iterations_max": int(np.max(ref_its)) if ref_its else 0}
        if cyc == "f64":
            r["passed"] = bool(worst < FP64_TOL and it_equal and repeat)
        else:
            r["passed"] = bool(worst <= max(1e-9, 10 * tol) and worst_res <= tol and repeat)
        row["cycles"][cyc] = r
        del dev
    row["passed"] = all(v["passed"] for v in row["cycles"].values())
    return row, fields


def steady_compare(grid, bc, th, tol=TOL, maxiter=500, cycles=("f64",)):
    from fluidcraft.cuda.heat3d import solve_steady

    tr, kr, rr = heat.solve_steady(grid, bc, th, tol=tol, maxiter=maxiter)
    tr = np.asarray(tr)
    mask = np.asarray(grid.cell_mask())
    row = {"ref_iterations": int(kr), "ref_residual": float(rr), "cycles": {}}
    out = None
    for cyc in cycles:
        dt_ = np.float64 if cyc == "f64" else np.float32
        ta, ka, ra = solve_steady(grid, bc, th, tol=tol, maxiter=maxiter, mg_dtype=dt_)
        tb, kb, _ = solve_steady(grid, bc, th, tol=tol, maxiter=maxiter, mg_dtype=dt_)
        rel = _rel_range(ta, tr, mask)
        r = {"iterations": int(ka), "residual": float(ra), "max_rel": rel, "hash": _sha(ta),
             "repeat_bitwise": bool(np.array_equal(ta, tb) and ka == kb)}
        if cyc == "f64":
            r["passed"] = bool(int(ka) == int(kr) and rel < FP64_TOL and r["repeat_bitwise"])
            out = ta
        else:
            r["passed"] = bool(rel <= max(1e-9, 10 * tol) and ra <= tol and r["repeat_bitwise"])
        row["cycles"][cyc] = r
    row["passed"] = all(v["passed"] for v in row["cycles"].values())
    return row, out, tr


# ----------------------------------------------------------------------------- HC-0 (b)


def run_hc0b(log=print) -> dict:
    from fluidcraft.cuda.heat3d import Heat3D

    rng = np.random.default_rng(20261121)
    rows = []
    cases = []
    grid_p = Grid((16, 32, 32), 1.0 / 32)
    sph = conduction_inclusion_3d.geometry((0.25 + 0.013, 0.5 + 0.021, 0.5 - 0.017))[1]
    th_p = heat.coefficients(grid_p, None, kf=0.7, bodies=(heat.Body("isothermal", sph, 1.5),),
                             source=rng.standard_normal(grid_p.shape) * 0.1)
    cases.append(("periodic", grid_p, None, th_p))
    grid_b = Grid.bounded((12, 26, 37), 1.0 / 32, periodic=(False, True, False), ghost=(2, 0, 3))
    bc_b = ((heat.Side("dirichlet", lambda p: 1.0 + np.sin(3.0 * p[1]) * p[2], where=lambda p: p[1] < 0.4),
             heat.Side("flux", lambda p: 0.3 * np.cos(2.0 * p[2]))),
            None,
            (heat.Side("outflow"), heat.Side("dirichlet", 0.25)))
    sph_b = conduction_inclusion_3d.geometry((0.19, 0.41, 0.6))[1]
    th_b = heat.coefficients(grid_b, bc_b, kf=1.3, bodies=(heat.Body("isothermal", sph_b, -0.5),),
                             source=rng.standard_normal(grid_b.shape) * 0.1)
    cases.append(("bounded", grid_b, bc_b, th_b))
    for name, grid, bc, th in cases:
        op = heat.make_operators(grid, bc, th)
        dt = 0.5 * heat.explicit_limit(grid, th)
        dev = Heat3D(grid, bc, th, dt, conduction="explicit")
        for trial in range(3):
            t = rng.standard_normal(grid.shape)
            ref_fill = np.asarray(op["fill"](jnp.asarray(t)))
            got_fill = dev.op_fill(t)
            ref_c = np.asarray(op["conduct"](jnp.asarray(t)))
            got_c = dev.op_conduct(t)
            ref_r = np.asarray(op["residual"](jnp.asarray(t), None))
            got_r = dev.op_conduct(t, residual=True)
            res = {}
            for key, a, b in (("fill", got_fill, ref_fill), ("conduct", got_c, ref_c), ("residual", got_r, ref_r)):
                scale = float(np.max(np.abs(b)))
                res[key] = float(np.max(np.abs(a - b)) / (scale if scale > 0 else 1.0))
            rows.append({"grid": name, "trial": trial, **res, "passed": bool(max(res.values()) <= 1e-13)})
            log(f"HC0B {name} {trial}: " + " ".join(f"{k} {v:.2e}" for k, v in res.items()))
        del dev
    return {"case": "HC0B", "rows": rows, "passed": all(r["passed"] for r in rows)}


# ----------------------------------------------------------------------------- three decaying modes (HC-1 a)

A_KAPPA = 0.05
A_MODES = (((1, 2, 1), 1.0, (0.2, 0.3, 0.1)), ((2, 1, 0), 0.5, (0.4, 0.0, 0.0)), ((0, 1, 3), 0.3, (0.0, 0.7, 0.0)))


def a_exact(points, time):
    """Sum of three products of sines that each decay as exp(-kappa |m|^2 t) under conduction."""
    out = 0.0
    for m, amp, ph in A_MODES:
        f = amp * math.exp(-A_KAPPA * sum(k * k for k in m) * time)
        for d in range(3):
            if m[d]:
                f = f * np.sin(m[d] * np.asarray(points[d]) + ph[d] + 0.5 * d)
        out = out + f
    return out


# ----------------------------------------------------------------------------- C0 slab (HC-1 b)

def _slab3(a):
    def sdf(points):
        y = np.asarray(points[2])
        return y - a, (np.zeros_like(y), np.zeros_like(y), np.ones_like(y))
    return sdf


def c0_setup(n, position, ratio, cs=1.0, upper=1.0):
    grid = Grid.bounded((8, 32, n), 1.0 / n, periodic=(True, True, False), align=32)
    a = (conduction_slab_2d.BASE * n + position) / n
    bc = (None, None, (heat.Side("dirichlet", 0.0), heat.Side("dirichlet", upper)))
    th = conjugate_heat.coefficients(grid, bc, _slab3(a), kf=conduction_slab_2d.KF, ks=ratio * conduction_slab_2d.KF, cf=conduction_slab_2d.CF, cs=cs, form="carried")
    return grid, bc, th, a


CASES = {"HC0B": run_hc0b}


def main(argv=None) -> int:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="tests.checks.heat3d_lockstep")
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--out")
    a = parser.parse_args(argv)
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    out = CASES[a.case](log=log)
    out["seconds"] = time.time() - t0
    out["passed"] = bool(out["passed"])
    text = json.dumps(out, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(f"{a.case} passed={out['passed']}")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
