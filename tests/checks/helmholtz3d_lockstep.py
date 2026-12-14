"""HC: the temperature on the CUDA layer against the reference layer.

The implicit solve, ``cuda/poisson3d`` with ``shift = 1``
(:class:`fluidcraft.cuda.helmholtz3d.Helmholtz3D`), against :func:`fluidcraft.ref.helmholtz.make_solver`
on the same systems.

The systems (:func:`systems`) are those of the temperature equation on all-periodic 3D grids, each built by the
reference constructors and :func:`fluidcraft.ref.heat.linear_parts`:

- ``c3``: the sphere of C3 (:mod:`fluidcraft.cases.heat.conduction_inclusion_3d`, form ``carried``) with its held
  frame; the steady solve (zeroth-order term = the links) and the first solve of an implicit step at Fourier numbers
  1 and 20 of the better conductor (``C/(gamma dt) + link``, the right-hand side of
  :func:`fluidcraft.ref.heat.make_step`'s first stage), conductivity ratios 1, 9, 667;
- ``iso``: an isothermal sphere (held cells, weight floor 1e-4) in a periodic box, steady and the implicit step at
  Fourier number 1;
- ``plain``: no body, uniform conductivity, the implicit step (no link at all).

:func:`compare` solves one system on the device and with the reference: float64 V-cycle, the same CG iterations as
the reference and ``max|x - x_ref| / max|x_ref| < 1e-10``; float32 V-cycle, the difference at most
``max(1e-9, 10 tol)`` and the device's own residual at most ``tol``; two device solves give the same bits.

* ``HC0R``: the V-cycle with stored reciprocals against the division on the same systems (:func:`run_hc0r`).
"""

from __future__ import annotations

import argparse
import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from fluidcraft.ref import conjugate_heat, heat, helmholtz  # noqa: E402
from fluidcraft.ref.grid import Grid  # noqa: E402
from fluidcraft.cases.heat import conduction_inclusion_3d

TOL = 1e-10
MAXITER = 200
FP64_TOL = 1e-10


def _sha(x) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()).hexdigest()


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b)) / (scale if scale > 0.0 else 1.0))


# ----------------------------------------------------------------------------- systems


def _sphere(centre, radius):
    def sdf(points):
        d = [np.asarray(points[k]) - centre[k] for k in range(3)]
        r = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        rs = np.where(r > 0.0, r, 1.0)
        return r - radius, tuple(c / rs for c in d)

    return sdf


def _systems_of(grid: Grid, th, kmax: float, fouriers, steady: bool):
    """``[(kind, mu, shift, live, rhs, x0)]``: the steady solve and the first implicit stage per Fourier number."""
    op = heat.make_operators(grid, None, th)
    mu, link, b0 = heat.linear_parts(grid, th, op["conduct"])
    start = jnp.where(th.held, th.value, 0.0)
    out = []
    if steady:
        out.append(("steady", mu, link, th.free, b0 + th.source, start))
    g = heat.GAMMA
    for fo in fouriers:
        dt = fo * grid.h ** 2 / kmax
        e0 = op["explicit"](start, None)
        i0 = op["conduct"](start)
        rhs = (th.cap * start + dt * e0 + (1.0 - g) * dt * i0) / (g * dt) + b0
        out.append((f"step_fo{fo:g}", mu, th.cap / (g * dt) + link, th.free, rhs, start))
    return out


def systems(case: str, n: int, ratio: float = 667.0, fouriers=(1.0, 20.0)):
    grid = Grid((n, n, n), 1.0 / n)
    if case == "c3":
        h = grid.h
        centre = tuple(0.5 + p * h for p in conduction_inclusion_3d.POSITION)
        polar, sdf = conduction_inclusion_3d.geometry(centre)
        ks = ratio * conduction_inclusion_3d.KF
        index = np.indices(grid.shape)
        frame = (index.min(axis=0) == 0) | (index.max(axis=0) == n - 1)
        truth = conduction_inclusion_3d.exact(grid.centres(), polar, ks)
        th = conjugate_heat.coefficients(grid, None, sdf, kf=conduction_inclusion_3d.KF, ks=ks, form="carried", held=frame, value=truth)
        return grid, _systems_of(grid, th, max(conduction_inclusion_3d.KF, ks), fouriers, True)
    if case == "iso":
        sdf = _sphere((0.5 + 0.37 / n, 0.5 + 0.19 / n, 0.5 + 0.28 / n), 0.25)
        th = heat.coefficients(grid, None, kf=1.0, cf=1.0, bodies=(heat.Body("isothermal", sdf, 1.0),))
        return grid, _systems_of(grid, th, 1.0, fouriers[:1], True)
    if case == "plain":
        th = heat.coefficients(grid, None, kf=1.0, cf=1.0)
        return grid, _systems_of(grid, th, 1.0, fouriers[:1], False)
    raise ValueError(case)


# ----------------------------------------------------------------------------- device against reference


def _device(mu, shift, live, h, dtype, tol=TOL, maxiter=MAXITER, hier=None, periodic=(True, True, True),
            recip=True):
    from fluidcraft.cuda.helmholtz3d import Helmholtz3D

    return Helmholtz3D(mu, shift, live, h, mg_dtype=dtype, tol=tol, maxiter=maxiter, hier=hier, periodic=periodic,
                       recip=recip)


def compare(grid, kind, mu, shift, live, rhs, x0, cycles=("f64", "f32"), recip=True) -> dict:
    ref = jax.jit(helmholtz.make_solver(mu, shift, live, grid.h, periodic=grid.periodic, tol=TOL, maxiter=MAXITER))
    xr, kr, rr = ref(rhs, x0)
    xr = np.asarray(xr)
    row = {"kind": kind, "ref_iterations": int(kr), "ref_residual": float(rr), "cycles": {}}
    rhs, x0 = np.asarray(rhs), np.asarray(x0)
    hier = None
    for cyc in cycles:
        dev = _device(mu, shift, live, grid.h, np.float64 if cyc == "f64" else np.float32, hier=hier,
                      periodic=grid.periodic, recip=recip)
        hier = dev.hier
        xa, ka, ra = dev.solve(rhs, x0)
        xb, kb, rb = dev.solve(rhs, x0)
        rel = _rel(xa, xr)
        r = {"iterations": ka, "residual": ra, "rel_x": rel, "repeat_bitwise": bool(np.array_equal(xa, xb) and ka == kb),
             "hash": _sha(xa), "levels": len(dev.hier["shapes"])}
        if cyc == "f64":
            r["passed"] = bool(ka == int(kr) and rel < FP64_TOL and r["repeat_bitwise"])
        else:
            r["passed"] = bool(rel <= max(1e-9, 10 * TOL) and ra <= TOL and r["repeat_bitwise"])
        row["cycles"][cyc] = r
    row["passed"] = all(v["passed"] for v in row["cycles"].values())
    return row


HC0_PLAN = [("c3", 32, 1.0), ("c3", 32, 9.0), ("c3", 32, 667.0), ("c3", 64, 667.0), ("c3", 64, 9.0),
            ("iso", 32, 1.0), ("iso", 64, 1.0), ("plain", 32, 1.0), ("c3", 128, 667.0)]


# ----------------------------------------------------------------------------- HC0R

RECIP_TOL = 1e-12


def run_hc0r(log=print, quick=False) -> dict:
    """The V-cycle with stored reciprocals (``recip``) against the division (the old arithmetic) on the HC0 systems.

    Rows in the order of ``HC0``; ``cycles.<c>.hash`` is the old path's solution (comparable with an
    earlier ``HC0.json``), ``hash_recip`` the new one's. Criterion R1:
    ``max|x_new - x_old| / max|x_old| <= 1e-12`` for the float64 cycle and ``<= 10 tol`` for the
    float32 cycle, iterations equal or one apart; both paths give the same
    bits twice.
    """
    plan = HC0_PLAN[:3] if quick else HC0_PLAN
    rows = []
    for case, n, ratio in plan:
        grid, syss = systems(case, n, ratio)
        for kind, mu, shift, live, rhs, x0 in syss:
            rhs, x0 = np.asarray(rhs), np.asarray(x0)
            row = {"case": case, "n": n, "ratio": ratio, "kind": kind, "cycles": {}}
            hier = None
            for cyc in ("f64", "f32"):
                dt = np.float64 if cyc == "f64" else np.float32
                old = _device(mu, shift, live, grid.h, dt, hier=hier, periodic=grid.periodic, recip=False)
                hier = old.hier
                xo, ko, ro = old.solve(rhs, x0)
                xo2, ko2, _ = old.solve(rhs, x0)
                del old
                new = _device(mu, shift, live, grid.h, dt, hier=hier, periodic=grid.periodic, recip=True)
                xn, kn, rn = new.solve(rhs, x0)
                xn2, kn2, _ = new.solve(rhs, x0)
                del new
                rel = _rel(xn, xo)
                rep = bool(np.array_equal(xo, xo2) and ko == ko2 and np.array_equal(xn, xn2) and kn == kn2)
                r = {"hash": _sha(xo), "hash_recip": _sha(xn), "iterations_old": int(ko), "iterations": int(kn),
                     "residual_old": float(ro), "residual": float(rn), "rel_new_old": rel,
                     "iteration_change": int(kn) - int(ko), "repeat_bitwise": rep}
                # R1: 1e-12 for the float64 cycle, 10 tol for the float32 cycle
                bound = RECIP_TOL if cyc == "f64" else 10 * TOL
                r["bound"] = bound
                r["passed"] = bool(rel <= bound and abs(int(kn) - int(ko)) <= 1 and rep)
                row["cycles"][cyc] = r
                log(f"HC0R {case} n={n} ratio={ratio:g} {kind} {cyc}: it {ko} -> {kn}, rel {rel:.2e}, "
                    f"passed={r['passed']}")
            row["passed"] = all(v["passed"] for v in row["cycles"].values())
            rows.append(row)
    return {"case": "HC0R", "tol": TOL, "recip_tol": RECIP_TOL, "rows": rows,
            "passed": all(r["passed"] for r in rows)}


CASES = {"HC0R": run_hc0r}


def main(argv=None) -> int:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="tests.checks.helmholtz3d_lockstep")
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out")
    a = parser.parse_args(argv)
    out = CASES[a.case](quick=a.quick)
    out["passed"] = bool(out["passed"])
    text = json.dumps(out, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(f"{a.case} passed={out['passed']}")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
