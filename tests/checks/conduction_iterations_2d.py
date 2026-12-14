"""CS: iterations of the conduction solves with a conducting solid.

The geometry of CI (:mod:`fluidcraft.cases.heat.conduction_inclusion_2d`): a solid circle of radius 0.25 in
a unit box of fluid, the outermost layer of cells held at the exact steady
field. Per conductivity ratio, grid and form of the face conductivity:

* the steady solve from zero;
* the two solves of one implicit step from zero (:func:`fluidcraft.ref.heat.make_step`,
  matrix ``C / (gamma dt) - L``), with the step chosen by the Fourier number of
  the better conductor, ``k_hi dt / (c h^2)`` (1 and 20; both capacities 1).

Hard condition (written before any run): every solve reaches a relative
residual of 1e-10 within 200 iterations. :func:`run_one` reports the counts of one ratio, grid and form; the tests
run it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import conjugate_heat, heat
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.heat import conduction_inclusion_2d

FOURIER = (1.0, 20.0)
TOL = 1e-10
MAXITER = 200
POSITION = conduction_inclusion_2d.POSITIONS[0]


def run_one(n: int, ratio: float, form: str) -> dict:
    grid = Grid((n, n), 1.0 / n)
    h = grid.h
    centre = (0.5 + POSITION[0] * h, 0.5 + POSITION[1] * h)
    polar, sdf = conduction_inclusion_2d.geometry(centre)
    ks = ratio * conduction_inclusion_2d.KF
    index = np.indices(grid.shape)
    frame = (index.min(axis=0) == 0) | (index.max(axis=0) == n - 1)
    truth = conduction_inclusion_2d.exact(grid.centres(), polar, ks)
    th = conjugate_heat.coefficients(grid, None, sdf, kf=conduction_inclusion_2d.KF, ks=ks, form=form, held=frame, value=truth)
    kappa = np.concatenate([np.asarray(k)[np.asarray(k) > 0.0] for k in th.kappa])
    t, iters, rel = heat.make_steady(grid, None, th, tol=TOL, maxiter=MAXITER)()
    row = {"n": n, "ratio": ratio, "form": form, "steady_cg": int(iters), "steady_residual": float(rel),
           "contrast": float(kappa.max() / kappa.min()), "steps": []}
    start = jnp.where(th.held, th.value, 0.0)
    for fourier in FOURIER:
        dt = fourier * h * h / max(conduction_inclusion_2d.KF, ks)
        step = heat.make_step(grid, None, th, dt, tol=TOL, maxiter=MAXITER)
        out, its = jax.jit(lambda x: step(x, None, None))(start)
        row["steps"].append({"fourier": fourier, "dt": dt, "cg": [int(v) for v in np.asarray(its)],
                             "finite": bool(np.all(np.isfinite(np.asarray(out))))})
    row["cg_max"] = max([row["steady_cg"]] + [max(s["cg"]) for s in row["steps"]])
    row["converged"] = bool(row["steady_residual"] <= TOL and row["cg_max"] < MAXITER
                            and all(s["finite"] for s in row["steps"]))
    return row
