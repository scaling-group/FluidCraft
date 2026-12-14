"""Periodic analytic flows for the fluid core.

* 2D Taylor-Green vortex: spatial order with the time step tied to ``h``
  (both errors are second order), and temporal order by self-convergence on
  one grid.
* 3D ABC flow: spatial order of the same code path in three dimensions.
"""

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.harness import knobs
from fluidcraft.harness.knobs import Knob
from fluidcraft.ref import ops, stepper
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.common import exact_solutions
from fluidcraft.cases.common.convergence import error_norms, observed_orders

FLOWS = {
    2: {"name": "taylor_green_2d", "exact": exact_solutions.taylor_green_2d, "umax": 1.0},
    3: {"name": "abc_3d", "exact": exact_solutions.abc_3d, "umax": 2.0},
}

# run measures the formal second order of the central step on smooth exact solutions, so it names the
# central scheme: QUICK's convection error has another order and a larger constant on coarse grids.
# ``convection=None`` runs the default.
CONVECTION = "central"
SPATIAL_ORDER = (1.9, 2.1)
TEMPORAL_ORDER = (1.8, 2.2)
NORMS = ("l2_u", "linf_u", "l2_p", "linf_p")


def _simulate(grid: Grid, flow: dict, nu: float, t_end: float, nsteps: int,
              timed: bool = False, convection=CONVECTION):
    """March the exact initial state to ``t_end``; return velocity, pressure, dt, seconds."""
    dt = t_end / nsteps
    u0 = tuple(jnp.asarray(a) for a in flow["exact"](grid, 0.0, nu).velocity)
    step = stepper.make_step(grid.h, nu, dt, convection=convection)
    run = jax.jit(lambda u: stepper.advance(u, step, nsteps))
    u = jax.block_until_ready(run(u0))  # the first call also compiles
    seconds = None
    if timed:
        start = time.perf_counter()
        u = jax.block_until_ready(run(u0))
        seconds = time.perf_counter() - start
    p = np.asarray(jax.jit(stepper.make_pressure(grid.h, nu, convection=convection))(u))
    return u, p - p.mean(), dt, seconds


def spatial_convergence(ndim: int, ns, nu: float, t_end: float, cfl: float, convection=CONVECTION) -> dict:
    """Errors against the exact solution on grids of ``ns`` cells per direction."""
    flow = FLOWS[ndim]
    rows = []
    for n in ns:
        grid = Grid.periodic_box(n, ndim)
        nsteps = max(1, math.ceil(t_end * flow["umax"] / (cfl * grid.h)))
        u, p, dt, seconds = _simulate(grid, flow, nu, t_end, nsteps, timed=True, convection=convection)
        exact = flow["exact"](grid, t_end, nu)
        l2_u, linf_u = error_norms(u, exact.velocity)
        l2_p, linf_p = error_norms((p,), (exact.pressure,))
        rows.append({
            "n": n, "h": grid.h, "dt": dt, "steps": nsteps,
            "l2_u": l2_u, "linf_u": linf_u, "l2_p": l2_p, "linf_p": linf_p,
            "seconds": seconds,
            "ns_per_cell_step": 1e9 * seconds / (grid.size * nsteps),
        })
    orders = {k: observed_orders([r[k] for r in rows]) for k in NORMS}
    return {"flow": flow["name"], "ndim": ndim, "nu": nu, "t_end": t_end, "cfl": cfl,
            "convection": ops.convection_name(convection), "grids": rows, "orders": orders}


def temporal_convergence(ndim: int, n: int, nu: float, t_end: float, steps,
                         steps_ref: int, convection=CONVECTION) -> dict:
    """Errors against a ``steps_ref``-step run on the same grid, so the spatial error cancels."""
    flow = FLOWS[ndim]
    grid = Grid.periodic_box(n, ndim)
    u_ref, p_ref, _, _ = _simulate(grid, flow, nu, t_end, steps_ref, convection=convection)
    rows = []
    for k in steps:
        u, p, dt, _ = _simulate(grid, flow, nu, t_end, k, convection=convection)
        l2_u, linf_u = error_norms(u, u_ref)
        l2_p, linf_p = error_norms((p,), (p_ref,))
        rows.append({"steps": k, "dt": dt, "l2_u": l2_u, "linf_u": linf_u,
                     "l2_p": l2_p, "linf_p": linf_p})
    orders = {key: observed_orders([r[key] for r in rows]) for key in NORMS}
    return {"flow": flow["name"], "ndim": ndim, "n": n, "nu": nu, "t_end": t_end,
            "steps_ref": steps_ref, "runs": rows, "orders": orders}


def _within(value: float, bounds: tuple[float, float]) -> bool:
    return bounds[0] <= value <= bounds[1]


# The knobs of run (fluidcraft.harness.knobs); the defaults are the values the case always ran with.
KNOBS = {"run": [
    Knob("grids_2d", "ints", default=(16, 32, 64, 128, 256), quick=(16, 32, 64), role="resolution",
         recorded_range=(16, 256), judged_min=16, doc="cells per side of the 2D spatial study"),
    Knob("nu_2d", "float", default=0.01, recorded=(0.01,), regime=lambda nu: {"Re": 1.0 / nu},
         doc="viscosity of the 2D spatial study (Re = 1 / nu)"),
    Knob("t_end_2d", "float", default=1.0, quick=0.5, recorded=(1.0,), role="numerics"),
    Knob("cfl", "float", default=0.25, recorded=(0.25,), role="numerics", doc="CFL number of the spatial studies"),
    Knob("n_temporal", "int", default=64, quick=32, recorded=(64,), role="numerics",
         doc="cells per side of the temporal study"),
    Knob("nu_temporal", "float", default=0.1, recorded=(0.1,), regime=lambda nu: {"Re": 1.0 / nu}),
    Knob("grids_3d", "ints", default=(16, 32, 64), quick=(8, 16, 32), recorded=((16, 32, 64),), role="numerics",
         doc="cells per side of the 3D ABC study"),
    Knob("nu_3d", "float", default=0.05, recorded=(0.05,)),
    Knob("convection", "str", default=CONVECTION, choices=tuple(ops.CONVECTION), recorded=(CONVECTION,),
         role="numerics", doc="the scheme run names (central: the formal order 2 it measures)"),
]}


def b1(quick: bool = False, spec: dict | None = None) -> dict:
    """Run the case and judge it against the roadmap criterion (observed order 2.0 +/- 0.1). ``spec``: values of
    ``KNOBS["run"]`` (``None``: the defaults, as before the knobs existed)."""
    k = knobs.values(KNOBS["run"], spec, quick)
    conv = k["convection"]
    t_end_3d = 0.25 if quick else 0.5
    temporal_steps = (20, 40, 80) if quick else (40, 80, 160, 320)
    s2 = spatial_convergence(2, k["grids_2d"], nu=k["nu_2d"], t_end=k["t_end_2d"], cfl=k["cfl"], convection=conv)
    t2 = temporal_convergence(2, k["n_temporal"], nu=k["nu_temporal"], t_end=k["t_end_2d"], steps=temporal_steps,
                              steps_ref=640 if quick else 2560, convection=conv)
    s3 = spatial_convergence(3, k["grids_3d"], nu=k["nu_3d"], t_end=t_end_3d, cfl=k["cfl"], convection=conv)
    checks = {
        "2d_spatial_l2_u": _within(s2["orders"]["l2_u"][-1], SPATIAL_ORDER),
        "2d_spatial_linf_u": _within(s2["orders"]["linf_u"][-1], SPATIAL_ORDER),
        "2d_spatial_l2_p": _within(s2["orders"]["l2_p"][-1], SPATIAL_ORDER),
        "2d_temporal_l2_u": _within(t2["orders"]["l2_u"][-1], TEMPORAL_ORDER),
        "2d_temporal_l2_p": _within(t2["orders"]["l2_p"][-1], TEMPORAL_ORDER),
        "3d_spatial_l2_u": _within(s3["orders"]["l2_u"][-1], SPATIAL_ORDER),
        "3d_spatial_l2_p": _within(s3["orders"]["l2_p"][-1], SPATIAL_ORDER),
    }
    return {
        "case": "taylor_green_abc.run", "impl": "ref", "quick": quick, "convection": conv,
        "criteria": {"spatial_order": SPATIAL_ORDER, "temporal_order": TEMPORAL_ORDER},
        "spatial_2d": s2, "temporal_2d": t2, "spatial_3d": s3,
        "checks": checks, "passed": all(checks.values()),
    }


CASES = {"run": b1}
