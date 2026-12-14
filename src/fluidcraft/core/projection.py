"""The projection core behind the contract: the incompressible projection method on the staggered (MAC) grid of
the reference layer, with bodies immersed by BDIM. This module only translates; the numerics are the existing
functions, called with their own arguments:

* periodic boxes without bodies: :func:`fluidcraft.ref.stepper.make_step` and ``make_pressure``, as
  :mod:`fluidcraft.cases.flows.taylor_green_abc` (``taylor_green_abc.run``) calls them;
* the Schaefer-Turek channel (descriptions tagged ``family: schaefer-turek``): :func:`fluidcraft.cases.flows.schaefer_turek_2d.simulate`
  on its ``paper`` grid family (channel 2.2 long, D/h = 20 2^k), or on its coarse smoke-test grid for
  ``resolution=None``.

``tests/suite/test_cores.py`` checks that a run through this module returns the numbers of the direct call bit for
bit.
"""

from __future__ import annotations

import math
import time

import jax
import numpy as np

from .contract import CaseDescription, CoreResult

NAME = "projection"


def _periodic_box(case: CaseDescription) -> bool:
    edge = case.extent[0]
    return (all(k == ("periodic", "periodic") for k in case.side_kinds()) and not case.bodies
            and all(abs(e - edge) < 1e-12 for e in case.extent))


class ProjectionCore:
    name = NAME

    def supports(self, case: CaseDescription) -> str | None:
        if case.heat != "none":
            return "heat transfer goes through the cases of the heat modules, not this contract yet"
        if _periodic_box(case):
            return None
        if case.tags.get("family") == "schaefer-turek" and case.dim == 2:
            return None
        return ("the projection core runs periodic boxes and the Schaefer-Turek channel through this contract; "
                "other problems run through their bench cases")

    def run(self, case: CaseDescription, resolution, t_end: float | None = None, **options) -> CoreResult:
        reason = self.supports(case)
        if reason:
            raise ValueError(reason)
        t_end = case.t_end if t_end is None else t_end
        if _periodic_box(case):
            return self._periodic(case, int(resolution), t_end, **options)
        return self._schaefer_turek(case, resolution, t_end, **options)

    def _periodic(self, case, n, t_end, cfl: float = 0.25, convection=None) -> CoreResult:
        from ..ref import ops, stepper
        from ..ref.grid import Grid

        grid = Grid.periodic_box(n, case.dim, length=case.extent[0])
        nsteps = max(1, math.ceil(t_end * case.u_max / (cfl * grid.h)))
        dt = t_end / nsteps
        faces = [grid.faces(d) for d in range(case.dim)]
        u0 = tuple(jax.numpy.asarray(case.initial(faces[d])[0][d]) for d in range(case.dim))
        step = stepper.make_step(grid.h, case.nu, dt, convection=convection)
        run = jax.jit(lambda u: stepper.advance(u, step, nsteps))
        start = time.perf_counter()
        u = jax.block_until_ready(run(u0))
        seconds = time.perf_counter() - start
        p = np.asarray(jax.jit(stepper.make_pressure(grid.h, case.nu, convection=convection))(u))
        return CoreResult(NAME, case.name, n, grid.h, dt, nsteps, np.array([t_end]),
                          fields={"velocity": tuple(np.asarray(c) for c in u), "velocity_points": tuple(faces),
                                  "pressure": p - p.mean(), "pressure_points": grid.centres()},
                          meta={"grid": "MAC, periodic", "cfl": cfl, "convection": ops.convection_name(convection),
                                "seconds": seconds, "includes_compile": True})

    def _schaefer_turek(self, case, resolution, t_end, scheme: str = "bdim", wall_shift: bool = False) -> CoreResult:
        from fluidcraft.cases.flows import schaefer_turek_2d

        test = case.tags["test"]
        if resolution is None:
            level, family = -1, "standard"
        else:
            k = math.log2(float(resolution) / 20.0)
            if abs(k - round(k)) > 1e-9 or k < 0:
                raise ValueError("the projection core runs the Schaefer-Turek channel at D/h = 20 2^k")
            level, family = int(round(k)), "paper"
        sim = schaefer_turek_2d.simulate(level, test, t_end, scheme=scheme, family=family, wall_shift=wall_shift)
        grid = sim["grid"]
        scale = case.coefficient_scale()
        force = np.stack([sim["c_d"], sim["c_l"]], axis=1) / scale
        pressure = {"delta_p": np.asarray(sim["delta_p_series"][schaefer_turek_2d.SCORED_DELTA_P]["v"])}
        for name, series in sim["delta_p_series"].items():
            if name.startswith("step_"):
                pressure[f"delta_p:{name}"] = np.asarray(series["v"])
        return CoreResult(NAME, case.name, case.l_ref / grid.h, grid.h, sim["dt"], sim["steps"], np.asarray(sim["t"]),
                          forces={"cylinder": force}, pressure=pressure,
                          fields={"velocity": sim["u_final"],
                                  "velocity_points": tuple(grid.faces(d) for d in range(grid.ndim)),
                                  "pressure": sim["p_step_final"], "pressure_points": grid.centres()},
                          meta={"grid": f"MAC, b2 family {family} level {level}", "length": grid.lengths[0],
                                "scheme": scheme, "wall_shift": wall_shift, "seconds": sim["seconds"],
                                "compile_seconds": sim["compile_seconds"],
                                "ms_per_step": 1e3 * sim["seconds"] / sim["steps"],
                                "cells": int(np.prod(grid.cells)), "max_div": sim["max_div"],
                                "net_outflux": sim["net_outflux"], "time_axis": "middle of each step",
                                "scored_delta_p": schaefer_turek_2d.SCORED_DELTA_P})
