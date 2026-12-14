"""M-L0: the float32 V-cycle by default with a float64 retry of a stalled step.

A forced stall (``stall_iters=1``: every solve stops after one iteration unconverged) makes every step a fallback,
and each fallback step must equal the pure float64 step from the same state bit for bit, so the run equals a pure
float64 run bit for bit; this also proves that the snapshot holds everything a step carries. Needs
``_fluidcraft_step3d`` and a GPU.
"""

from __future__ import annotations

import hashlib

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.checks import bounded_step3d
from fluidcraft.cuda import step3d as c3  # noqa: E402

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")


def _digest(core, steps):
    h = hashlib.sha256()
    u, phi = core.state()
    for a in tuple(u) + (phi,):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    h.update(np.asarray(core.s.history(steps), dtype=np.float64).tobytes())
    h.update(repr(core.time_state()).encode())
    return h.hexdigest()


def _run(box, body, outflow, steps, **kw):
    grid, bc = bounded_step3d.box_grid(box), bounded_step3d.box_bc(box)
    imm = None if body is None else bounded_step3d.body_immersion(grid, body)
    u0 = bounded_step3d.initial_state(grid, bc)
    core = c3.Flow3D(grid, bounded_step3d.NU, bounded_step3d.DT, bc, convection="central", outflow=outflow, imm=imm, **kw)
    core.set_state(tuple(np.asarray(a) for a in u0))
    core.advance(steps)
    return core


@gpu
@pytest.mark.parametrize("box,body,outflow", [("channel", None, "all"), ("cavity", None, "all"),
                                              ("channel", "cylinder", "weighted"), ("periodic0", None, "live")])
def test_forced_fallback_equals_float64(box, body, outflow):
    steps = 6
    ref = _run(box, body, outflow, steps, mg_dtype=np.float64)
    auto = _run(box, body, outflow, steps, stall_iters=1)
    assert auto.mg_mode == "auto"
    assert len(auto.fallbacks) == steps, auto.fallbacks
    assert _digest(auto, steps) == _digest(ref, steps)


@gpu
def test_default_is_auto_without_fallback_and_close_to_float64():
    steps = 6
    ref = _run("channel", "cylinder", "weighted", steps, mg_dtype=np.float64)
    auto = _run("channel", "cylinder", "weighted", steps)
    assert auto.mg_mode == "auto" and auto.fallbacks == []
    (ua, _), (ur, _) = auto.state(), ref.state()
    scale = max(float(np.max(np.abs(a))) for a in ur)
    assert max(float(np.max(np.abs(a - b))) for a, b in zip(ua, ur)) / scale <= 1e-7


@gpu
def test_auto_falls_back_to_float64_where_unsupported():
    grid, bc = bounded_step3d.box_grid("channel"), bounded_step3d.box_bc("channel")
    core = c3.Flow3D(grid, bounded_step3d.NU, bounded_step3d.DT, bc, prepare=False)
    assert core.mg_mode == "float64" and not core.auto


# ---------------------------------------------------------------- Rigid3D (L0-a)

def _rigid_digest(dev, steps):
    h = hashlib.sha256()
    u, phi = dev.state()
    for a in tuple(u) + (phi,):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    h.update(np.asarray(dev.s.body(), dtype=np.float64).tobytes())
    h.update(np.asarray(dev.s.history(steps), dtype=np.float64).tobytes())
    return h.hexdigest()


def _rigid_run(name, steps, **kw):
    from tests.checks import rigid3d_lockstep
    from fluidcraft.cuda.rigid3d import Rigid3D

    grid, bc, radius, xc, s, force, g, conv, u0 = rigid3d_lockstep.case_setup(name)
    dev = Rigid3D(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, bc, radius=radius, xc=xc, density_ratio=s, force=force, convection=conv,
                  inflow_factor=g, factor_steps=steps if g else 0, **kw)
    dev.set_state(tuple(np.asarray(a) for a in u0), xc=xc)
    dev.advance(steps)
    return dev


def _leaflets_run(case, steps, **kw):
    from tests.checks import rigid3d_lockstep
    from fluidcraft.cuda.rigid3d import Rigid3D

    grid, bc, u0 = rigid3d_lockstep.leaflet_setup(case)
    dev = Rigid3D(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, bc, bodies=rigid3d_lockstep.leaflets(case), convection="quick", **kw)
    dev.set_state(tuple(np.asarray(a) for a in u0), theta=[0.0, 0.0])
    dev.advance(steps)
    return dev


@gpu
@pytest.mark.parametrize("kind,name", [("sphere", "box_heavy"), ("sphere", "channel"), ("leaflets", "free"),
                                       ("leaflets", "stop")])
def test_rigid_forced_fallback_equals_float64(kind, name):
    steps = 6
    run = _rigid_run if kind == "sphere" else _leaflets_run
    ref = run(name, steps, mg_dtype=np.float64)
    auto = run(name, steps, stall_iters=1)
    assert auto.mg_mode == "auto"
    assert len(auto.fallbacks) == steps, auto.fallbacks
    assert _rigid_digest(auto, steps) == _rigid_digest(ref, steps)
