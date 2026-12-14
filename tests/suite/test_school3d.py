"""Several self-propelled swimmers (C6b).

* criterion a6: the reference school step with one body is the reference deforming step, bit for bit;
* criterion b8: the host-driven step and the step graph give the same bits with two and three bodies;
* criterion b9: a contact and a window escape stop ``advance`` with an error.

The reference tests run on any JAX device; the device tests (:class:`fluidcraft.cuda.swim3d.Swim3D`) need
``_fluidcraft_step3d`` and a GPU.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import eel_reference_3d, eel_school_3d
from fluidcraft.cases.common import eel_setup_3d
from fluidcraft.cuda import step3d as c3
from fluidcraft.cuda import swim3d
from fluidcraft.ref import school3d
from fluidcraft.ref.fringe import Fringe, with_fringe
from fluidcraft.ref.free_body import DeformingBody, initial_extra, make_coupled_step

jax.config.update("jax_enable_x64", True)
gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")

FRINGE = Fringe(ahead=(-0.75, 0.6, None), width=(0.6, 0.5, None), tau=0.05)


def _bits(a) -> bytes:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()


@pytest.mark.parametrize("influence,fringe", [("full", None), ("reuse", None), ("reuse", FRINGE)])
def test_one_body_school_is_the_deforming_step(influence, fringe):
    gait, t0, frac, yaw = eel_setup_3d.STARTS[1]
    s = eel_setup_3d.setup(gait, 16)
    grid, dt = s["grid"], s["dt"]
    xc = tuple(jnp.asarray(f * b) for f, b in zip(frac, s["box"]))
    policy = eel_reference_3d.INFLUENCE_POLICIES[influence]
    body = DeformingBody(s["measure"], 1.0, (0.0,) * 4, sigma=True, weak_link=eel_setup_3d.WEAK)
    old = make_coupled_step(grid, eel_setup_3d.NU, dt, body, None, tol=1e-10, maxiter=500, diagnostics=True, influence=policy)
    new = school3d.make_school_step(grid, eel_setup_3d.NU, dt, [body], tol=1e-10, maxiter=500, diagnostics=True,
                                  influence=policy)
    if fringe is not None:
        old = with_fringe(old, grid, fringe, dt)
        new = school3d.school_fringe(new, grid, fringe, dt)
    old, new = jax.jit(old), jax.jit(new)
    u0 = tuple(jnp.asarray(c) for c in eel_setup_3d.flow_3d(grid))
    zeros = jnp.zeros(grid.shape)
    a = (u0, zeros, xc, jnp.zeros(4), jnp.zeros(4), jnp.asarray(yaw), jnp.asarray(t0))
    b = (u0, zeros, (xc,), jnp.zeros(4), jnp.zeros(4), (jnp.asarray(yaw),), jnp.asarray(t0))
    if policy is not None:
        a = a + (initial_extra(grid, 4, rigid=False),)
        b = b + (school3d.initial_extra(grid, 4),)
    for _ in range(6):
        a, ia = old(a)
        b, ib = new(b)
        for x, y in zip(a[0], b[0]):
            assert _bits(x) == _bits(y)
        assert _bits(a[1]) == _bits(b[1])
        assert _bits(jnp.stack(a[2])) == _bits(jnp.stack(b[2][0]))
        assert _bits(a[3]) == _bits(b[3]) and _bits(a[4]) == _bits(b[4])
        assert _bits(a[5]) == _bits(b[5][0]) and _bits(a[6]) == _bits(b[6])
        for key in ("cg_iterations", "frame_velocity", "correction", "momentum"):
            assert _bits(ia[key]) == _bits(ib[key]), key


def _school(host, centres, yaws, nsteps=6, influence="reuse", dtype=np.float32, tol=1e-6, box=(4.0, 2.0, 1.0), **kw):
    s = eel_setup_3d.setup("kern_fast", 32, box)   # the core: y and z in multiples of 32 cells
    xcs = [[f * b for f, b in zip(c, s["box"])] for c in centres]
    st = eel_school_3d.make_solver(s, xcs, 4, influence, tol, dtype, nsteps + 1, 1.25, host=host, **kw)
    st.set_state(u=eel_setup_3d.flow_3d(s["grid"]), xc=xcs, yaw=yaws, step=0)
    return st


# 1 L apart (at L/h = 32 the contact distance eps + 2 h is 0.09 L); three fish in a 4 L x 4 L x 1 L box
THREE = ([(0.5, 0.25, 0.5), (0.5, 0.5, 0.5), (0.5, 0.75, 0.5)], [0.3, 0.2, 0.25], (4.0, 4.0, 1.0))
TWO = ([(0.5, 0.25, 0.5), (0.5, 0.75, 0.5)], [0.3, 0.25], (4.0, 2.0, 1.0))


@gpu
@pytest.mark.parametrize("bodies", [TWO, THREE], ids=["two", "three"])
@pytest.mark.parametrize("fringe", [None, FRINGE], ids=["plain", "fringe"])
def test_host_driven_step_and_step_graph_give_the_same_bits(bodies, fringe):
    out = {}
    for drive in ("host", "graph"):
        st = _school(drive == "host", bodies[0], bodies[1], box=bodies[2], fringe=fringe)
        st.advance(2)
        st.advance(4)
        f = st.state()
        out[drive] = ([_bits(c) for c in f["u"]], _bits(f["phi"]), _bits(f["xc"]), _bits(f["yaw"]), _bits(f["q"]),
                      _bits(st.history_rows(6)))
    assert out["host"] == out["graph"]
    h = st.history(6)
    assert h["xc"].shape == (6, len(bodies[0]), 3) and np.all(h["contact"] == 0) and np.all(h["escape"] == 0)


@gpu
def test_contact_stops_the_run():
    st = _school(False, [(0.5, 0.4875, 0.5), (0.5, 0.5125, 0.5)], [0.0, 0.0])   # 0.05 L apart: the bands meet
    with pytest.raises(RuntimeError, match="contact at step 1"):
        st.advance(1)


@gpu
def test_window_escape_stops_the_run():
    s = eel_setup_3d.setup("kern_fast", 32)
    xcs = [[f * b for f, b in zip(c, s["box"])] for c in TWO[0]]
    st = eel_school_3d.make_solver(s, xcs, 4, "reuse", 1e-6, np.float32, 3, 1.25, drift=0.0)
    far = [list(xcs[0]), [xcs[1][0] + 0.5, xcs[1][1], xcs[1][2]]]   # body 1 half a length beyond the window's plan
    st.set_state(xc=far, yaw=TWO[1], step=0)
    # the group's centre moves with body 1, so body 0 is found outside first
    with pytest.raises(RuntimeError, match="body [01] left the shared window at step 1"):
        st.advance(1)



@gpu
def test_the_window_can_follow_one_body():
    """``fringe_body``: the following window's zones about body 0's centre instead of the group's. Two free fish side
    by side (body 0 lies 0.5 L from the group's centre in y) with zones in the near field, four steps from rest at
    1.25 T, fp64, ``full`` 1e-10: the device with ``fringe_body=0`` follows the reference with the zones about body 0
    (criterion b4: device geometry, velocity difference below 1e-6) and not the reference with the
    zones about the group's centre; an index that names no body is refused."""
    s = eel_setup_3d.setup("kern_fast", 32)
    xcs = [[f * b for f, b in zip(c, s["box"])] for c in TWO[0]]
    nsteps = 4
    st = eel_school_3d.make_solver(s, xcs, 4, "full", 1e-10, np.float64, nsteps + 1, 1.25, fringe=FRINGE, fringe_body=0)
    st.set_state(xc=xcs, yaw=TWO[1], step=0)
    about_body = eel_school_3d.reference_steps(s, 2, 4, "full", 1e-10, xcs, TWO[1], 1.25, nsteps, fringe=FRINGE, fringe_body=0)
    about_group = eel_school_3d.reference_steps(s, 2, 4, "full", 1e-10, xcs, TWO[1], 1.25, nsteps, fringe=FRINGE)
    worst_body = 0.0
    for ra, rg in zip(about_body, about_group):
        st.advance(1)
        u = st.state()["u"]
        worst_body = max(worst_body, eel_setup_3d._rel_fields(u, ra["u"]))
    assert worst_body < 1e-6, worst_body
    assert eel_setup_3d._rel_fields(u, rg["u"]) > 1e-3
    with pytest.raises(ValueError, match="fringe_body"):
        eel_school_3d.make_solver(s, xcs, 4, "full", 1e-10, np.float64, 3, 1.25, fringe=FRINGE, fringe_body=2)


@gpu
def test_power_leaves_the_step_bits_and_records_each_body_s_work():
    """``power``: the work of each body over each step in the record (one column per body), the step's state the same
    bits as without it; a prescribed motion (no free modes) refuses it."""
    runs = {}
    for power in (False, True):
        st = _school(False, TWO[0], TWO[1], nsteps=3, power=power)
        st.advance(3)
        f = st.state()
        runs[power] = (st, [_bits(c) for c in f["u"]], _bits(f["phi"]), _bits(f["xc"]), _bits(f["q"]))
    assert runs[True][1:] == runs[False][1:]
    work = runs[True][0].history(3)["work"]
    assert work.shape == (3, 2) and np.all(np.isfinite(work)) and np.all(work != 0.0)
    assert "work" not in runs[False][0].history(3)
    s = eel_setup_3d.setup("kern_fast", 32)
    with pytest.raises(ValueError, match="power needs free bodies"):
        swim3d.Swim3D(s["grid"], s["sw"], s["measure"], eel_setup_3d.NU, s["dt"], 2, dofs=0, power=True)
