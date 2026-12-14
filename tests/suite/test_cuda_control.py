"""Control inputs on the CUDA layer: ``set_control`` of the rigid bodies (``Rigid3D``) and of the swimmers
(``Swim3D``), see :mod:`fluidcraft.ref.control`.

The control is a device array added to the body's own external force in the Schur residual (``ext + ctl``), so:
a control equal to the body's own force (with zero force in the body) gives the same bits as that force in the body;
a zero control gives the step without it bit for bit; under a control that changes every step the rigid sphere
follows the reference's coupled step with the same control within the float64 lockstep tolerance. The hinged
leaflets under random torques are held to the reference by the L2 judge (``cases/compose-two-leaflets-controlled``,
``tests/suite/test_compose.py``). Needs a GPU and the extensions.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cuda import step3d as c3

rigid = pytest.mark.skipif(not c3.available() or not hasattr(c3.extension(), "Rigid"),
                           reason="the CUDA extension _fluidcraft_step3d with Rigid is not available")
swim = pytest.mark.skipif(not c3.available() or not hasattr(c3.extension(), "Swim"),
                          reason="the CUDA extension _fluidcraft_step3d with Swim is not available")


@pytest.fixture(autouse=True)
def _x64():
    jax.config.update("jax_enable_x64", True)


def _bits(*arrays) -> list:
    out = []
    for a in arrays:
        for x in jax.tree_util.tree_leaves(a):
            out.append(np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes())
    return out


# ----------------------------------------------------------------------------- rigid sphere (V1 box_heavy)

def _sphere(force, steps):
    from tests.checks import rigid3d_lockstep
    from fluidcraft.cuda.rigid3d import Rigid3D

    grid, bc, radius, xc, s, _, g, conv, u0 = rigid3d_lockstep.case_setup("box_heavy")
    dev = Rigid3D(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, bc, radius=radius, xc=xc, density_ratio=s, force=force, convection=conv,
                  inflow_factor=g, factor_steps=steps if g else 0, mg_dtype=np.float64)
    dev.set_state(tuple(np.asarray(a) for a in u0), xc=xc)
    return dev


def _sphere_run(dev, steps, controls=None):
    for k in range(steps):
        if controls is not None:
            dev.set_control(controls[k])
        dev.advance(1)
    b = dev.body()
    return _bits(dev.state(), b["q"], b["xc"], b["force"])


@rigid
def test_rigid_control_equals_the_body_force():
    from tests.checks import rigid3d_lockstep

    force = np.asarray(rigid3d_lockstep.case_setup("box_heavy")[5], dtype=np.float64)
    a = _sphere_run(_sphere(tuple(force), 3), 3)
    b = _sphere_run(_sphere((0.0,) * 6, 3), 3, [force] * 3)
    assert a == b


@rigid
def test_rigid_zero_control_is_the_step_without_control():
    from tests.checks import rigid3d_lockstep

    force = tuple(rigid3d_lockstep.case_setup("box_heavy")[5])
    a = _sphere_run(_sphere(force, 3), 3)
    b = _sphere_run(_sphere(force, 3), 3, [np.zeros(6)] * 3)
    assert a == b


@rigid
def test_rigid_follows_the_reference_under_a_changing_control():
    from tests.checks import rigid3d_lockstep
    from fluidcraft.cuda.rigid3d import sphere_sdf
    from fluidcraft.ref.free_body import RigidBody, initial_extra, make_coupled_step

    steps = 4
    grid, bc, radius, xc, s, force, g, conv, u0 = rigid3d_lockstep.case_setup("box_heavy")
    rng = np.random.default_rng(11)
    scale = max(float(np.max(np.abs(force))), 1e-3)
    controls = [scale * rng.uniform(-1.0, 1.0, size=6) for _ in range(steps)]
    step = jax.jit(make_coupled_step(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, RigidBody(sphere_sdf(radius), s, force), None,
                                     eps_cells=1.0, tol=1e-10, bc=bc, convection=conv, inflow_factor=g))
    state = (u0, jnp.zeros(grid.shape), tuple(jnp.asarray(v) for v in xc), jnp.zeros(6), jnp.zeros(6),
             initial_extra(grid, 6, solved=6))
    dev = _sphere(force, steps)
    for k in range(steps):
        state = step(state, {"force": jnp.asarray(controls[k])})
        dev.set_control(controls[k])
        dev.advance(1)
        u, _ = dev.state()
        b = dev.body()
        for got, want in ((u, state[0]), (b["q"], state[3]), (b["force"], state[5]["force"]),
                          (b["xc"], jnp.stack(state[2]))):
            for x, y in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want)):
                y = np.asarray(y)
                assert float(np.max(np.abs(np.asarray(x) - y))) <= rigid3d_lockstep.FP64_TOL * max(float(np.max(np.abs(y))), 1e-300)


# ----------------------------------------------------------------------------- swimmers (K4's eel, 16 cells per length)

def _eel(res: int = 16):
    from fluidcraft.cases.common import eel_setup_3d as k4

    gait, t0, frac, yaw = k4.STARTS[1]
    s = k4.setup(gait, res)
    return k4, s, t0, [f * b for f, b in zip(frac, s["box"])], yaw


@swim
def test_swim3d_control_equals_the_body_force():
    from fluidcraft.cuda import swim3d

    def run(force, control, steps=3):
        k4, s, t0, xc, yaw = _eel(32)            # Swim3D: axes 1 and 2 multiples of 32 cells
        st = swim3d.Swim3D(s["grid"], s["sw"], s["measure"], k4.NU, s["dt"], steps + 1, dofs=4, t0=t0,
                           weak_link=k4.WEAK, force=force)
        st.set_state(u=k4.flow_3d(s["grid"]), xc=xc, yaw=yaw, step=0)
        if control is not None:
            st.set_control(control)
        st.advance(steps)
        return _bits(st.state())

    f = [0.02, -0.01, 0.005, 0.003]
    assert run(f, None) == run(None, f)
    assert run(f, None) == run(f, [0.0] * 4)


@swim
def test_swim3d_control_changing_every_step_reaches_the_step():
    """A control set before every step is not the first control held (a stale device value would make them equal);
    the same sequence twice gives the same bits."""
    from fluidcraft.cuda import swim3d

    def run(force, controls):
        k4, s, t0, xc, yaw = _eel(32)            # Swim3D: axes 1 and 2 multiples of 32 cells
        st = swim3d.Swim3D(s["grid"], s["sw"], s["measure"], k4.NU, s["dt"], len(controls) + 1, dofs=4, t0=t0,
                           weak_link=k4.WEAK, force=force)
        st.set_state(u=k4.flow_3d(s["grid"]), xc=xc, yaw=yaw, step=0)
        for c in controls:
            st.set_control(c)
            st.advance(1)
        return _bits(st.state())

    cs = [[0.02, -0.01, 0.005, 0.003], [-0.03, 0.02, 0.0, -0.004], [0.01, 0.01, -0.002, 0.0]]
    changing = run(None, cs)
    assert changing != run(None, [cs[0]] * 3)
    assert changing == run(None, cs)


# ----------------------------------------------------------------------------- heating (Heat3D)

@swim
def test_heat3d_source_control_follows_the_reference():
    """``set_source`` before every step against the reference step with ``control={"source": q}``; a zero control
    on a step built with ``source_control`` gives the bits of the step without it."""
    from tests.checks import heat3d_lockstep
    from fluidcraft.cuda import heat3d
    from fluidcraft.ref import heat

    grid, bc, th, _ = heat3d_lockstep.c0_setup(32, 0.3, 667.0)
    dt = 0.25 / 32
    rng = np.random.default_rng(5)
    qs = [rng.uniform(0.0, 2.0) * np.exp(-((np.arange(grid.shape[2]) - 16.0) / 4.0) ** 2)[None, None, :]
          * np.ones(grid.shape) for _ in range(3)]
    dev = heat3d.Heat3D(grid, bc, th, dt, tol=1e-12, maxiter=300, source_control=True)
    dev.set_state(np.zeros(grid.shape))
    ref = jax.jit(lambda t, c: heat.make_step(grid, bc, th, dt, tol=1e-12, maxiter=300)(t, None, None, control=c))
    t = jnp.zeros(grid.shape)
    free = np.asarray(th.free, dtype=bool)          # the cells with an unknown (the ghost layers are filled apart)
    for q in qs:
        dev.set_source(q)
        dev.step(1)
        t, _ = ref(t, {"source": jnp.asarray(q)})
        want = np.asarray(t)[free]
        assert float(np.max(np.abs(dev.state()[free] - want))) <= 1e-9 * float(np.max(np.abs(want)))
    a = heat3d.Heat3D(grid, bc, th, dt, tol=1e-12, maxiter=300)
    b = heat3d.Heat3D(grid, bc, th, dt, tol=1e-12, maxiter=300, source_control=True)
    b.set_source(0.0)
    for dv in (a, b):
        dv.set_state(np.zeros(grid.shape))
        dv.step(3)
    assert np.array_equal(a.state(), b.state())


# ----------------------------------------------------------------------------- inflow on the 3D core

@rigid
def test_rigid_follows_the_reference_under_an_inflow_control():
    """``set_inflow((start, end))`` before every step against the reference's ``control={"inflow": (start, end)}``:
    the free sphere in the channel of V1 (``channel_factor``), an inflow factor that changes every step."""
    from tests.checks import rigid3d_lockstep
    from fluidcraft.cuda.rigid3d import Rigid3D, sphere_sdf
    from fluidcraft.ref.free_body import RigidBody, initial_extra, make_coupled_step

    steps = 3
    grid, bc, radius, xc, s, force, g, conv, u0 = rigid3d_lockstep.case_setup("channel_factor")
    pairs = [(1.0, 1.1), (1.1, 0.95), (0.95, 1.2)]
    step = jax.jit(make_coupled_step(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, RigidBody(sphere_sdf(radius), s, force), None,
                                     eps_cells=1.0, tol=1e-10, bc=bc, convection=conv, inflow_factor=g))
    state = (u0, jnp.zeros(grid.shape), tuple(jnp.asarray(v) for v in xc), jnp.zeros(6), jnp.zeros(6),
             initial_extra(grid, 6, solved=6))
    dev = Rigid3D(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, bc, radius=radius, xc=xc, density_ratio=s, force=force, convection=conv,
                  inflow_factor=g, factor_steps=steps, mg_dtype=np.float64)
    dev.set_state(tuple(np.asarray(a) for a in u0), xc=xc)
    for pair in pairs:
        state = step(state, {"inflow": jnp.asarray(pair)})
        dev.set_inflow(pair)
        dev.advance(1)
        u, _ = dev.state()
        b = dev.body()
        for got, want in ((u, state[0]), (b["q"], state[3])):
            for x, y in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want)):
                y = np.asarray(y)
                assert float(np.max(np.abs(np.asarray(x) - y))) <= rigid3d_lockstep.FP64_TOL * max(float(np.max(np.abs(y))), 1e-300)


@rigid
def test_inflow_control_with_jumps_and_a_table_of_one_row():
    """A table of one row (every step reads it) and factors that jump between steps, the device stepped without a
    read until the end: the sphere's velocity and the field against the reference."""
    from tests.checks import rigid3d_lockstep
    from fluidcraft.cuda.rigid3d import Rigid3D, sphere_sdf
    from fluidcraft.ref.free_body import RigidBody, initial_extra, make_coupled_step

    grid, bc, radius, xc, s, force, g, conv, u0 = rigid3d_lockstep.case_setup("channel_factor")
    pairs = [(1.0, 1.0), (1.3, 1.3), (0.8, 1.1), (1.1, 1.1), 1.25]
    step = jax.jit(make_coupled_step(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, RigidBody(sphere_sdf(radius), s, force), None,
                                     eps_cells=1.0, tol=1e-10, bc=bc, convection=conv, inflow_factor=g))
    state = (u0, jnp.zeros(grid.shape), tuple(jnp.asarray(v) for v in xc), jnp.zeros(6), jnp.zeros(6),
             initial_extra(grid, 6, solved=6))
    dev = Rigid3D(grid, rigid3d_lockstep.NU, rigid3d_lockstep.DT, bc, radius=radius, xc=xc, density_ratio=s, force=force, convection=conv,
                  inflow_factor=g, factor_steps=1, mg_dtype=np.float64)
    dev.set_state(tuple(np.asarray(a) for a in u0), xc=xc)
    for pair in pairs:
        state = step(state, {"inflow": jnp.asarray(pair)})
        dev.set_inflow(pair)
        dev.advance(1)
    u, _ = dev.state()
    b = dev.body()
    for got, want in ((u, state[0]), (b["q"], state[3]), (b["xc"], jnp.stack(state[2]))):
        for x, y in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want)):
            y = np.asarray(y)
            assert float(np.max(np.abs(np.asarray(x) - y))) <= 1e-9 * max(float(np.max(np.abs(y))), 1e-300)


# ----------------------------------------------------------------------------- gait control

def _eel_translation(res: int = 16):
    """K4's eel at ``res`` cells per length with the recoil of translation only (a driven gait needs it)."""
    import dataclasses

    from fluidcraft.cases.common import eel_setup_3d as k4
    from fluidcraft.ref import swimmer3d

    gait, t0, frac, yaw = k4.STARTS[0]
    s = k4.setup(gait, res)
    sw = dataclasses.replace(s["sw"], recoil="translation")
    measure = swimmer3d.make_measure(s["grid"], sw, eps=s["eps_cells"] * s["h"])
    return k4, s, sw, measure, t0, [f * b for f, b in zip(frac, s["box"])], yaw


# ----------------------------------------------------------------------------- the Env on both backends

@rigid
def test_env_device_follows_the_reference_backend():
    """The same actions on the two hinged leaflets through Env on the CUDA layer and on the reference layer."""
    from pathlib import Path

    from tests.checks import rigid3d_lockstep
    from fluidcraft.env import Env

    manifest = Path(__file__).resolve().parents[2] / "cases" / "compose-two-leaflets" / "compose.toml"
    dev = Env.from_composition(manifest, backend="device")
    ref = Env.from_composition(manifest, backend="reference")
    dev.reset(seed=4)
    ref.reset(seed=4)
    rng = np.random.default_rng(9)
    for k in range(4):
        action = {"torque": rng.uniform(-0.05, 0.05, size=2)} if k != 2 else {}
        a, b = dev.step(action), ref.step(action)
        for key in ("u", "theta", "q", "torque"):
            x, y = np.asarray(a[key]), np.asarray(b[key])
            assert float(np.max(np.abs(x - y))) <= rigid3d_lockstep.FP64_TOL * max(float(np.max(np.abs(y))), 1e-300), (k, key)


# ----------------------------------------------------------------------------- gait control on Swim3D and Deform3D

def _swim_gait(rates, force=None, env=False):
    """Swim3D (32 cells per length: its axes 1 and 2 multiples of 32) with the gait rate of each step (None: left
    as it is), directly or through Env.from_device (None: the gait left out of the action)."""
    from fluidcraft.env import Env
    from fluidcraft.cuda import swim3d

    k4, s, sw, measure, t0, xc, yaw = _eel_translation(32)

    def make():
        st = swim3d.Swim3D(s["grid"], sw, measure, k4.NU, s["dt"], len(rates) + 1, dofs=4, t0=t0, weak_link=k4.WEAK)
        st.set_state(u=k4.flow_3d(s["grid"]), xc=xc, yaw=yaw, step=0)
        return st

    if env:
        e = Env.from_device(make)
        assert set(e.action_space) == {"force", "gait"}
        e.reset()
        for r in rates:
            e.step({} if r is None else {"gait": r, "force": force})
        return e._twins[0].module
    st = make()
    for r in rates:
        if r is not None:
            st.set_gait(r)
        st.advance(1)
    return st


@swim
def test_swim3d_gait_rate_one_is_the_plain_table():
    plain = _swim_gait([None] * 3).state()
    ruled = _swim_gait([1.0, 1.0, 1.0]).state()
    for key in ("u", "q", "xc"):
        for x, y in zip(jax.tree_util.tree_leaves(ruled[key]), jax.tree_util.tree_leaves(plain[key])):
            x, y = np.asarray(x), np.asarray(y)
            assert float(np.max(np.abs(x - y))) <= 1e-12 * max(float(np.max(np.abs(y))), 1e-300), key


@swim
def test_swim3d_follows_the_reference_under_a_changing_gait():
    """Swim3D, the swimmer of the compositions, under gait rates that change every step against the reference's
    deforming step with control={"gait": rate}, within the bound of the device-against-reference tests of the swimmers (1e-6)."""
    from fluidcraft.cuda import swim3d
    from fluidcraft.ref.free_body import DeformingBody, make_coupled_step

    rates = [1.3, 0.7, 1.6]
    k4, s, sw, measure, t0, xc, yaw = _eel_translation(32)
    grid = s["grid"]
    step = jax.jit(make_coupled_step(grid, k4.NU, s["dt"], DeformingBody(measure, 1.0, (0.0,) * 4, sigma=True,
                                                                         weak_link=k4.WEAK), None, tol=1e-10))
    zeros = jnp.zeros(grid.shape)
    state = (tuple(jnp.asarray(c) for c in k4.flow_3d(grid)), zeros, tuple(jnp.asarray(float(c)) for c in xc),
             jnp.zeros(4), jnp.zeros(4), jnp.asarray(float(yaw)), jnp.asarray(float(t0)))
    st = swim3d.Swim3D(grid, sw, measure, k4.NU, s["dt"], len(rates) + 1, dofs=4, t0=t0, weak_link=k4.WEAK)
    st.set_state(u=k4.flow_3d(grid), xc=xc, yaw=yaw, step=0)
    assert "gait" in st.controls
    for r in rates:
        state = step(state, {"gait": jnp.asarray(r)})
        st.set_gait(r)
        st.advance(1)
        got = st.state()
        for x, y in ((got["u"], state[0]), (got["q"], state[3])):
            for a, b in zip(jax.tree_util.tree_leaves(x), jax.tree_util.tree_leaves(y)):
                b = np.asarray(b)
                err = float(np.max(np.abs(np.asarray(a) - b)))
                assert err <= 1e-6 * max(float(np.max(np.abs(b))), 1e-12), (r, err)


@swim
def test_env_from_device_drives_the_swimmer_gait():
    """The same gait and force through Env.from_device as by the module's own setters gives the same bits; a step
    whose action leaves both out takes no force and the gait at rate one."""
    f = [0.01, -0.005, 0.0, 0.002]
    rates = [1.3, None, 0.7]
    via = _swim_gait(rates, f, env=True).state()
    from fluidcraft.cuda import swim3d  # noqa: F401  (the direct run, step by step)

    k4, s, sw, measure, t0, xc, yaw = _eel_translation(32)
    st = swim3d.Swim3D(s["grid"], sw, measure, k4.NU, s["dt"], len(rates) + 1, dofs=4, t0=t0, weak_link=k4.WEAK)
    st.set_state(u=k4.flow_3d(s["grid"]), xc=xc, yaw=yaw, step=0)
    for r in rates:
        st.set_control([0.0] * 4 if r is None else f)
        st.set_gait(1.0 if r is None else r)
        st.advance(1)
    direct = st.state()
    assert _bits(via["u"], via["phi"], via["xc"], via["q"]) == _bits(direct["u"], direct["phi"], direct["xc"],
                                                                     direct["q"])


deform = pytest.mark.skipif(not c3.available() or not hasattr(c3.extension(), "Deform"),
                            reason="the CUDA extension _fluidcraft_step3d with Deform is not available")


def _heart(rates, steps=3):
    """The left heart's deforming wall (bench lv, level dev) from rest at 0.145 of the cycle, on the device with the
    gait rate of each step (None: no control)."""
    from fluidcraft.cases.bodies import idealized_left_ventricle_3d

    geo, dev = idealized_left_ventricle_3d.device_solver("dev", t0=0.145 * idealized_left_ventricle_3d.T + idealized_left_ventricle_3d.time_step(idealized_left_ventricle_3d.geometry("dev")["h"]))
    grid = geo["grid"]
    dev.set_state(tuple(np.zeros(grid.shape) for _ in range(3)), None, 0.145 * idealized_left_ventricle_3d.T, 0)
    for r in rates[:steps]:
        if r is not None:
            dev.set_gait(r)
        dev.advance(1)
    return dev


@deform
def test_deform3d_gait_rate_one_is_the_plain_motion():
    a, _ = _heart([None] * 2, 2).state()
    b, _ = _heart([1.0] * 2, 2).state()
    scale = max(float(np.max(np.abs(c))) for c in a)
    assert max(float(np.max(np.abs(x - y))) for x, y in zip(b, a)) <= 1e-14 * scale


@deform
def test_deform3d_follows_the_reference_under_a_changing_gait():
    """The heart beating faster, slower, faster (gait rates per step) on the device against the reference's deforming
    step with control={"gait": rate}; the device measures the same function at the same gait state, so the bound is
    the lockstep's of tests/suite/test_cuda_deform3d.py, widened to 1e-10 for the two compilations of the measure."""
    from fluidcraft.cases.bodies import idealized_left_ventricle_3d

    rates = [1.4, 0.6, 1.2]
    geo, step = idealized_left_ventricle_3d.reference_step("dev")
    grid = geo["grid"]
    dev = _heart([], 0)
    assert dev.controls == {"gait": ()}
    u, phi, z = tuple(jnp.zeros(grid.shape) for _ in range(3)), jnp.zeros(grid.shape), jnp.asarray(0.145 * idealized_left_ventricle_3d.T)
    plain = _heart([None] * 3)
    for r in rates:
        u, phi, out = step(u, phi, z, control={"gait": jnp.asarray(r)})
        z = out["t1"]
        dev.set_gait(r)
        dev.advance(1)
    got, _ = dev.state()
    scale = max(float(np.max(np.abs(np.asarray(c)))) for c in u)
    err = max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in zip(got, u))
    assert err <= 1e-10 * scale, err
    assert abs(dev._gait_state - float(z)) <= 1e-15 * abs(float(z))
    moved = max(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))) for x, y in zip(got, plain.state()[0]))
    assert moved >= 1e-3 * scale                     # the gait reached the step
