"""Gait control: the deforming body's gait state driven from outside (``control={"gait": rate}``).

The state's ``t`` is the swimmer's gait state (the time, or a vector its midline reads); the control sets its rate,
held over the step. Checks (CPU, float64): a rate of 1 is the step without control bit for bit; a rate of 2 on a
gait equals the gait twice as fast; a gait of (phase, amplitude) with the amplitude held equals the fixed swimmer; a
changing amplitude keeps the field's momentum at zero (a neutrally buoyant, force-free swimmer); wrong shapes are
refused; in 3D the full recoil is refused with a driven gait and a rate of 1 is the step without control to round-off;
the swimmer's displacement has a gradient with respect to a sequence of gait rates that agrees with central
differences. A deforming part (:mod:`fluidcraft.ref.prescribed_deforming`) takes a scalar rate: 1 is the step without control
bit for bit, a rate r is the motion r times as fast, 0 stands still.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref import adjoint, swimmer2d
from fluidcraft.ref.free_body import DeformingBody, make_coupled_step
from fluidcraft.ref.grid import Grid

N, LENGTH, DT, NU = 48, 3.0, 0.01, 1e-3


def _bits(tree):
    return [np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(tree)]


def _swimmer(angle, times=None, poisson=None):
    grid = Grid((N, N), LENGTH / N)
    s = np.linspace(0.0, 1.0, 81)
    w = 0.08 * np.sqrt(np.abs(np.sin(np.pi * s)))
    w[0] = w[-1] = 0.0
    sw = swimmer2d.Swimmer2D(s, w, swimmer2d.angle_midline(angle))
    measure = swimmer2d.make_measure(grid, sw, grid.h, times=times)
    return grid, make_coupled_step(grid, NU, DT, DeformingBody(measure, 1.0, (0.0, 0.0, 0.0)), None,
                                   diagnostics=True, poisson=poisson)


def _state(grid, t0):
    zeros = jnp.zeros(grid.shape)
    return ((zeros, zeros), zeros, (jnp.asarray(0.5 * LENGTH), jnp.asarray(0.5 * LENGTH)),
            jnp.zeros(3), jnp.zeros(3), jnp.asarray(0.0), jnp.asarray(t0))


def _run(step, state, nsteps, rates=None):
    run = jax.jit(lambda s, c: step(s, c) if c is not None else step(s))
    infos = []
    for k in range(nsteps):
        state, info = run(state, None if rates is None else {"gait": jnp.asarray(rates[k])})
        infos.append(info)
    return state, infos


def wave(s, t):
    return 0.6 * jnp.sin(2.0 * jnp.pi * (s - t))


def test_rate_one_is_the_step_without_control():
    grid, step = _swimmer(wave)
    a, _ = _run(step, _state(grid, 0.0), 3)
    b, _ = _run(step, _state(grid, 0.0), 3, [1.0] * 3)
    assert _bits(a) == _bits(b)


def test_rate_two_is_the_gait_twice_as_fast():
    grid, step_a = _swimmer(wave)
    _, step_b = _swimmer(lambda s, t: wave(s, 2.0 * t))
    a, _ = _run(step_a, _state(grid, 0.0), 3, [2.0] * 3)
    b, _ = _run(step_b, _state(grid, 0.0), 3)
    for x, y in zip(jax.tree_util.tree_leaves(a[:6]), jax.tree_util.tree_leaves(b[:6])):
        x, y = np.asarray(x), np.asarray(y)
        assert float(np.max(np.abs(x - y))) <= 1e-11 * max(float(np.max(np.abs(y))), 1e-12)
    assert abs(float(a[6]) - 2.0 * float(b[6])) <= 1e-14


def _amp(s, z):
    return z[1] * jnp.sin(2.0 * jnp.pi * (s - z[0]))


AMP_TIMES = [np.array([p, a]) for p in np.linspace(0.0, 1.0, 17) for a in (0.0, 0.6, 1.0)]


def test_amplitude_state_held_equals_the_fixed_swimmer():
    grid, step_a = _swimmer(_amp, times=AMP_TIMES)
    _, step_b = _swimmer(wave)
    zstate = _state(grid, 0.0)[:6] + (jnp.asarray([0.0, 0.6]),)
    a, _ = _run(step_a, zstate, 3, [np.array([1.0, 0.0])] * 3)
    b, _ = _run(step_b, _state(grid, 0.0), 3)
    for x, y in zip(jax.tree_util.tree_leaves(a[:6]), jax.tree_util.tree_leaves(b[:6])):
        x, y = np.asarray(x), np.asarray(y)
        assert float(np.max(np.abs(x - y))) <= 1e-11 * max(float(np.max(np.abs(y))), 1e-12)


def test_changing_amplitude_keeps_the_momentum_zero():
    grid, step = _swimmer(_amp, times=AMP_TIMES)
    zstate = _state(grid, 0.0)[:6] + (jnp.asarray([0.0, 0.3]),)
    rates = [np.array([1.0, 8.0]), np.array([1.0, 8.0]), np.array([1.5, -4.0]), np.array([0.5, 0.0])]
    final, infos = _run(step, zstate, len(rates), rates)
    for info in infos:
        assert float(np.max(np.abs(np.asarray(info["momentum"])))) < 1e-12
        assert np.all(np.isfinite(np.asarray(info["frame_velocity"])))
    assert np.allclose(np.asarray(final[6]), [0.0 + DT * 4.0, 0.3 + DT * 12.0], atol=1e-14)
    assert float(np.max(np.abs(np.asarray(final[3])))) > 1e-5        # it swims


def test_wrong_gait_shapes_are_refused():
    grid, step = _swimmer(wave)
    with pytest.raises(ValueError, match="gait state"):
        step(_state(grid, 0.0), {"gait": jnp.asarray([1.0, 0.0])})


def test_3d_full_recoil_is_refused_and_rate_one_is_the_plain_step():
    from fluidcraft.cases.common import eel_setup_3d
    from fluidcraft.ref import swimmer3d

    gait, t0, frac, yaw = eel_setup_3d.STARTS[0]
    s = eel_setup_3d.setup(gait, 16)
    with pytest.raises(ValueError, match="recoil"):
        swimmer3d.kinematics(s["sw"], 0.0, rate=1.0)
    sw = dataclasses.replace(s["sw"], recoil="translation")
    grid = s["grid"]
    measure = swimmer3d.make_measure(grid, sw, eps=s["eps_cells"] * s["h"])
    step = jax.jit(lambda st, c: make_coupled_step(grid, eel_setup_3d.NU, s["dt"], DeformingBody(measure, 1.0, (0.0,) * 4),
                                                   None)(st, c))
    zeros = jnp.zeros(grid.shape)
    xc = tuple(jnp.asarray(f * b) for f, b in zip(frac, s["box"]))
    st = ((zeros, zeros, zeros), zeros, xc, jnp.zeros(4), jnp.zeros(4), jnp.asarray(yaw), jnp.asarray(t0))
    a = step(st, None)
    b = step(st, {"gait": jnp.asarray(1.0)})
    # the rate enters the kinematics as an explicit tangent, compiled apart from the default: round-off (6.5e-16)
    for x, y in zip(jax.tree_util.tree_leaves(b), jax.tree_util.tree_leaves(a)):
        x, y = np.asarray(x), np.asarray(y)
        assert float(np.max(np.abs(x - y))) <= 1e-14 * max(float(np.max(np.abs(y))), 1e-300)


def test_gradient_with_respect_to_a_gait_sequence():
    """The swimmer's displacement after four steps against four rates of a scalar gait: the gradient through the
    deforming step (differentiable Poisson solves) agrees with central differences."""
    grid, step = _swimmer(wave, poisson=adjoint.solve_weighted_diff)

    def one(state, control):
        return step(state, control)[0]

    def displacement(rates):
        final, _ = adjoint.controlled_rollout(one, _state(grid, 0.2), {"gait": rates})
        return final[2][0] - 0.5 * LENGTH

    r0 = jnp.asarray([1.0, 1.2, 0.8, 1.1])
    d = jnp.asarray([0.5, -0.3, 0.2, 0.4])
    g = jax.jit(jax.grad(displacement))(r0)
    f = jax.jit(displacement)
    slope = float(jnp.sum(g * d))
    err = min(abs((float(f(r0 + e * d)) - float(f(r0 - e * d))) / (2.0 * e) - slope) for e in (1e-2, 1e-3, 1e-4))
    assert err <= 1e-6 * abs(slope), (slope, err)


# ----------------------------------------------------------------------------- deforming parts (ref.prescribed_deforming)

def _balloon(growth=0.5):
    """A sphere of fluid of radius 0.3 (1 + growth t), the material expanding uniformly, joined to a tube up to the
    outflow side (as tests/suite/test_prescribed_deforming.py)."""
    from fluidcraft.ref import boundary as bd
    from fluidcraft.ref import prescribed_deforming as dfm

    centre, r0, tube_r = (0.55, 0.5, 0.5), 0.3, 0.12

    def sphere(points, t):
        r = r0 * (1.0 + growth * t)
        rate = growth / (1.0 + growth * t)
        dx = [points[e] - centre[e] for e in range(3)]
        q = jnp.sqrt(dx[0] ** 2 + dx[1] ** 2 + dx[2] ** 2)
        qs = jnp.where(q > 0.0, q, 1.0)
        return r - q, tuple(-c / qs for c in dx), tuple(rate * c for c in dx)

    def tube(points, t):
        y, x = points[1] - centre[1], points[2] - centre[2]
        rho = jnp.sqrt(y * y + x * x)
        rs = jnp.where(rho > 0.0, rho, 1.0)
        zero = jnp.zeros_like(rho)
        radial = (tube_r - rho, (zero, -y / rs, -x / rs), (zero, zero, zero))
        axial = (points[0] - centre[0], (zero + 1.0, zero, zero), (zero, zero, zero))
        return dfm.intersect(lambda p, tt: radial, lambda p, tt: axial)(points, t)

    grid = Grid.bounded((24, 16, 16), 1.0 / 16.0)
    wall = bd.Side("wall")
    bc = ((wall, bd.Side("outflow", speed=1.0, backflow=True)), (wall, wall), (wall, wall))
    return grid, bc, dfm.union(sphere, tube)


def _part_run(growth, rates, nsteps=2):
    from fluidcraft.ref import prescribed_deforming as dfm

    grid, bc, part = _balloon(growth)
    step = jax.jit(dfm.make_deforming_step(grid, 0.01, 0.01, bc, part, convection="central", maxiter=200),
                   static_argnames=("precond",))
    u, phi, t = tuple(jnp.zeros(grid.shape) for _ in range(3)), jnp.zeros(grid.shape), jnp.asarray(0.0)
    for k in range(nsteps):
        ctl = None if rates is None else {"gait": jnp.asarray(rates[k])}
        u, phi, out = step(u, phi, t, control=ctl)
        t = out["t1"]
    return u, phi, t, out


def test_part_rate_one_is_the_step_without_control():
    a, b = _part_run(0.5, None), _part_run(0.5, [1.0, 1.0])
    assert _bits(a[:3]) == _bits(b[:3])


def test_part_at_rate_r_is_the_motion_r_times_as_fast():
    """A balloon growing at 0.5 per unit time driven at rate 1.6 is the balloon growing at 0.8 (its gait state is the
    time scaled by 1.6, its surface velocity scaled by 1.6): equal to round-off."""
    u, phi, t, _ = _part_run(0.5, [1.6, 1.6])
    u2, phi2, t2, _ = _part_run(0.8, None)
    assert abs(float(t) - 1.6 * float(t2)) <= 1e-15
    scale = max(float(jnp.max(jnp.abs(c))) for c in u2)
    assert scale > 1e-3
    assert max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(u, u2)) <= 1e-12 * scale


def test_part_at_rate_zero_stands_still():
    from fluidcraft.ref import prescribed_deforming as dfm

    u, phi, t, out = _part_run(0.5, [0.0, 0.0])
    assert float(t) == 0.0
    assert all(float(jnp.max(jnp.abs(b))) == 0.0 for b in out["imm"].body)
    grid, bc, part = _balloon(0.5)
    step = dfm.make_deforming_step(grid, 0.01, 0.01, bc, part, convection="central", maxiter=200)
    assert step.controls == {"gait": ()}
    with pytest.raises(ValueError, match="scalar rate"):
        step(*(tuple(jnp.zeros(grid.shape) for _ in range(3)), jnp.zeros(grid.shape)), 0.0,
             control={"gait": jnp.ones(2)})
    with pytest.raises(ValueError, match="unknown control"):
        step(*(tuple(jnp.zeros(grid.shape) for _ in range(3)), jnp.zeros(grid.shape)), 0.0, control={"force": 1.0})
