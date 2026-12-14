"""Control inputs of the reference steps (fluidcraft.ref.control), batched environments of any controlled step
(fluidcraft.env.StepEnvs) and gradients with respect to a control sequence (adjoint.controlled_rollout).

Checks: a control equal to the body's own input gives the same step bit for bit (a torque or force in the control
against the same value in the body, an inflow control against a constant inflow factor, a prescribed pose in the
control against the body's motion functions); a control changes the step; unknown names are refused; every member
of a batch equals its single run; the gradient with respect to a sequence of torques agrees with central
differences.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import cylinder_added_mass_2d
from fluidcraft.env import StepEnvs
from fluidcraft.ref import adjoint, swimmer2d, boundary
from fluidcraft.ref.boundary import Side
from fluidcraft.ref.free_body import DeformingBody, RigidBody, Walls, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.hinged import Hinge, initial_state, make_hinged_step
from fluidcraft.ref.prescribed_rigid import PrescribedBody, make_prescribed_step

NX, NY = 48, 24
H = 1.0 / NY
NU = 0.01
DT = 0.25 * H
HINGE, ARM = (0.8, 0.75), 0.25


def _grid():
    return Grid.bounded((NX, NY), H, align=8)


def _bc():
    return ((Side("inflow", lambda q: (4.0 * q[1] * (1.0 - q[1]), np.zeros_like(q[1]))),
             Side("outflow", speed=2.0 / 3.0)), (Side("wall"), Side("wall")))


def _disc(radius):
    def sdf(points, xc):
        dx, dy = points[0] - xc[0], points[1] - xc[1]
        r = jnp.sqrt(dx * dx + dy * dy + 1e-300)
        return r - radius, (dx / r, dy / r)
    return sdf


def _initial():
    grid = _grid()
    y = grid.faces(0)[1]
    return boundary.make_fill(grid, _bc())((jnp.asarray(4.0 * y * (1.0 - y)), jnp.zeros(grid.shape)))


def _arm_disc(points, angle):
    xc = (HINGE[0] + ARM * jnp.sin(angle), HINGE[1] - ARM * jnp.cos(angle))
    return _disc(0.12)(points, xc)


def _hinged(torque=0.0, inflow_factor=None, nu=NU, poisson=None, convection="central"):
    return make_hinged_step(_grid(), nu, DT, [Hinge(_arm_disc, HINGE, None, 1.3, torque=torque)], bc=_bc(),
                            tol=1e-12, inflow_factor=inflow_factor, convection=convection, poisson=poisson)


def _bits(tree):
    return [np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(tree)]


def _march(step, state, nsteps, control=None):
    run = jax.jit(lambda s, c: step(s, c) if c is not None else step(s))
    for _ in range(nsteps):
        state = run(state, control)
    return state


# ----------------------------------------------------------------------------- hinged body

def test_hinged_torque_control_equals_the_body_torque():
    state = initial_state(_grid(), [0.0], _initial())
    a = _march(_hinged(torque=0.4), state, 4)
    b = _march(_hinged(), state, 4, {"torque": jnp.asarray([0.4])})
    assert _bits(a) == _bits(b)
    c = _march(_hinged(), state, 4)
    assert float(b[3][0]) > float(c[3][0])          # a positive torque turns the arm faster that way


def test_hinged_inflow_control_equals_a_constant_factor():
    state = initial_state(_grid(), [0.0], _initial())
    a = _march(_hinged(inflow_factor=lambda t: 0.8), state, 4)
    b = _march(_hinged(), state, 4, {"inflow": jnp.asarray(0.8)})
    assert _bits(a) == _bits(b)


def test_unknown_control_names_and_wrong_shapes_are_refused():
    state = initial_state(_grid(), [0.0], _initial())
    with pytest.raises(ValueError, match="unknown control"):
        _hinged()(state, {"force": jnp.asarray([1.0])})
    with pytest.raises(ValueError, match="needs shape"):
        _hinged()(state, {"torque": jnp.asarray(0.4)})          # one torque per hinge, not a scalar
    with pytest.raises(ValueError, match="scalar or a pair"):
        _hinged()(state, {"inflow": jnp.asarray([1.0, 1.0, 1.0])})


def test_bounded_inflow_control_held_and_ramped():
    """Held: equal to a constant inflow factor bit for bit. Ramped (start, end): equal to a linear inflow factor
    evaluated at the start and the end of the step."""
    from fluidcraft.ref import bdim
    from fluidcraft.ref.boundary import make_bounded_immersed_step

    grid = _grid()
    imm = bdim.measure(grid, lambda q: _disc(0.12)(q, (0.5, 0.5)),
                       lambda q: (np.zeros_like(q[0]), np.zeros_like(q[0])))
    plain = make_bounded_immersed_step(grid, NU, DT, _bc(), tol=1e-12, convection="central")
    const = make_bounded_immersed_step(grid, NU, DT, _bc(), tol=1e-12, convection="central",
                                       inflow_factor=lambda t: 0.8)
    a = jax.jit(lambda u, phi: const(u, phi, imm, "mg", 0.0))(_initial(), jnp.zeros(grid.shape))
    b = jax.jit(lambda u, phi: plain(u, phi, imm, inflow=jnp.asarray(0.8)))(_initial(), jnp.zeros(grid.shape))
    assert _bits(a[:2]) == _bits(b[:2])
    lin = make_bounded_immersed_step(grid, NU, DT, _bc(), tol=1e-12, convection="central",
                                     inflow_factor=lambda t: 0.8 + 3.0 * t)
    t0 = 2.0 * DT
    c = jax.jit(lambda u, phi: lin(u, phi, imm, "mg", t0))(_initial(), jnp.zeros(grid.shape))
    d = jax.jit(lambda u, phi: plain(u, phi, imm, inflow=jnp.asarray([0.8 + 3.0 * t0, 0.8 + 3.0 * (t0 + DT)])))(
        _initial(), jnp.zeros(grid.shape))
    _close(d[:2], c[:2], rel=1e-13)


def test_coupled_inflow_control_on_a_bounded_grid():
    from fluidcraft.ref.free_body import initial_extra

    def build(factor):
        return make_coupled_step(_grid(), NU, DT, RigidBody(_disc(0.1), 1.5, (0.0, -0.5, 0.0)), None, bc=_bc(),
                                 tol=1e-12, inflow_factor=factor, convection="central")

    s0 = (_initial(), jnp.zeros(_grid().shape), (jnp.asarray(0.6), jnp.asarray(0.5)), jnp.zeros(3), jnp.zeros(3),
          initial_extra(_grid(), 3, solved=3))
    a = _march(build(lambda t: 0.8), s0, 3)
    b = _march(build(None), s0, 3, {"inflow": jnp.asarray(0.8)})
    assert _bits(a) == _bits(b)


# ----------------------------------------------------------------------------- free rigid body

def _free_disc(points, xc):
    dx, dy = points[0] - xc[0], points[1] - xc[1]
    r = jnp.sqrt(dx * dx + dy * dy + 1e-300)
    return r - cylinder_added_mass_2d.R, (dx / r, dy / r)


def _cavity(force):
    grid = Grid((32, 32), cylinder_added_mass_2d.BOX / 32)
    step = make_coupled_step(grid, cylinder_added_mass_2d.NU, 0.01, RigidBody(_free_disc, 0.5, force),
                             Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity), tol=1e-12)
    zeros = jnp.zeros(grid.shape)
    v0 = jnp.asarray([0.05, -0.02, 0.0])
    state = ((zeros, zeros), zeros, (jnp.asarray(cylinder_added_mass_2d.CENTRE[0]), jnp.asarray(cylinder_added_mass_2d.CENTRE[1])), v0, v0)
    return step, state


def test_coupled_force_control_equals_the_body_force():
    f = (cylinder_added_mass_2d.FORCE, 0.3 * cylinder_added_mass_2d.FORCE, 0.0)
    step_a, state = _cavity(f)
    step_b, _ = _cavity((0.0, 0.0, 0.0))
    a = _march(step_a, state, 4)
    b = _march(step_b, state, 4, {"force": jnp.asarray(f)})
    assert _bits(a) == _bits(b)
    c = _march(step_b, state, 4)
    assert float(b[3][0]) > float(c[3][0])


def test_coupled_inflow_control_needs_a_bounded_grid():
    step, state = _cavity((0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="bounded grid"):
        step(state, {"inflow": 1.0})


# ----------------------------------------------------------------------------- deforming body (2D swimmer)

def _swimmer(force):
    n, length = 48, 3.0
    grid = Grid((n, n), length / n)
    s = np.linspace(0.0, 1.0, 81)
    w = 0.08 * np.sqrt(np.abs(np.sin(np.pi * s)))
    w[0] = w[-1] = 0.0
    sw = swimmer2d.Swimmer2D(s, w, swimmer2d.angle_midline(lambda s, t: 0.6 * jnp.sin(2.0 * jnp.pi * (s - t))))
    step = make_coupled_step(grid, 1e-3, 0.01, DeformingBody(swimmer2d.make_measure(grid, sw, grid.h), 1.0, force),
                             None)
    zeros = jnp.zeros(grid.shape)
    state = ((zeros, zeros), zeros, (jnp.asarray(0.5 * length), jnp.asarray(0.5 * length)),
             jnp.zeros(3), jnp.zeros(3), jnp.asarray(0.0), jnp.asarray(0.0))
    return step, state


def test_deforming_force_control_equals_the_body_force():
    f = (0.02, -0.01, 0.0)
    step_a, state = _swimmer(f)
    step_b, _ = _swimmer((0.0, 0.0, 0.0))
    a = _march(step_a, state, 3)
    b = _march(step_b, state, 3, {"force": jnp.asarray(f)})
    assert _bits(a) == _bits(b)
    c = _march(step_b, state, 3)
    assert float(b[3][0]) > float(c[3][0])


# ----------------------------------------------------------------------------- prescribed motion

def test_prescribed_pose_control_equals_the_body_motion():
    amp, w, om = 0.05, 2.0 * math.pi, 0.5
    position = lambda t: (jnp.asarray(0.5), 0.5 + amp * jnp.sin(w * t))
    velocity = lambda t: jnp.stack([0.0 * t, amp * w * jnp.cos(w * t), om + 0.0 * t])
    step = make_prescribed_step(_grid(), NU, DT, _bc(), PrescribedBody(_disc(0.12), position, velocity),
                                tol=1e-12, convection="central")
    run_a = jax.jit(lambda u, phi, t: step(u, phi, t))
    run_b = jax.jit(lambda u, phi, t, c: step(u, phi, t, control=c))
    ua = ub = _initial()
    pa = pb = jnp.zeros(_grid().shape)
    for k in range(3):
        t = jnp.asarray(k * DT)
        ua, pa, oa = run_a(ua, pa, t)
        ctl = {"position": jnp.stack(position(t + DT)), "velocity": velocity(t + DT)}
        ub, pb, ob = run_b(ub, pb, t, ctl)
    assert _bits((ua, pa, oa)) == _bits((ub, pb, ob))


def test_prescribed_orientation_control_equals_the_body_motion():
    def turned(points, xc, angle):        # an ellipse turned by angle
        c, s = jnp.cos(angle), jnp.sin(angle)
        dx, dy = points[0] - xc[0], points[1] - xc[1]
        x, y = c * dx + s * dy, -s * dx + c * dy
        r = jnp.sqrt((x / 0.14) ** 2 + (y / 0.09) ** 2 + 1e-300)
        gx, gy = x / 0.14 ** 2 / r, y / 0.09 ** 2 / r
        g = jnp.sqrt(gx * gx + gy * gy)
        return (r - 1.0) / g, ((c * gx - s * gy) / g, (s * gx + c * gy) / g)

    om = 2.0
    body = PrescribedBody(turned, lambda t: (jnp.asarray(0.5), jnp.asarray(0.5)),
                          lambda t: jnp.stack([0.0 * t, 0.0 * t, om + 0.0 * t]), orientation=lambda t: om * t)
    step = make_prescribed_step(_grid(), NU, DT, _bc(), body, tol=1e-12, convection="central")
    run_a = jax.jit(lambda u, phi, t: step(u, phi, t))
    run_b = jax.jit(lambda u, phi, t, c: step(u, phi, t, control=c))
    ua = ub = _initial()
    pa = pb = jnp.zeros(_grid().shape)
    for k in range(2):
        t = jnp.asarray(k * DT)
        ua, pa, oa = run_a(ua, pa, t)
        ub, pb, ob = run_b(ub, pb, t, {"orientation": om * (t + DT)})
    assert _bits((ua, pa, oa)) == _bits((ub, pb, ob))


# ----------------------------------------------------------------------------- batched environments

def _make_env(params):
    step = _hinged(nu=params["nu"])

    def one(state, control):
        new = step(state, control)
        return new, {"theta": new[2][0], "omega": new[3][0], "torque": new[4]["torque"][0]}

    return one


def _close(got, want, rel=1e-12):
    for x, y in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want)):
        x, y = np.asarray(x), np.asarray(y)
        if np.issubdtype(y.dtype, np.integer):
            assert np.array_equal(x, y), (x, y)
        else:
            assert float(np.max(np.abs(x - y))) <= rel * max(float(np.max(np.abs(y))), 1e-300)


def test_step_envs_match_single_runs():
    """Different viscosities and torques that change between calls; every leaf of the state, the step's record
    (time, step count, CG counts, the fluid's torque) included, equals the member's own run."""
    n, k = 3, 2
    torques = [np.array([[-0.3], [0.0], [0.5]]), np.array([[0.2], [-0.4], [0.1]])]
    nus = np.array([0.01, 0.012, 0.015])
    state = initial_state(_grid(), [0.0], _initial())
    envs = StepEnvs(_make_env, n, control_steps=k)
    envs.reset(state, {"nu": nus})
    obs = None
    for tq in torques:
        obs = envs.step({"torque": jnp.asarray(tq)})
    assert obs["theta"].shape == (n, k)
    for e in range(n):
        single = state
        for tq in torques:
            single = _march(_hinged(nu=float(nus[e])), single, k, {"torque": jnp.asarray(tq[e])})
        got = jax.tree_util.tree_map(lambda x: x[e], envs.state)
        _close((got[0], got[2], got[3]), (single[0], single[2], single[3]))
        # the potential in the fluid; inside the disc its cells are barely linked to the rest and set by rounding
        x, y = _grid().centres()
        th = float(single[2][0])
        fluid = np.hypot(x - HINGE[0] - ARM * np.sin(th), y - HINGE[1] + ARM * np.cos(th)) > 0.12 + 2.0 * H
        _close(np.asarray(got[1])[fluid], np.asarray(single[1])[fluid])
        _close({k_: v for k_, v in got[4].items() if k_ != "res"},
               {k_: v for k_, v in single[4].items() if k_ != "res"})
        # the CG residuals sit at the tolerance (1e-12) and are set by rounding: compared far below it
        assert float(jnp.max(jnp.abs(got[4]["res"] - single[4]["res"]))) <= 1e-15
    assert len({float(obs["omega"][e, -1]) for e in range(n)}) == n
    assert envs.healthy().tolist() == [True] * n


def test_step_envs_reset_where_and_one_environment():
    state = initial_state(_grid(), [0.0], _initial())
    envs = StepEnvs(_make_env, 2)
    envs.reset(state, {"nu": 0.01})
    envs.step({"torque": jnp.asarray([[0.3], [0.3]])})
    moved = envs.state
    envs.reset_where(np.array([True, False]), state)
    _close(jax.tree_util.tree_map(lambda x: x[0], envs.state), jax.tree_util.tree_map(jnp.asarray, state))
    _close(jax.tree_util.tree_map(lambda x: x[1], envs.state), jax.tree_util.tree_map(lambda x: x[1], moved))
    one = StepEnvs(_make_env, 1)                        # n = 1 with one hinge: shapes are not guessed
    one.reset(state, {"nu": 0.01})
    obs = one.step({"torque": jnp.asarray([[0.3]])})
    assert obs["theta"].shape == (1, 1)
    _close(jax.tree_util.tree_map(lambda x: x[0], one.state), _march(_hinged(), state, 1, {"torque": jnp.asarray([0.3])}))
    with pytest.raises(ValueError, match="leading axis"):
        one.step({"torque": jnp.asarray([0.3, 0.1])})   # (2,) is neither a scalar nor one entry per environment


# ----------------------------------------------------------------------------- gradient through a control sequence

NSTEPS = 6


def _objective(torques, segment=None):
    step = _hinged(poisson=adjoint.solve_weighted_diff)
    state = initial_state(_grid(), [0.0], _initial())
    final, omega = adjoint.controlled_rollout(step, state, {"torque": torques}, observe=lambda s: s[3][0],
                                              segment=segment)
    return final[2][0] + jnp.mean(omega)


def test_gradient_with_respect_to_a_torque_sequence_matches_central_differences():
    t0 = jnp.asarray(np.linspace(-0.2, 0.3, NSTEPS)[:, None])
    d = jnp.asarray(np.random.default_rng(3).standard_normal((NSTEPS, 1)))
    f = jax.jit(_objective)
    g = jax.jit(jax.grad(_objective))(t0)
    slope = float(jnp.sum(g * d))
    errors = []
    for e in (1e-2, 1e-3, 1e-4, 1e-5):
        fd = (float(f(t0 + e * d)) - float(f(t0 - e * d))) / (2.0 * e)
        errors.append(abs(fd - slope) / abs(slope))
    assert min(errors) <= 1e-6, (slope, errors)
    gs = jax.jit(jax.grad(lambda t: _objective(t, segment=3)))(t0)       # segments of the rollout: the same gradient
    assert float(jnp.max(jnp.abs(gs - g))) <= 1e-12 * float(jnp.max(jnp.abs(g)))


# ----------------------------------------------------------------------------- L2 lockstep under control inputs

class _HingedTwin:
    """The hinged step as a lockstep twin (both sides are the reference here: the hook is what is checked)."""

    def __init__(self, step, state):
        self.step, self.st = step, state

    def advance(self, control=None):
        self.st = self.step(self.st) if control is None else self.step(self.st, control)

    def fields(self):
        from fluidcraft.harness.compose.lockstep import Field

        return {"u": Field("velocity", tuple(np.asarray(a) for a in self.st[0])),
                "theta": Field("body", np.asarray(self.st[2])), "q": Field("body", np.asarray(self.st[3]))}

    def iterations(self):
        return [int(v) for v in np.asarray(self.st[4]["cg"]).ravel()]

    def recipe(self):
        return ["reference hinged step"]


class _PlainHingedSetup:
    """A composition that takes no inputs: the twins step with ``advance()``."""

    def __init__(self):
        self.step = jax.jit(_hinged())

    def initial(self, rng):
        return {"u": tuple(np.asarray(a) for a in _initial())}

    def _twin(self, state):
        return _HingedTwin(self.step, initial_state(_grid(), [0.0], tuple(jnp.asarray(a) for a in state["u"])))

    def device(self, state):
        return self._twin(state)

    def reference(self, state):
        return self._twin(state)

    def context(self):
        return {"grid": _grid(), "dt": DT}


class _HingedSetup(_PlainHingedSetup):
    """The same composition with a torque from outside at every step."""

    def controls(self, rng, steps):
        return [{"torque": rng.uniform(-0.5, 0.5, size=1)} for _ in range(steps)]


def test_lockstep_passes_the_same_controls_to_both_twins():
    from fluidcraft.harness.compose import lockstep

    out = lockstep.run(_HingedSetup(), 2, seed=5, rule={"single_seeds": 1, "round_off": 0.0})
    assert out["controls"] is not None and out["repeat_bitwise"] and out["iterations_equal"]
    assert max(out["max_rel"].values()) == 0.0
    assert max(out["single_steps"][0]["rel"].values()) == 0.0
    plain = lockstep.run(_PlainHingedSetup(), 2, seed=5)
    assert plain["controls"] is None and plain["hash"] != out["hash"]
    ref = lockstep.reference_run(_HingedSetup(), 2, seed=5)
    assert ref["controls"] == out["controls"] and ref["hash"] == out["hash"]


def test_controls_hash_tells_order_and_missing_steps_apart():
    from fluidcraft.harness.compose.lockstep import controls_hash

    one = {"torque": np.array([1.0])}
    assert controls_hash([None, None]) is None
    assert controls_hash([{}, one]) != controls_hash([one, {}])
    assert controls_hash([None, one]) != controls_hash([one, None])


# ----------------------------------------------------------------------------- heating

def test_heat_source_control_equals_a_constant_source():
    """A heat source given as a control equals the same source given as a constant ``source_time`` bit for bit
    (the conjugate slab of HC1, no flow, implicit conduction); a field source changes the temperature where it acts."""
    from tests.checks import heat3d_lockstep
    from fluidcraft.ref import heat

    grid, bc, th, _ = heat3d_lockstep.c0_setup(16, 0.3, 10.0)
    dt = 0.25 / 16
    t0 = jnp.zeros(grid.shape)
    plain = jax.jit(lambda t, c: heat.make_step(grid, bc, th, dt, tol=1e-12)(t, None, None, control=c))
    timed = jax.jit(lambda t: heat.make_step(grid, bc, th, dt, tol=1e-12, source_time=lambda s: 0.7)(t, None, None))
    a, b = t0, t0
    for _ in range(3):
        a, _ = timed(a)
        b, _ = plain(b, {"source": jnp.asarray(0.7)})
    assert _bits(a) == _bits(b)
    spot = jnp.zeros(grid.shape).at[4, 16, 10].set(5.0)
    c, _ = plain(t0, {"source": spot})
    d, _ = plain(t0, None)
    assert float(c[4, 16, 10] - d[4, 16, 10]) > 0.0
    with pytest.raises(ValueError, match="field of shape"):
        plain(t0, {"source": jnp.zeros(3)})
    # explicit conduction: the control heats the free cells only, as source_time (the held cells stay as they are)
    dte = 0.4 * heat.explicit_limit(grid, th)
    ex = jax.jit(lambda t, c: heat.make_step(grid, bc, th, dte, conduction="explicit")(t, None, None, control=c))
    ext = jax.jit(lambda t: heat.make_step(grid, bc, th, dte, conduction="explicit",
                                           source_time=lambda s: 0.7)(t, None, None))
    a, b = t0, t0
    for _ in range(3):
        a, _ = ext(a)
        b, _ = ex(b, {"source": jnp.asarray(0.7)})
    assert _bits(a) == _bits(b)


def test_gradient_with_respect_to_a_heating_sequence():
    """The mean temperature of the slab after four steps against a scalar heat source per step: the gradient
    through the implicit conduction (differentiable solver) agrees with central differences."""
    from tests.checks import heat3d_lockstep
    from fluidcraft.ref import heat

    grid, bc, th, _ = heat3d_lockstep.c0_setup(16, 0.3, 10.0)
    dt = 0.25 / 16
    step = heat.make_step(grid, bc, th, dt, tol=1e-12, wrap_solver=adjoint.differentiable_solver)
    free = jnp.asarray(th.free, dtype=jnp.float64)

    def objective(q):
        def one(t, c):
            return step(t, None, None, control=c)[0]
        t, _ = adjoint.controlled_rollout(one, jnp.zeros(grid.shape), {"source": q})
        return jnp.sum(free * t) / jnp.sum(free)

    q0 = jnp.asarray([0.5, 1.0, -0.3, 0.8])
    d = jnp.asarray([0.3, -0.2, 0.5, 0.1])
    g = jax.jit(jax.grad(objective))(q0)
    f = jax.jit(objective)
    slope = float(jnp.sum(g * d))
    err = min(abs((float(f(q0 + e * d)) - float(f(q0 - e * d))) / (2.0 * e) - slope) for e in (1e-2, 1e-3, 1e-4))
    assert err <= 1e-6 * abs(slope), (slope, err)


# ----------------------------------------------------------------------------- optimal control (A and B together)

def test_optimal_control_of_a_hinged_disc():
    """A torque per step on the hinged disc, found by L-BFGS-B through the adjoint (``controlled_rollout`` and
    ``design.minimise``): the arm reaches a target angle after the run with little effort. The control sequence is the
    design vector; the gradient of the whole run costs one reverse pass."""
    from fluidcraft.ref import design

    nsteps, target, effort = 8, 0.02, 1e-4
    step = _hinged(poisson=adjoint.solve_weighted_diff)
    state = initial_state(_grid(), [0.0], _initial())

    def cost(torques):
        final, _ = adjoint.controlled_rollout(step, state, {"torque": torques[:, None]})
        return (final[2][0] - target) ** 2 / target ** 2 + effort * jnp.sum(torques ** 2)

    free = float(cost(jnp.zeros(nsteps)))
    out = design.minimise(cost, np.zeros(nsteps), maxiter=40)
    final, _ = jax.jit(lambda t: adjoint.controlled_rollout(step, state, {"torque": t[:, None]}))(jnp.asarray(out["x"]))
    assert out["value"] <= 0.05 * free, (out["value"], free, out["message"])
    assert abs(float(final[2][0]) - target) <= 0.05 * target, float(final[2][0])
