"""Batched environments (:mod:`fluidcraft.cylinder_envs2d`): every member of a batch equals its own solo run.

* Reference backend (``jax.vmap`` of the reference step, any device): each member against the
  reference step of one environment, not vmapped, within 1e-12 (the two compile differently, so
  rounding may differ); CG iteration counts equal.
* CUDA backend (skipped without the extension and a GPU): each member against a solver of one
  environment built with the member's viscosity and body velocity on the unbatched path, bit for
  bit (velocity, potential, forces, CG iterations), across a change of the actuation; and against the
  reference step within the K1 tolerance (1e-10 relative, float64 V-cycle).

The members differ in Reynolds number and rotation rate and start from B2's initial state with noise of
different amplitudes, so their CG solves stop after different numbers of iterations: the batch must not
let one member's solve change another's.
"""

from __future__ import annotations

import numpy as np
import pytest

from fluidcraft import cylinder_envs2d as E
from fluidcraft.cuda import step2d as fast

RE = np.array([60.0, 100.0, 150.0, 200.0])
ALPHA = np.array([0.0, 0.5, -1.0, 1.0])
ALPHA2 = np.array([1.0, 0.0, 0.25, -0.5])     # the action of the second control interval
NOISE = np.array([0.0, 0.03, 0.1, 0.3])        # noise amplitude of the initial state, in units of um
REF_TOL = 1e-12
K1_TOL = 1e-10                                 # tests.checks.step2d_lockstep.FP64_TOL


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b)) / (scale if scale > 0.0 else 1.0))


def _initial(case):
    """The members' initial velocities, (n, *shape) per component (filled)."""
    import jax.numpy as jnp

    from fluidcraft.ref.boundary import make_fill

    fill = make_fill(case.grid, case.bc)
    rng = np.random.default_rng(7)
    noise = [rng.standard_normal(case.grid.shape) for _ in case.u0]
    members = [fill(tuple(jnp.asarray(np.asarray(c) + a * case.um * w) for c, w in zip(case.u0, noise)))
               for a in NOISE]
    return tuple(np.stack([np.asarray(m[d]) for m in members]) for d in range(case.grid.ndim))


def _solo_reference(case, e, steps):
    """Member ``e`` marched by the reference step alone: ``steps`` with ALPHA, then ``steps`` with ALPHA2."""
    u0 = tuple(c[e] for c in _initial(case))
    r1 = E.reference_run(case, RE[e], ALPHA[e], steps, u0=u0)
    r2 = E.reference_run(case, RE[e], ALPHA2[e], steps, u0=r1["u"], phi0=r1["phi"])
    force = np.concatenate([r1["force"], r2["force"]])
    iters = np.concatenate([r1["iterations"], r2["iterations"]])
    return r2["u"], r2["phi"], case.coefficient * force, iters


def _batch(case, backend, steps, **kw):
    env = E.CylinderEnvs2D(case, len(RE), backend=backend, control_steps=steps, **kw)
    env.reset(RE, ALPHA, state=(_initial(case), None))
    o1 = env.step()
    o2 = env.step(ALPHA2)
    u, phi = env.state()
    force = np.stack([np.concatenate([o1["c_d"], o2["c_d"]], axis=1),
                      np.concatenate([o1["c_l"], o2["c_l"]], axis=1)], axis=-1)
    iters = np.concatenate([o1["iterations"], o2["iterations"]], axis=1)
    return env, u, phi, force, iters, o2


def test_reference_batch_matches_solo_runs():
    case = E.CylinderChannel2D(level=-1, re_min=60.0, alpha_max=1.0)
    steps = 4
    env, u, phi, force, iters, obs = _batch(case, "ref", steps)
    assert obs["probes"].shape == (len(RE), len(case.probe_points), 2)
    assert obs["t"] == pytest.approx(2 * steps * case.dt)
    assert len(set(map(tuple, iters.reshape(len(RE), -1)))) > 1, "the members should differ in CG iterations"
    for e in range(len(RE)):
        su, sphi, sforce, siters = _solo_reference(case, e, steps)
        assert max(_rel(u[d][e], su[d]) for d in range(2)) <= REF_TOL
        assert _rel(phi[e], sphi) <= REF_TOL
        assert _rel(force[e], sforce) <= REF_TOL
        assert np.array_equal(iters[e], siters)
    assert np.all(np.isfinite(force))


def test_parameters_are_checked():
    case = E.CylinderChannel2D(level=-1, re_min=60.0, alpha_max=1.0)
    env = E.CylinderEnvs2D(case, 2, backend="ref", control_steps=1, probes=False)
    with pytest.raises(ValueError):
        env.reset([50.0, 100.0])                # below re_min: the time step is not set for it
    with pytest.raises(ValueError):
        env.reset([80.0, 100.0], alpha=[0.0, 1.5])
    with pytest.raises(RuntimeError):
        env.step()
    with pytest.raises(ValueError):
        E.CylinderEnvs2D(case, 2, backend="jax")
    with pytest.raises(ValueError):
        E.CylinderEnvs2D(case, 0, backend="ref")
    with pytest.raises(ValueError):
        E.CylinderEnvs2D(case, 2, backend="ref", control_steps=0)


cuda = pytest.mark.skipif(not fast.available(), reason=f"_fluidcraft_step2d: {fast.unavailable_reason()}")


def _solo_cuda(case, e, steps, mg_dtype, options):
    """Member ``e`` on the unbatched path: one environment, its viscosity in the configuration and
    ``imm.body = alpha m`` uploaded (no env_nu, no actuation), the second interval in a second solver
    started from the first one's state."""
    from fluidcraft.ref import bdim

    out = []
    state = (tuple(c[e] for c in _initial(case)), None)
    for alpha in (ALPHA[e], ALPHA2[e]):
        body = tuple(np.asarray(alpha * np.asarray(m)) for m in case.mode)
        s = fast.Flow2D(case.grid, bdim.with_body(case.imm, body), float(case.nu(RE[e])), case.dt, bc=case.bc,
                            own=case.own, mg_dtype=mg_dtype, options=options, convection=E.CONVECTION)
        s.set_state(*state)
        s.fill_state()
        s.advance(steps)
        u, phi = s.state()
        state = (tuple(c[0] for c in u), phi[0])
        _, iters = s.history()
        out.append((case.coefficient * s.forces()[:, 0, :], iters[:, 0, :]))
    force = np.concatenate([f for f, _ in out])
    iters = np.concatenate([i for _, i in out])
    return state[0], state[1], force, iters


VARIANTS = {
    "base_f64": (np.float64, None),
    "base_graph_f32_tail": (np.float32, {"graph": 1, "fused": 0, "mg_fused": 0, "tail": 1}),
    "fused_f32_tail_pdl": (np.float32, {"graph": 1, "fused": 1, "mg_fused": 1, "tail": 1, "pdl": 1}),
}


@cuda
@pytest.mark.parametrize("name", tuple(VARIANTS))
def test_cuda_batch_is_bitwise_its_solo_runs(name):
    mg_dtype, options = VARIANTS[name]
    case = E.CylinderChannel2D(level=0, re_min=60.0, alpha_max=1.0)
    steps = 10
    env, u, phi, force, iters, _ = _batch(case, "cuda", steps, mg_dtype=mg_dtype, options=options)
    assert len(set(map(tuple, iters.reshape(len(RE), -1)))) > 1, "the members should differ in CG iterations"
    for e in range(len(RE)):
        su, sphi, sforce, siters = _solo_cuda(case, e, steps, mg_dtype, options)
        for d in range(2):
            assert np.array_equal(u[d][e], su[d]), (name, e, d, _rel(u[d][e], su[d]))
        assert np.array_equal(phi[e], sphi), (name, e, _rel(phi[e], sphi))
        assert np.array_equal(force[e], sforce), (name, e, _rel(force[e], sforce))
        assert np.array_equal(iters[e], siters), (name, e)


@cuda
@pytest.mark.parametrize("name", ("base_f64", "fused_f32_tail_pdl"))
def test_cuda_batch_matches_reference(name):
    """Against the reference step: K1's tolerances, 1e-10 for the float64 V-cycle and 1e-9 for the float32 one."""
    mg_dtype, options = VARIANTS[name]
    tol = K1_TOL if mg_dtype == np.float64 else 1e-9
    case = E.CylinderChannel2D(level=0, re_min=60.0, alpha_max=1.0)
    steps = 10
    env, u, phi, force, iters, _ = _batch(case, "cuda", steps, mg_dtype=mg_dtype, options=options)
    for e in range(len(RE)):
        su, sphi, sforce, siters = _solo_reference(case, e, steps)
        assert max(_rel(u[d][e], su[d]) for d in range(2)) <= tol, (name, e)
        assert _rel(force[e], sforce) <= tol, (name, e)
        assert np.sum(iters[e] != siters) <= (1 if mg_dtype == np.float64 else 4), (name, e)


# --------------------------------------------------------------------------- peak inflow per environment

UM = np.array([1.5, 1.2, 1.8, 1.0])           # peak inflow of the members (Re and alpha as above)


@cuda
@pytest.mark.parametrize("name", ("base_f64", "fused_f32_tail_pdl"))
def test_cuda_inflow_batch_is_bitwise_its_solo_runs(name):
    """Members with their own inflow (and Re, rotation): bitwise their one-environment solver built with that
    inflow's boundary conditions, and within 1e-10 of the reference step with them."""
    from fluidcraft.ref import bdim

    mg_dtype, options = VARIANTS[name]
    case = E.CylinderChannel2D(level=0, re_min=60.0, alpha_max=1.0, um_max=1.8)
    steps = 10
    env = E.CylinderEnvs2D(case, len(RE), backend="cuda", control_steps=steps, mg_dtype=mg_dtype, options=options,
                 probes=False, inflow=True)
    import jax.numpy as jnp

    from fluidcraft.ref.boundary import make_fill

    rng = np.random.default_rng(11)
    noise = [rng.standard_normal(case.grid.shape) for _ in range(2)]
    members = [make_fill(case.grid, case.bc_for(UM[e]))(tuple(
        jnp.asarray(np.asarray(c) + NOISE[e] * UM[e] * w) for c, w in zip(case.initial_for(UM[e]), noise)))
        for e in range(len(RE))]
    u0 = tuple(np.stack([np.asarray(m[d]) for m in members]) for d in range(2))
    env.reset(RE, ALPHA, um=UM, state=(u0, None))
    obs = env.step()
    u, phi = env.state()
    _, iters_all = env.solver.history()
    assert len({tuple(x) for x in np.moveaxis(iters_all, 0, 1).reshape(len(RE), -1)}) > 1
    for e in range(len(RE)):
        a = float(case.amplitude(ALPHA[e], UM[e]))
        body = tuple(np.asarray(a * np.asarray(m)) for m in case.mode)
        s = fast.Flow2D(case.grid, bdim.with_body(case.imm, body), float(case.nu(RE[e], UM[e])), case.dt,
                            bc=case.bc_for(UM[e]), own=case.own, mg_dtype=mg_dtype, options=options,
                            convection=E.CONVECTION)
        s.set_state(tuple(c[e] for c in u0))
        s.fill_state()
        s.advance(steps)
        su, sphi = s.state()
        _, siters = s.history()
        sforce = case.coefficient_of(UM[e]) * s.forces()[:, 0, :]
        for d in range(2):
            assert np.array_equal(u[d][e], su[d][0]), (name, e, d, _rel(u[d][e], su[d][0]))
        assert np.array_equal(phi[e], sphi[0]), (name, e)
        assert np.array_equal(obs["c_d"][e], sforce[:, 0]) and np.array_equal(obs["c_l"][e], sforce[:, 1]), (name, e)
        assert np.array_equal(obs["iterations"][e], siters[:, 0, :]), (name, e)
        if name == "base_f64":
            r = E.reference_run(case, RE[e], ALPHA[e], steps, um=UM[e], u0=tuple(c[e] for c in u0))
            assert max(_rel(u[d][e], r["u"][d]) for d in range(2)) <= K1_TOL, e
            assert _rel(obs["c_d"][e], case.coefficient_of(UM[e]) * r["force"][:, 0]) <= K1_TOL, e


def test_inflow_needs_the_flag():
    case = E.CylinderChannel2D(level=-1, re_min=60.0, um_max=1.8)
    env = E.CylinderEnvs2D(case, 2, backend="ref", control_steps=1, probes=False)
    with pytest.raises(ValueError):
        env.reset([80.0, 100.0], um=[1.5, 1.2])
    with pytest.raises(NotImplementedError):
        E.CylinderEnvs2D(case, 2, backend="ref", inflow=True)


# --------------------------------------------------------------------------- prescribed motion (heaving cylinder)

HEAVE_RE = np.array([80.0, 120.0, 150.0])
HEAVE_A = np.array([0.0, 0.25, 0.4])
HEAVE_F = np.array([0.2, 0.3, 0.4])


def test_heaving_batch_matches_solo_runs():
    """Members with their own Re, amplitude and frequency (geometry and multigrid hierarchy rebuilt every step)
    against the reference prescribed-motion step run alone, over two control intervals."""
    case = E.HeavingCylinder2D(level=-1, re_min=60.0, amplitude_max=0.4, frequency_max=0.4)
    steps = 4
    env = E.CylinderEnvs2D(case, len(HEAVE_RE), backend="ref", control_steps=steps, probes=False)
    env.reset(HEAVE_RE, amplitude=HEAVE_A, frequency=HEAVE_F)
    o1, o2 = env.step(), env.step()
    u, phi = env.state()
    for e in range(len(HEAVE_RE)):
        r1 = E.reference_heave_run(case, HEAVE_RE[e], HEAVE_A[e], HEAVE_F[e], steps)
        r2 = E.reference_heave_run(case, HEAVE_RE[e], HEAVE_A[e], HEAVE_F[e], steps, u0=r1["u"], phi0=r1["phi"],
                                   t0=steps * case.dt)
        assert max(_rel(u[d][e], r2["u"][d]) for d in range(2)) <= REF_TOL, e
        assert _rel(phi[e], r2["phi"]) <= REF_TOL, e
        for k, key in enumerate(("c_d", "c_l")):
            got = np.concatenate([o1[key][e], o2[key][e]])
            want = case.coefficient * np.concatenate([r1["force"][:, k], r2["force"][:, k]])
            assert _rel(got, want) <= REF_TOL, (e, key)
        assert np.array_equal(np.concatenate([o1["iterations"][e], o2["iterations"][e]]),
                              np.concatenate([r1["iterations"], r2["iterations"]])), e
        assert np.allclose(o2["y"][e], r2["y"], rtol=0.0, atol=1e-15)
    assert np.all(np.isfinite(o2["c_d"]))
    with pytest.raises(ValueError):
        env.step(0.1)                              # its motion is a parameter, not an action


@cuda
@pytest.mark.parametrize("name", ("base_graph_f32_tail", "fused_f32_tail_pdl"))
def test_cuda_state_from_another_inflow_is_refilled(name):
    """A state that holds the boundary values of another inflow (here B2's initial state at um 1.5 for members
    at um 1.0 and 1.8): reset fills it with each member's own boundary data, so both paths follow the reference
    step (which fills inside every step) within the tolerance of the float32 V-cycle. Without the fill the fused
    path read the old inflow faces and diverged."""
    mg_dtype, options = VARIANTS[name]
    case = E.CylinderChannel2D(level=0, re_min=60.0, alpha_max=1.0, um_max=1.8)
    steps = 10
    ums, res = np.array([1.0, 1.8]), np.array([80.0, 150.0])
    env = E.CylinderEnvs2D(case, 2, backend="cuda", control_steps=steps, mg_dtype=mg_dtype, options=options, probes=False,
                 inflow=True)
    start = case.initial_for(1.5)
    env.reset(res, 0.0, um=ums, state=(start, None))
    obs = env.step()
    u, _ = env.state()
    for e in range(2):
        r = E.reference_run(case, res[e], 0.0, steps, um=ums[e], u0=start)
        assert np.all(np.isfinite(obs["c_d"][e]))
        assert max(_rel(u[d][e], r["u"][d]) for d in range(2)) <= 1e-9, (name, e)
