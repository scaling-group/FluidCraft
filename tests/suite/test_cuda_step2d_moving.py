"""Tests for K3: whole-step CUDA moving-body solver (MovingBody2D) on B5, B16, and B14."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cuda import step2d as fast
from fluidcraft.cases.bodies import eel_uniform_2d
from fluidcraft.cases.bodies import cylinder_added_mass_2d, fish_2d
from fluidcraft.cuda.body2d import LateralGait2D
from fluidcraft.ref import swimmer2d as ref_body
from fluidcraft.ref.free_body import DeformingBody, InfluencePolicy, RigidBody, Walls, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid

pytestmark = pytest.mark.skipif(not fast.available(), reason=fast.unavailable_reason())

LATERAL = LateralGait2D(inextensible=False)       # these tests are the x = s eel: eel_uniform_2d.eel(h, "type10") and this gait


def _rel(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b))) / (scale if scale > 0.0 else 1.0)


def _eel_setup(h: float = 0.04, box=(2.56, 1.28)):
    grid = Grid((int(round(box[0] / h)), int(round(box[1] / h))), h)
    sw = eel_uniform_2d.eel(h, "type10")
    measure = ref_body.make_measure(grid, sw, eps=h)
    m = eel_uniform_2d.steps_per_period(h, eel_uniform_2d.CFL)
    dt = eel_uniform_2d.PERIOD / m
    dbody = DeformingBody(measure, 1.0, (0.0, 0.0, 0.0), sigma=True, weak_link=eel_uniform_2d.WEAK_LINK)
    zeros = jnp.zeros(grid.shape, dtype=jnp.float64)
    xc0 = (jnp.asarray(box[0] - 0.8, dtype=jnp.float64), jnp.asarray(0.5 * box[1], dtype=jnp.float64))
    state0 = ((zeros, zeros), zeros, xc0, jnp.zeros(3, dtype=jnp.float64),
              jnp.zeros(3, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64),
              jnp.asarray(0.0, dtype=jnp.float64))
    return grid, sw, dbody, dt, xc0, state0


def test_k3_eel_fp64_matches_reference():
    grid, sw, dbody, dt, xc0, state0 = _eel_setup(h=0.04)
    nsteps = 6
    step = jax.jit(make_coupled_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=True))
    st = state0
    infos = []
    for _ in range(nsteps):
        st, info = step(st)
        infos.append({k: np.asarray(v) for k, v in info.items()})
    u_ref, phi_ref, xc_ref, q_ref, qp_ref, alpha_ref, t_ref = st

    solver = fast.MovingBody2D(
        grid, eel_uniform_2d.NU, dt, kind="lateral", swimmer=sw, gait=LATERAL, mg_dtype=np.float64,
        options={"graph": 0, "fused": 0, "mg_fused": 0},
    )
    solver.set_state(state0[0], state0[1], xc=xc0, q=state0[3], q_prev=state0[4], alpha=0.0, t=0.0)
    solver.advance(nsteps)
    u, phi, xc, q, qp, alpha, t = solver.state()
    hist = solver.moving_history()

    assert _rel(u[0], u_ref[0]) < 1e-10
    assert _rel(u[1], u_ref[1]) < 1e-10
    phi_d = phi - np.mean(phi)
    phi_ref_d = np.asarray(phi_ref) - np.mean(np.asarray(phi_ref))
    assert _rel(phi_d, phi_ref_d) < 1e-9
    assert np.max(np.abs(np.asarray(xc) - np.asarray(xc_ref))) < 1e-12
    assert _rel(q, q_ref) < 1e-10
    assert _rel(qp, qp_ref) < 1e-10
    assert abs(alpha - float(alpha_ref)) < 1e-12
    assert abs(t - float(t_ref)) < 1e-14

    c0_ref = np.stack([inf["correction"][0] for inf in infos])
    c1_ref = np.stack([inf["correction"][1] for inf in infos])
    ns_ref = np.stack([inf["net_source"] for inf in infos])
    assert _rel(hist["c0"], c0_ref) < 1e-11
    assert _rel(hist["c1"], c1_ref) < 1e-11
    assert np.max(np.abs(hist["net_source"] - ns_ref)) < 1e-12
    vol = grid.h ** 2
    assert abs(float(np.sum(u[0])) * vol) < 1e-13
    assert abs(float(np.sum(u[1])) * vol) < 1e-13


def test_k3_eel_fast_fp32_and_repeatability():
    grid, sw, dbody, dt, xc0, state0 = _eel_setup(h=0.04)
    nsteps = 8
    step = jax.jit(make_coupled_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=False))
    st = state0
    for _ in range(nsteps):
        st = step(st)
    u_ref, _, xc_ref, q_ref, _, alpha_ref, _ = st

    solver = fast.MovingBody2D(
        grid, eel_uniform_2d.NU, dt, kind="lateral", swimmer=sw, gait=LATERAL, mg_dtype=np.float32,
        warm_pressure=True, warm_inf=True,
        options={"graph": 1, "fused": 1, "mg_fused": 1, "tiles": 1, "pdl": 1},
    )
    solver.set_state(state0[0], state0[1], xc=xc0, q=state0[3], q_prev=state0[4], alpha=0.0, t=0.0)
    solver.advance(nsteps)
    st1 = solver.state()
    h1 = solver.moving_history()

    assert _rel(st1[0][0], u_ref[0]) < 1e-7
    assert _rel(st1[0][1], u_ref[1]) < 1e-7
    assert np.max(np.abs(np.asarray(st1[2]) - np.asarray(xc_ref))) < 1e-9
    assert _rel(st1[3], q_ref) < 1e-7
    assert abs(st1[5] - float(alpha_ref)) < 1e-9

    # Bitwise repeatability after set_state
    solver.set_state(state0[0], state0[1], xc=xc0, q=state0[3], q_prev=state0[4], alpha=0.0, t=0.0)
    solver.advance(nsteps)
    st2 = solver.state()
    h2 = solver.moving_history()
    assert np.array_equal(st1[0][0], st2[0][0])
    assert np.array_equal(st1[0][1], st2[0][1])
    assert np.array_equal(st1[1], st2[1])
    assert np.array_equal(st1[3], st2[3])
    assert np.array_equal(h1["q"], h2["q"])
    assert np.array_equal(h1["cg_iterations"], h2["cg_iterations"])


@pytest.mark.parametrize(
    "name,policy",
    [
        ("stage1_1", InfluencePolicy(stage1=1, stage2=0)),
        ("vcycle_1_predict", InfluencePolicy(stage1=0, stage2=0, cycles=1, warm=True, predict=True)),
    ],
)
def test_k3_eel_r2_influence_policies(name: str, policy: InfluencePolicy):
    grid, sw, dbody, dt, xc0, state0 = _eel_setup(h=0.04)
    nsteps = 6
    step = jax.jit(make_coupled_step(grid, eel_uniform_2d.NU, dt, dbody, None, diagnostics=True, influence=policy))
    st = state0 + (initial_extra(grid, 3, rigid=False),)
    for _ in range(nsteps):
        st, _ = step(st)
    u_ref, _, xc_ref, q_ref, _, alpha_ref, _ = st[:7]

    solver = fast.MovingBody2D(
        grid, eel_uniform_2d.NU, dt, kind="lateral", swimmer=sw, gait=LATERAL, mg_dtype=np.float64,
        influence=name, options={"graph": 1, "fused": 0, "mg_fused": 0},
    )
    solver.set_state(state0[0], state0[1], xc=xc0, q=state0[3], q_prev=state0[4], alpha=0.0, t=0.0)
    solver.advance(nsteps)
    u, _, xc, q, _, alpha, _ = solver.state()
    hist = solver.moving_history()

    assert _rel(u[0], u_ref[0]) < 1e-8
    assert _rel(u[1], u_ref[1]) < 1e-8
    assert np.max(np.abs(np.asarray(xc) - np.asarray(xc_ref))) < 1e-10
    assert _rel(q, q_ref) < 1e-8
    assert abs(alpha - float(alpha_ref)) < 1e-10
    # Stage 2 influence CG iterations must be 0 under both 'stage1_1' and 'vcycle_1_predict'
    assert np.all(hist["cg_iterations"][:, 1, 1:] == 0)
    if name == "vcycle_1_predict":
        assert np.all(hist["cg_iterations"][1:, 0, 1:] == 0)


def test_k3_fish_curvature_matches_reference():
    h = 0.04
    box = (2.56, 1.28)
    grid = Grid((int(round(box[0] / h)), int(round(box[1] / h))), h)
    sw = fish_2d.fish(h)
    measure = ref_body.make_measure(grid, sw, eps=h)
    m = eel_uniform_2d.steps_per_period(h, eel_uniform_2d.CFL)
    dt = eel_uniform_2d.PERIOD / m
    dbody = DeformingBody(measure, 1.0, (0.0, 0.0, 0.0), sigma=True, weak_link=eel_uniform_2d.WEAK_LINK)
    zeros = jnp.zeros(grid.shape, dtype=jnp.float64)
    xc0 = (jnp.asarray(box[0] - 0.8, dtype=jnp.float64), jnp.asarray(0.5 * box[1], dtype=jnp.float64))
    state0 = ((zeros, zeros), zeros, xc0, jnp.zeros(3, dtype=jnp.float64),
              jnp.zeros(3, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64),
              jnp.asarray(0.0, dtype=jnp.float64))

    nsteps = 5
    step = jax.jit(make_coupled_step(grid, fish_2d.NU, dt, dbody, None, diagnostics=False))
    st = state0
    for _ in range(nsteps):
        st = step(st)
    u_ref, _, xc_ref, q_ref, _, alpha_ref, _ = st

    solver = fast.MovingBody2D(
        grid, fish_2d.NU, dt, kind="curvature", swimmer=sw, mg_dtype=np.float64,
        options={"graph": 0, "fused": 0, "mg_fused": 0},
    )
    solver.set_state(state0[0], state0[1], xc=xc0, q=state0[3], q_prev=state0[4], alpha=0.0, t=0.0)
    solver.advance(nsteps)
    u, _, xc, q, _, alpha, _ = solver.state()

    assert _rel(u[0], u_ref[0]) < 1e-10
    assert _rel(u[1], u_ref[1]) < 1e-10
    assert np.max(np.abs(np.asarray(xc) - np.asarray(xc_ref))) < 1e-12
    assert _rel(q, q_ref) < 1e-10
    assert abs(alpha - float(alpha_ref)) < 1e-12


@pytest.mark.parametrize("density_ratio", [0.1, 1.0])
def test_k3_rigid_circle_b14_matches_reference(density_ratio: float):
    n = 64
    dt = 0.01
    nsteps = 5
    grid = Grid((n, n), cylinder_added_mass_2d.BOX / n)
    rbody = RigidBody(cylinder_added_mass_2d.body_sdf, density_ratio, (cylinder_added_mass_2d.FORCE, 0.0, 0.0))
    walls = Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity)
    step = jax.jit(make_coupled_step(grid, cylinder_added_mass_2d.NU, dt, rbody, walls, mode="schur"))
    zeros = jnp.zeros(grid.shape, dtype=jnp.float64)
    xc0 = (jnp.asarray(cylinder_added_mass_2d.CENTRE[0], dtype=jnp.float64), jnp.asarray(cylinder_added_mass_2d.CENTRE[1], dtype=jnp.float64))
    state0 = ((zeros, zeros), zeros, xc0, jnp.zeros(3, dtype=jnp.float64), jnp.zeros(3, dtype=jnp.float64))

    st = state0
    for _ in range(nsteps):
        st = step(st)
    u_ref, _, xc_ref, q_ref, _ = st

    solver = fast.MovingBody2D(
        grid, cylinder_added_mass_2d.NU, dt, kind="circle", radius=cylinder_added_mass_2d.R, walls=walls,
        density_ratio=density_ratio, force=(cylinder_added_mass_2d.FORCE, 0.0, 0.0),
        mg_dtype=np.float64, options={"graph": 1, "fused": 0, "mg_fused": 0},
    )
    solver.set_state(state0[0], state0[1], xc=xc0, q=state0[3], q_prev=state0[4])
    solver.advance(nsteps)
    u, _, xc, q, _, _, _ = solver.state()

    assert _rel(u[0], u_ref[0]) < 1e-10
    assert _rel(u[1], u_ref[1]) < 1e-10
    assert np.max(np.abs(np.asarray(xc) - np.asarray(xc_ref))) < 1e-12
    assert _rel(q, q_ref) < 1e-10
