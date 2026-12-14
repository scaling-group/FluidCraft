"""ref/structures/solid.py: small fast checks (T1 runs the full cases in fluidcraft.cases.structures.solid_2d)."""

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.structures import solid_2d
from fluidcraft.ref.structures import solid


def test_beam_tangent_matches_finite_differences():
    model, _ = solid_2d.cantilever(4)
    rng = np.random.default_rng(0)
    q = jnp.asarray(np.where(model.fixed, model.q0, model.q0 + 0.02 * rng.standard_normal(model.n)))
    k = np.asarray(solid.stiffness(model, q))
    f = jax.jit(lambda x: solid.internal_force(model, x))
    e = 1e-6
    fd = np.stack([(np.asarray(f(q.at[j].add(e))) - np.asarray(f(q.at[j].add(-e)))) / (2 * e) for j in range(model.n)], 1)
    assert np.max(np.abs(k - fd)) <= 1e-6 * np.max(np.abs(k))


def test_q2_rigid_motion_has_no_energy():
    model, _, _ = solid_2d.th_bar(2, 1, 0.5e6, g=0.0)
    q0 = np.asarray(model.q0).reshape(-1, 2)
    c, s = np.cos(0.4), np.sin(0.4)
    q = (q0 @ np.array([[c, s], [-s, c]]) + np.array([0.3, -0.2])).ravel()
    assert abs(float(solid.energy(model, jnp.asarray(q)))) <= 1e-9
    assert np.max(np.abs(np.asarray(solid.internal_force(model, jnp.asarray(q))))) <= 1e-6


def test_cantilever_against_elastica():
    ref = solid_2d.elastica_tip(1.0)
    dx, dy, _, _, _ = solid_2d.beam_tip(16, 1.0, steps=5)
    assert abs(dy / ref[1] - 1.0) < 1e-3
    assert abs(dx / ref[0] - 1.0) < 3e-3


def test_generalized_alpha_parameters():
    p = solid.galpha(1.0)
    assert np.allclose([p["am"], p["af"], p["gamma"], p["beta"]], [0.5, 0.5, 0.5, 0.25])
    p = solid.galpha(0.0)
    assert np.isclose(p["gamma"], 0.5 - p["am"] + p["af"])
