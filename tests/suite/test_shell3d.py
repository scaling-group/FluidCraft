"""ref/structures/shell3d.py: the Loop basis and the patch maps."""

import jax.numpy as jnp
import numpy as np

from fluidcraft.ref.structures import shell3d, solid


def _points():
    rng = np.random.default_rng(1)
    p = rng.random((200, 2)) * 0.98 + 0.01
    return p[p.sum(1) < 0.99]


def test_partition_of_unity_and_positivity():
    p = _points()
    n = np.asarray(shell3d.basis(jnp.asarray(p[:, 0]), jnp.asarray(p[:, 1])))
    assert np.max(np.abs(n.sum(0) - 1.0)) < 1e-14
    assert n.min() > 0.0


def test_linear_reproduction_on_the_lattice():
    """With control points sampled from an affine map, the limit surface is that map (the lattice placement)."""
    p = _points()
    n = np.asarray(shell3d.basis(jnp.asarray(p[:, 0]), jnp.asarray(p[:, 1])))
    lin = lambda i, j: 0.3 + 1.7 * i - 0.9 * j
    vals = np.array([lin(*shell3d.PLACE[k]) for k in range(1, 13)])
    assert np.max(np.abs(vals @ n - lin(p[:, 0], p[:, 1]))) < 1e-13


def test_flat_patch_in_its_plane_has_no_energy():
    """A rigid motion of a flat patch costs no energy, also through the ghost maps."""
    geom = lambda s1, s2: (s1, s2, 0.0 * s1)
    p = shell3d.Patch(3, 3, geom, ["extrapolate"] * 4, 1.0, 0.3, 0.01)
    model = p.model()
    q0 = model.q0.reshape(-1, 3)
    c, s = np.cos(0.3), np.sin(0.3)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    q = (q0 @ rot.T + np.array([0.1, -0.2, 0.05])).ravel()
    assert abs(float(solid.energy(model, jnp.asarray(q)))) < 1e-12
    assert abs(float(solid.energy(model, jnp.asarray(model.q0)))) < 1e-14
