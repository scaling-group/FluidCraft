"""Small pieces of 3D box flows shared by cases and checks: the hash of a state, a sphere by its signed distance,
a wall at rest, and the immersion of a box without a body."""

from __future__ import annotations

import hashlib

import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import bdim


def state_hash(u, phi) -> str:
    h = hashlib.sha256()
    for a in tuple(u) + (phi,):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    return h.hexdigest()


def _sphere(cx, cy, cz, r):
    def sdf(points):
        dx, dy, dz = (np.asarray(points[0]) - cx, np.asarray(points[1]) - cy, np.asarray(points[2]) - cz)
        q = np.sqrt(dx * dx + dy * dy + dz * dz)
        qs = np.where(q > 0.0, q, 1.0)
        return q - r, (dx / qs, dy / qs, dz / qs)
    return sdf


def _at_rest(points):
    return tuple(np.zeros_like(np.asarray(points[0])) for _ in points)


def no_body(shape, h: float = 1.0):
    """mu0 = 1, mu1 = 0, at rest."""
    far = jnp.full(shape, 1e6)
    zero = jnp.zeros(shape)
    imm = bdim.immersion((far,) * 3, ((zero,) * 3,) * 3, (zero,) * 3, h, zero)
    assert all(float(jnp.min(m)) == 1.0 for m in imm.mu0)
    return imm
