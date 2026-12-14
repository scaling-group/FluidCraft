"""Oriented 2D rigid shapes: the ellipse by its signed distance in the body frame, turned into the lab frame."""

from __future__ import annotations

import jax.numpy as jnp


def _rotate(dx, dy, angle):
    """Coordinates in the body frame: the lab offset turned by ``-angle``."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    return c * dx + s * dy, -s * dx + c * dy


def _to_lab(vx, vy, angle):
    c, s = jnp.cos(angle), jnp.sin(angle)
    return c * vx - s * vy, s * vx + c * vy


def make_ellipse_sdf(b: float, a: float = 1.0):
    def sdf(points, xc, angle):
        bx, by = _rotate(points[0] - xc[0], points[1] - xc[1], angle)
        k0 = jnp.hypot(bx / a, by / b)
        gx, gy = bx / (a * a), by / (b * b)
        k1 = jnp.hypot(gx, gy)
        safe = jnp.where(k1 > 0.0, k1, 1.0)
        dist = jnp.where(k1 > 0.0, k0 * (k0 - 1.0) / safe, -b)
        nx, ny = _to_lab(gx / safe, gy / safe, angle)
        return dist, (nx, ny)

    return sdf
