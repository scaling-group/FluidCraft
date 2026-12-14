"""Exact solutions used by the verification cases."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fluidcraft.ref.grid import Grid


@dataclass(frozen=True)
class FlowState:
    """Velocity at the MAC points and zero-mean pressure at the cell centres."""

    velocity: tuple[np.ndarray, ...]
    pressure: np.ndarray


def taylor_green_2d(grid: Grid, t: float, nu: float) -> FlowState:
    """Decaying Taylor-Green vortex on [0, 2 pi]^2 (rho = 1).

    u = sin x cos y F, v = -cos x sin y F, p = (cos 2x + cos 2y) F^2 / 4,
    with F = exp(-2 nu t).
    """
    f = np.exp(-2.0 * nu * t)
    x, y = grid.faces(0)
    u = np.sin(x) * np.cos(y) * f
    x, y = grid.faces(1)
    v = -np.cos(x) * np.sin(y) * f
    x, y = grid.centres()
    p = 0.25 * (np.cos(2.0 * x) + np.cos(2.0 * y)) * f * f
    return FlowState((u, v), p - p.mean())


def _abc(x, y, z, a, b, c):
    return (a * np.sin(z) + c * np.cos(y),
            b * np.sin(x) + a * np.cos(z),
            c * np.sin(y) + b * np.cos(x))


def abc_3d(grid: Grid, t: float, nu: float, a: float = 1.0, b: float = 1.0,
           c: float = 1.0) -> FlowState:
    """Arnold-Beltrami-Childress flow on [0, 2 pi]^3 (rho = 1).

    curl u = u, so u . grad u = grad(|u|^2 / 2) and the flow decays without
    changing shape: u = u0 F, p = -|u0|^2 F^2 / 2, with F = exp(-nu t).
    """
    f = np.exp(-nu * t)
    velocity = tuple(_abc(*grid.faces(d), a, b, c)[d] * f for d in range(3))
    centre = _abc(*grid.centres(), a, b, c)
    p = -0.5 * sum(q * q for q in centre) * f * f
    return FlowState(velocity, p - p.mean())
