"""A window that follows the body on a periodic grid: a damping zone at the seam.

On a periodic grid the box has no edge, so a swimmer meets its own wake after one box length. The
rule of this module puts the edge back: a zone of the grid, at a fixed offset from the body centre
in each chosen direction, in which the velocity is brought to rest. The zone moves with the body
(its position is a function of the centre at the start of the step), so the fluid ahead of the
body has passed through it and is still, and the wake is absorbed when it reaches it from behind.
Nothing is translated or interpolated: on a periodic array a shift of the window by whole cells is
a relabelling, and the zone's position is all that moves.

The rule acts on the state between steps: before a step the velocity is multiplied by

    m(x) = exp(-(dt / tau) * sum_e S_e(x)),   S_e = cos^2(pi xi_e / 2) for xi_e < 1, else 0,
    xi_e = |x_e - (x_c,e + ahead_e)|_periodic / (width_e / 2),

over the directions ``e`` that have a seam; ``tau = 0`` sets the zone to rest outright (``m = 0``
where some ``xi_e < 1``), the rule of a window whose newly exposed cells are quiescent. The step
itself is unchanged: its projections make the damped field solenoidal again.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from .grid import Grid


@dataclass(frozen=True)
class Fringe:
    """Seams of a following window: per direction the offset ``ahead`` of the zone's middle from the
    body centre (``None``: no seam in that direction) and the zone's full ``width``; ``tau`` is the
    damping time (0: the zone is set to rest)."""

    ahead: tuple
    width: tuple
    tau: float = 0.1

    def rate(self, dt: float) -> float:
        return 0.0 if self.tau == 0.0 else dt / self.tau

    def label(self) -> str:
        parts = [f"{'xyz'[e]}{a:g}w{w:g}" for e, (a, w) in enumerate(zip(self.ahead, self.width)) if a is not None]
        return "fringe_" + "_".join(parts) + (f"_tau{self.tau:g}" if self.tau else "_reset")


def make_mask(grid: Grid, fringe: Fringe, dt: float):
    """``mask(xc) -> (m_0, ..., m_{n-1})``: the factor of each velocity component on its faces."""
    n = grid.ndim
    lengths = grid.lengths
    rate = fringe.rate(dt)
    half_pi = 0.5 * jnp.pi

    def mask(xc):
        out = []
        for d in range(n):
            total, inside = 0.0, False
            for e in range(n):
                if fringe.ahead[e] is None:
                    continue
                coord = jnp.asarray((np.arange(grid.shape[e]) + (0.0 if e == d else 0.5)) * grid.h)
                r = coord - (xc[e] + fringe.ahead[e])
                r = r - lengths[e] * jnp.round(r / lengths[e])
                xi = jnp.abs(r) / (0.5 * fringe.width[e])
                s = jnp.where(xi < 1.0, jnp.cos(half_pi * xi) ** 2, 0.0)
                shape = tuple(-1 if k == e else 1 for k in range(n))
                total = total + s.reshape(shape)
                inside = inside | (xi < 1.0).reshape(shape)
            if fringe.tau == 0.0:
                m = jnp.where(inside, 0.0, 1.0)
            else:
                m = jnp.exp(-rate * total)
            out.append(jnp.broadcast_to(m, grid.shape))
        return tuple(out)

    return mask


def with_fringe(step, grid: Grid, fringe: Fringe, dt: float, centre: int = 2):
    """``step`` with the velocity damped before it: ``state[0]`` is the velocity, ``state[centre]`` the body centre."""
    mask = make_mask(grid, fringe, dt)

    def wrapped(state):
        m = mask(state[centre])
        u = tuple(a * b for a, b in zip(state[0], m))
        return step((u,) + tuple(state[1:]))

    return wrapped
