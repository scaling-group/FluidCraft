"""MG: BDIM weights for the multigrid-preconditioned CG (B13, B14 and the B2 channel).

:func:`geometry` builds the grid, the immersion and the Poisson weights of B13 and B14 on periodic boxes and of the
B2 channel (Neumann on every side) on its grid levels; the tests of the CUDA smoother kernels use it.
"""

from __future__ import annotations

import jax.numpy as jnp

from fluidcraft.ref import bdim
from fluidcraft.ref.boundary import poisson_weights
from fluidcraft.ref.grid import Grid
from fluidcraft.cases.flows import schaefer_turek_2d, taylor_couette_2d
from fluidcraft.cases.bodies import cylinder_added_mass_2d


def _b14_sdf(points):
    db, nb = cylinder_added_mass_2d.body_sdf(points, cylinder_added_mass_2d.CENTRE)
    dw, nw = cylinder_added_mass_2d.wall_sdf(points)
    body = db < dw
    return jnp.where(body, db, dw), tuple(jnp.where(body, a, b) for a, b in zip(nb, nw))


def geometry(name: str, n: int):
    """``(grid, imm, mu)``: B13 and B14 on an n x n periodic box, the B2 channel at grid level n."""
    if name == "B13":
        grid = Grid((n, n), taylor_couette_2d.BOX / n)
        imm = bdim.measure(grid, taylor_couette_2d.signed_distance, taylor_couette_2d.body_velocity)
        return grid, imm, imm.mu0
    if name == "B14":
        grid = Grid((n, n), cylinder_added_mass_2d.BOX / n)
        imm = bdim.measure(grid, _b14_sdf, cylinder_added_mass_2d.wall_velocity)
        return grid, imm, imm.mu0
    grid = schaefer_turek_2d.make_grid(n)
    imm = bdim.measure(grid, schaefer_turek_2d.cylinder_sdf, schaefer_turek_2d.at_rest)
    return grid, imm, poisson_weights(imm, grid)
