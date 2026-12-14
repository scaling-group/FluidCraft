"""A local approximation B~ of the marker operator B = E P0 E^T from a tabulated lattice response (K-IB;
"B~").

Away from walls and BDIM bodies, E P0 E^T on a uniform MAC grid depends only on the markers' relative offset and
on the source marker's position inside its cell. The table holds, for each source position on a Q x Q (x Q)
grid of fractional positions and each force component, the response P0 E^T e of a unit marker force computed
once on an open box (walls 4R or more away). B~ for a marker set takes, for every source marker, the response of
the nearest tabulated fractional position and interpolates it with the target markers' own kernel (E) at the
true offsets, keeping only pairs within the radius R; it is then symmetrized. ``make_precond`` returns
``r -> B~^-1 r`` (dense; the markers are few in the reference layer), with an optional exact extra block (the
structure's ``c S^T K^-1 S`` of the coupled step) added before the solve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .. import ops
from ..grid import Grid
from .ib import Transfer
from ..poisson import dead_cells, solve_weighted


@dataclass(frozen=True)
class Table:
    h: float
    radius: float                 # truncation radius (length units)
    q: int                        # fractional positions per direction
    box: Grid                     # the open box of the responses
    centre: tuple                 # the reference cell's lower corner in the box (length units)
    responses: jax.Array          # (q^n, n_src, n, *box.shape): response component e of a unit force in d


def build_table(h: float, radius_cells: float, q: int = 4, ndim: int = 2, margin: float = 4.0,
                tol: float = 1e-12) -> Table:
    """Responses ``P0 E^T e_d`` of unit marker forces on an open box of half-width ``margin * R + 4h``."""
    half = int(math.ceil(margin * radius_cells)) + 4
    cells = (2 * half,) * ndim
    box = Grid.bounded(cells, h, align=8)
    mu = tuple(jnp.asarray(w) for w in box.face_weights())
    live = jnp.logical_not(dead_cells(mu))
    corner = tuple(half * h for _ in range(ndim))
    fr = (np.arange(q) + 0.5) / q
    grids = np.stack(np.meshgrid(*([fr] * ndim), indexing="ij"), -1).reshape(-1, ndim)
    out = []
    for f in grids:
        X = jnp.asarray((np.asarray(corner) + f * h)[None, :])
        tr = Transfer(box, X)
        per = []
        for d in range(ndim):
            F = jnp.zeros((1, ndim)).at[0, d].set(1.0)
            e = tr.spread(F)
            phi, _, _ = solve_weighted(jnp.where(live, ops.divergence(e, h), 0.0), mu, h, tol=tol, maxiter=5000,
                                       compatible=True)
            g = ops.gradient(phi, h)
            per.append(jnp.stack([a - m * b for a, m, b in zip(e, mu, g)]))
        out.append(jnp.stack(per))
    return Table(h, radius_cells * h, q, box, corner, jnp.stack(out))


def assemble(table: Table, X, active=None):
    """B~ for markers ``X`` (M, n): a dense (M n, M n) matrix, pairs beyond the radius zero, symmetrized."""
    h, q = table.h, table.q
    M, n = X.shape
    frac = X / h - jnp.floor(X / h)
    idx = jnp.clip(jnp.floor(frac * q).astype(jnp.int32), 0, q - 1)
    flat = idx[:, 0] * q + idx[:, 1] if n == 2 else (idx[:, 0] * q + idx[:, 1]) * q + idx[:, 2]
    fq = (idx + 0.5) / q
    src = jnp.asarray(table.centre)[None, :] + fq * h                 # source positions in the box (M, n)
    cols = []
    for j in range(M):
        tgt = src[j][None, :] + (X - X[j][None, :])                  # every marker at its offset from j
        tr = Transfer(table.box, tgt)
        resp = table.responses[flat[j]]                               # (n_src, n, *shape)
        blk = jnp.stack([tr.interp(tuple(resp[d, e] for e in range(n))) for d in range(n)], -1)  # (M, n, n)
        near = jnp.sqrt(jnp.sum((X - X[j][None, :]) ** 2, axis=1)) <= table.radius
        cols.append(jnp.where(near[:, None, None], blk, 0.0))
    B = jnp.stack(cols, 1)                                            # (M_i, M_j, n_i, n_j)
    B = jnp.transpose(B, (0, 2, 1, 3)).reshape(M * n, M * n)
    B = 0.5 * (B + B.T)
    if active is not None:
        a = jnp.repeat(jnp.asarray(active), n)
        B = jnp.where(a[:, None] & a[None, :], B, jnp.where(jnp.eye(M * n, dtype=bool), 1.0, 0.0))
    return B


def make_precond(table: Table):
    """``marker_precond`` for :func:`fluidcraft.ref.markers.ib.make_ib_step` / ``make_ib_fsi``: ``r -> (B~ + extra)^-1 r``."""

    def factory(X, active, extra=None):
        M, n = X.shape
        B = assemble(table, X, active)
        if extra is not None:
            a = jnp.repeat(jnp.asarray(active), n)
            B = B + jnp.where(a[:, None] & a[None, :], extra, 0.0)
        lu = jax.scipy.linalg.lu_factor(B)

        def minv(r):
            return jax.scipy.linalg.lu_solve(lu, r.reshape(-1)).reshape(M, n)

        return minv

    return factory
