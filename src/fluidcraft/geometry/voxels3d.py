"""The exact signed distance of a geometry given as cells, at the grid's nodes."""

from __future__ import annotations

import numpy as np


def node_sdf(d, h: float, ghost):
    """``sdf(points) -> (distance, normal)`` from :func:`node_distance`'s array, for the grid's own points (the
    arrays of ``Grid.centres()`` or ``Grid.faces(d)`` of a grid with cell size ``h`` and these ghost layers);
    positive in the fluid, the normal points into the fluid (on a flat piece: (0, 1, 0))."""
    half = 0.5 * float(h)
    top = [m - 1 for m in d.shape]

    def index(p, a):
        p = np.asarray(p, dtype=np.float64)
        if p.ndim != 3:
            raise ValueError("points: the grid's own centres or faces (three-dimensional arrays)")
        k = np.moveaxis(p, a, 0)[:, 0, 0] / half + 2 * ghost[a]
        kr = np.rint(k)
        if np.max(np.abs(k - kr)) > 1e-6 or kr.min() < 0 or kr.max() > top[a]:
            raise ValueError("points off the half-cell lattice of the stored grid")
        return kr.astype(np.int64)

    def sdf(points):
        k = [index(points[a], a) for a in range(3)]
        dist = d[np.ix_(*k)].astype(np.float64) * half
        normal = []
        for a in range(3):
            up, dn = list(k), list(k)
            up[a] = np.minimum(k[a] + 1, top[a])
            dn[a] = np.maximum(k[a] - 1, 0)
            normal.append(d[np.ix_(*up)].astype(np.float64) - d[np.ix_(*dn)].astype(np.float64))
        norm = np.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
        flat = norm == 0.0
        norm = np.where(flat, 1.0, norm)
        normal = [c / norm for c in normal]
        normal[1] = np.where(flat, 1.0, normal[1])
        return dist, tuple(normal)

    return sdf
