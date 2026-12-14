"""Pieces of the cold-plate cases on the 3D core: the grid coarsening rule, the conductivity scale, the overlap of a face with a box, the checkpoint writer and the material fields."""

from __future__ import annotations

import os
import jax.numpy as jnp
import numpy as np
from fluidcraft.ref import heat
from fluidcraft.ref.grid import Grid


CS_SCALE = 1e-3


def coarsens_evenly(stored: int) -> bool:
    """H5's rule (``h5.coarsens_evenly``), here asked of every axis."""
    s = int(stored)
    while s % 2 == 0 and s >= 8:
        s //= 2
    return s % 2 == 0


def with_materials(grid: Grid, th, ks: float, k_cell, c_cell, region):
    """``th`` (from ``conjugate_heat.coefficients`` with the solid's conductivity ``ks``) with the faces whose two cells are
    both in ``region`` (a cell mask, all solid) set to the series value of the two cells' conductivities ``k_cell``
    times the face's open fraction in ``th`` (0 on closed boundary faces, 1 on interior and dirichlet faces), and the
    heat capacity of the cells in ``region`` set to ``c_cell``. Raises if a face it changes was not a plain solid
    face of ``th`` (``ks`` times 0 or 1): the cut faces of the fluid's band and the ``carried`` corrections stay."""
    kappa = []
    k_cell = np.asarray(k_cell, dtype=np.float64)
    region = np.asarray(region, dtype=bool)
    ks = float(ks)
    for d in range(grid.ndim):
        old = np.asarray(th.kappa[d], dtype=np.float64)
        lo, hi = np.roll(k_cell, 1, axis=d), k_cell
        both = np.roll(region, 1, axis=d) & region
        open_ = old / ks
        plain = np.isclose(open_, 0.0, rtol=0.0, atol=1e-14) | np.isclose(open_, 1.0, rtol=1e-14, atol=0.0)
        if not bool(np.all(plain[both])):
            raise ValueError(f"direction {d}: a face in the material region is not a plain solid face")
        ser = 2.0 * lo * hi / np.where(lo + hi > 0.0, lo + hi, 1.0)
        kappa.append(np.where(both, ser * np.round(open_), old))
    cap = np.where(region, np.asarray(c_cell, dtype=np.float64), np.asarray(th.cap))
    return heat.Thermal(tuple(jnp.asarray(k) for k in kappa), jnp.asarray(cap), th.source, th.held, th.value,
                        th.free, th.cf, th.kf)


def _overlap(c, lo, hi, hn):
    return np.clip((np.minimum(c + 0.5 * hn, hi) - np.maximum(c - 0.5 * hn, lo)) / hn, 0.0, 1.0)


def _save(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
