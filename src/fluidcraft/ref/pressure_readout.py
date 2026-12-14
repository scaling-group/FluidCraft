"""Pressure read-out outside the immersed band.

The step's potential inside the BDIM band (cells whose centre lies within the band, and cells in the body) is
not the pressure: in a channel the near-wall cells carry a potential whose streamwise slope is about 4% below the
core's, on both grids of H4. Every reported pressure therefore reads cells at least
``d_min`` from every immersed wall:

* :func:`interior_mask`: the cells at least ``d_min_cells`` cells from every immersed wall (and, optionally, from the
  domain walls given as extra distance fields);
* :func:`section_profile`: the area mean of the pressure over the interior cells of each slice normal to an axis.

``D_MIN_CELLS = 3`` is the band (``eps`` = 1 cell) plus the error layer of about two cells next to it.
Old read-outs that average every cell whose centre is in the fluid stay in the benches under an
``_all_fluid`` name, for history. NumPy only; gather only.
"""

from __future__ import annotations

import numpy as np

D_MIN_CELLS = 3.0


def interior_mask(dist, h: float, d_min_cells: float = D_MIN_CELLS, extra=()) -> np.ndarray:
    """Cells at least ``d_min_cells * h`` from every immersed wall.

    ``dist``: the signed distance to the immersed walls at the cell centres (positive in the fluid, unshifted:
    the true geometry, not the distance the kernels see); ``extra``: further distance fields (for example the
    distance to a no-slip domain wall) that must also be at least ``d_min_cells * h``.
    """
    lim = d_min_cells * h
    mask = np.asarray(dist) >= lim
    for e in extra:
        mask &= np.asarray(e) >= lim
    return mask


def section_profile(p, mask, axis: int = 0, sl=None) -> tuple[np.ndarray, np.ndarray]:
    """``(mean, count)``: per slice normal to ``axis`` the mean of ``p`` over ``mask`` (uniform cells: the area
    mean) and the number of cells; slices without core cells give ``nan``. ``sl`` restricts the slices (a slice
    object along ``axis``, for example the interior cells)."""
    p, mask = np.asarray(p), np.asarray(mask)
    if sl is not None:
        idx = [slice(None)] * p.ndim
        idx[axis] = sl
        p, mask = p[tuple(idx)], mask[tuple(idx)]
    other = tuple(a for a in range(p.ndim) if a != axis)
    count = mask.sum(axis=other)
    total = np.where(mask, p, 0.0).sum(axis=other)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return mean, count
