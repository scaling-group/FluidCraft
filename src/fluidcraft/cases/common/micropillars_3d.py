"""H11's geometry: the micropillar array of TSMC's silicon-integrated micro-cooler (IMC-Si), a strip of one cooling
compartment.

Nothing here needs JAX. Lengths in um; x along the flow, y up, z across (periodic).

From Lien et al., "An energy-efficient Si-integrated micro-cooler for high power and power-density computing
applications", IEEE ECTC 2024, pp. 1025-1029: a 25.2 x 32.2 mm die cooled in 3 x 3 compartments of about 92 mm^2,
each with one inlet and one outlet; in each a staggered array of egg-shaped silicon micropillars of 340 x 220 um,
150 um high, etched into silicon that keeps 625 um as its base; a lid sealed on the ribs between the compartments.

Not stated in the paper, and set here:

* the pillars' pitches. The paper's photograph of the etched die (Fig. 1a, 0.134 mm a pixel) has a texture whose
  Fourier peaks are those of a centred rectangular lattice of 0.766 x 0.400 mm (two pillars per cell: every row
  shifted by half a pitch against the one before). With the pillars' long side along the 0.766 direction the
  clearances are 134 to 180 um, which is what the paper's micrograph shows; that is taken: the flow runs along the
  pillars' long side, rows 383 um apart along the flow, pillars 400 um apart across it;
* the egg's outline: a half ellipse of 110 x 110 um at the upstream end and one of 230 x 110 um at the downstream
  end (blunt nose, tapered tail);
* the gap between the pillars' tops and the lid (the sealant's thickness): 100 um;
* the base: 100 um of it are in the box; the rest of the silicon below (and the bonding film and the thinned test
  chip) carry a uniform flux in one dimension and are added to the temperatures afterwards.
"""

from __future__ import annotations

import numpy as np

PILLAR_L, PILLAR_W, PILLAR_H = 340.0, 220.0, 150.0
NOSE, TAIL = 110.0, 230.0                         # the two half ellipses' lengths along the flow
PITCH_X, PITCH_Z = 383.0, 400.0                   # between rows along the flow; between pillars across it
GAP = 100.0                                        # between the pillars' tops and the lid
BASE = 100.0                                       # silicon below the pillars inside the box
BASE_REST = 625.0 - BASE                           # the rest of the silicon base, added in one dimension
Y_TOP = BASE + PILLAR_H + GAP
RASTER = 1.0                                       # um: the lattice the in-plane distance is built on


def egg(dx, dz):
    """Inside the pillar centred at the origin (``dx`` along the flow from the widest section)."""
    a = np.where(dx < 0.0, NOSE, TAIL)
    return (dx / a) ** 2 + (dz / (0.5 * PILLAR_W)) ** 2 < 1.0


def centres(rows: int, x_first: float, lz: float):
    """The pillars' centres (the widest section) of ``rows`` rows in a strip ``lz`` wide (a multiple of PITCH_Z)."""
    out = []
    for r in range(rows):
        x = x_first + r * PITCH_X
        z = 0.5 * PITCH_Z * (r % 2)
        while z < lz - 1e-9:
            out.append((x, z))
            z += PITCH_Z
    return out


def plane_distance(rows: int, x_first: float, lx: float, lz: float):
    """``(d, x0)``: the in-plane signed distance (um, positive in the water) to the pillars on a lattice of RASTER,
    ``d[i, k]`` at ``x = x0 + (i + 0.5) RASTER`` and ``z = (k + 0.5) RASTER``, periodic in z. Built by an exact
    distance transform of the pillars' cells on that lattice."""
    from scipy import ndimage

    pad = 400.0
    nx, nz = int(round((lx + 2 * pad) / RASTER)), int(round(lz / RASTER))
    x = -pad + (np.arange(nx) + 0.5) * RASTER
    z = (np.arange(nz) + 0.5) * RASTER
    solid = np.zeros((nx, nz), dtype=bool)
    for cx, cz in centres(rows, x_first, lz):
        i0, i1 = np.searchsorted(x, cx - NOSE - 2.0), np.searchsorted(x, cx + TAIL + 2.0)
        for shift in (-lz, 0.0, lz):
            dz = z[None, :] - (cz + shift)
            if np.abs(dz).min() > 0.5 * PILLAR_W:
                continue
            solid[i0:i1] |= egg(x[i0:i1, None] - cx, dz)
    tiled = np.concatenate([solid, solid, solid], axis=1)
    inside = ndimage.distance_transform_edt(~tiled)[:, nz:2 * nz]
    outside = ndimage.distance_transform_edt(tiled)[:, nz:2 * nz]
    d = np.where(solid, -(outside - 0.5), inside - 0.5) * RASTER
    return d, -pad


def node_distance(h_um: float, cells, ghost, rows: int, x_first: float) -> np.ndarray:
    """The signed distance in half cells on the nodes of the half-cell lattice of a stored grid, periodic in z (no
    ghost layers there): water above the base between and above the pillars, up to the lid, which is the domain
    wall."""
    from scipy import ndimage

    half = 0.5 * h_um
    lx, lz = cells[0] * h_um, cells[2] * h_um
    plane, x0 = plane_distance(rows, x_first, lx, lz)
    x = (np.arange(2 * (cells[0] + 2 * ghost[0]) + 1) - 2 * ghost[0]) * half
    y = (np.arange(2 * (cells[1] + 2 * ghost[1]) + 1) - 2 * ghost[1]) * half
    z = np.arange(2 * cells[2] + 1) * half
    xi = (np.clip(x, x0 + 1.0, x0 + plane.shape[0] * RASTER - 1.0) - x0) / RASTER - 0.5
    zi = (z % lz) / RASTER - 0.5
    p = ndimage.map_coordinates(plane, np.meshgrid(xi, zi, indexing="ij"), order=1, mode="grid-wrap")
    top = BASE + PILLAR_H
    out = np.empty((x.size, y.size, z.size))
    for j, yy in enumerate(y):
        if yy < BASE:                      # in the base: the water is above, beside a pillar's foot
            slab = -np.hypot(BASE - yy, np.maximum(-p, 0.0))
        elif yy <= top:                    # between the pillars
            slab = np.where(p > 0.0, np.minimum(p, yy - BASE), -np.minimum(-p, top - yy))
        else:                              # above the pillars' tops
            slab = np.minimum(np.hypot(np.maximum(p, 0.0), yy - top), yy - BASE)
        out[:, j, :] = slab
    out /= half
    return out


