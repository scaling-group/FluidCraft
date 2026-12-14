"""Uniform MAC (staggered) grid for the reference layer, periodic or bounded per direction.

Index convention, for any dimension n (2 or 3), on the stored arrays:

* cell ``i = (i_0, ..., i_{n-1})`` covers ``[(i_d - g_d) h, (i_d - g_d + 1) h]``
  in every direction ``d``, with ``g_d`` ghost cells per side (zero in
  periodic directions);
* the pressure ``p[i]`` lives at the cell centre;
* the velocity component ``u_d[i]`` lives at the centre of the lower
  ``d``-face of cell ``i``.

All arrays of one grid have the shape ``grid.shape``, ghost layers included.
Neighbours are read with ``jnp.roll`` (a gather), never written with a
scatter. In a bounded direction the interior cells are ``g_d .. g_d + N_d - 1``;
the faces ``g_d`` and ``g_d + N_d`` are the boundary faces (``x_d = 0`` and
``x_d = L_d``), and ghost cells are dead in the Poisson problem: the boundary
faces carry zero weight, which is the homogeneous Neumann condition of the
projection. The periodic wrap of a bounded direction only ever connects ghost
layers, so the periodic stencils of :mod:`fluidcraft.ref.ops` serve both cases;
the boundary conditions fill the ghost layers (:mod:`fluidcraft.ref.boundary`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """A uniform grid with spacing ``h`` in every direction.

    ``periodic`` (default: every direction) and ``ghost`` (default: 0 in
    periodic directions, 1 in bounded ones) describe the layout; ``shape`` is
    the stored shape, ghost layers included.
    """

    shape: tuple[int, ...]
    h: float
    periodic: tuple[bool, ...] | None = None
    ghost: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        shape = tuple(int(n) for n in self.shape)
        if len(shape) not in (2, 3):
            raise ValueError(f"only 2D and 3D grids are supported, got {shape}")
        periodic = (True,) * len(shape) if self.periodic is None else tuple(bool(p) for p in self.periodic)
        ghost = tuple(0 if p else 1 for p in periodic) if self.ghost is None else tuple(int(g) for g in self.ghost)
        if len(periodic) != len(shape) or len(ghost) != len(shape):
            raise ValueError("periodic and ghost need one entry per direction")
        for p, g in zip(periodic, ghost):
            if (p and g != 0) or (not p and g < 1):
                raise ValueError(f"periodic directions have no ghost cells, bounded ones at least one: "
                                 f"periodic={periodic}, ghost={ghost}")
        cells = tuple(n - 2 * g for n, g in zip(shape, ghost))
        # a periodic direction of one or two cells: the planes of a 2D case on the 3D core
        if any(n < 4 and not (p and n >= 1) for n, p in zip(cells, periodic)):
            raise ValueError(f"need at least 4 cells per direction, got {cells}")
        if not self.h > 0.0:
            raise ValueError(f"spacing must be positive, got {self.h}")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "periodic", periodic)
        object.__setattr__(self, "ghost", ghost)

    @classmethod
    def periodic_box(cls, n: int, ndim: int, length: float = 2.0 * np.pi) -> "Grid":
        """A cube of edge ``length`` with ``n`` cells per direction."""
        return cls(shape=(n,) * ndim, h=length / n)

    @classmethod
    def bounded(cls, cells, h: float, periodic=None, ghost=None, align: int = 1) -> "Grid":
        """A grid with ``cells`` interior cells per direction (bounded unless ``periodic`` says so).

        Without an explicit ``ghost``, each bounded direction gets the fewest
        ghost cells (at least one) that make its stored size a multiple of
        ``align``, so that multigrid can halve it often.
        """
        cells = tuple(int(n) for n in cells)
        periodic = (False,) * len(cells) if periodic is None else tuple(bool(p) for p in periodic)
        if ghost is None:
            ghost = []
            for n, p in zip(cells, periodic):
                if p:
                    ghost.append(0)
                    continue
                g = 1
                while (n + 2 * g) % align:
                    g += 1
                    if g > align:
                        raise ValueError(f"cannot pad {n} cells to a multiple of {align}")
                ghost.append(g)
        shape = tuple(n + 2 * g for n, g in zip(cells, ghost))
        return cls(shape=shape, h=h, periodic=periodic, ghost=tuple(ghost))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def cells(self) -> tuple[int, ...]:
        """Interior cells per direction."""
        return tuple(n - 2 * g for n, g in zip(self.shape, self.ghost))

    @property
    def lengths(self) -> tuple[float, ...]:
        return tuple(n * self.h for n in self.cells)

    @property
    def interior(self) -> tuple[slice, ...]:
        return tuple(slice(g, g + n) for g, n in zip(self.ghost, self.cells))

    def centres(self) -> tuple[np.ndarray, ...]:
        """Coordinates of the cell centres, where the pressure lives."""
        return self._points(tuple(0.5 for _ in self.shape))

    def faces(self, d: int) -> tuple[np.ndarray, ...]:
        """Coordinates of the lower ``d``-faces, where ``u_d`` lives."""
        return self._points(tuple(0.0 if e == d else 0.5 for e in range(self.ndim)))

    def _points(self, offset: tuple[float, ...]) -> tuple[np.ndarray, ...]:
        axes = []
        for n, o, g in zip(self.shape, offset, self.ghost):
            index = np.arange(n) if g == 0 else np.arange(n) - g
            axes.append((index + o) * self.h)
        return tuple(np.meshgrid(*axes, indexing="ij"))

    def _index(self, d: int) -> np.ndarray:
        """Stored index along direction ``d``, broadcast to ``shape``."""
        return np.arange(self.shape[d]).reshape(tuple(-1 if e == d else 1 for e in range(self.ndim)))

    def cell_mask(self) -> np.ndarray:
        """Interior cells (all cells of a periodic grid)."""
        mask = np.ones(self.shape, dtype=bool)
        for d in range(self.ndim):
            if not self.periodic[d]:
                i = self._index(d)
                mask = mask & (i >= self.ghost[d]) & (i < self.ghost[d] + self.cells[d])
        return mask

    def face_mask(self, d: int) -> np.ndarray:
        """``d``-faces that carry flux: strictly inside in ``d``, on interior cells across it."""
        mask = np.ones(self.shape, dtype=bool)
        for e in range(self.ndim):
            if self.periodic[e]:
                continue
            i, g, n = self._index(e), self.ghost[e], self.cells[e]
            mask = mask & (((i > g) & (i < g + n)) if e == d else ((i >= g) & (i < g + n)))
        return mask

    def face_weights(self) -> tuple[np.ndarray, ...]:
        """1 on the faces that carry flux, 0 on boundary and ghost faces (the Neumann condition)."""
        return tuple(self.face_mask(d).astype(np.float64) for d in range(self.ndim))

    def boundary_index(self, d: int, side: int) -> int:
        """Stored index of the boundary ``d``-face: ``side = 0`` at ``x_d = 0``, 1 at ``x_d = L_d``."""
        if self.periodic[d]:
            raise ValueError(f"direction {d} is periodic")
        return self.ghost[d] + (self.cells[d] if side else 0)
