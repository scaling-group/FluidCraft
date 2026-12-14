"""Static nested grids with 2:1 refinement: the composite grid of the reference layer (roadmap P2).

Levels: level 0 is the finest and level
``l`` has the spacing ``h_l = 2^l h_0``. The coarsest level ``L - 1`` covers the domain with its
boundary conditions (a :class:`~fluidcraft.ref.grid.Grid`, periodic or bounded per direction). Every
finer level is a rectangular patch, fixed in space, aligned with the cells of the next coarser
level (its parent) and at least ``MARGIN`` parent cells away from the parent's boundary. A patch
is a bounded :class:`Grid` of its own with at least ``MIN_GHOST`` ghost layers per side; its
interior corner sits at ``origins[l]`` (physical coordinates). All shapes are static.

Composite unknowns
------------------
* Cells: every interior cell of level 0, and the cells of a coarser level that no finer level
  covers (its *valid* cells).
* Faces: a patch owns the faces of its closed region, the faces on its boundary (the coarse-fine
  interface, CFI) included; the coarsest level carries all its faces. Covered faces of a parent
  hold the mean of the fine faces on them (:func:`average_faces`), so the divergence of a valid
  parent cell next to the CFI sees the sum of the fine fluxes: mass is refluxed by construction.

Operators
---------
* Ghost cells of a patch next to its faces (:func:`_scalar_stencil`): the quadratic coarse-fine
  interpolation of Martin & Cartwright (1996), as in Chombo's QuadCFInterp: tensor-product
  quadratic interpolation along the interface on the parent cells next to the patch, then the
  quadratic through that value and the first two fine cells along the normal (weights 8/15, 2/3
  and -1/5). It is exact for quadratics, so the fine gradient at the CFI is second order.
* Ghost faces of a patch, read by the momentum stencils (:func:`_velocity_stencil`):
  tensor-product quadratic interpolation of the parent faces of the same component, covered
  ones holding the fine means.
* Composite gradient (:func:`composite_flux`): each level's gradient of its ghost-filled
  potential times its face weights; covered parent faces take the mean of the fine fluxes.
  Composite divergence: each level's divergence on its valid cells. The composite Laplacian
  ``D G`` is conservative (its volume-weighted sum vanishes) and second order across the CFI,
  but not symmetric: ``D = -G^T`` fails at the CFI.
  The projection ``u - G phi`` with ``D G phi = D u`` is exact on the composite grid to the solver
  tolerance; it is oblique, not orthogonal.
* Solver (:class:`CompositeProjection`): flexible GMRES (:func:`fgmres`, BiCGStab as an option)
  preconditioned by one FAC V-cycle (:func:`make_fac`): a patch V-cycle (Galerkin multigrid built
  from :mod:`fluidcraft.ref.multigrid`, with the CFI lumped into a Dirichlet-type diagonal), the coarse
  correction (recursively; the coarsest level by :func:`fluidcraft.ref.multigrid.make_vcycle`) and a
  second patch V-cycle. Every inner product is a fixed-order sum (:func:`fluidcraft.ref.ops.fixed_sum`);
  every transfer is a gather with static indices or a slice.
* Time stepping (:func:`make_step`): Heun with a full composite projection in each stage and the
  same time step on all levels; the immersion slots act on level 0 only. :func:`make_subcycled_step`
  is the first subcycling variant (2:1, interface fluxes owned by the parent).
* The coarse-fine interpolation of the potential is a parameter (``INTERFACES``) so that the
  symmetric two-point scheme can be measured against the quadratic one; for that symmetric scheme
  ``CompositeProjection(..., method="pcg")`` is a flexible preconditioned CG (:func:`pcg`).
* Opt-in momentum refluxing (``make_step(..., reflux=True)``, :func:`make_reflux_rhs`): the
  staggered control volumes (the CFI faces normal to
  their component reach to the parent cell centre) and the parent's fluxes through a patch
  boundary replaced by the fine ones, so ``sum V R`` over :func:`control_volumes` vanishes on a
  periodic box; with ``interface="constant"`` the composite gradient sums to zero as well.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import boundary
from . import multigrid as mg
from . import ops, stepper
from .grid import Grid
from .poisson import dead_cells

RATIO = 2
MIN_GHOST = 2          # the momentum stencils of a boundary face read one face beyond it
MARGIN = 3             # parent cells between a patch and the parent's boundary
# Coarse-fine interpolation of the potential. Along the
# normal, the ghost value from the parent line and the first two fine cells; along the interface,
# the parent nodes around the target. "quadratic" (default, Martin & Cartwright 1996) is exact for
# quadratics; "linear" for linear functions; "constant" takes the parent cell itself and the linear
# normal weights, which makes the composite Laplacian symmetric (D = -G^T, the two-point scheme of
# Losasso et al. 2006) at the cost of an O(1) tangential error in the CFI gradient.
INTERFACES = ("quadratic", "linear", "constant")
CF_NORMAL = {"quadratic": (8.0 / 15.0, 2.0 / 3.0, -1.0 / 5.0),
             "linear": (2.0 / 3.0, 1.0 / 3.0, 0.0),
             "constant": (2.0 / 3.0, 1.0 / 3.0, 0.0)}


def cf_lumped(interface: str = "quadratic") -> float:
    """The CFI row of a patch with the parent at zero, lumped onto the diagonal: ``1 - (fine weights)``."""
    w = CF_NORMAL[interface]
    return 1.0 - w[1] - w[2]


def _tangential(eta, interface: str):
    """``[(offset, weights)]`` of the parent nodes along one direction for targets at ``eta`` (+-1/4)."""
    eta = np.asarray(eta, dtype=np.float64)
    if interface == "quadratic":
        w = _quadratic(eta)
        return [(-1, w[0]), (0, w[1]), (1, w[2])]
    if interface == "linear":
        a = np.abs(eta)
        return [(-1, np.where(eta < 0.0, a, 0.0)), (0, 1.0 - a), (1, np.where(eta > 0.0, a, 0.0))]
    if interface == "constant":
        return [(0, np.ones_like(eta))]
    raise ValueError(f"unknown interface interpolation {interface!r}")


def _quadratic(eta):
    """Lagrange weights of the nodes -1, 0 and 1 at ``eta``."""
    eta = np.asarray(eta, dtype=np.float64)
    return (0.5 * eta * (eta - 1.0), 1.0 - eta * eta, 0.5 * eta * (eta + 1.0))


def _ghost(cells: int, align: int) -> int:
    """Fewest ghost layers (at least MIN_GHOST) that make the stored size a multiple of ``align``."""
    g = MIN_GHOST
    while (cells + 2 * g) % align:
        g += 1
        if g > MIN_GHOST + align:
            raise ValueError(f"cannot pad {cells} cells to a multiple of {align}")
    return g


@dataclass(frozen=True)
class NestedGrid:
    """The levels of a static composite grid.

    ``grids[l]`` is level ``l`` (0 finest); ``origins[l]`` the physical coordinates of the lower
    corner of its interior; for ``l < L - 1``, level ``l`` covers the parent cells
    ``lowers[l] .. lowers[l] + extents[l]`` (interior indices of level ``l + 1``).
    """

    grids: tuple
    origins: tuple
    lowers: tuple
    extents: tuple

    @property
    def levels(self) -> int:
        return len(self.grids)

    @property
    def ndim(self) -> int:
        return self.grids[0].ndim

    def centres(self, level: int) -> tuple:
        """Physical coordinates of the cell centres of a level."""
        return tuple(p + o for p, o in zip(self.grids[level].centres(), self.origins[level]))

    def faces(self, level: int, d: int) -> tuple:
        """Physical coordinates of the lower ``d``-faces of a level."""
        return tuple(p + o for p, o in zip(self.grids[level].faces(d), self.origins[level]))

    def cells(self, valid_only: bool = True) -> int:
        """Composite cells (valid cells of every level), or all interior cells of every level."""
        total = 0
        for l, grid in enumerate(self.grids):
            mask = valid_cells(self, l) if valid_only else grid.cell_mask()
            total += int(mask.sum())
        return total

    def stored(self) -> int:
        """Stored cells of every level, ghost layers included."""
        return sum(g.size for g in self.grids)


def nest(coarse: Grid, boxes, align: int = 8, ghost: int | None = None) -> NestedGrid:
    """Levels from the coarsest grid and the patch boxes ``[(lower, extent), ...]``.

    The boxes are ordered from the coarsest patch to the finest, each in interior cells of its
    parent: the patch covers the parent cells ``lower .. lower + extent`` in every direction and
    has ``2 extent`` cells of half the parent's spacing. Without ``ghost``, every direction of a
    patch gets the fewest ghost layers (at least MIN_GHOST) that make its stored size a multiple of
    ``align``, so that the patch V-cycle can halve it.
    """
    grids, origins, lowers, extents = [coarse], [tuple(0.0 for _ in coarse.shape)], [], []
    for lower, extent in boxes:
        parent, origin = grids[-1], origins[-1]
        lower = tuple(int(v) for v in lower)
        extent = tuple(int(v) for v in extent)
        if len(lower) != parent.ndim or len(extent) != parent.ndim:
            raise ValueError("a box needs one lower corner and one extent per direction")
        for d in range(parent.ndim):
            if extent[d] < 2:
                raise ValueError(f"a patch needs at least 2 parent cells per direction, got {extent}")
            if lower[d] < MARGIN or lower[d] + extent[d] > parent.cells[d] - MARGIN:
                raise ValueError(f"patch {lower} + {extent} is not {MARGIN} cells inside its parent "
                                 f"of {parent.cells} cells")
        cells = tuple(RATIO * e for e in extent)
        gh = tuple(_ghost(n, align) if ghost is None else int(ghost) for n in cells)
        if min(gh) < MIN_GHOST:
            raise ValueError(f"a patch needs at least {MIN_GHOST} ghost layers")
        grids.append(Grid.bounded(cells, parent.h / RATIO, periodic=(False,) * parent.ndim, ghost=gh))
        origins.append(tuple(o + a * parent.h for o, a in zip(origin, lower)))
        lowers.append(lower)
        extents.append(extent)
    return NestedGrid(tuple(reversed(grids)), tuple(reversed(origins)), tuple(reversed(lowers)),
                  tuple(reversed(extents)))


# --------------------------------------------------------------------------- masks (numpy, static)

def _axis(shape, d: int) -> np.ndarray:
    return np.arange(shape[d]).reshape(tuple(-1 if e == d else 1 for e in range(len(shape))))


def _box(shape, lo, hi) -> np.ndarray:
    mask = np.ones(shape, dtype=bool)
    for d in range(len(shape)):
        i = _axis(shape, d)
        mask = mask & (i >= lo[d]) & (i < hi[d])
    return mask


def carried_faces(nested: NestedGrid, l: int, d: int) -> np.ndarray:
    """``d``-faces that level ``l`` carries: the closed patch region, or every face of the coarsest level."""
    grid = nested.grids[l]
    if l == nested.levels - 1:
        return np.ones(grid.shape, dtype=bool)
    hi = tuple(g + n + (1 if e == d else 0) for e, (g, n) in enumerate(zip(grid.ghost, grid.cells)))
    return _box(grid.shape, grid.ghost, hi)


def covered_cells(nested: NestedGrid, l: int) -> np.ndarray:
    """Cells of level ``l`` under level ``l - 1`` (none on level 0)."""
    grid = nested.grids[l]
    if l == 0:
        return np.zeros(grid.shape, dtype=bool)
    lo, ext = nested.lowers[l - 1], nested.extents[l - 1]
    start = tuple(g + a for g, a in zip(grid.ghost, lo))
    return _box(grid.shape, start, tuple(s + e for s, e in zip(start, ext)))


def covered_faces(nested: NestedGrid, l: int, d: int) -> np.ndarray:
    """``d``-faces of level ``l`` in the closed region of level ``l - 1``, the CFI included."""
    grid = nested.grids[l]
    if l == 0:
        return np.zeros(grid.shape, dtype=bool)
    lo, ext = nested.lowers[l - 1], nested.extents[l - 1]
    start = tuple(g + a for g, a in zip(grid.ghost, lo))
    stop = tuple(s + e + (1 if k == d else 0) for k, (s, e) in enumerate(zip(start, ext)))
    return _box(grid.shape, start, stop)


def valid_cells(nested: NestedGrid, l: int, start: int = 0) -> np.ndarray:
    """Composite cells of level ``l`` in the problem of levels ``start .. L - 1``."""
    mask = nested.grids[l].cell_mask()
    if l > start:
        mask = mask & ~covered_cells(nested, l)
    return mask


def valid_faces(nested: NestedGrid, l: int, d: int) -> np.ndarray:
    """Composite faces of level ``l``: carried and not covered by a finer level."""
    mask = carried_faces(nested, l, d)
    if l > 0:
        mask = mask & ~covered_faces(nested, l, d)
    return mask


# --------------------------------------------------------------------------- gathers with static indices

def _flat(shape, index, periodic) -> np.ndarray:
    out = []
    for i, s, p in zip(index, shape, periodic):
        i = np.asarray(i, dtype=np.int64)
        if p:
            i = np.mod(i, s)
        if np.any(i < 0) or np.any(i >= s):
            raise ValueError("a coarse-fine stencil leaves the stored array; enlarge MARGIN or the parent")
        out.append(i)
    return np.ravel_multi_index(tuple(np.broadcast_arrays(*out)), shape)


def _pack(shape, pos, own, par) -> dict:
    """Targets ``pos`` (flat indices into the fine array) and their terms, as static numpy arrays."""
    size, count = int(np.prod(shape)), pos.size
    if np.unique(pos).size != count:
        raise ValueError("duplicate ghost targets")
    slot = np.full(size, count, dtype=np.int64)
    slot[pos] = np.arange(count)
    mask = np.zeros(size, dtype=bool)
    mask[pos] = True
    return {"slot": slot.reshape(shape), "mask": mask.reshape(shape), "own": own, "par": par,
            "count": count}


def _terms(flat, idx, w):
    out = None
    for k in range(idx.shape[0]):
        term = jnp.asarray(w[k], dtype=flat.dtype) * flat[idx[k]]
        out = term if out is None else out + term
    return out


def _fill(stencil: dict, fine, parent):
    """``fine`` with its ghost targets replaced by the stencil values (gathers only)."""
    values = _terms(parent.ravel(), *stencil["par"])
    if stencil["own"] is not None:
        values = values + _terms(fine.ravel(), *stencil["own"])
    values = jnp.concatenate([values, jnp.zeros((1,), dtype=values.dtype)])
    return jnp.where(stencil["mask"], values[stencil["slot"]], fine)


def _scalar_stencil(nested: NestedGrid, l: int, interface: str = "quadratic") -> dict:
    """Coarse-fine interpolation of the ghost cells next to the faces of patch ``l``.

    For the ghost cell beyond the low ``d``-face of fine cell ``j`` (and alike on the high side),
    with fine spacing ``h`` and the CFI at 0: the ghost centre is at ``-h/2``, the centre of the
    parent cell of the line just outside the patch at ``-h``, the first two fine centres at ``h/2``
    and ``3h/2``. ``"quadratic"``: tensor-product quadratic interpolation along the interface on
    the parent line (nodes ``J - 1, J, J + 1``, targets at ``-1/4`` or ``1/4`` of a parent cell),
    then ``ghost = 8/15 parent + 2/3 fine_0 - 1/5 fine_1``, the quadratic through the three
    centres. ``"linear"`` and ``"constant"``: see ``INTERFACES``. Edge and corner ghost cells are
    not filled: the composite gradient reads only the face neighbours.
    """
    fine, par = nested.grids[l], nested.grids[l + 1]
    n, lo, ext = fine.ndim, nested.lowers[l], nested.extents[l]
    gf, gp = fine.ghost, par.ghost
    normal = CF_NORMAL[interface]
    pos, own_i, own_w, par_i, par_w = [], [], [], [], []
    for d in range(n):
        tang = [e for e in range(n) if e != d]
        mesh = [m.ravel() for m in np.meshgrid(*[np.arange(2 * ext[e]) for e in tang], indexing="ij")]
        count = mesh[0].size
        for side in (0, 1):
            if side == 0:
                ghost_i, first, second, line = -1, 0, 1, lo[d] - 1
            else:
                ghost_i, first, second, line = 2 * ext[d], 2 * ext[d] - 1, 2 * ext[d] - 2, lo[d] + ext[d]

            def fine_flat(i_d):
                index = [None] * n
                index[d] = np.full(count, i_d + gf[d])
                for e, m in zip(tang, mesh):
                    index[e] = m + gf[e]
                return _flat(fine.shape, index, (False,) * n)

            pos.append(fine_flat(ghost_i))
            own_i.append(np.stack([fine_flat(first), fine_flat(second)]))
            own_w.append(np.stack([np.full(count, normal[1]), np.full(count, normal[2])]))
            node = [lo[e] + m // 2 for e, m in zip(tang, mesh)]
            taps = [_tangential(np.where(m % 2 == 0, -0.25, 0.25), interface) for m in mesh]
            idx_terms, w_terms = [], []
            for choice in itertools.product(*[range(len(t)) for t in taps]):
                index = [None] * n
                index[d] = np.full(count, line + gp[d])
                w = np.full(count, normal[0])
                for k, (e, q) in enumerate(zip(tang, choice)):
                    o, wk = taps[k][q]
                    index[e] = node[k] + o + gp[e]
                    w = w * wk
                idx_terms.append(_flat(par.shape, index, par.periodic))
                w_terms.append(w)
            par_i.append(np.stack(idx_terms))
            par_w.append(np.stack(w_terms))
    return _pack(fine.shape, np.concatenate(pos),
                 (np.concatenate(own_i, axis=1), np.concatenate(own_w, axis=1)),
                 (np.concatenate(par_i, axis=1), np.concatenate(par_w, axis=1)))


def _velocity_stencil(nested: NestedGrid, l: int, c: int) -> dict:
    """Tensor-product quadratic interpolation of the ghost ``c``-faces of patch ``l`` from its parent.

    Every face of component ``c`` within two fine cells of the owned region (and stored) that the
    patch does not own takes the quadratic interpolation of the parent's ``c``-faces around it.
    Along ``c`` the parent nodes are its faces, across ``c`` its cell centres; the three nodes
    nearest to the target are used in each direction. Covered parent faces hold fine means, so the
    stencil may read them.
    """
    fine, par = nested.grids[l], nested.grids[l + 1]
    n, lo, ext = fine.ndim, nested.lowers[l], nested.extents[l]
    gf, gp = fine.ghost, par.ghost
    ranges = []
    for e in range(n):
        top = 2 * ext[e] + (2 if e == c else 1)
        ranges.append(np.arange(max(-gf[e], -2), min(2 * ext[e] + gf[e] - 1, top) + 1))
    mesh = [m.ravel() for m in np.meshgrid(*ranges, indexing="ij")]
    owned = np.ones(mesh[0].size, dtype=bool)
    for e in range(n):
        owned &= (mesh[e] >= 0) & (mesh[e] <= 2 * ext[e] - (0 if e == c else 1))
    mesh = [m[~owned] for m in mesh]
    count = mesh[0].size
    nodes = [lo[e] + mesh[e] / 2.0 - (0.0 if e == c else 0.25) for e in range(n)]
    near = [np.floor(t + 0.5).astype(np.int64) for t in nodes]
    weights = [_quadratic(t - j) for t, j in zip(nodes, near)]
    idx_terms, w_terms = [], []
    for offsets in itertools.product((-1, 0, 1), repeat=n):
        index = [near[e] + offsets[e] + gp[e] for e in range(n)]
        w = np.ones(count)
        for e in range(n):
            w = w * weights[e][offsets[e] + 1]
        idx_terms.append(_flat(par.shape, index, par.periodic))
        w_terms.append(w)
    pos = _flat(fine.shape, [mesh[e] + gf[e] for e in range(n)], (False,) * n)
    return _pack(fine.shape, pos, None, (np.stack(idx_terms), np.stack(w_terms)))


def scalar_stencils(nested: NestedGrid, interface: str = "quadratic") -> list:
    if interface not in INTERFACES:
        raise ValueError(f"unknown interface interpolation {interface!r}")
    return [_scalar_stencil(nested, l, interface) for l in range(nested.levels - 1)]


def velocity_stencils(nested: NestedGrid) -> list:
    return [[_velocity_stencil(nested, l, c) for c in range(nested.ndim)]
            for l in range(nested.levels - 1)]


def fill_scalar(nested: NestedGrid, phi, stencils=None, start: int = 0) -> list:
    """Each patch's ghost cells next to its faces from its parent (quadratic coarse-fine interpolation)."""
    stencils = scalar_stencils(nested) if stencils is None else stencils
    out = list(phi)
    for l in range(start, nested.levels - 1):
        out[l] = _fill(stencils[l], phi[l], phi[l + 1])
    return out


def fill_velocity(nested: NestedGrid, u, stencils=None, coarse_fill=None) -> list:
    """Ghost faces of every patch from its parent; the coarsest level through ``coarse_fill`` (domain conditions)."""
    stencils = velocity_stencils(nested) if stencils is None else stencils
    out = list(u)
    if coarse_fill is not None:
        out[-1] = coarse_fill(out[-1])
    for l in range(nested.levels - 2, -1, -1):
        out[l] = tuple(_fill(stencils[l][c], out[l][c], out[l + 1][c]) for c in range(nested.ndim))
    return out


# --------------------------------------------------------------------------- restriction and prolongation

def _pair_sum(x, axis: int):
    """``x[2i] + x[2i + 1]`` along ``axis`` (a fixed order: the sum of two numbers is exact in either order)."""
    return (jax.lax.slice_in_dim(x, 0, x.shape[axis], 2, axis=axis)
            + jax.lax.slice_in_dim(x, 1, x.shape[axis], 2, axis=axis))


def average_cells(nested: NestedGrid, l: int, fine, parent):
    """Cells of level ``l + 1`` under level ``l`` := the mean of the ``2^n`` fine cells of each."""
    fg, pg = nested.grids[l], nested.grids[l + 1]
    lo, ext = nested.lowers[l], nested.extents[l]
    block = fine[fg.interior]
    for axis in range(fg.ndim):
        block = _pair_sum(block, axis)
    block = block / float(RATIO ** fg.ndim)
    pad = [(g + a, s - g - a - e) for g, a, e, s in zip(pg.ghost, lo, ext, pg.shape)]
    return jnp.where(covered_cells(nested, l + 1), jnp.pad(block, pad), parent)


def average_faces(nested: NestedGrid, l: int, fine, parent) -> tuple:
    """Faces of level ``l + 1`` in the closed region of level ``l`` := the mean of the ``2^(n-1)`` fine faces on each."""
    fg, pg = nested.grids[l], nested.grids[l + 1]
    lo, ext = nested.lowers[l], nested.extents[l]
    n = fg.ndim
    out = list(parent)
    for d in range(n):
        index = []
        for e in range(n):
            g = fg.ghost[e]
            index.append(slice(g, g + 2 * ext[e] + 1, 2) if e == d else slice(g, g + 2 * ext[e]))
        block = fine[d][tuple(index)]
        for e in range(n):
            if e != d:
                block = _pair_sum(block, e)
        block = block / float(RATIO ** (n - 1))
        pad = [(g + a, s - g - a - e - (1 if k == d else 0))
               for k, (g, a, e, s) in enumerate(zip(pg.ghost, lo, ext, pg.shape))]
        out[d] = jnp.where(covered_faces(nested, l + 1, d), jnp.pad(block, pad), parent[d])
    return tuple(out)


def average_down(nested: NestedGrid, u) -> list:
    """Covered faces of every parent := fine means, from the finest level up."""
    out = list(u)
    for l in range(nested.levels - 1):
        out[l + 1] = average_faces(nested, l, out[l], out[l + 1])
    return out


def average_down_cells(nested: NestedGrid, p) -> list:
    out = list(p)
    for l in range(nested.levels - 1):
        out[l + 1] = average_cells(nested, l, out[l], out[l + 1])
    return out


def interpolate_cells(nested: NestedGrid, l: int, parent):
    """Linear interpolation of a parent cell field into the interior of patch ``l`` (ghost cells zero)."""
    fg, pg = nested.grids[l], nested.grids[l + 1]
    lo, ext = nested.lowers[l], nested.extents[l]
    index = tuple(slice(g + a - 1, g + a + e + 1) for g, a, e in zip(pg.ghost, lo, ext))
    fine = mg.prolong(parent[index], (False,) * fg.ndim)
    fine = fine[tuple(slice(RATIO, RATIO + RATIO * e) for e in ext)]
    return jnp.pad(fine, [(g, g) for g in fg.ghost])


# --------------------------------------------------------------------------- composite operators

def composite_flux(nested: NestedGrid, phi, mu, stencils=None, start: int = 0) -> list:
    """``mu G phi`` on every level of the problem ``start .. L - 1``; covered parent faces get fine means."""
    stencils = scalar_stencils(nested) if stencils is None else stencils
    filled = fill_scalar(nested, phi, stencils, start)
    flux = [None] * nested.levels
    for l in range(start, nested.levels):
        flux[l] = tuple(m * g for m, g in zip(mu[l], ops.gradient(filled[l], nested.grids[l].h)))
    for l in range(start, nested.levels - 1):
        flux[l + 1] = average_faces(nested, l, flux[l], flux[l + 1])
    return flux


def divergence(nested: NestedGrid, u, start: int = 0) -> list:
    """Divergence of a composite face field (covered faces averaged down) on the valid cells."""
    out = [None] * nested.levels
    for l in range(start, nested.levels):
        mask = valid_cells(nested, l, start)
        out[l] = jnp.where(mask, ops.divergence(u[l], nested.grids[l].h), 0.0)
    return out


def make_operator(nested: NestedGrid, mu, start: int = 0, stencils=None):
    """``phi -> D(mu G phi) - c dead phi`` on the composite cells of the levels ``start .. L - 1``.

    Dead cells (every face weight zero, inside a body) are pinned as in
    :func:`fluidcraft.ref.poisson.weighted_operator`; the output is zero on cells that are not composite
    unknowns (covered parent cells, ghost cells).
    """
    stencils = scalar_stencils(nested) if stencils is None else stencils
    valid = [jnp.asarray(valid_cells(nested, l, start)) for l in range(nested.levels)]
    dead = [valid[l] & dead_cells(mu[l]) for l in range(nested.levels)]
    pin = [2.0 * nested.ndim / g.h ** 2 for g in nested.grids]

    def apply(phi):
        flux = composite_flux(nested, phi, mu, stencils, start)
        out = [None] * nested.levels
        for l in range(start, nested.levels):
            div = ops.divergence(flux[l], nested.grids[l].h) - pin[l] * jnp.where(dead[l], phi[l], 0.0)
            out[l] = jnp.where(valid[l], div, 0.0)
        return out

    return apply


def _volumes(nested: NestedGrid, start: int = 0) -> list:
    """Cell volume on the composite cells of each level, zero elsewhere (numpy)."""
    return [valid_cells(nested, l, start).astype(np.float64) * g.h ** g.ndim
            for l, g in enumerate(nested.grids)]


def make_dot(nested: NestedGrid, start: int = 0):
    """Volume-weighted inner product over the composite cells.

    The weighted products of all levels are concatenated in a fixed order and reduced by one
    :func:`fluidcraft.ref.ops.fixed_sum`: one summation tree, part of the program.
    """
    vol = _volumes(nested, start)

    def dot(a, b):
        parts = [(jnp.asarray(vol[l], dtype=a[l].dtype) * a[l] * b[l]).ravel()
                 for l in range(start, nested.levels)]
        return ops.fixed_sum(jnp.concatenate(parts))

    return dot


def make_dots(nested: NestedGrid):
    """``(V, w) -> [<V_i, w>]`` for a stack of composite vectors (leading axis), one reduction for all."""
    vol = _volumes(nested)

    def dots(stack, w):
        parts = []
        for l in range(nested.levels):
            v = stack[l]
            prod = jnp.asarray(vol[l], dtype=w[l].dtype)[None] * v * w[l][None]
            parts.append(prod.reshape(v.shape[0], -1))
        return ops.fixed_sum(jnp.concatenate(parts, axis=1), axis=1)

    return dots


# --------------------------------------------------------------------------- patch V-cycle

def _colours(shape, dtype):
    grids = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    red = jnp.asarray((sum(grids) % 2 == 0).astype(np.float64), dtype=dtype)
    return red, 1.0 - red


def _coarsen_flags(shape) -> tuple:
    return tuple(s % 2 == 0 and s >= 8 for s in shape)


def _centre(coef):
    n = coef.ndim // 2
    return coef[tuple((s - 1) // 2 for s in coef.shape[:n])]


def cf_diagonal(nested: NestedGrid, l: int, mu, interface: str = "quadratic"):
    """The CFI rows of patch ``l`` lumped onto the diagonal: ``cf_lumped mu_cfi / h^2`` per CFI face of a cell.

    With the parent at zero the CFI flux of the boundary cell is ``mu (phi_0 / 3 + phi_1 / 5) / h``
    for the quadratic interpolation (:func:`_scalar_stencil`); the patch V-cycle keeps its operator
    symmetric with the lumped sum.
    """
    grid = nested.grids[l]
    inside = grid.cell_mask()
    out = jnp.zeros(grid.shape, dtype=mu[0].dtype)
    for d in range(grid.ndim):
        i = _axis(grid.shape, d)
        low = inside & (i == grid.ghost[d])
        high = inside & (i == grid.ghost[d] + grid.cells[d] - 1)
        out = out + jnp.where(low, mu[d], 0.0) + jnp.where(high, jnp.roll(mu[d], -1, axis=d), 0.0)
    return cf_lumped(interface) * out / grid.h ** 2


def make_patch_vcycle(mu, h: float, diagonal, sweeps: int = 2, dense_max: int = mg.DENSE_MAX):
    """``g -> approx A^{-1} g`` for ``A = D(mu G .) - diagonal - c dead`` on a bounded patch.

    ``mu`` is zero on the patch boundary faces and outside, ``diagonal`` the lumped CFI coupling
    (:func:`cf_diagonal`). Built like :func:`fluidcraft.ref.multigrid.make_vcycle`: Galerkin coarse
    operators of ``K = -A``, linear interpolation masked to live cells, red-black Gauss-Seidel,
    and a dense generalized inverse on the coarsest level (no null space: the CFI acts as a
    Dirichlet condition).
    """
    n = len(mu)
    dtype = mu[0].dtype
    shape = mu[0].shape
    onehot = np.zeros((3,) * n)
    onehot[(1,) * n] = 1.0
    onehot = jnp.asarray(onehot.reshape((3,) * n + (1,) * n), dtype=dtype)
    coef = mg.face_stencil(mu, h) + onehot * diagonal
    diag0 = _centre(coef)
    dead = diag0 <= 0.0
    c = 2.0 * n / (h * h)

    def apply0(x):
        flux = tuple(m * g for m, g in zip(mu, ops.gradient(x, h)))
        return -ops.divergence(flux, h) + diagonal * x + c * jnp.where(dead, x, 0.0)

    red0, black0 = _colours(shape, dtype)
    levels = [{"apply": apply0, "diag": jnp.where(dead, c, diag0), "live": (~dead).astype(dtype),
               "update": jnp.ones(shape, dtype=dtype), "red": red0, "black": black0, "shape": shape}]
    periodic = (False,) * n
    current = coef
    while True:
        flags = _coarsen_flags(levels[-1]["shape"])
        if not any(flags):
            break
        current = mg.galerkin(current, periodic, flags)
        levels[-1]["coarsen"] = flags
        cshape = current.shape[n:]
        diag = _centre(current)
        live = diag > 0.0
        red, black = _colours(cshape, dtype)
        levels.append({"apply": (lambda cf: lambda x: mg.apply_stencil(cf, x))(current), "coef": current,
                       "diag": jnp.where(live, diag, 1.0), "live": live.astype(dtype),
                       "update": live.astype(dtype), "red": red, "black": black, "shape": cshape})
    last = levels[-1]
    size = int(np.prod(last["shape"]))
    if size > dense_max:
        raise ValueError(f"the coarsest level of a patch V-cycle has {last['shape']} cells (more than "
                         f"{dense_max}): give patches stored sizes 2^k times a small odd number")
    if len(levels) == 1:
        dense = mg.dense_matrix(coef) + jnp.diag(jnp.where(dead, c, 0.0).ravel())
    else:
        dense = mg.dense_matrix(last["coef"])
    inverse = mg.generalized_inverse(dense)

    def smooth(lev, g, x, order):
        for colour in order:
            x = x + lev[colour] * lev["update"] * (g - lev["apply"](x)) / lev["diag"]
        return x

    def repeat(count, body, x):
        return jax.lax.fori_loop(0, count, lambda _, y: body(y), x)

    def cycle(k, g):
        lev = levels[k]
        if k == len(levels) - 1:
            return mg.dense_solve(inverse, g)
        x = repeat(sweeps, lambda y: smooth(lev, g, y, ("red", "black")), jnp.zeros_like(g))
        r = lev["live"] * (g - lev["apply"](x))
        e = cycle(k + 1, mg.restrict(r, levels[k + 1]["shape"], periodic, lev["coarsen"]))
        x = x + lev["live"] * mg.prolong(e, periodic, lev["coarsen"])
        return repeat(sweeps, lambda y: smooth(lev, g, y, ("black", "red")), x)

    def vcycle(g):
        return -cycle(0, g)

    vcycle.levels = len(levels)
    vcycle.shapes = [lev["shape"] for lev in levels]
    return vcycle


# --------------------------------------------------------------------------- FAC preconditioner and solver

def prebuild(nested: NestedGrid, mu, sweeps: int = 2, interface: str = "quadratic") -> dict:
    """The V-cycles of :func:`make_fac` for levels whose weights do not change, built once (opt-in).

    ``{"patches": {l: patch V-cycle}, "coarse": V-cycle of the coarsest level}`` for the patch levels
    ``1 .. L - 2`` (every patch but the finest, which carries a moving body) and,
    with more than one level, the coarsest. A step whose geometry changes passes it to
    :class:`CompositeProjection` (``prebuilt``) and rebuilds only the remaining levels. Build it from traced
    weights inside the compiled function, outside its time loop (see :class:`CompositeProjection`).
    """
    L = nested.levels
    patches = {}
    for l in range(1, L - 1):
        grid = nested.grids[l]
        pmu = tuple(m * jnp.asarray(grid.face_mask(d), dtype=m.dtype) for d, m in enumerate(mu[l]))
        patches[l] = make_patch_vcycle(pmu, grid.h, cf_diagonal(nested, l, mu[l], interface), sweeps)
    coarse = None
    if L > 1:
        top = nested.grids[-1]
        coarse = mg.make_vcycle(mu[-1], top.h, sweeps=sweeps, periodic=top.periodic)
    return {"patches": patches, "coarse": coarse}


FAC_CYCLES = ("both", "pre", "post")


def make_fac(nested: NestedGrid, mu, sweeps: int = 2, coarse_cycles: int = 1, stencils=None,
             interface: str = "quadratic", prebuilt=None, cycles: str = "both"):
    """One FAC V-cycle from zero, ``r -> approx L^{-1} r`` for the composite operator ``L``.

    On the problem of levels ``s .. L - 1``: a patch V-cycle on level ``s`` with the parent at zero;
    the composite residual, whose parent part carries the CFI fluxes of that correction and, on the
    cells under the patch, the mean of the patch residual; the correction of the coarser problem
    ``s + 1 .. L - 1`` (recursively; the coarsest level by ``coarse_cycles`` Galerkin V-cycles of
    :func:`fluidcraft.ref.multigrid.make_vcycle` over all its cells); its linear interpolation into the
    patch; a second patch V-cycle on the new residual. ``prebuilt`` (:func:`prebuild`; default
    ``None``: everything is built here) supplies the V-cycles of levels whose weights are fixed.

    ``cycles`` (opt-in; ``"both"`` is the cycle described above): ``"pre"`` leaves out the second patch
    V-cycle; ``"post"`` leaves out the first, so the parent problem gets the mean of the patch residual
    and no coarse-fine fluxes, and the one patch V-cycle acts on the residual of the interpolated
    coarse correction. Either halves the patch V-cycles of an application.
    """
    if cycles not in FAC_CYCLES:
        raise ValueError(f"cycles must be one of {FAC_CYCLES}, got {cycles!r}")
    stencils = scalar_stencils(nested, interface) if stencils is None else stencils
    L = nested.levels
    patches, live = [], []
    ready = {} if prebuilt is None else prebuilt["patches"]
    for l in range(L - 1):
        if l in ready:
            patches.append(ready[l])
            continue
        grid = nested.grids[l]
        pmu = tuple(m * jnp.asarray(grid.face_mask(d), dtype=m.dtype) for d, m in enumerate(mu[l]))
        patches.append(make_patch_vcycle(pmu, grid.h, cf_diagonal(nested, l, mu[l], interface), sweeps))
    for l in range(L):
        mask = jnp.asarray(nested.grids[l].cell_mask())
        live.append((mask & jnp.logical_not(dead_cells(mu[l]))).astype(mu[l][0].dtype))
    top = nested.grids[-1]
    if prebuilt is not None and prebuilt["coarse"] is not None:
        coarse = prebuilt["coarse"]
    else:
        coarse = mg.make_vcycle(mu[-1], top.h, sweeps=sweeps, periodic=top.periodic)
    coarse_operator = make_operator(nested, mu, L - 1, stencils)
    interior = [jnp.asarray(g.cell_mask()) for g in nested.grids]
    parent_valid = [jnp.asarray(valid_cells(nested, l + 1, l)) for l in range(L - 1)]
    dead = [interior[l] & dead_cells(mu[l]) for l in range(L)]
    pin = [2.0 * nested.ndim / g.h ** 2 for g in nested.grids]

    def rows(s, e_s, e_parent):
        """Level-``s`` rows of the operator of the problem ``s .. L - 1`` (all interior cells of ``s`` unknown)."""
        h = nested.grids[s].h
        flux = tuple(m * g for m, g in zip(mu[s], ops.gradient(_fill(stencils[s], e_s, e_parent), h)))
        div = ops.divergence(flux, h) - pin[s] * jnp.where(dead[s], e_s, 0.0)
        return jnp.where(interior[s], div, 0.0)

    def coupling(s, e_s):
        """Parent rows that the CFI fluxes of ``e_s`` produce with the parent at zero."""
        par = nested.grids[s + 1]
        zero = jnp.zeros(par.shape, dtype=e_s.dtype)
        flux = tuple(m * g for m, g in zip(mu[s], ops.gradient(_fill(stencils[s], e_s, zero), nested.grids[s].h)))
        pflux = average_faces(nested, s, flux, tuple(zero for _ in range(nested.ndim)))
        return jnp.where(parent_valid[s], ops.divergence(pflux, par.h), 0.0)

    def coarse_solve(r):
        e = coarse(r)
        for _ in range(coarse_cycles - 1):
            e = e + coarse(r - coarse_operator([None] * (L - 1) + [e])[L - 1])
        return e

    def fac(s, r):
        e = [None] * L
        if s == L - 1:
            e[s] = coarse_solve(r[s])
            return e
        if cycles == "post":
            nxt = list(r)
            nxt[s] = None
            nxt[s + 1] = average_cells(nested, s, live[s] * r[s], r[s + 1])
            en = fac(s + 1, nxt)
            e_s = live[s] * interpolate_cells(nested, s, en[s + 1])
            e[s] = e_s + patches[s](r[s] - rows(s, e_s, en[s + 1]))
            for l in range(s + 1, L):
                e[l] = en[l]
            return e
        e_s = patches[s](r[s])
        res_s = r[s] - rows(s, e_s, jnp.zeros_like(r[s + 1]))
        nxt = list(r)
        nxt[s] = None
        # the parent problem: CFI fluxes of the correction on its valid cells, the patch residual under the patch
        nxt[s + 1] = average_cells(nested, s, live[s] * res_s, r[s + 1] - coupling(s, e_s))
        en = fac(s + 1, nxt)
        e_s = e_s + live[s] * interpolate_cells(nested, s, en[s + 1])
        if cycles != "pre":
            e_s = e_s + patches[s](r[s] - rows(s, e_s, en[s + 1]))
        e[s] = e_s
        for l in range(s + 1, L):
            e[l] = en[l]
        return e

    def precond(r):
        return fac(0, list(r))

    precond.patch_levels = [p.levels for p in patches]
    return precond


def _footprint(nested: NestedGrid, l: int, align: int = 8):
    """The parent cells under patch ``l`` as a bounded grid of their own, and the slices that embed it.

    Returns ``(grid, parent_slices, own_slices)``: ``grid`` has ``extents[l]`` cells at the parent's
    spacing and ghost layers padded like a patch; ``parent_slices`` cut the footprint out of a
    parent array, ``own_slices`` the interior out of a footprint array.
    """
    par = nested.grids[l + 1]
    lo, ext = nested.lowers[l], nested.extents[l]
    gh = tuple(_ghost(e, align) for e in ext)
    grid = Grid.bounded(ext, par.h, periodic=(False,) * par.ndim, ghost=gh)
    parent_slices = tuple(slice(g + a, g + a + e) for g, a, e in zip(par.ghost, lo, ext))
    own_slices = tuple(slice(g, g + e) for g, e in zip(gh, ext))
    return grid, parent_slices, own_slices


def make_afac(nested: NestedGrid, mu, sweeps: int = 2, interface: str = "quadratic", subtract: bool = False):
    """Additive composite preconditioner, ``r -> sum_l I_l V_l r_l`` (opt-in).

    Every level runs its own V-cycle at the same time on the residual of its whole box, whose
    covered cells hold the mean of the finer residuals (:func:`average_down_cells`): the patch
    V-cycle of :func:`make_fac` (the CFI lumped into the diagonal) on a patch, the Galerkin V-cycle
    of :func:`fluidcraft.ref.multigrid.make_vcycle` on the coarsest level. The corrections are summed
    from the coarsest level down, each parent's sum linearly interpolated into its patch. No level
    waits for another, so on a GPU the cycles of levels of one shape can share their launches;
    the price is that a smooth error is corrected by every level that covers it, which the outer
    Krylov method has to absorb (FGMRES or BiCGStab; it is not symmetric).

    ``subtract=True`` is McCormick's AFAC: each patch also solves its problem coarsened to the
    parent's spacing on its footprint (the averaged patch residual, the boundary lumped as for a
    patch) and subtracts that correction, interpolated, from its own, so that it adds only what the
    parent cannot represent. The coarsened cycles are independent as well (one more small cycle per
    patch, again of one shape for levels of one shape).
    """
    L = nested.levels
    patches, live, coarsened = [], [], []
    for l in range(L - 1):
        grid = nested.grids[l]
        pmu = tuple(m * jnp.asarray(grid.face_mask(d), dtype=m.dtype) for d, m in enumerate(mu[l]))
        patches.append(make_patch_vcycle(pmu, grid.h, cf_diagonal(nested, l, mu[l], interface), sweeps))
        if subtract:
            fgrid, psl, osl = _footprint(nested, l)
            # the parent's weights on the footprint's interior faces (the parent does not see a body)
            fmu = []
            for d in range(grid.ndim):
                cut = mu[l + 1][d][tuple(slice(s.start, s.stop + (1 if e == d else 0)) for e, s in enumerate(psl))]
                pad = [(g, s - g - n - (1 if e == d else 0))
                       for e, (g, s, n) in enumerate(zip(fgrid.ghost, fgrid.shape, fgrid.cells))]
                fmu.append(jnp.pad(cut, pad) * jnp.asarray(fgrid.face_mask(d), dtype=cut.dtype))
            fmu = tuple(fmu)
            diag = jnp.zeros(fgrid.shape, dtype=fmu[0].dtype)
            inside = fgrid.cell_mask()
            for d in range(fgrid.ndim):
                i = _axis(fgrid.shape, d)
                low = inside & (i == fgrid.ghost[d])
                high = inside & (i == fgrid.ghost[d] + fgrid.cells[d] - 1)
                diag = diag + jnp.where(low, 1.0, 0.0) + jnp.where(high, 1.0, 0.0)
            diag = cf_lumped(interface) * diag / fgrid.h ** 2
            coarsened.append((make_patch_vcycle(fmu, fgrid.h, diag, sweeps), fgrid, psl, osl))
    for l in range(L):
        mask = jnp.asarray(nested.grids[l].cell_mask())
        live.append((mask & jnp.logical_not(dead_cells(mu[l]))).astype(mu[l][0].dtype))
    top = nested.grids[-1]
    coarse = mg.make_vcycle(mu[-1], top.h, sweeps=sweeps, periodic=top.periodic)

    def precond(r):
        full = average_down_cells(nested, [live[l] * r[l] for l in range(L)])
        e = [patches[l](full[l]) for l in range(L - 1)] + [coarse(full[L - 1])]
        if subtract:
            for l in range(L - 1):
                vcycle, fgrid, psl, osl = coarsened[l]
                par = nested.grids[l + 1]
                rhs = jnp.zeros(fgrid.shape, dtype=full[l + 1].dtype).at[osl].set(full[l + 1][psl])
                e2 = vcycle(rhs)
                back = jnp.zeros(par.shape, dtype=e2.dtype).at[psl].set(e2[osl])
                e[l] = e[l] - live[l] * interpolate_cells(nested, l, back)
        out = [None] * L
        out[L - 1] = e[L - 1]
        for l in range(L - 2, -1, -1):
            out[l] = e[l] + live[l] * interpolate_cells(nested, l, out[l + 1])
        return out

    precond.patch_levels = [p.levels for p in patches]
    return precond


PRECONDITIONERS = ("fac", "afac", "afac_sub")


def _safe_div(a, b):
    ok = b != 0.0
    return jnp.where(ok, a / jnp.where(ok, b, 1.0), 0.0)


def bicgstab(apply, precond, dot, b, x0, tol: float = 1e-10, maxiter: int = 100):
    """Right-preconditioned BiCGStab on lists of level arrays; returns ``(x, iterations, relative residual)``.

    Stops when ``|r| <= tol |b|`` (norms of ``dot``) or after ``maxiter`` iterations; each
    iteration applies the operator and the preconditioner twice.
    """
    tm = jax.tree_util.tree_map
    r = tm(lambda u, v: u - v, list(b), apply(list(x0)))
    rhat = r
    bnorm = jnp.sqrt(dot(b, b))
    scale = jnp.where(bnorm > 0.0, bnorm, 1.0)
    zero = tm(jnp.zeros_like, r)
    one = jnp.ones((), dtype=bnorm.dtype)

    def cond(state):
        k, _, r, *_ = state
        return (k < maxiter) & (jnp.sqrt(dot(r, r)) > tol * scale)

    def body(state):
        k, x, r, p, v, rho, alpha, omega = state
        rho_new = dot(rhat, r)
        beta = _safe_div(rho_new, rho) * _safe_div(alpha, omega)
        p = tm(lambda r_, p_, v_: r_ + beta * (p_ - omega * v_), r, p, v)
        y = precond(p)
        v = apply(y)
        alpha = _safe_div(rho_new, dot(rhat, v))
        s = tm(lambda r_, v_: r_ - alpha * v_, r, v)
        z = precond(s)
        t = apply(z)
        omega = _safe_div(dot(t, s), dot(t, t))
        x = tm(lambda x_, y_, z_: x_ + alpha * y_ + omega * z_, x, y, z)
        r = tm(lambda s_, t_: s_ - omega * t_, s, t)
        return k + 1, x, r, p, v, rho_new, alpha, omega

    k, x, r, *_ = jax.lax.while_loop(cond, body, (0, list(x0), r, zero, zero, one, one, one))
    return x, k, jnp.sqrt(dot(r, r)) / scale


def fgmres(apply, precond, dot, b, x0, tol: float = 1e-10, maxiter: int = 100, restart: int = 10,
           dots=None):
    """Right-preconditioned flexible GMRES(``restart``) on lists of level arrays.

    Returns ``(x, iterations, relative residual estimate)``. Each loop pass is either an Arnoldi
    step (``z = M v_c``, ``w = A z``, Gram-Schmidt, a Givens rotation) or, at the start of a cycle,
    the true residual ``b - A x``; both share one call site of the operator and one of the
    preconditioner, which keeps the compiled graph small. With ``dots`` (``(V, w) -> [<V_i, w>]``,
    :func:`make_dots`) the orthogonalization is classical Gram-Schmidt applied twice (CGS2): two
    batched reductions instead of one per basis vector, as stable as modified Gram-Schmidt;
    without it, modified Gram-Schmidt with ``dot``. Both run in a fixed order. ``iterations``
    counts the Arnoldi steps; the solution is updated at the end of each cycle, at convergence
    (``|r| <= tol |b|`` by the Givens estimate) or at ``maxiter``.
    """
    tm = jax.tree_util.tree_map
    m = int(restart)
    b, x0 = list(b), list(x0)
    bnorm = jnp.sqrt(dot(b, b))
    scale = jnp.where(bnorm > 0.0, bnorm, 1.0)
    target = tol * scale
    dtype = bnorm.dtype
    rows, cols = jnp.arange(m + 1), jnp.arange(m)

    def take(stack, i):
        return tm(lambda a: jax.lax.dynamic_index_in_dim(a, i, axis=0, keepdims=False), stack)

    def put(stack, i, v):
        return tm(lambda a, x: jax.lax.dynamic_update_index_in_dim(a, x, i, axis=0), stack, v)

    def select(flag, a, c):
        return tm(lambda x, y: jnp.where(flag, x, y), a, c)

    def cond(state):
        k, _, _, _, _, _, _, _, _, _, done = state
        return (k < maxiter) & jnp.logical_not(done)

    def body(state):
        k, j, x, V, Z, H, cs, sn, g, res, done = state
        c = jnp.maximum(j - 1, 0)                      # the Arnoldi column of this pass
        restart_pass = j == 0
        z = precond(take(V, c))
        w = apply(select(restart_pass, x, z))
        # cycle start: the true residual
        r = tm(lambda u, v: u - v, b, w)
        beta = jnp.sqrt(dot(r, r))
        v0 = tm(lambda u: u / jnp.where(beta > 0.0, beta, 1.0), r)
        # Arnoldi step: orthogonalize against V[0 .. c]
        if dots is not None:
            live = (rows <= c).astype(dtype)

            def subtract(w, coeff):
                out = []
                for wl, vl in zip(w, V):
                    acc = wl
                    for i in range(m + 1):
                        acc = acc - coeff[i] * vl[i]
                    out.append(acc)
                return out

            h1 = live * dots(V, w)
            w = subtract(w, h1)
            h2 = live * dots(V, w)
            w = subtract(w, h2)
            hcol = h1 + h2
        else:
            h = []
            for i in range(m):
                vi = tm(lambda a: a[i], V)
                hi = jnp.where(i <= c, dot(w, vi), 0.0)
                w = tm(lambda u, v: u - hi * v, w, vi)
                h.append(hi)
            hcol = jnp.concatenate([jnp.stack(h), jnp.zeros((1,), dtype)])
        hn = jnp.sqrt(dot(w, w))
        vnext = tm(lambda u: u / jnp.where(hn > 0.0, hn, 1.0), w)
        col = jnp.where(rows == c + 1, hn, hcol)
        for i in range(m - 1):                          # the earlier rotations, in order
            a_, b_ = col[i], col[i + 1]
            keep = i < c
            na = cs[i] * a_ + sn[i] * b_
            nb = -sn[i] * a_ + cs[i] * b_
            col = jnp.where(keep & (rows == i), na, jnp.where(keep & (rows == i + 1), nb, col))
        a_ = jax.lax.dynamic_index_in_dim(col, c, keepdims=False)
        b_ = jax.lax.dynamic_index_in_dim(col, c + 1, keepdims=False)
        rr = jnp.sqrt(a_ * a_ + b_ * b_)
        cn = jnp.where(rr > 0.0, a_ / jnp.where(rr > 0.0, rr, 1.0), 1.0)
        sm = jnp.where(rr > 0.0, b_ / jnp.where(rr > 0.0, rr, 1.0), 0.0)
        col = jnp.where(rows == c, rr, jnp.where(rows == c + 1, 0.0, col))
        gc = jax.lax.dynamic_index_in_dim(g, c, keepdims=False)
        g_a = jnp.where(rows == c, cn * gc, jnp.where(rows == c + 1, -sm * gc, g))
        cs_a = jnp.where(cols == c, cn, cs)
        sn_a = jnp.where(cols == c, sm, sn)
        H_a = jnp.where(cols[None, :] == c, col[:, None], H)
        Z_a = put(Z, c, z)
        res_a = jnp.abs(jax.lax.dynamic_index_in_dim(g_a, c + 1, keepdims=False))
        finish = (res_a <= target) | (j == m) | (k + 1 >= maxiter)
        # back substitution on the leading j x j block, then x + Z y
        y = jnp.zeros((m,), dtype)
        for i in reversed(range(m)):
            s = g_a[i]
            for q in range(i + 1, m):
                s = s - H_a[i, q] * y[q]
            d = H_a[i, i]
            yi = jnp.where((i < j) & (d != 0.0), s / jnp.where(d != 0.0, d, 1.0), 0.0)
            y = jnp.where(cols == i, yi, y)
        x_a = x
        for i in range(m):
            zi = tm(lambda a: a[i], Z_a)
            x_a = tm(lambda u, v: u + y[i] * v, x_a, zi)
        arnoldi = (k + 1, jnp.where(finish, 0, j + 1), select(finish, x_a, x), put(V, c + 1, vnext), Z_a,
                   H_a, cs_a, sn_a, g_a, res_a, finish & (res_a <= target))
        start = (k, jnp.ones_like(j), x, put(V, 0, v0), Z, jnp.zeros_like(H), jnp.zeros_like(cs),
                 jnp.zeros_like(sn), jnp.where(rows == 0, beta, 0.0), beta, beta <= target)
        return tm(lambda p, q: jnp.where(restart_pass, p, q), start, arnoldi)

    V = tm(lambda a: jnp.zeros((m + 1,) + a.shape, a.dtype), b)
    Z = tm(lambda a: jnp.zeros((m,) + a.shape, a.dtype), b)
    state = (jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32), x0, V, Z, jnp.zeros((m + 1, m), dtype),
             jnp.zeros((m,), dtype), jnp.zeros((m,), dtype), jnp.zeros((m + 1,), dtype),
             jnp.zeros((), dtype), jnp.zeros((), bool))
    k, _, x, _, _, _, _, _, _, res, _ = jax.lax.while_loop(cond, body, state)
    return x, k, res / scale


def poisson_weights(nested: NestedGrid, mu0=None, dtype=jnp.float64) -> list:
    """Face weights of every level: 1 on the faces a level carries (the domain's face weights on the
    coarsest level), times ``mu0`` (BDIM, on level 0) if given."""
    out = []
    for l, grid in enumerate(nested.grids):
        if l == nested.levels - 1:
            base = grid.face_weights()
        else:
            base = tuple(carried_faces(nested, l, d).astype(np.float64) for d in range(grid.ndim))
        w = tuple(jnp.asarray(b, dtype=dtype) for b in base)
        if l == 0 and mu0 is not None:
            w = tuple(a * m for a, m in zip(w, mu0))
        out.append(w)
    return out


def pcg(apply, precond, dot, b, x0, tol: float = 1e-10, maxiter: int = 100):
    """Flexible preconditioned CG on lists of level arrays, for a symmetric composite operator.

    Returns ``(x, iterations, relative residual)``. CG runs on the positive operator ``-apply`` with
    the preconditioner ``-precond``, as :func:`fluidcraft.ref.poisson.solve_weighted`; the coefficient
    is Polak-Ribiere's ``(<r, z> - <r, z_old>) / <r_old, z_old>`` because the FAC V-cycle is not an
    exactly symmetric operator (its coarse correction restricts by averaging and prolongs
    linearly). Valid only for the symmetric two-point coarse-fine scheme (``interface="constant"``,
    D = -G^T in the volume-weighted inner product ``dot``). Each iteration applies the operator
    and the preconditioner once; it keeps six composite vectors (x, r, p, z, z_old, A p).
    """
    tm = jax.tree_util.tree_map

    def neg_a(x):
        return tm(lambda a: -a, apply(x))

    def prec(r):
        return tm(lambda a: -a, precond(r))

    bb = tm(lambda a: -a, list(b))
    x = list(x0)
    r = tm(lambda u, v: u - v, bb, neg_a(x))
    z = prec(r)
    rz = dot(r, z)
    bnorm = jnp.sqrt(dot(bb, bb))
    scale = jnp.where(bnorm > 0.0, bnorm, 1.0)

    def cond(state):
        k, _, r = state[:3]
        return (k < maxiter) & (jnp.sqrt(dot(r, r)) > tol * scale)

    def body(state):
        k, x, r, p, rz, z_old = state
        ap = neg_a(p)
        alpha = _safe_div(rz, dot(p, ap))
        x = tm(lambda x_, p_: x_ + alpha * p_, x, p)
        r = tm(lambda r_, a_: r_ - alpha * a_, r, ap)
        z = prec(r)
        rz_new = dot(r, z)
        beta = _safe_div(rz_new - dot(r, z_old), rz)
        p = tm(lambda z_, p_: z_ + beta * p_, z, p)
        return k + 1, x, r, p, rz_new, z

    k, x, r = jax.lax.while_loop(cond, body, (0, x, r, z, rz, z))[:3]
    return x, k, jnp.sqrt(dot(r, r)) / scale


SOLVERS = ("fgmres", "bicgstab")
# Solvers that need the symmetric composite operator, i.e. the two-point coarse-fine scheme
# (interface="constant"); kept apart from SOLVERS so the tests over SOLVERS keep their meaning.
SYMMETRIC_SOLVERS = ("pcg",)


class CompositeProjection:
    """The geometry-dependent parts of the composite projection: weights, stencils, masks, FAC and solver.

    Build it inside the compiled function from traced weights (an argument of the jitted function):
    built from constant weights, the Galerkin hierarchy is evaluated op by op while tracing and
    folded into the program as large constants, and compilation becomes very slow.
    ``method="pcg"`` (flexible CG, :func:`pcg`) needs ``interface="constant"``. ``precond="afac"``
    replaces the multiplicative FAC V-cycle by the additive :func:`make_afac` (opt-in). ``prebuilt``
    (:func:`prebuild`, opt-in) hands in the V-cycles of the levels whose weights are fixed.
    """

    def __init__(self, nested: NestedGrid, mu, tol: float = 1e-10, maxiter: int = 100, sweeps: int = 2,
                 coarse_cycles: int = 1, method: str = "fgmres", restart: int = 10,
                 interface: str = "quadratic", precond: str = "fac", precond_dtype=None, prebuilt=None,
                 fac_cycles: str = "both"):
        if method not in SOLVERS + SYMMETRIC_SOLVERS:
            raise ValueError(f"unknown solver {method!r}")
        if method in SYMMETRIC_SOLVERS and interface != "constant":
            raise ValueError(f"{method!r} needs the symmetric operator of interface='constant', "
                             f"got {interface!r}")
        if precond not in PRECONDITIONERS:
            raise ValueError(f"unknown preconditioner {precond!r}")
        self.nested, self.mu, self.tol, self.maxiter = nested, mu, tol, maxiter
        self.method, self.restart, self.interface = method, restart, interface
        L = nested.levels
        self.stencils = scalar_stencils(nested, interface)
        self.valid = [jnp.asarray(valid_cells(nested, l)) for l in range(L)]
        self.live = [self.valid[l] & jnp.logical_not(dead_cells(mu[l])) for l in range(L)]
        self.carried = [tuple(jnp.asarray(carried_faces(nested, l, d)) for d in range(nested.ndim))
                        for l in range(L)]
        self.apply = make_operator(nested, mu, 0, self.stencils)
        # precond_dtype (opt-in, e.g. jnp.float32): the preconditioner built from and run on that precision,
        # as the single-precision V-cycles of the CUDA path; it is then not an exactly linear operator
        mu_p = mu if precond_dtype is None else [tuple(m.astype(precond_dtype) for m in ml) for ml in mu]
        if prebuilt is not None and (precond != "fac" or precond_dtype is not None):
            raise ValueError("prebuilt V-cycles serve the multiplicative FAC in the precision of the weights")
        if precond in ("afac", "afac_sub"):
            inner = make_afac(nested, mu_p, sweeps, interface, subtract=(precond == "afac_sub"))
        elif prebuilt is None:
            inner = make_fac(nested, mu_p, sweeps, coarse_cycles, self.stencils, interface, cycles=fac_cycles)
        else:
            inner = make_fac(nested, mu_p, sweeps, coarse_cycles, self.stencils, interface, prebuilt=prebuilt,
                             cycles=fac_cycles)
        if precond_dtype is None:
            self.precond = inner
        else:
            def lowered(r, inner=inner):
                out = inner([x.astype(precond_dtype) for x in r])
                return [y.astype(x.dtype) for x, y in zip(r, out)]
            self.precond = lowered
        self.dot = make_dot(nested)
        self.dots = make_dots(nested)

    def solve(self, rhs, x0=None):
        x0 = [jnp.zeros_like(r) for r in rhs] if x0 is None else x0
        if self.method == "bicgstab":
            return bicgstab(self.apply, self.precond, self.dot, rhs, x0, self.tol, self.maxiter)
        if self.method == "pcg":
            # CG on the singular problem needs a compatible right-hand side: without this, re-projecting
            # a divergence-free field (a right-hand side of pure rounding noise, with a nonzero mean)
            # ran to maxiter and diverged (|phi| up to 1e16, B1N n = 32); FGMRES stays bounded
            return pcg(self.apply, self.precond, self.dot, self.compatible(rhs), x0, self.tol, self.maxiter)
        return fgmres(self.apply, self.precond, self.dot, rhs, x0, self.tol, self.maxiter, self.restart,
                      self.dots)

    def compatible(self, rhs):
        """``rhs`` minus its volume-weighted mean over the live composite cells (zero elsewhere)."""
        ones = [m.astype(r.dtype) for m, r in zip(self.live, rhs)]
        mean = self.dot(rhs, ones) / self.dot(ones, ones)
        return [jnp.where(m, r - mean, 0.0) for m, r in zip(self.live, rhs)]

    def flux(self, phi):
        return composite_flux(self.nested, phi, self.mu, self.stencils)

    def project(self, u, sigma=None, phi0=None, averaged: bool = False):
        """``(u - mu G phi, phi, iterations, relative residual)`` with ``D(mu G phi) = D u - sigma`` on the live cells.

        ``averaged=True`` says that the covered faces of ``u`` already hold the fine means.
        """
        if not averaged:
            u = average_down(self.nested, u)
        div = divergence(self.nested, u)
        if sigma is not None:
            div[0] = div[0] - sigma
        div = [jnp.where(m, d, 0.0) for m, d in zip(self.live, div)]
        phi, iters, rel = self.solve(div, phi0)
        flux = self.flux(phi)
        out = [tuple(jnp.where(c, a - f, a) for c, a, f in zip(self.carried[l], u[l], flux[l]))
               for l in range(self.nested.levels)]
        return average_down(self.nested, out), phi, iters, rel


# --------------------------------------------------------------------------- momentum refluxing (review R4)
#
# Staggered control volumes that tile the domain: every
# composite face carries a control volume of its own level's cell size centred on it, except the
# CFI faces of a patch normal to their component, whose control volume reaches outwards to the
# centre of the parent cell (1.5 fine cells): the face's own fine control volume plus the inner
# half of the control volume of the ghost face beyond it. Refluxing makes the momentum update
# conservative on that tiling:
# * the outer flux of an extended control volume is the parent's flux at the parent cell centre
#   plus the fine flux's deviation from its mean over the 2^(n-1) fine faces on the parent face
#   (the outer fluxes on a parent face sum to the parent flux; the deviation keeps the fine-scale
#   modes that the parent cannot see from feeding back on themselves, which made the plain share
#   unstable where the flow leaves the patch);
# * the side fluxes of an extended control volume are those of its two parts, 2/3 of the CFI
#   face's own flux and 1/3 of the ghost face's;
# * the parent's flux through a patch boundary tangential to its component is the overlap-weighted
#   fine flux on the same plane: 1/4, 1/2, 1/4 on the fine faces 2J - 1, 2J, 2J + 1 for every
#   parent face J (the ghost faces -1 and 2 ext + 1 at the two ends), a second-order average.
# All of it is opt-in (reflux=False keeps the original code path bit for bit).

def momentum_fluxes(u, h: float, nu: float) -> list:
    """Flux form of :func:`fluidcraft.ref.stepper.make_rhs` with central convection: ``flux[d][e]`` per level array.

    ``flux[d][e][i]`` is the convective plus viscous flux of ``u_d`` through the lower ``e``-face of
    the control volume of ``u_d[i]``. For ``e == d`` it sits at the centre of cell ``i - e_d``:
    ``c^2 - nu (u_d[i] - u_d[i - e_d]) / h`` with ``c = (u_d[i] + u_d[i - e_d]) / 2``; otherwise on
    the edge at the lower ``e``-side of the face: ``a b - nu (u_d[i] - u_d[i - e_e]) / h`` with
    ``a = (u_e[i] + u_e[i - e_d]) / 2`` and ``b = (u_d[i] + u_d[i - e_e]) / 2``. Then
    ``R_d = -sum_e (flux[d][e][i + e_e] - flux[d][e][i]) / h`` is ``-N_d + nu L u_d`` of
    :func:`fluidcraft.ref.ops.convection_central` and :func:`fluidcraft.ref.ops.laplacian` up to rounding.
    """
    n = len(u)
    out = []
    for d in range(n):
        ud = u[d]
        row = []
        for e in range(n):
            if e == d:
                prev = jnp.roll(ud, 1, axis=d)
                c = 0.5 * (ud + prev)
                row.append(c * c - nu * (ud - prev) / h)
            else:
                a = 0.5 * (u[e] + jnp.roll(u[e], 1, axis=d))
                prev = jnp.roll(ud, 1, axis=e)
                b = 0.5 * (ud + prev)
                row.append(a * b - nu * (ud - prev) / h)
        out.append(row)
    return out


def _cfi_sides(nested: NestedGrid, l: int, c: int) -> tuple:
    """Masks of the low and high CFI faces of patch ``l`` normal to component ``c`` (numpy)."""
    grid = nested.grids[l]
    lo, hi = [], []
    for side in (0, 1):
        start, stop = [], []
        for e in range(grid.ndim):
            g, n = grid.ghost[e], grid.cells[e]
            if e == c:
                k = g + (0 if side == 0 else n)
                start.append(k)
                stop.append(k + 1)
            else:
                start.append(g)
                stop.append(g + n)
        (lo if side == 0 else hi).append(_box(grid.shape, start, stop))
    return lo[0], hi[0]


def _extended_sides(nested: NestedGrid, l: int, c: int, e: int) -> tuple:
    """Masks of the ``e``-flux entries of ``u_c`` that belong to the extended control volumes of patch ``l`` (numpy).

    The low (``i_c = 0``) and high (``i_c = 2 ext_c``) CFI columns, ``e``-rows ``0 .. 2 ext_e`` (both
    patch boundaries included), interior cells along the remaining direction.
    """
    grid = nested.grids[l]
    out = []
    for side in (0, 1):
        start, stop = [], []
        for d in range(grid.ndim):
            g, n = grid.ghost[d], grid.cells[d]
            if d == c:
                k = g + (0 if side == 0 else n)
                start.append(k)
                stop.append(k + 1)
            elif d == e:
                start.append(g)
                stop.append(g + n + 1)
            else:
                start.append(g)
                stop.append(g + n)
        out.append(_box(grid.shape, start, stop))
    return out[0], out[1]


def _share_stencil(nested: NestedGrid, l: int, c: int) -> dict:
    """Outer fluxes of the extended control volumes of the CFI faces of patch ``l`` normal to ``c``.

    Targets: the fine CFI faces (``i_c = 0`` and ``2 ext_c``, interior tangential cells). Value: the
    parent's flux at the centre of the parent cell beyond (parent array, the parent face ``lo_c`` or
    ``lo_c + ext_c`` of the same parent cell column) plus the fine array at the target minus its
    mean over the ``2^(n-1)`` fine faces on that parent face. The fine array holds the fine flux
    half a fine cell outside each CFI face; its deviation from the mean carries the tangential
    variation at the fine resolution and sums to zero, so the outer fluxes on a parent face sum
    to the parent flux.
    """
    fine, par = nested.grids[l], nested.grids[l + 1]
    n, lo, ext = fine.ndim, nested.lowers[l], nested.extents[l]
    gf, gp = fine.ghost, par.ghost
    tang = [e for e in range(n) if e != c]
    mesh = [m.ravel() for m in np.meshgrid(*[np.arange(2 * ext[e]) for e in tang], indexing="ij")]
    count = mesh[0].size
    siblings = 2 ** (n - 1)
    pos, own_i, own_w, par_i, par_w = [], [], [], [], []
    for side in (0, 1):
        i_c = 0 if side == 0 else 2 * ext[c]
        I_c = lo[c] + (0 if side == 0 else ext[c])

        def fine_flat(tangential):
            index = [None] * n
            index[c] = np.full(count, i_c + gf[c])
            for e, t in zip(tang, tangential):
                index[e] = t + gf[e]
            return _flat(fine.shape, index, (False,) * n)

        pos.append(fine_flat(mesh))
        terms_i, terms_w = [fine_flat(mesh)], [np.ones(count)]
        for sub in itertools.product((0, 1), repeat=n - 1):
            terms_i.append(fine_flat([2 * (t // 2) + s for t, s in zip(mesh, sub)]))
            terms_w.append(np.full(count, -1.0 / siblings))
        own_i.append(np.stack(terms_i))
        own_w.append(np.stack(terms_w))
        index = [None] * n
        index[c] = np.full(count, I_c + gp[c])
        for e, t in zip(tang, mesh):
            index[e] = lo[e] + t // 2 + gp[e]
        par_i.append(_flat(par.shape, index, par.periodic)[None])
        par_w.append(np.ones((1, count)))
    return _pack(fine.shape, np.concatenate(pos),
                 (np.concatenate(own_i, axis=1), np.concatenate(own_w, axis=1)),
                 (np.concatenate(par_i, axis=1), np.concatenate(par_w, axis=1)))


def _reflux_stencil(nested: NestedGrid, l: int, c: int, e: int) -> dict:
    """The parent's ``e``-fluxes of ``u_c`` on the boundary of patch ``l`` (``e != c``) as overlap-weighted fine sums.

    Targets (parent array): the edges on the patch's low and high ``e``-boundary (parent index
    ``lo_e`` and ``lo_e + ext_e`` along ``e``) of the parent ``c``-faces ``J = lo_c .. lo_c + ext_c``,
    the patch's parent cells along every other direction. Sources (fine array): the fine fluxes on
    the same plane (fine rows 0 and ``2 ext_e``). Along ``c`` the parent face's control volume
    covers the fine faces ``2(J - lo_c) - 1, 2(J - lo_c), 2(J - lo_c) + 1`` with weights 1/4, 1/2,
    1/4 of its width; at the two ends the extended control volume of the CFI face takes the part
    that its side fluxes (2/3 own, 1/3 ghost face, :func:`make_reflux_rhs`) leave, which is again
    1/4, 1/2, 1/4 with the ghost faces ``-1`` and ``2 ext_c + 1``. Along the remaining direction
    (3D) each of the two fine cells takes 1/2.
    """
    fine, par = nested.grids[l], nested.grids[l + 1]
    n, lo, ext = fine.ndim, nested.lowers[l], nested.extents[l]
    gf, gp = fine.ghost, par.ghost
    other = [f for f in range(n) if f not in (c, e)]
    pos, idx_terms, w_terms = [], [], []
    rel_c = np.arange(ext[c] + 1)
    taps = np.stack([2 * rel_c - 1, 2 * rel_c, 2 * rel_c + 1], axis=1)
    wts = np.tile(np.array([0.25, 0.5, 0.25]), (ext[c] + 1, 1))
    axes = [rel_c] + [np.arange(ext[f]) for f in other]
    mesh = [m.ravel() for m in np.meshgrid(*axes, indexing="ij")]
    count = mesh[0].size
    for side in (0, 1):
        p_e = lo[e] + (0 if side == 0 else ext[e])
        f_e = 0 if side == 0 else 2 * ext[e]
        index = [None] * n
        index[c] = mesh[0] + lo[c] + gp[c]
        index[e] = np.full(count, p_e + gp[e])
        for k, f in enumerate(other):
            index[f] = mesh[1 + k] + lo[f] + gp[f]
        pos.append(_flat(par.shape, index, par.periodic))
        side_i, side_w = [], []
        for t in range(3):
            for sub in itertools.product((0, 1), repeat=len(other)):
                findex = [None] * n
                findex[c] = taps[mesh[0], t] + gf[c]
                findex[e] = np.full(count, f_e + gf[e])
                for k, f in enumerate(other):
                    findex[f] = 2 * mesh[1 + k] + sub[k] + gf[f]
                side_i.append(_flat(fine.shape, findex, (False,) * n))
                side_w.append(wts[mesh[0], t] * 0.5 ** len(other))
        idx_terms.append(np.stack(side_i))
        w_terms.append(np.stack(side_w))
    return _pack(par.shape, np.concatenate(pos), None,
                 (np.concatenate(idx_terms, axis=1), np.concatenate(w_terms, axis=1)))


def make_reflux_rhs(nested: NestedGrid, nu: float):
    """``rhs(v) -> [R_l]``: the momentum right-hand side of every level from ghost-filled velocities, refluxed.

    ``v`` holds every level with its ghost faces filled (:func:`fill_velocity`). The result agrees
    with :func:`fluidcraft.ref.stepper.make_rhs` (central convection) everywhere except

    * on the CFI faces of a patch normal to their component, whose control volume is ``[-h, h/2]``
      (CFI at 0, patch at positive coordinates; the face's own control volume plus the inner half
      of the ghost face's): the normal flux difference is ``(F(h/2) - S) / (1.5 h)``, where ``S``
      (:func:`_share_stencil`) is the parent's flux at the parent cell centre plus the deviation of
      the fine flux at ``-h/2`` from its mean over the fine faces on the same parent face; the side
      fluxes are ``2/3`` of the face's own plus ``1/3`` of the ghost face's (over the 1.5 times
      wider side faces of the 1.5 times larger volume);
    * on the parent faces next to a patch boundary tangential to their component: the parent's
      edge fluxes there are the overlap-weighted fine fluxes (:func:`_reflux_stencil`).

    The volume-weighted sum over :func:`control_volumes` of ``R`` then telescopes to the domain
    boundary fluxes: zero on a periodic domain, to rounding. The deviation term in ``S`` matters:
    with the parent flux alone (plus slopes from the parent) a fine-scale tangential mode of the
    CFI faces, which the parent averages out, drops out of the outer flux, and the update gets a
    self term ``-U u_0 / (1.5 h)`` that grows where the flow leaves the patch (B1N diverged under
    refinement); with the face's own flux alone at the side faces, the parent
    faces at the patch corners had an O(1) truncation error.
    """
    L, n = nested.levels, nested.ndim
    shares = [[_share_stencil(nested, l, c) for c in range(n)] for l in range(L - 1)]
    replace = [[{e: _reflux_stencil(nested, l, c, e) for e in range(n) if e != c} for c in range(n)]
               for l in range(L - 1)]
    sides = [[tuple(jnp.asarray(m) for m in _cfi_sides(nested, l, c)) for c in range(n)] for l in range(L - 1)]
    extended = [[{e: tuple(jnp.asarray(m) for m in _extended_sides(nested, l, c, e)) for e in range(n) if e != c}
                 for c in range(n)] for l in range(L - 1)]
    high = []
    for l in range(L - 1):
        par = nested.grids[l + 1]
        high.append([jnp.asarray(_axis(par.shape, c) == par.ghost[c] + nested.lowers[l][c] + nested.extents[l][c])
                     for c in range(n)])

    def rhs(v):
        raw = [momentum_fluxes(v[l], nested.grids[l].h, nu) for l in range(L)]
        flux = [[list(row) for row in f] for f in raw]
        for l in range(L - 1):
            for c in range(n):
                for e, stencil in replace[l][c].items():
                    flux[l + 1][c][e] = _fill(stencil, flux[l + 1][c][e], raw[l][c][e])
                for e, (low_cols, high_cols) in extended[l][c].items():
                    f = raw[l][c][e]
                    own_low = (2.0 / 3.0) * f + (1.0 / 3.0) * jnp.roll(f, 1, axis=c)     # ghost face -1
                    own_high = (2.0 / 3.0) * f + (1.0 / 3.0) * jnp.roll(f, -1, axis=c)   # ghost face 2 ext + 1
                    flux[l][c][e] = jnp.where(low_cols, own_low, jnp.where(high_cols, own_high, flux[l][c][e]))
        out = []
        for l in range(L):
            h = nested.grids[l].h
            r = []
            for d in range(n):
                tang = None
                for e in range(n):
                    if e != d:
                        t = jnp.roll(flux[l][d][e], -1, axis=e) - flux[l][d][e]
                        tang = t if tang is None else tang + t
                lower = flux[l][d][d]
                upper = jnp.roll(lower, -1, axis=d)
                normal = upper - lower
                if l < L - 1:
                    # the parent's flux at the centre of the parent cell beyond each CFI face: the
                    # lower d-flux of the parent face lo_d (cell lo_d - 1), the upper one of lo_d + ext_d
                    pc = raw[l + 1][d][d]
                    q = jnp.where(high[l][d], jnp.roll(pc, -1, axis=d), pc)
                    low_side, high_side = sides[l][d]
                    beyond = jnp.where(high_side, upper, lower)     # fine flux half a fine cell outside
                    s = _fill(shares[l][d], beyond, q)
                    normal = jnp.where(low_side, (upper - s) / 1.5, jnp.where(high_side, (s - lower) / 1.5, normal))
                body = normal if tang is None else normal + tang
                r.append(-body / h)
            out.append(tuple(r))
        return out

    return rhs


def control_volumes(nested: NestedGrid) -> list:
    """Volumes of the momentum control volumes that tile the domain, per level and component (numpy).

    ``h^n`` on every composite face (:func:`valid_faces`), ``1.5 h^n`` on the CFI faces of a patch
    normal to their component (their control volume reaches to the parent cell centre), zero on the
    faces that are not composite unknowns. ``sum V u`` is the composite momentum that refluxing
    conserves (the diagnostic of :func:`fluidcraft.cases.flows.taylor_green_nested_2d.composite_momentum`).
    """
    out = []
    for l, grid in enumerate(nested.grids):
        per = []
        for c in range(grid.ndim):
            vol = np.where(valid_faces(nested, l, c), grid.h ** grid.ndim, 0.0)
            if l < nested.levels - 1:
                lo, hi = _cfi_sides(nested, l, c)
                vol = np.where(lo | hi, 1.5 * vol, vol)
            per.append(vol)
        out.append(tuple(per))
    return out


def make_momentum_sum(nested: NestedGrid):
    """``u -> [sum V u_c]``: the composite momentum per component, one fixed-order sum per component."""
    vol = control_volumes(nested)

    def total(u):
        out = []
        for c in range(nested.ndim):
            parts = [(jnp.asarray(vol[l][c], dtype=u[l][c].dtype) * u[l][c]).ravel() for l in range(nested.levels)]
            out.append(ops.fixed_sum(jnp.concatenate(parts)))
        return jnp.stack(out)

    return total


# --------------------------------------------------------------------------- momentum and time stepping

def level_convections(nested: NestedGrid, spec=None) -> list:
    """The convection operator of every level, finest first.

    ``spec`` as in :func:`fluidcraft.ref.boundary.convection_for`. An operator serves every level as it
    is. A name (``None``: the default scheme) gives the coarsest level the operator of its own grid
    (central near its bounded sides) and every patch the plain operator: a patch holds at least
    ``MIN_GHOST`` = 2 ghost layers, filled from its parent, which is as far as the widest stencil of
    ``ops.CONVECTION`` reads from a face the patch carries.
    """
    if callable(spec):
        return [spec] * nested.levels
    name = ops.convection_name(spec)
    return [ops.convection(name)] * (nested.levels - 1) + [boundary.convection_for(nested.grids[-1], name)]


def _reflux_scheme(convection) -> None:
    """Refluxing is the flux form of the central scheme only: the scheme must be named ``central``
    (by the argument, or for the whole block by ``ops.default_convection("central")``)."""
    named = convection is ops.convection_central if callable(convection) else ops.convection_name(convection) == "central"
    if not named:
        raise ValueError("refluxing is written for the central convection (momentum_fluxes): "
                         "pass convection='central' with reflux=True")


def make_momentum(nested: NestedGrid, nu: float, bc=None, closure=None, convection=None,
                  reflux: bool = False):
    """``(rhs, correct, fill)``: the momentum right-hand side of every level, the outflow flux balance of
    the coarsest level and its ghost fill (``bc`` None: the coarsest level is periodic).

    ``rhs(u, imm)``: ghost faces of every patch from its parent, the coarsest level's ghost layers from
    its conditions; ``closure`` (an immersion's momentum closure) acts on level 0; each level applies
    its own stencils. A patch keeps its owned faces; the coarsest level follows
    :func:`fluidcraft.ref.boundary.make_bounded_immersed_step` (zero on prescribed boundary faces, the
    convective rate on outflow faces). The values on covered faces are overwritten by the averages.
    ``convection``: ``None`` (the default scheme), a name or an operator, per level by
    :func:`level_convections`. ``reflux=True`` takes the refluxed flux form :func:`make_reflux_rhs`
    on every level instead of each level's own stencils; it exists for the central scheme only, so
    ``convection`` must then be named ``"central"``.
    """
    L = nested.levels
    top = nested.grids[-1]
    if reflux:
        _reflux_scheme(convection)
    fluid = [stepper.make_rhs(g.h, nu, c) for g, c in zip(nested.grids, level_convections(nested, convection))]
    refluxed = make_reflux_rhs(nested, nu) if reflux else None
    stencils = velocity_stencils(nested)
    owned = [tuple(jnp.asarray(carried_faces(nested, l, d)) for d in range(nested.ndim)) for l in range(L)]
    if bc is not None:
        fill = boundary.make_fill(top, bc)
        rate, correct = boundary.make_outflow(top, bc)
        unknown = tuple(jnp.asarray(m) for m in boundary.unknown_faces(top, bc))
    else:
        fill, rate, unknown = None, None, None

        def correct(u):
            return u

    def fields(u, imm):
        v = fill_velocity(nested, u, stencils, fill)
        if closure is not None:
            v[0] = closure(v[0], imm, nested.grids[0].h)
            if L == 1 and fill is not None:
                v[0] = fill(v[0])
        return v

    def rhs(u, imm=None):
        v = fields(u, imm)
        fluxed = refluxed(v) if refluxed is not None else None
        out = []
        for l in range(L):
            r = fluxed[l] if fluxed is not None else fluid[l](v[l])
            if l == L - 1:
                if bc is not None:
                    r = tuple(jnp.where(m, a, 0.0) for m, a in zip(unknown, r))
                    r = tuple(a + b for a, b in zip(r, rate(v[l])))
            else:
                r = tuple(jnp.where(m, a, 0.0) for m, a in zip(owned[l], r))
            out.append(r)
        return out

    rhs.fields = fields
    return rhs, correct, fill


def _lin(a, b, s: float):
    return [tuple(x + s * y for x, y in zip(p, q)) for p, q in zip(a, b)]


def make_step(nested: NestedGrid, nu: float, dt: float, bc=None, tol: float = 1e-10, maxiter: int = 100,
              immerse=None, closure=None, convection=None,
              sweeps: int = 2, reflux: bool = False):
    """Heun step on the composite grid with the same ``dt`` on every level.

    ``step(u, phi, imm=None, comp=None) -> (u_next, phi_next, stages)``; ``u`` is a list of velocity
    tuples (one per level), ``phi`` a list of potentials (the first-stage warm start), ``comp`` a
    :class:`CompositeProjection` built once for a fixed geometry. The structure follows
    :func:`fluidcraft.ref.boundary.make_bounded_immersed_step`: ``u1 = P(immerse(u + dt R(u)))`` and,
    ``u2 = P((u1 + immerse(u + dt R(u1))) / 2)`` (the corrector ``"once"``); ``immerse(f, imm, h)``
    and ``closure(u, imm, h)`` act on level 0. Before each projection the covered faces are averaged
    down and the outflow faces of the coarsest level corrected. ``stages`` holds the fields of
    :func:`fluidcraft.ref.boundary.make_bounded_immersed_step` as lists of levels. ``reflux=True``: the
    refluxed momentum right-hand side (:func:`make_reflux_rhs`); with ``interface="constant"`` in
    ``comp`` the whole step then conserves the composite momentum of :func:`control_volumes`.
    """
    L = nested.levels
    rhs, correct, fill = make_momentum(nested, nu, bc, closure, convection, reflux)
    h0 = nested.grids[0].h

    def immersed(f, imm):
        """The immersion on level 0, then the covered faces averaged down (the input is any composite field)."""
        if immerse is not None and imm is not None:
            f = list(f)
            f0 = fill(f[0]) if (L == 1 and fill is not None) else f[0]
            f[0] = immerse(f0, imm, h0)
        return average_down(nested, f)

    def prepare(field):
        """The outflow flux balance of the coarsest level (its boundary faces are never covered)."""
        field = list(field)
        field[-1] = correct(field[-1])
        return field

    def step(u, phi, imm=None, comp=None):
        if comp is None:
            comp = CompositeProjection(nested, poisson_weights(nested, None if imm is None else imm.mu0),
                             tol, maxiter, sweeps)
        sigma = None if imm is None else imm.sigma
        f1 = _lin(u, rhs(u, imm), dt)
        mixed1 = prepare(immersed(f1, imm))
        u1, phi1, it1, _ = comp.project(mixed1, sigma, phi, averaged=True)
        r1 = rhs(u1, imm)
        w = [tuple(0.5 * (a + b + dt * c) for a, b, c in zip(x, y, z)) for x, y, z in zip(u, u1, r1)]
        g = immersed(_lin(u, r1, dt), imm)
        field = [tuple(0.5 * (a + b) for a, b in zip(x, y)) for x, y in zip(u1, g)]
        mixed2 = prepare(field)
        u2, phi2, it2, _ = comp.project(mixed2, sigma, [0.5 * p for p in phi1], averaged=True)
        stages = {"f1": f1, "mixed1": mixed1, "u1": u1, "phi1": phi1, "w": w, "mixed2": mixed2,
                  "u2": u2, "phi2": phi2, "iterations": jnp.stack([it1, it2])}
        if L == 1 and fill is not None:
            u2 = [fill(u2[0])]
        return u2, [2.0 * p for p in phi2], stages

    step.rhs = rhs
    return step


def make_pressure(nested: NestedGrid, nu: float, bc=None, convection=None, reflux: bool = False):
    """Instantaneous pressure of a composite flow without bodies: ``D G p = D R(u)`` (one extra solve).

    ``pressure(u, comp, p0=None) -> (p, iterations)``; ``R`` is averaged down, so the parent cells next
    to the CFI see the fine rates. The composite counterpart of :func:`fluidcraft.ref.stepper.make_pressure`.
    ``reflux`` selects the refluxed ``R`` (:func:`make_reflux_rhs`), as in :func:`make_step`.
    """
    rhs, correct, _ = make_momentum(nested, nu, bc, None, convection, reflux)

    def pressure(u, comp, p0=None):
        r = list(average_down(nested, rhs(u)))
        r[-1] = correct(r[-1])
        div = [jnp.where(m, d, 0.0) for m, d in zip(comp.live, divergence(nested, r))]
        p, iters, _ = comp.solve(div, p0)
        return p, iters

    return pressure


# --------------------------------------------------------------------------- subcycling (First variant)

def _normal_stencil(nested: NestedGrid, l: int, c: int) -> dict:
    """Flux-preserving interpolation of the parent's ``c``-faces onto the CFI faces of patch ``l`` normal to ``c``.

    A fine face takes ``u_J + sum_e eta_e (u_{J+e} - u_{J-e}) / 2`` from the parent face ``J`` it lies
    on (``eta_e = -1/4`` or ``1/4`` of a parent cell along each tangential direction ``e``): the mean
    of the ``2^(n-1)`` fine faces on a parent face is exactly the parent value, so the patch receives
    the parent's flux, and the interpolation is second order.
    """
    fine, par = nested.grids[l], nested.grids[l + 1]
    n, lo, ext = fine.ndim, nested.lowers[l], nested.extents[l]
    gf, gp = fine.ghost, par.ghost
    tang = [e for e in range(n) if e != c]
    mesh = [m.ravel() for m in np.meshgrid(*[np.arange(2 * ext[e]) for e in tang], indexing="ij")]
    count = mesh[0].size
    pos, par_i, par_w = [], [], []
    for side in (0, 1):
        i_c = 0 if side == 0 else 2 * ext[c]
        I_c = lo[c] + (0 if side == 0 else ext[c])
        index = [None] * n
        index[c] = np.full(count, i_c + gf[c])
        for e, m in zip(tang, mesh):
            index[e] = m + gf[e]
        pos.append(_flat(fine.shape, index, (False,) * n))
        node = {e: lo[e] + m // 2 for e, m in zip(tang, mesh)}
        eta = {e: np.where(m % 2 == 0, -0.25, 0.25) for e, m in zip(tang, mesh)}
        terms_i, terms_w = [], []
        base = [None] * n
        base[c] = np.full(count, I_c + gp[c])
        for e in tang:
            base[e] = node[e] + gp[e]
        terms_i.append(_flat(par.shape, base, par.periodic))
        terms_w.append(np.ones(count))
        for e in tang:
            for o, sgn in ((1, 0.5), (-1, -0.5)):
                index = list(base)
                index[e] = node[e] + o + gp[e]
                terms_i.append(_flat(par.shape, index, par.periodic))
                terms_w.append(sgn * eta[e])
        par_i.append(np.stack(terms_i))
        par_w.append(np.stack(terms_w))
    return _pack(fine.shape, np.concatenate(pos), None,
                 (np.concatenate(par_i, axis=1), np.concatenate(par_w, axis=1)))


def make_subcycled_step(nested: NestedGrid, nu: float, dt0: float, tol: float = 1e-10, maxiter: int = 200,
                        convection=None, sweeps: int = 2):
    """Heun with 2:1 subcycling: level ``l`` advances with ``dt_l = 2^l dt0``; one call advances ``dt_{L-1}``.

    ``step(u) -> (u_next, iterations)`` for a composite state ``u`` (covered faces averaged down). The
    coarsest level (periodic; bounded domains are not covered yet) takes one Heun step of its own
    (:func:`fluidcraft.ref.stepper.make_step`, FFT projection over all its cells). Each patch then takes
    two steps per parent step:

    * its ghost faces come from the parent interpolated linearly in time between the parent's states
      at the start and the end of the parent step (each Heun stage at its own time);
    * its CFI faces normal to their component take the parent's faces at the stage's end time through
      :func:`_normal_stencil`, which preserves the parent's flux; the momentum update does not touch
      them;
    * its projection has homogeneous Neumann conditions on the CFI (those faces carry zero weight):
      ``fluidcraft.ref.poisson.solve_weighted`` with the Galerkin V-cycle of the patch. The problem is
      compatible because the parent fields are divergence-free on the cells the patch covers.

    After its two steps the patch's faces are averaged onto the parent. The parent's CFI faces then
    equal the fine means, and every covered parent cell has the summed (zero) divergence of the fine
    cells it holds, so the composite field is divergence-free without a separate synchronization
    solve; the interface flux is the parent's, which is the difference from the synchronization
    projection of Almgren et al. (1998). No immersion yet.
    """
    from .poisson import solve_weighted

    L = nested.levels
    top = nested.grids[-1]
    if not all(top.periodic):
        raise NotImplementedError("subcycling covers periodic coarsest grids only")
    n = nested.ndim
    dts = [dt0 * RATIO ** l for l in range(L)]
    schemes = level_convections(nested, convection)
    coarse_step = stepper.make_step(top.h, nu, dts[-1], schemes[-1])
    fluid = [stepper.make_rhs(g.h, nu, c) for g, c in zip(nested.grids, schemes)]
    ghosts = velocity_stencils(nested)
    normals = [[_normal_stencil(nested, l, c) for c in range(n)] for l in range(L - 1)]
    inner = [tuple(jnp.asarray(g.face_mask(d)) for d in range(n)) for g in nested.grids]
    projectors = []
    for l in range(L - 1):
        grid = nested.grids[l]
        mu = tuple(jnp.asarray(grid.face_mask(d), dtype=jnp.float64) for d in range(n))
        precond = mg.make_vcycle(mu, grid.h, sweeps=sweeps, periodic=(False,) * n)
        live = jnp.asarray(grid.cell_mask())
        projectors.append((mu, precond, live))

    def interp(a, b, theta):
        return tuple((1.0 - theta) * x + theta * y for x, y in zip(a, b))

    def set_normals(l, u, parent):
        return tuple(_fill(normals[l][c], u[c], parent[c]) for c in range(n))

    def rhs(l, u, parent):
        v = tuple(_fill(ghosts[l][c], u[c], parent[c]) for c in range(n))
        return tuple(jnp.where(m, r, 0.0) for m, r in zip(inner[l], fluid[l](v)))

    def project(l, f, phi0):
        mu, precond, live = projectors[l]
        h = nested.grids[l].h
        div = jnp.where(live, ops.divergence(f, h), 0.0)
        phi, iters, _ = solve_weighted(div, mu, h, x0=phi0, tol=tol, maxiter=maxiter, precond=precond,
                                       periodic=(False,) * n)
        g = ops.gradient(phi, h)
        return tuple(a - m * b for a, m, b in zip(f, mu, g)), phi, iters

    def patch_step(l, u, phi, p0, p1, th0, th1):
        """One Heun step of patch ``l`` over the parent-time fractions ``[th0, th1]``."""
        dt = dts[l]
        f1 = tuple(a + dt * b for a, b in zip(u, rhs(l, u, interp(p0, p1, th0))))
        f1 = set_normals(l, f1, interp(p0, p1, th1))
        u1, phi1, it1 = project(l, f1, phi)
        g = tuple(a + dt * b for a, b in zip(u, rhs(l, u1, interp(p0, p1, th1))))
        field = set_normals(l, tuple(0.5 * (a + b) for a, b in zip(u1, g)), interp(p0, p1, th1))
        u2, phi2, it2 = project(l, field, 0.5 * phi1)
        return u2, 2.0 * phi2, it1 + it2

    def advance(l, u, phi, p0, p1, th0, th1, iters):
        """Patch ``l`` over ``[th0, th1]`` of its parent's step, with its finer levels subcycled inside."""
        start = u[l]
        end, phi_l, it = patch_step(l, u[l], phi[l], p0, p1, th0, th1)
        phi = list(phi)
        phi[l] = phi_l
        iters = iters + it
        u = list(u)
        if l > 0:
            for k in range(RATIO):
                u, phi, iters = advance(l - 1, u, phi, start, end, k / RATIO, (k + 1) / RATIO, iters)
            end = average_faces(nested, l - 1, u[l - 1], end)
        u[l] = end
        return u, phi, iters

    def step(u, phi=None):
        phi = [jnp.zeros(g.shape) for g in nested.grids] if phi is None else list(phi)
        u = list(u)
        start = u[-1]
        end = coarse_step(start)
        iters = jnp.zeros((), jnp.int32)
        if L > 1:
            for k in range(RATIO):
                u, phi, iters = advance(L - 2, u, phi, start, end, k / RATIO, (k + 1) / RATIO, iters)
            end = average_faces(nested, L - 2, u[L - 2], end)
        u[-1] = end
        return u, phi, iters

    step.dt = dts[-1]
    return step


def zeros(nested: NestedGrid, dtype=jnp.float64) -> tuple:
    """``(u, phi)`` of zeros on every level."""
    u = [tuple(jnp.zeros(g.shape, dtype=dtype) for _ in range(g.ndim)) for g in nested.grids]
    phi = [jnp.zeros(g.shape, dtype=dtype) for g in nested.grids]
    return u, phi


def composite_mean(nested: NestedGrid, p) -> jax.Array:
    """Volume-weighted mean of a cell field over the composite cells (fixed-order sums)."""
    dot = make_dot(nested)
    ones = [jnp.ones(g.shape, dtype=x.dtype) for g, x in zip(nested.grids, p)]
    return dot(p, ones) / dot(ones, ones)
