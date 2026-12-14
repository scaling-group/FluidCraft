"""Geometric multigrid V-cycle with Galerkin coarse operators for ``D(mu G phi)`` (reference layer).

Cell-centred, on the grids of :mod:`fluidcraft.ref.grid`. Each direction is
periodic or bounded; a bounded direction carries dead ghost layers and zero
face weights on the boundary faces, so the weights alone encode the Neumann
condition. Only the interpolation needs to know which directions are periodic.

* **Coarse operators** are Galerkin products ``A_c = R A P`` with
  ``R = P^T / 2^k`` (``k`` the number of halved directions). The finest level
  is applied through its face weights; coarser levels are full stencils of
  radius 2 (``5^n`` coefficients per cell), built one direction at a time.
* **Interpolation** ``P`` is tensor-product linear interpolation of cell
  values (weights 3/4 and 1/4) and is masked to the live cells of the finer
  level. Periodic directions wrap; bounded directions do not (the end cells
  copy the end coarse value), so the two ends of a channel never couple.
  Masking keeps the pinned dead cells out of the coarse operators. Without it
  their pinned diagonal acts as a spurious Dirichlet condition near every body
  and the preconditioned CG needs 31 to 40 iterations at 256 and 512 cells per
  side instead of 5 or 6 (numpy prototype, B13 and B14 weights).
* **Smoother**: red-black Gauss-Seidel on every level, red then black before
  the coarse correction and black then red after it. Each colour update is a
  diagonal step on that colour, so the reversed order is the adjoint and the
  V-cycle is symmetric for any stencil.
* **Coarsest level**: a dense symmetric generalized inverse from an
  elimination without pivoting that skips zero pivots, so singular Neumann or
  periodic problems are solved exactly on the range of the operator. The
  known null vector, the constant on the live cells, is deflated explicitly
  (:func:`deflated_inverse`): round-off in the Galerkin products lifts its
  eigenvalue to 1e-11 to 1e-10 of the largest, and on the B2 channel at
  D/h = 121 (2688 x 512 cells, eight levels) its pivot passed the zero-pivot
  threshold, so the coarse solve inverted it: <x, -V x> for a random x rose
  from 9.3e2 (D/h = 60.5) to 4.3e8, the warm-started CG stalled at its
  iteration limit and the run turned NaN.

Directions are halved while their size is even and at least 8, each on its
own (semi-coarsening), so elongated channels coarsen as far as their sizes
allow. The old rediscretized coarsening (tangential face averages) needed
12, 11 and 90 CG iterations at 32, 64 and 128 cells per side on B13.
"""

from __future__ import annotations

import itertools
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from . import ops
from .poisson import dead_cells

# fine cell 2I + t receives W[t] of coarse cell I, for t in T
_T = (-1, 0, 1, 2)
_W = {-1: 0.25, 0: 0.75, 1: 0.75, 2: 0.25}
COARSE_RADIUS = 2
DENSE_MAX = 2048
# M-CL: a coarse cell is live when its Galerkin centre exceeds this times the
# level's largest centre. The coarse correction at a cell is about g_I / a_II, and the restricted residual g_I (at most
# 64 x 125 = 8000 terms) carries a round-off of about 8000 u = 9e-13 of the level's operator scale; a centre below
# that turns round-off into an O(1) correction. 1e-10 leaves a margin of about 100. Invariant under scaling the
# operator; nothing is dropped when every weight is small alike.
COARSE_LIVE_TAU = 1e-10
PIVOT_RTOL = 1e-10


def _all_periodic(ndim: int, periodic) -> tuple[bool, ...]:
    if periodic is None:
        return (True,) * ndim
    periodic = tuple(bool(p) for p in periodic)
    if len(periodic) != ndim:
        raise ValueError(f"periodic has {len(periodic)} entries for a {ndim}D grid")
    return periodic


# --------------------------------------------------------------------------- transfers

def _interp_axis(c, axis: int, periodic: bool = True):
    """Linear interpolation along one direction: coarse ``I`` feeds fine ``2I - 1 .. 2I + 2``."""
    if periodic:
        lo = jnp.roll(c, 1, axis=axis)    # c[I - 1]
        hi = jnp.roll(c, -1, axis=axis)   # c[I + 1]
    else:
        n = c.shape[axis]
        lo = jnp.concatenate([jax.lax.slice_in_dim(c, 0, 1, axis=axis),
                              jax.lax.slice_in_dim(c, 0, n - 1, axis=axis)], axis=axis)
        hi = jnp.concatenate([jax.lax.slice_in_dim(c, 1, n, axis=axis),
                              jax.lax.slice_in_dim(c, n - 1, n, axis=axis)], axis=axis)
    even = 0.75 * c + 0.25 * lo           # fine 2I   sits between c[I-1] and c[I]
    odd = 0.75 * c + 0.25 * hi            # fine 2I+1 sits between c[I] and c[I+1]
    shape = list(c.shape)
    shape[axis] *= 2
    return jnp.stack([even, odd], axis=axis + 1).reshape(shape)


def prolong(c, periodic=None, coarsen=None):
    """Separable linear interpolation to the next finer cell-centred grid.

    ``coarsen[d]`` says whether direction ``d`` is refined (default: all).
    """
    periodic = _all_periodic(c.ndim, periodic)
    coarsen = (True,) * c.ndim if coarsen is None else tuple(coarsen)
    for axis in range(c.ndim):
        if coarsen[axis]:
            c = _interp_axis(c, axis, periodic[axis])
    return c


def restrict(f, coarse_shape, periodic=None, coarsen=None):
    """``P^T f / 2^k``: the transpose of ``prolong``, scaled to average (``k`` halved directions)."""
    transpose = jax.linear_transpose(lambda c: prolong(c, periodic, coarsen),
                                     jax.ShapeDtypeStruct(tuple(coarse_shape), f.dtype))
    k = sum(1 for a, b in zip(f.shape, coarse_shape) if a != b)
    return transpose(f)[0] / (2 ** k)


def _interp_weights(nc: int, periodic: bool) -> dict:
    """``w[t][I] = P[2I + t, I]`` along one direction, as static numpy arrays."""
    w = {t: np.full(nc, _W[t]) for t in _T}
    if not periodic:
        w[0][0] += 0.25       # fine 0 copies coarse 0
        w[-1][0] = 0.0
        w[1][-1] += 0.25      # fine 2 nc - 1 copies coarse nc - 1
        w[2][-1] = 0.0
    return w


# --------------------------------------------------------------------------- stencils

def face_stencil(mu, h: float):
    """``-D(mu G .)`` as a radius-1 stencil array of shape ``(3,) * n + grid``.

    ``coef[o + 1][i]`` multiplies ``phi[i + o]``. Dead cells get a zero row: this
    is the operator restricted to the live cells, the input of the Galerkin products.
    """
    n = len(mu)
    shape = mu[0].shape
    zero = jnp.zeros(shape, dtype=mu[0].dtype)
    centre = sum(m + jnp.roll(m, -1, axis=d) for d, m in enumerate(mu)) / (h * h)
    rows = {}
    for d, m in enumerate(mu):
        plus = tuple(1 if e == d else 0 for e in range(n))
        minus = tuple(-1 if e == d else 0 for e in range(n))
        rows[plus] = -jnp.roll(m, -1, axis=d) / (h * h)
        rows[minus] = -m / (h * h)
    rows[(0,) * n] = centre
    coef = jnp.stack([rows.get(o, zero) for o in itertools.product((-1, 0, 1), repeat=n)])
    return coef.reshape((3,) * n + shape)


def apply_stencil(coef, x):
    """``(K x)[i] = sum_o coef[o][i] x[i + o]``, periodic indices (a gather).

    ``x`` is wrap-padded once and every offset is a static slice of it.
    Entries that couple across a bounded direction are zero by construction.
    """
    n = x.ndim
    radii = [(s - 1) // 2 for s in coef.shape[:n]]
    xp = x
    for axis, r in enumerate(radii):
        if r:
            if x.shape[axis] < r:
                raise ValueError(f"stencil radius {r} exceeds the grid size {x.shape[axis]}")
            xp = jnp.concatenate([jax.lax.slice_in_dim(xp, x.shape[axis] - r, x.shape[axis], axis=axis),
                                  xp, jax.lax.slice_in_dim(xp, 0, r, axis=axis)], axis=axis)
    out = None
    for offset in itertools.product(*[range(-r, r + 1) for r in radii]):
        idx = tuple(slice(r + o, r + o + s) for o, r, s in zip(offset, radii, x.shape))
        term = coef[tuple(o + r for o, r in zip(offset, radii))] * xp[idx]
        out = term if out is None else out + term
    return out


def _galerkin_axis(coef, axis: int, periodic: bool):
    """``P_a^T K P_a`` for linear interpolation ``P_a`` along one direction (no scaling).

    ``coef`` has shape ``offsets + grid``; the offset axis ``axis`` grows to
    radius 2 and the grid axis ``axis`` halves.
    """
    n = coef.ndim // 2
    r_in = (coef.shape[axis] - 1) // 2
    nf = coef.shape[n + axis]
    nc = nf // 2
    w = _interp_weights(nc, periodic)
    coarse = np.arange(nc)
    grid_axis = n - 1 + axis           # position of the grid axis once the offset axis is taken
    out = [None] * (2 * COARSE_RADIUS + 1)
    for t in _T:
        for s in range(-r_in, r_in + 1):
            c_s = jax.lax.index_in_dim(coef, s + r_in, axis=axis, keepdims=False)
            g = jnp.roll(c_s, -t, axis=grid_axis)                  # c_s[2I + t]
            g = jax.lax.slice_in_dim(g, 0, nf, 2, axis=grid_axis)
            for big in range(-COARSE_RADIUS, COARSE_RADIUS + 1):
                tp = t + s - 2 * big                               # fine 2I + t + s = 2(I + S) + tp
                if tp not in _W:
                    continue
                wtp = np.roll(w[tp], -big)
                if not periodic:
                    wtp = np.where((coarse + big >= 0) & (coarse + big < nc), wtp, 0.0)
                fac = w[t] * wtp
                if not np.any(fac):
                    continue
                shape = [1] * g.ndim
                shape[grid_axis] = nc
                term = jnp.asarray(fac.reshape(shape), dtype=g.dtype) * g
                k = big + COARSE_RADIUS
                out[k] = term if out[k] is None else out[k] + term
    zero = jnp.zeros_like(next(o for o in out if o is not None))
    return jnp.stack([zero if o is None else o for o in out], axis=axis)


def galerkin(coef, periodic, coarsen):
    """``R K P`` with ``R = P^T / 2^k`` for the stencil ``coef``, one direction at a time."""
    n = coef.ndim // 2
    k = 0
    for axis in range(n):
        if coarsen[axis]:
            coef = _galerkin_axis(coef, axis, periodic[axis])
            k += 1
        elif coef.shape[axis] != 2 * COARSE_RADIUS + 1:
            # embed the offsets of an untouched direction in radius 2
            r = (coef.shape[axis] - 1) // 2
            pad = [(0, 0)] * coef.ndim
            pad[axis] = (COARSE_RADIUS - r, COARSE_RADIUS - r)
            coef = jnp.pad(coef, pad)
    return coef / (2 ** k)


def _centre(coef):
    n = coef.ndim // 2
    return coef[tuple((s - 1) // 2 for s in coef.shape[:n])]


# --------------------------------------------------------------------------- coarse live cells (M-CL)

def coarse_live(coef):
    """``(live, dropped)`` of a Galerkin level: live where the centre exceeds
    COARSE_LIVE_TAU times the level's largest centre; dropped the cells with a positive centre not above it (the
    coarse correction there would be round-off of the restricted residual divided by that centre)."""
    centre = _centre(coef)
    live = centre > COARSE_LIVE_TAU * jnp.max(centre)
    return live, (centre > 0.0) & jnp.logical_not(live)


def drop_cells(coef, dropped):
    """``coef`` with the rows of the ``dropped`` cells and every coefficient that couples to them set to zero (their
    row and column removed symmetrically). Where nothing is dropped every entry is the one it was."""
    n = coef.ndim // 2
    radii = [(s_ - 1) // 2 for s_ in coef.shape[:n]]
    out = []
    for offset in itertools.product(*[range(-r, r + 1) for r in radii]):
        nb = dropped
        for axis, o in enumerate(offset):
            if o:
                nb = jnp.roll(nb, -o, axis=axis)  # nb[i] = dropped[i + o]
        mask = dropped | nb
        out.append(jnp.where(mask, jnp.zeros((), coef.dtype), coef[tuple(o + r for o, r in zip(offset, radii))]))
    return jnp.stack(out).reshape(coef.shape)


# --------------------------------------------------------------------------- coarsest solve

def dense_matrix(coef):
    """Dense matrix of a stencil on its (small) periodic grid, built with gathers only."""
    n = coef.ndim // 2
    shape = coef.shape[n:]
    size = int(np.prod(shape))
    radii = [(s - 1) // 2 for s in coef.shape[:n]]
    eye = jnp.eye(size, dtype=coef.dtype).reshape((size,) + shape)
    acc = None
    for offset in itertools.product(*[range(-r, r + 1) for r in radii]):
        e = eye
        for axis, o in enumerate(offset):
            if o:
                e = jnp.roll(e, -o, axis=axis + 1)   # e[j, i] = [j == i + o]
        term = e * coef[tuple(o + r for o, r in zip(offset, radii))][None]
        acc = term if acc is None else acc + term
    mt = acc.reshape(size, size)                   # mt[j, i] = K[i, j]
    return 0.5 * (mt + mt.T)


def generalized_inverse(a, rtol: float = PIVOT_RTOL):
    """Symmetric generalized inverse of a symmetric positive semi-definite matrix.

    ``a = L D L^T`` by elimination without pivoting; a pivot at or below
    ``rtol`` times its original diagonal is skipped (its row is numerically
    zero). Returns ``G = L^{-T} D^+ L^{-1} = sum_k D^+_k m_k m_k^T`` with
    ``m_k`` the rows of ``L^{-1}``, which satisfies ``a G a = a``.

    Only elementwise rank-1 updates in a fixed order: no matrix product, so no
    library GEMM whose algorithm XLA would pick by timing (the result would
    then change between compilations).
    """
    size = a.shape[0]
    d0 = jnp.diagonal(a)
    index = jnp.arange(size)

    def body(k, state):
        a, m, g = state
        col = jax.lax.dynamic_index_in_dim(a, k, axis=1, keepdims=False)
        p = jax.lax.dynamic_index_in_dim(col, k, keepdims=False)
        ok = p > rtol * jax.lax.dynamic_index_in_dim(d0, k, keepdims=False)
        safe = jnp.where(ok, p, 1.0)
        l = jnp.where(ok, col / safe, 0.0)
        a = a - jnp.where(ok, p, 0.0) * jnp.outer(l, l)
        # row k of L^{-1} is final once the pivots before k are eliminated
        mk = jax.lax.dynamic_index_in_dim(m, k, axis=0, keepdims=False)
        g = g + jnp.where(ok, 1.0 / safe, 0.0) * jnp.outer(mk, mk)
        lp = jnp.where(index == k, 0.0, l)
        m = m - jnp.outer(lp, mk)
        return a, m, g

    zero = jnp.zeros((size, size), dtype=a.dtype)
    _, _, g = jax.lax.fori_loop(0, size, body, (a, jnp.eye(size, dtype=a.dtype), zero))
    return g


def deflated_inverse(a, null):
    """``(G, n)``: ``G`` the generalized inverse of ``a + s n n^T``, ``n`` the unit vector along ``null``.

    ``null`` spans a known null direction of the symmetric positive
    semi-definite ``a`` (the constant on the live cells); ``s`` is the largest
    diagonal entry, so that direction becomes an ordinary, well-conditioned
    pivot instead of one that round-off may or may not push below the
    zero-pivot threshold. :func:`dense_solve` with ``n`` projects ``n`` out
    before and after the multiply, which gives the generalized inverse of
    ``a`` on the complement of ``n``. Other null directions (dead cells,
    further disconnected live regions) are still skipped as zero pivots.
    """
    norm = jnp.sqrt(ops.fixed_sum(null * null))
    n = null / jnp.where(norm > 0.0, norm, 1.0)
    shift = jnp.max(jnp.diagonal(a))
    return generalized_inverse(a + shift * (n[:, None] * n[None, :])), n


def dense_solve(inverse, g, null=None):
    """``inverse @ g`` as an explicit multiply and fixed-order row sum (no library GEMV).

    With the unit vector ``null``, the result is ``Q inverse Q g`` with
    ``Q = I - null null^T`` (see :func:`deflated_inverse`).
    """
    v = g.ravel()
    if null is not None:
        v = v - null * ops.fixed_sum(null * v)
    e = ops.fixed_sum(inverse * v[None, :], axis=1)
    if null is not None:
        e = e - null * ops.fixed_sum(null * e)
    return e.reshape(g.shape)


# --------------------------------------------------------------------------- hierarchy

def _colours(shape, dtype):
    grids = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    red = jnp.asarray((sum(grids) % 2 == 0).astype(np.float64), dtype=dtype)
    return red, 1.0 - red


def _coarsen_flags(shape) -> tuple[bool, ...]:
    return tuple(s % 2 == 0 and s >= 8 for s in shape)


class ShallowHierarchyWarning(UserWarning):
    """The coarsening stopped while the coarsest level is still larger than the exact-solve limit."""


def _warn_shallow(levels: list, dense_max: int) -> None:
    """Warn when the hierarchy stops above the exact-solve limit; the arithmetic is not touched.

    A direction coarsens only while its stored size is even and at least 8
    (:func:`_coarsen_flags`), so an odd stored size stops the hierarchy early. The
    coarsest level is then too large for the dense solve and gets only Gauss-Seidel
    sweeps: the cycle still converges, but slowly (on odd-sized cold plate grids a
    V-cycle contracted by 0.98 to 0.99 against 0.04 to 0.09 when aligned).
    """
    shape = tuple(levels[-1]["shape"])
    size = int(np.prod(shape))
    if size > dense_max:
        warnings.warn(f"multigrid stopped coarsening at shape {shape} ({size} cells, above the exact-solve "
                      f"limit {dense_max}) after {len(levels)} level(s) from {tuple(levels[0]['shape'])}; "
                      "a direction coarsens only while it is even and at least 8. Build the grid with "
                      "Grid.bounded(..., align=16) (or another power of two) for a deep hierarchy.",
                      ShallowHierarchyWarning, stacklevel=3)


def make_vcycle(mu, h: float, sweeps: int = 2, periodic=None, coarsest_pairs: int = 10,
                dense_max: int = DENSE_MAX):
    """Return ``g -> approx A^{-1} g`` (one V-cycle from zero) for ``A = D(mu G .) - c dead``.

    ``A`` is negative semi-definite (see :func:`fluidcraft.ref.poisson.weighted_operator`);
    internally the cycle works on ``K = -A``. ``periodic`` lists the periodic
    directions (default: all). The coarsest level is solved densely when it
    has at most ``dense_max`` cells, otherwise with ``coarsest_pairs``
    symmetric Gauss-Seidel sweep pairs.
    """
    ndim = len(mu)
    periodic = _all_periodic(ndim, periodic)
    dtype = mu[0].dtype
    dead = dead_cells(mu)
    c = 2.0 * ndim / (h * h)

    def apply0(x):
        flux = tuple(m * g for m, g in zip(mu, ops.gradient(x, h)))
        return -ops.divergence(flux, h) + c * jnp.where(dead, x, 0.0)

    diag0 = sum(m + jnp.roll(m, -1, axis=d) for d, m in enumerate(mu)) / (h * h)
    live0 = jnp.logical_not(dead)
    red0, black0 = _colours(mu[0].shape, dtype)
    levels = [{"apply": apply0, "diag": jnp.where(dead, c, diag0),
               "live": live0.astype(dtype), "update": jnp.ones_like(diag0),
               "red": red0, "black": black0, "shape": mu[0].shape}]
    coef = None
    while True:
        shape = levels[-1]["shape"]
        flags = _coarsen_flags(shape)
        if not any(flags):
            break
        coef = galerkin(face_stencil(mu, h) if coef is None else coef, periodic, flags)
        levels[-1]["coarsen"] = flags
        cshape = coef.shape[ndim:]
        live, dropped = coarse_live(coef)  # M-CL
        coef = drop_cells(coef, dropped)
        diag = _centre(coef)
        red, black = _colours(cshape, dtype)
        levels.append({"apply": (lambda cf: lambda x: apply_stencil(cf, x))(coef),
                       "coef": coef, "diag": jnp.where(live, diag, 1.0),
                       "live": live.astype(dtype), "update": live.astype(dtype),
                       "red": red, "black": black, "shape": cshape})

    last = levels[-1]
    size = int(np.prod(last["shape"]))
    _warn_shallow(levels, dense_max)
    if size <= dense_max:
        if len(levels) == 1:
            dense = dense_matrix(face_stencil(mu, h)) + jnp.diag(jnp.where(dead, c, 0.0).ravel())
        else:
            dense = dense_matrix(last["coef"])
        # the constant on the live cells is a null vector of every level: deflate it
        last["inverse"], last["null"] = deflated_inverse(dense, last["live"].ravel())
        last["dense"] = dense

    def smooth(lev, g, x, order):
        for colour in order:
            x = x + lev[colour] * lev["update"] * (g - lev["apply"](x)) / lev["diag"]
        return x

    def repeat(count, body, x):
        # a compiled loop keeps the graph small; unrolled sweeps made compilation slow
        return jax.lax.fori_loop(0, count, lambda _, y: body(y), x)

    def cycle(k, g):
        lev = levels[k]
        if k == len(levels) - 1:
            if "inverse" in lev:
                return dense_solve(lev["inverse"], g, lev["null"])
            x = jnp.zeros_like(g)
            return repeat(coarsest_pairs,
                          lambda y: smooth(lev, g, smooth(lev, g, y, ("red", "black")),
                                           ("black", "red")), x)
        x = repeat(sweeps, lambda y: smooth(lev, g, y, ("red", "black")), jnp.zeros_like(g))
        r = lev["live"] * (g - lev["apply"](x))
        coarse = levels[k + 1]["shape"]
        e = cycle(k + 1, restrict(r, coarse, periodic, lev["coarsen"]))
        x = x + lev["live"] * prolong(e, periodic, lev["coarsen"])
        return repeat(sweeps, lambda y: smooth(lev, g, y, ("black", "red")), x)

    def vcycle(g):
        return -cycle(0, g)

    vcycle.levels = len(levels)
    vcycle.shapes = [lev["shape"] for lev in levels]
    # (matrix, inverse, unit null vector) of the dense coarsest solve, for diagnostics
    vcycle.coarsest = ((last["dense"], last["inverse"], last["null"]) if "inverse" in last else None)
    return vcycle


# --------------------------------------------------------------------------- stacked right-hand sides

def _ex(a):
    """A grid array broadcast over the trailing stack axis."""
    return a[..., None]


def _grad_stack(x, h: float, ndim: int):
    """``ops.gradient`` over the ``ndim`` grid axes of a stacked field (same expression)."""
    return tuple((x - jnp.roll(x, 1, axis=d)) / h for d in range(ndim))


def _div_stack(u, h: float, ndim: int):
    """``ops.divergence`` over the grid axes of a stacked field (same expression)."""
    return sum(jnp.roll(u[d], -1, axis=d) - u[d] for d in range(ndim)) / h


def prolong_stack(c, periodic, coarsen):
    """:func:`prolong` of a stacked field ``(*grid, m)``: the trailing axis is not refined."""
    for axis in range(len(coarsen)):
        if coarsen[axis]:
            c = _interp_axis(c, axis, periodic[axis])
    return c


def restrict_stack(f, coarse_shape, periodic, coarsen):
    """:func:`restrict` of a stacked field; ``coarse_shape`` includes the stack axis."""
    transpose = jax.linear_transpose(lambda c: prolong_stack(c, periodic, coarsen),
                                     jax.ShapeDtypeStruct(tuple(coarse_shape), f.dtype))
    k = sum(1 for a, b in zip(f.shape[:-1], coarse_shape[:-1]) if a != b)
    return transpose(f)[0] / (2 ** k)


def _shifted_reads(x, radii, rolls: bool):
    """``offset -> x[i + offset]`` (periodic) for every stencil offset of a stacked field.

    The reference pads ``x`` once and slices it; with ``rolls`` every offset is
    a roll of ``x``, which XLA reads in place inside the consuming kernel
    instead of first writing a padded copy (same values).
    """
    n = x.ndim - 1
    offsets = list(itertools.product(*[range(-r, r + 1) for r in radii]))
    if rolls:
        return {o: (jnp.roll(x, tuple(-v for v in o), axis=tuple(range(n))) if any(o) else x)
                for o in offsets}
    xp = x
    for axis, r in enumerate(radii):
        if r:
            if x.shape[axis] < r:
                raise ValueError(f"stencil radius {r} exceeds the grid size {x.shape[axis]}")
            xp = jnp.concatenate([jax.lax.slice_in_dim(xp, x.shape[axis] - r, x.shape[axis], axis=axis),
                                  xp, jax.lax.slice_in_dim(xp, 0, r, axis=axis)], axis=axis)
    return {o: xp[tuple(slice(r + v, r + v + s) for v, r, s in zip(o, radii, x.shape)) + (slice(None),)]
            for o in offsets}


def apply_stencil_stack(coef, x, rolls: bool = False):
    """:func:`apply_stencil` of a stacked field ``(*grid, m)``; ``coef`` is not stacked.

    ``rolls`` reads the neighbours through rolls instead of a padded copy
    (:func:`_shifted_reads`).
    """
    n = x.ndim - 1
    radii = [(s - 1) // 2 for s in coef.shape[:n]]
    if rolls:
        reads = _shifted_reads(x, radii, True)
        out = None
        for offset in itertools.product(*[range(-r, r + 1) for r in radii]):
            term = _ex(coef[tuple(o + r for o, r in zip(offset, radii))]) * reads[offset]
            out = term if out is None else out + term
        return out
    xp = x
    for axis, r in enumerate(radii):
        if r:
            if x.shape[axis] < r:
                raise ValueError(f"stencil radius {r} exceeds the grid size {x.shape[axis]}")
            xp = jnp.concatenate([jax.lax.slice_in_dim(xp, x.shape[axis] - r, x.shape[axis], axis=axis),
                                  xp, jax.lax.slice_in_dim(xp, 0, r, axis=axis)], axis=axis)
    out = None
    for offset in itertools.product(*[range(-r, r + 1) for r in radii]):
        idx = tuple(slice(r + o, r + o + s) for o, r, s in zip(offset, radii, x.shape)) + (slice(None),)
        term = _ex(coef[tuple(o + r for o, r in zip(offset, radii))]) * xp[idx]
        out = term if out is None else out + term
    return out


def dense_solve_stack(inverse, g, null=None):
    """:func:`dense_solve` for every column of a stacked field (the same fixed-order sums)."""
    m = g.shape[-1]
    v = g.reshape(-1, m)
    if null is not None:
        v = v - null[:, None] * ops.fixed_sum(null[:, None] * v, axis=0)[None, :]
    e = ops.fixed_sum(inverse[:, :, None] * v[None, :, :], axis=1)
    if null is not None:
        e = e - null[:, None] * ops.fixed_sum(null[:, None] * e, axis=0)[None, :]
    return e.reshape(g.shape)


def _parity_mask(shape, parity: int, dtype):
    """1 on the cells whose index sum has the given parity, 0 elsewhere (computed, not stored)."""
    idx = sum(jax.lax.broadcasted_iota(jnp.int32, tuple(shape), d) for d in range(len(shape)))
    return ((idx % 2) == parity).astype(dtype)


def make_vcycle_stack(mu, h: float, sweeps: int = 2, periodic=None, coarsest_pairs: int = 10,
                      dense_max: int = DENSE_MAX, dtype=None,
                      coefs=None, windows=None, uniform=None, rolls: bool = False):
    """:func:`make_vcycle` for several right-hand sides stacked on a trailing axis.

    ``g`` has the shape ``(*grid, m)``; the hierarchy (Galerkin operators,
    dense coarsest inverse) is built once from ``mu`` in its own precision,
    exactly as :func:`make_vcycle` builds it. With the stack last, every
    coefficient array is read once per cell for all ``m`` columns, where
    ``jax.vmap`` of :func:`make_vcycle` reads it once per column. In float64
    each column is the same arithmetic as :func:`make_vcycle`.

    ``dtype`` (e.g. ``jnp.float32``) runs the cycle in another precision: the
    hierarchy is cast once, the input is cast on entry and the result cast
    back.

    Each half-sweep reads one mask: the colour times the live-cell update
    mask is formed once per level, and on the finest level, where every cell
    is updated, the colour is computed from the cell index. The products are
    of 0/1 values, so the iterates are the same as with the separate masks.
    The first half-sweep from the zero guess applies no operator
    (``A 0 = 0``), which gives the same values (a sign of zero aside) and
    saves one operator application per level and cycle.

    ``coefs``, if given, are the coarse operators level by level (as
    :func:`galerkin` would build them, e.g. :func:`galerkin_levels_window`).
    With ``windows`` and ``uniform`` (from ``galerkin_levels_window(...,
    with_windows=True)`` and :func:`uniform_levels`), a coarse
    level whose operator is uniform outside a window is applied as the
    uniform stencil (no coefficient reads) with the window recomputed from
    the stored coefficients, and its masks and diagonal are the uniform
    values outside the window: the same values as the stored arrays.
    ``rolls`` reads the neighbours of the coarse stencils through rolls
    instead of padded copies (same values, other fusion).
    """
    ndim = len(mu)
    periodic = _all_periodic(ndim, periodic)
    base = mu[0].dtype
    work = base if dtype is None else jnp.dtype(dtype)
    dead = dead_cells(mu)
    c = 2.0 * ndim / (h * h)
    mu_w = tuple(m.astype(work) for m in mu)
    dead_w = dead

    def apply0(x):
        flux = tuple(_ex(m) * g for m, g in zip(mu_w, _grad_stack(x, h, ndim)))
        return -_div_stack(flux, h, ndim) + c * jnp.where(_ex(dead_w), x, 0.0)

    diag0 = sum(m + jnp.roll(m, -1, axis=d) for d, m in enumerate(mu)) / (h * h)
    live0 = jnp.logical_not(dead)
    red0, black0 = _colours(mu[0].shape, base)
    levels = [{"apply": apply0, "diag": jnp.where(dead, c, diag0),
               "live": live0.astype(base), "update": jnp.ones_like(diag0),
               "red": red0, "black": black0, "shape": mu[0].shape}]
    coef = None
    while True:
        shape = levels[-1]["shape"]
        flags = _coarsen_flags(shape)
        if not any(flags):
            break
        if coefs is not None:
            coef = coefs[len(levels) - 1]
        else:
            coef = galerkin(face_stencil(mu, h) if coef is None else coef, periodic, flags)
        levels[-1]["coarsen"] = flags
        cshape = coef.shape[ndim:]
        if coefs is None:  # M-CL; given coefficients come with their dropped cells removed by their producer
            live, dropped = coarse_live(coef)
            coef = drop_cells(coef, dropped)
        else:
            live = _centre(coef) > 0.0
        diag = _centre(coef)
        red, black = _colours(cshape, base)
        levels.append({"coef": coef, "diag": jnp.where(live, diag, 1.0),
                       "live": live.astype(base), "update": live.astype(base),
                       "red": red, "black": black, "shape": cshape})

    last = levels[-1]
    size = int(np.prod(last["shape"]))
    _warn_shallow(levels, dense_max)
    if size <= dense_max:
        if len(levels) == 1:
            dense = dense_matrix(face_stencil(mu, h)) + jnp.diag(jnp.where(dead, c, 0.0).ravel())
        else:
            dense = dense_matrix(last["coef"])
        last["inverse"], last["null"] = deflated_inverse(dense, last["live"].ravel())

    # the cycle's copy of the hierarchy, in the working precision
    for lev in levels:
        for key in ("diag", "live", "update", "red", "black", "coef", "inverse", "null"):
            if key in lev:
                lev[key] = lev[key].astype(work)
        if "coef" in lev:
            lev["apply"] = (lambda cf: lambda x: apply_stencil_stack(cf, x, rolls))(lev["coef"])

    for lev in levels:
        lev["diag_of"] = (lambda a: lambda: a)(lev["diag"])
        lev["live_of"] = (lambda a: lambda: a)(lev["live"])
    for k, lev in enumerate(levels):
        for colour, parity in (("red", 0), ("black", 1)):
            if k == 0:
                lev[colour + "_mask"] = (lambda shape, p: lambda: _parity_mask(shape, p, work))(
                    lev["shape"], parity)
            else:
                m = lev[colour] * lev["update"]
                lev[colour + "_mask"] = (lambda a: lambda: a)(m)
    if windows is not None:
        for k, lev in enumerate(levels):
            if k == 0 or k - 1 >= len(windows) or windows[k - 1] is None:
                continue
            _window_level(lev, windows[k - 1], jnp.asarray(uniform[k - 1], dtype=work), work, ndim,
                          rolls)

    def smooth(lev, g, x, order):
        for colour in order:
            x = x + _ex(lev[colour + "_mask"]()) * (g - lev["apply"](x)) / _ex(lev["diag_of"]())
        return x

    def repeat(count, body, x):
        return jax.lax.fori_loop(0, count, lambda _, y: body(y), x)

    def cycle(k, g):
        lev = levels[k]
        m = g.shape[-1]
        if k == len(levels) - 1:
            if "inverse" in lev:
                return dense_solve_stack(lev["inverse"], g, lev["null"])
            x = jnp.zeros_like(g)
            return repeat(coarsest_pairs,
                          lambda y: smooth(lev, g, smooth(lev, g, y, ("red", "black")),
                                           ("black", "red")), x)
        # from x = 0 the first half-sweep needs no operator: A 0 = 0
        x = _ex(lev["red_mask"]()) * g / _ex(lev["diag_of"]())
        x = smooth(lev, g, x, ("black",))
        x = repeat(sweeps - 1, lambda y: smooth(lev, g, y, ("red", "black")), x)
        r = _ex(lev["live_of"]()) * (g - lev["apply"](x))
        coarse = tuple(levels[k + 1]["shape"]) + (m,)
        e = cycle(k + 1, restrict_stack(r, coarse, periodic, lev["coarsen"]))
        x = x + _ex(lev["live_of"]()) * prolong_stack(e, periodic, lev["coarsen"])
        return repeat(sweeps, lambda y: smooth(lev, g, y, ("black", "red")), x)

    def vcycle(g):
        out = -cycle(0, g.astype(work))
        return out.astype(g.dtype)

    vcycle.levels = len(levels)
    vcycle.shapes = [lev["shape"] for lev in levels]
    vcycle.dtype = work
    return vcycle


# --------------------------------------------------------------------------- hierarchy around a body

def uniform_levels(shape, h: float, dtype=jnp.float64):
    """Per coarse level, the operator of ``mu == 1`` on the periodic grid ``shape``: one value per offset.

    On a periodic grid with unit weights every cell of a Galerkin level holds
    the same stencil; this is the stencil of cell 0 of each level, built with
    the same functions (and once, outside any time loop).
    """
    ndim = len(shape)
    periodic = (True,) * ndim

    def build(mu):
        out, coef, shp = [], None, tuple(shape)
        while True:
            flags = _coarsen_flags(shp)
            if not any(flags):
                break
            coef = galerkin(face_stencil(mu, h) if coef is None else coef, periodic, flags)
            out.append(coef[(Ellipsis,) + (0,) * ndim])
            shp = coef.shape[ndim:]
        return out

    mu1 = tuple(jnp.ones(tuple(shape), dtype) for _ in range(ndim))
    return [np.asarray(v) for v in jax.jit(build)(mu1)]


def _take(a, start, width, axes):
    """``a`` restricted to ``[start, start + width)`` (periodic) along the grid ``axes`` (gathers)."""
    for axis, s, w in zip(axes, start, width):
        n = a.shape[axis]
        a = jnp.take(a, (s + jnp.arange(w, dtype=jnp.int32)) % n, axis=axis)
    return a


def _embed_stencil(values, uniform, start, shape):
    """Coefficients ``values`` (offsets + window) on the whole level, ``uniform`` elsewhere."""
    nd = len(shape)
    noff = values.ndim - nd
    gathered, inside = values, None
    for d, (s, n) in enumerate(zip(start, shape)):
        axis = noff + d
        local = (jnp.arange(n, dtype=jnp.int32) - s) % n
        ok = local < values.shape[axis]
        gathered = jnp.take(gathered, jnp.where(ok, local, 0), axis=axis)
        mask = ok.reshape(tuple(-1 if e == d else 1 for e in range(nd)))
        inside = mask if inside is None else inside & mask
    fill = jnp.asarray(uniform, dtype=values.dtype).reshape(uniform.shape + (1,) * nd)
    return jnp.where(inside, gathered, fill)


GALERKIN_HALO = 3     # coarse cells beyond the cells whose fine inputs differ from the uniform ones


def galerkin_levels_window(mu, h: float, start, window, uniform, with_windows: bool = False):
    """The coarse operators of :func:`make_vcycle_stack` for weights that are 1 outside a window.

    ``mu`` are the whole-grid face weights of a periodic grid, equal to 1
    except on the faces ``[start, start + window)`` (periodic); ``uniform``
    is :func:`uniform_levels` of the grid. A coarse cell ``I`` reads the fine
    coefficients of cells ``2I - 1 .. 2I + 2`` only (and the face stencil of a
    fine cell reads its own and the next face), so outside a window that grows
    by one cell (plus ``GALERKIN_HALO``) per level the coarse operators are
    the uniform ones. Each level is formed by :func:`galerkin` on a region
    that holds that window with four more fine cells on each side, of which
    the inner part is kept, and embedded in the uniform stencil. When the
    window reaches the size of a level, that level and the coarser ones are
    formed on the whole grid. Same functions, same per-cell expressions.
    ``with_windows`` also returns, per level, ``(start, width)`` of the cells
    whose operator may differ from the uniform one (``None`` for a level
    formed on the whole grid).
    """
    ndim = len(mu)
    shape = tuple(mu[0].shape)
    periodic = (True,) * ndim
    out, windows = [], []
    fine_start = [jnp.asarray(s, dtype=jnp.int32) for s in start]
    fine_w = [int(w) for w in window]
    coef_full = None          # the current level on the whole grid (coarse levels)
    shp = shape
    level = 0
    while True:
        flags = _coarsen_flags(shp)
        if not any(flags):
            break
        cshape = tuple(n // 2 if f else n for n, f in zip(shp, flags))
        cs, cw, rs, rw, keep = [], [], [], [], []
        for d in range(ndim):
            if flags[d]:
                c_start = fine_start[d] // 2 - GALERKIN_HALO
                c_w = -(-fine_w[d] // 2) + 2 * GALERKIN_HALO + 1
            else:
                c_start, c_w = fine_start[d], fine_w[d]
            if c_w + 4 >= cshape[d]:
                # the window covers this direction of the level: take all of it
                cs.append(jnp.asarray(0, jnp.int32))
                cw.append(cshape[d])
                rs.append(jnp.asarray(0, jnp.int32))
                rw.append(shp[d])
                keep.append(slice(None))
            elif flags[d]:
                cs.append(c_start)
                cw.append(c_w)
                rs.append(2 * c_start - 4)
                rw.append(2 * c_w + 8)
                keep.append(slice(2, 2 + c_w))
            else:
                cs.append(c_start)
                cw.append(c_w)
                rs.append(c_start)
                rw.append(c_w)
                keep.append(slice(None))
        whole = all(w == n for w, n in zip(cw, cshape))
        if level == 0:
            region_mu = tuple(_take(m, rs, rw, range(ndim)) for m in mu)
            fine = face_stencil(region_mu, h)
        else:
            noff = coef_full.ndim - ndim
            fine = _take(coef_full, rs, rw, range(noff, noff + ndim))
        coarse = galerkin(fine, periodic, flags)
        noff = coarse.ndim - ndim
        coarse = coarse[(slice(None),) * noff + tuple(keep)]
        if whole:
            coef_full = coarse
            windows.append(None)
        else:
            coef_full = _embed_stencil(coarse, uniform[level], cs, cshape)
            windows.append((tuple(cs), tuple(cw)))
        out.append(coef_full)
        fine_start, fine_w = cs, cw
        shp = cshape
        level += 1
    return (out, windows) if with_windows else out


def _uniform_apply(stencil, x, rolls: bool = False):
    """:func:`apply_stencil_stack` with the same coefficients ``stencil`` (offsets) at every cell."""
    n = x.ndim - 1
    radii = [(s - 1) // 2 for s in stencil.shape[:n]]
    reads = _shifted_reads(x, radii, rolls)
    out = None
    for offset in itertools.product(*[range(-r, r + 1) for r in radii]):
        term = stencil[tuple(o + r for o, r in zip(offset, radii))] * reads[offset]
        out = term if out is None else out + term
    return out


def _place(win, start, base):
    """``base`` (a whole level, possibly with a trailing stack axis) with its window set to ``win``.

    A gather of the small window and a select: window cell ``k`` lands at
    index ``(start + k) mod n``.
    """
    nd = len(start)
    gathered, inside = win, None
    for d, s in enumerate(start):
        n = base.shape[d]
        local = (jnp.arange(n, dtype=jnp.int32) - s) % n
        ok = local < win.shape[d]
        gathered = jnp.take(gathered, jnp.where(ok, local, 0), axis=d)
        mask = ok.reshape(tuple(-1 if e == d else 1 for e in range(nd)))
        inside = mask if inside is None else inside & mask
    inside = inside.reshape(inside.shape + (1,) * (base.ndim - nd))
    return jnp.where(inside, gathered, base)


def _window_level(lev, window, stencil, work, ndim, rolls: bool = False):
    """Window accessors of one coarse level (see ``make_vcycle_stack``'s ``windows``)."""
    start, width = window
    shape = tuple(lev["shape"])
    radius = COARSE_RADIUS
    rs = [s - radius for s in start]
    rw = [w + 2 * radius for w in width]
    noff = lev["coef"].ndim - ndim
    region = _take(lev["coef"], rs, rw, range(noff, noff + ndim))
    keep = tuple(slice(radius, radius + w) for w in width) + (slice(None),)
    centre = stencil[tuple((s - 1) // 2 for s in stencil.shape)]
    small = {key: _take(lev[key], start, width, range(ndim)) for key in ("diag", "live")}
    masks = {c: _take(lev[c] * lev["update"], start, width, range(ndim)) for c in ("red", "black")}

    def apply(x):
        y = apply_stencil_stack(region, _take(x, rs, rw, range(ndim)), rolls)[keep]
        return _place(y, start, _uniform_apply(stencil, x, rolls))

    lev["apply"] = apply
    lev["diag_of"] = lambda: _place(small["diag"], start, jnp.full(shape, centre, dtype=work))
    lev["live_of"] = lambda: _place(small["live"], start, jnp.ones(shape, dtype=work))
    for colour, parity in (("red", 0), ("black", 1)):
        lev[colour + "_mask"] = (lambda c, p: lambda: _place(masks[c], start,
                                                              _parity_mask(shape, p, work)))(colour, parity)


def make_vcycle_single(mu, h: float, dtype=jnp.float32, **options):
    """:func:`make_vcycle` for one right-hand side, run in ``dtype`` (default single precision).

    The hierarchy is built in the precision of ``mu`` and cast once
    (:func:`make_vcycle_stack`). Rounding makes the cycle slightly nonlinear,
    so the result carries ``flexible = True``, which
    :func:`fluidcraft.ref.poisson.solve_weighted` reads to take the
    Polak-Ribiere coefficient.
    """
    stacked = make_vcycle_stack(mu, h, dtype=dtype, **options)

    def vcycle(g):
        return stacked(g[..., None])[..., 0]

    vcycle.levels = stacked.levels
    vcycle.shapes = stacked.shapes
    vcycle.dtype = stacked.dtype
    vcycle.flexible = True
    return vcycle
