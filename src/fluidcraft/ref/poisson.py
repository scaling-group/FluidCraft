"""Poisson solvers for the reference layer.

Bounded directions follow the layout of :mod:`fluidcraft.ref.grid`: the interior
cells are flanked by dead ghost layers and the boundary faces carry zero
weight, which is a homogeneous Neumann condition for the potential.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy.fft as jfft
import numpy as np

from . import ops


def periodic_laplacian_symbol(shape: tuple[int, ...], h: float, dtype):
    """Eigenvalues of ``D G`` on a periodic grid: ``sum_d -(4/h^2) sin^2(pi k_d / n_d)``."""
    lam = jnp.zeros(shape, dtype=dtype)
    for d, n in enumerate(shape):
        k = jnp.arange(n, dtype=dtype)
        s = -(4.0 / (h * h)) * jnp.sin(jnp.pi * k / n) ** 2
        lam = lam + s.reshape(tuple(n if e == d else 1 for e in range(len(shape))))
    return lam


def solve_periodic(rhs, h: float):
    """Solve ``(D G) phi = rhs`` exactly with FFTs; ``phi`` has zero mean.

    The mean of ``rhs`` is discarded. It is zero for any discrete divergence
    on a periodic grid, which is the only right-hand side used here.
    """
    lam = periodic_laplacian_symbol(rhs.shape, h, rhs.dtype)
    rhs_hat = jnp.fft.fftn(rhs)
    zero = lam == 0.0
    phi_hat = jnp.where(zero, 0.0, rhs_hat / jnp.where(zero, 1.0, lam))
    return jnp.real(jnp.fft.ifftn(phi_hat)).astype(rhs.dtype)


def mixed_laplacian_symbol(cells: tuple[int, ...], h: float, periodic, dtype):
    """Eigenvalues of ``D G`` with periodic directions and Neumann (cell-centred) bounded ones.

    A bounded direction of ``n`` cells has the DCT-II eigenvectors
    ``cos(pi k (i + 1/2) / n)`` and eigenvalues ``-(4/h^2) sin^2(pi k / (2 n))``.
    """
    lam = jnp.zeros(cells, dtype=dtype)
    for d, n in enumerate(cells):
        k = jnp.arange(n, dtype=dtype)
        arg = jnp.pi * k / n if periodic[d] else 0.5 * jnp.pi * k / n
        s = -(4.0 / (h * h)) * jnp.sin(arg) ** 2
        lam = lam + s.reshape(tuple(n if e == d else 1 for e in range(len(cells))))
    return lam


def solve_unit(rhs, h: float, periodic=None, ghost=None):
    """Exact solve of ``D G phi = rhs`` for unit weights on the interior of a grid.

    FFT in the periodic directions, DCT-II in the bounded ones (homogeneous
    Neumann at the boundary faces). ``ghost`` gives the ghost cells per side
    (default 1 in bounded directions); ``phi`` is zero there and has zero mean
    over the interior. The constant mode of ``rhs`` is discarded. With every
    direction periodic this is exactly :func:`solve_periodic`.
    """
    ndim = rhs.ndim
    periodic = (True,) * ndim if periodic is None else tuple(bool(p) for p in periodic)
    if all(periodic):
        return solve_periodic(rhs, h)
    if ghost is None:
        ghost = tuple(0 if p else 1 for p in periodic)
    interior = tuple(slice(g, s - g) for g, s in zip(ghost, rhs.shape))
    f = rhs[interior]
    bounded = [d for d in range(ndim) if not periodic[d]]
    cyclic = [d for d in range(ndim) if periodic[d]]
    for d in bounded:
        f = jfft.dct(f, type=2, axis=d, norm="ortho")
    if cyclic:
        f = jnp.fft.fftn(f, axes=cyclic)
    lam = mixed_laplacian_symbol(f.shape, h, periodic, rhs.dtype)
    zero = lam == 0.0
    f = jnp.where(zero, 0.0, f / jnp.where(zero, 1.0, lam))
    if cyclic:
        f = jnp.real(jnp.fft.ifftn(f, axes=cyclic))
    for d in bounded:
        f = jfft.idct(f, type=2, axis=d, norm="ortho")
    return jnp.pad(f.astype(rhs.dtype), [(g, g) for g in ghost])


def dead_cells(mu):
    """Cells whose every face has zero weight; the pressure there is pinned to zero."""
    closed = None
    for d, m in enumerate(mu):
        both = (m == 0.0) & (jnp.roll(m, -1, axis=d) == 0.0)
        closed = both if closed is None else closed & both
    return closed


def live_regions(mu):
    """Connected regions of the live cells: ``(labels, count)``, on the host (numpy; a fixed geometry).

    Two live cells belong to one region when a chain of faces of nonzero weight joins them (the faces across the
    wrap of a periodic direction included). ``labels`` is an int32 array of the grid's shape, 0 on the dead cells
    and ``1 .. count`` on the live ones; the regions are numbered by their first cell in row-major order.

    The weighted operator couples only cells of one region, so it has one constant null vector per region:
    ``D(mu G phi) = rhs`` is solvable only when ``rhs`` sums to zero over every region, and ``phi`` is determined
    up to one constant per region. With ``count == 1`` this is the single
    constant on the live cells that the solvers have always handled.

    Every round takes, per cell, the smallest label among the cell and its neighbours across open faces, and then
    follows the labels (a label is the index of a cell of the same region) until they stop changing, so a straight
    duct takes two rounds and the number of rounds grows with the number of turns of a region, not with its length.
    """
    mu = [np.asarray(m) for m in mu]
    shape = mu[0].shape
    size = int(np.prod(shape))
    kind = np.int32 if size < 2 ** 31 - 1 else np.int64
    opened = [m != 0.0 for m in mu]                       # the face between cell i - e_d and cell i
    live = np.zeros(shape, dtype=bool)
    for d, o in enumerate(opened):
        live |= o | np.roll(o, -1, axis=d)
    index = np.arange(size, dtype=kind).reshape(shape)
    lab = np.where(live, index, kind(size))               # dead cells: the sentinel `size`
    while True:
        new = lab
        for d, o in enumerate(opened):
            new = np.minimum(new, np.where(o, np.roll(lab, 1, axis=d), kind(size)))
            new = np.minimum(new, np.where(np.roll(o, -1, axis=d), np.roll(lab, -1, axis=d), kind(size)))
        flat = np.append(new.ravel(), kind(size))         # the sentinel points at itself
        while True:
            nxt = flat[flat]
            if np.array_equal(nxt, flat):
                break
            flat = nxt
        new = flat[:-1].reshape(shape)
        if np.array_equal(new, lab):
            break
        lab = new
    root = live & (lab == index)                          # the first cell of each region
    number = np.cumsum(root.ravel(), dtype=np.int64).astype(np.int32)
    labels = np.where(live, np.append(number, 0)[lab.ravel()].reshape(shape), 0).astype(np.int32)
    return labels, int(root.sum())


def region_sums(v, labels, count: int):
    """``[sum of v over region k for k = 1 .. count]``: one fixed-order sum per region (gathers and selects only)."""
    return jax.lax.map(lambda k: ops.fixed_sum(jnp.where(labels == k, v, 0.0)), jnp.arange(1, count + 1))


def region_projection(labels, count: int):
    """``v -> v`` minus its mean over each region, on the cells of that region (dead cells unchanged): the
    projection onto the complement of the operator's null space (:func:`live_regions`)."""
    labels = jnp.asarray(labels)
    cells = region_sums(jnp.ones(labels.shape), labels, count)

    def project(v):
        means = jnp.concatenate([jnp.zeros(1, v.dtype), region_sums(v, labels, count) / cells])
        return v - jnp.take(means, labels)

    return project


def weighted_operator(mu, h: float):
    """``phi -> D(mu G phi) - c * dead * phi``, a symmetric negative semi-definite operator.

    ``mu`` holds the weights on the faces of each direction (the BDIM ``mu0``,
    times zero on the boundary faces of bounded directions). Dead cells get
    ``-c phi`` with ``c = 2 n / h^2`` so that the system stays definite there;
    their right-hand side must be zero.
    """
    dead = dead_cells(mu)
    c = 2.0 * len(mu) / (h * h)

    def apply(phi):
        flux = tuple(m * g for m, g in zip(mu, ops.gradient(phi, h)))
        return ops.divergence(flux, h) - c * jnp.where(dead, phi, 0.0)

    return apply


def _dot(a, b):
    return ops.fixed_sum(a * b)


BATCHED_LAYOUT = "stack"


def solve_weighted_batched(rhs, mu, h: float, x0=None, tol: float = 1e-10, maxiter: int = 500,
                           precond="mg", periodic=None, layout=None):
    """``solve_weighted`` for a stack of right-hand sides (leading axis) that share ``mu``.

    One compiled CG loop serves the whole stack, which keeps compilation small
    when a stage needs several solves with the same operator. With the
    multigrid preconditioner the default ``layout`` (``BATCHED_LAYOUT``,
    "stack") moves the stack to the last axis and runs
    :func:`solve_weighted_stack` with :func:`fluidcraft.ref.multigrid.make_vcycle_stack`:
    the coefficient arrays are read once for all right-hand sides instead of
    once per right-hand side, and every column is the arithmetic of
    :func:`solve_weighted` (on the H200, 100 B5 steps at h = 0.01 and 0.005
    gave the bits of the vmap layout). ``"vmap"``
    is ``jax.vmap`` of :func:`solve_weighted`; other preconditioners always
    take that layout.
    """
    layout = BATCHED_LAYOUT if layout is None else layout
    if layout not in ("stack", "vmap"):
        raise ValueError(f"layout must be stack or vmap, got {layout!r}")
    if layout == "stack" and isinstance(precond, str) and precond == "mg":
        from .multigrid import make_vcycle_stack

        pre = make_vcycle_stack(mu, h, periodic=periodic)
        x, k, rel = solve_weighted_stack(jnp.moveaxis(rhs, 0, -1), mu, h,
                                         x0=None if x0 is None else jnp.moveaxis(x0, 0, -1),
                                         tol=tol, maxiter=maxiter, precond=pre, periodic=periodic)
        return jnp.moveaxis(x, -1, 0), k, rel
    if x0 is None:
        x0 = jnp.zeros_like(rhs)
    return jax.vmap(lambda r, x: solve_weighted(r, mu, h, x0=x, tol=tol, maxiter=maxiter,
                                                precond=precond, periodic=periodic))(rhs, x0)


def make_preconditioner(mu, h: float, precond="mg", periodic=None):
    """``r -> approx A^{-1} r`` for ``A = weighted_operator(mu, h)``.

    ``"mg"`` is one Galerkin multigrid V-cycle (:mod:`fluidcraft.ref.multigrid`),
    robust to the BDIM weight contrast; ``"fft"`` is the exact periodic solve
    of ``D G``, exact for ``mu == 1`` but stalling when ``mu`` has tiny values.
    A callable is returned unchanged, so a hierarchy built once for a fixed
    geometry can serve many solves.
    """
    if callable(precond):
        return precond
    if precond == "mg":
        from .multigrid import make_vcycle

        return make_vcycle(mu, h, periodic=periodic)
    if precond == "fft":
        return lambda r: solve_periodic(r, h)
    raise ValueError(f"unknown preconditioner {precond!r}")


def solve_weighted(rhs, mu, h: float, x0=None, tol: float = 1e-10, maxiter: int = 500,
                   precond="mg", periodic=None, flexible: bool | None = None, compatible: bool = False,
                   regions=None):
    """Solve ``D(mu G phi) = rhs`` (``phi = 0`` on dead cells) by preconditioned CG.

    CG runs on the positive operator ``-A``; ``precond`` is as in
    :func:`make_preconditioner` and ``periodic`` lists the periodic directions
    for the multigrid interpolation (default: all). Iterates until the
    residual norm falls below ``tol * |rhs|`` or ``maxiter``.
    ``flexible`` (default: the preconditioner's ``flexible`` attribute, else
    False) takes the Polak-Ribiere coefficient, for a preconditioner that is
    not exactly linear, such as a V-cycle in single precision
    (:func:`fluidcraft.ref.multigrid.make_vcycle_single`).
    ``compatible`` (default False: the arithmetic above, unchanged) projects the
    constant on the live cells out of the residual and of the preconditioned
    residual at every iteration (one sum and one update each). The Neumann
    problem determines ``phi`` only up to that constant; a right-hand side
    with a component along it of 4.7e-15 of its norm made the CG diverge on a
    cold plate geometry where the V-cycle amplifies that direction.
    ``regions`` (default None: one region, the arithmetic above, unchanged): ``(labels, count)`` of
    :func:`live_regions`. With ``compatible`` and more than one region the projection removes the mean over each
    region (:func:`region_projection`): the operator has one constant null vector per region, and the multigrid's
    coarse levels join regions that the fine level separates, so the V-cycle returns a part along the other
    constants that only this projection removes.
    Returns ``(phi, iterations, relative_residual)``.
    """
    apply = weighted_operator(mu, h)
    approx = make_preconditioner(mu, h, precond, periodic)
    if flexible is None:
        flexible = bool(getattr(approx, "flexible", False))

    def neg_a(x):
        return -apply(x)

    if compatible and regions is not None and int(regions[1]) > 1:
        project = region_projection(regions[0], int(regions[1]))

        def prec(r):
            return project(-approx(r))
    elif compatible:
        live = jnp.logical_not(dead_cells(mu))
        count = ops.fixed_sum(jnp.where(live, 1.0, 0.0))

        def project(v):
            return v - jnp.where(live, ops.fixed_sum(jnp.where(live, v, 0.0)) / count, 0.0)

        def prec(r):
            return project(-approx(r))
    else:
        def project(v):
            return v

        def prec(r):
            return -approx(r)

    b = -rhs
    x = jnp.zeros_like(rhs) if x0 is None else x0
    r = project(b - neg_a(x))
    z = prec(r)
    p = z
    rz = _dot(r, z)
    bnorm = jnp.sqrt(_dot(b, b))
    target = tol * jnp.where(bnorm > 0.0, bnorm, 1.0)

    def cond(state):
        k, _, r = state[:3]
        return (k < maxiter) & (jnp.sqrt(_dot(r, r)) > target)

    def body(state):
        k, x, r, p, rz = state
        ap = neg_a(p)
        alpha = rz / _dot(p, ap)
        x = x + alpha * p
        r = project(r - alpha * ap)
        z = prec(r)
        rz_new = _dot(r, z)
        p = z + (rz_new / rz) * p
        return k + 1, x, r, p, rz_new

    def body_flexible(state):
        k, x, r, p, rz, z_old = state
        ap = neg_a(p)
        alpha = rz / _dot(p, ap)
        x = x + alpha * p
        r = project(r - alpha * ap)
        z = prec(r)
        rz_new = _dot(r, z)
        p = z + ((rz_new - _dot(r, z_old)) / rz) * p
        return k + 1, x, r, p, rz_new, z

    if flexible:
        k, x, r = jax.lax.while_loop(cond, body_flexible, (0, x, r, p, rz, z))[:3]
    else:
        k, x, r, _, _ = jax.lax.while_loop(cond, body, (0, x, r, p, rz))
    rel = jnp.sqrt(_dot(r, r)) / jnp.where(bnorm > 0.0, bnorm, 1.0)
    return x, k, rel


def solve_weighted_guarded(rhs, mu, h: float, x0=None, tol: float = 1e-10, maxiter: int = 500, precond="mg",
                           periodic=None, stag_k: int = 20, accept: float = 100.0):
    """:func:`solve_weighted` (non-flexible CG, ``compatible=False``) with the stagnation guard of the device's float64
    cycle (the reference of criterion CG-c). The loop also stops when the smallest
    ``r.r`` of the iterations 1 .. k has not fallen for ``stag_k`` iterations; a solve that stopped without converging
    returns its best iterate when ``|r_best| <= accept * tol * |rhs|``. While every iteration converges or falls this
    is :func:`solve_weighted`'s arithmetic. Returns ``(phi, iterations, relative_residual, info)``, info a dict of
    ``stop`` (0 converged, 1 stagnation, 2 maxiter), ``best_relres``, ``best_iter``, ``accepted``."""
    apply = weighted_operator(mu, h)
    approx = make_preconditioner(mu, h, precond, periodic)

    def neg_a(x):
        return -apply(x)

    b = -rhs
    x = jnp.zeros_like(rhs) if x0 is None else x0
    r = b - neg_a(x)
    z = -approx(r)
    p = z
    rz = _dot(r, z)
    bnorm = jnp.sqrt(_dot(b, b))
    bn = jnp.where(bnorm > 0.0, bnorm, 1.0)
    target = tol * bn
    active0 = (0 < maxiter) & (jnp.sqrt(_dot(r, r)) > target)

    def cond(state):
        return state[-1]

    def body(state):
        k, x, r, p, rz, best_rr, best_k, since, stop, xb, _ = state
        ap = neg_a(p)
        alpha = rz / _dot(p, ap)
        x = x + alpha * p
        r = r - alpha * ap
        rr = _dot(r, r)
        k = k + 1
        conv = jnp.sqrt(rr) <= target
        active = (k < maxiter) & jnp.logical_not(conv)
        better = (best_k == 0) | (rr < best_rr)
        upd = jnp.logical_not(conv) & better
        best_rr = jnp.where(upd, rr, best_rr)
        best_k = jnp.where(upd, k, best_k)
        since = jnp.where(conv, since, jnp.where(better, 0, since + 1))
        stag = jnp.logical_not(conv) & jnp.logical_not(better) & active & (since >= stag_k)
        stop = jnp.where(stag, 1, stop)
        active = active & jnp.logical_not(stag)
        stop = jnp.where(jnp.logical_not(conv) & jnp.logical_not(active) & (stop == 0), 2, stop)
        save = upd & active & (jnp.sqrt(rr) <= accept * target)
        xb = jnp.where(save, x, xb)
        z = -approx(r)
        rz_new = _dot(r, z)
        p = z + (rz_new / rz) * p
        return k, x, r, p, rz_new, best_rr, best_k, since, stop, xb, active

    zero = jnp.zeros((), dtype=jnp.int32)
    state = (zero, x, r, p, rz, jnp.zeros((), dtype=r.dtype), zero, zero, zero, jnp.zeros_like(x), active0)
    k, x, r, _, _, best_rr, best_k, _, stop, xb, _ = jax.lax.while_loop(cond, body, state)
    ok = (stop > 0) & (best_k > 0) & (jnp.sqrt(best_rr) <= accept * target)
    x = jnp.where(ok & (best_k != k), xb, x)
    rr_out = jnp.where(ok, best_rr, _dot(r, r))
    info = {"stop": stop, "best_relres": jnp.sqrt(best_rr) / bn, "best_iter": best_k, "accepted": ok}
    return x, k, jnp.sqrt(rr_out) / bn, info


def weighted_operator_stack(mu, h: float):
    """:func:`weighted_operator` applied to every column of a stacked field ``(*grid, m)``."""
    n = len(mu)
    dead = dead_cells(mu)[..., None]
    c = 2.0 * n / (h * h)

    def apply(phi):
        grads = tuple((phi - jnp.roll(phi, 1, axis=d)) / h for d in range(n))
        flux = tuple(m[..., None] * g for m, g in zip(mu, grads))
        div = sum(jnp.roll(flux[d], -1, axis=d) - flux[d] for d in range(n)) / h
        return div - c * jnp.where(dead, phi, 0.0)

    return apply


def _dots_stack(*pairs, summer=None):
    """Per-column ``fixed_sum(a * b)`` of stacked fields: one row per pair, shape ``(len(pairs), m)``."""
    m = pairs[0][0].shape[-1]
    prods = jnp.stack([(a * b).reshape(-1, m) for a, b in pairs])
    return (ops.fixed_sum if summer is None else summer)(prods, axis=1)


def solve_weighted_stack(rhs, mu, h: float, x0=None, tol: float = 1e-10, maxiter: int = 500,
                         precond=None, periodic=None, flexible: bool = False, summer=None,
                         lean: bool = False):
    """:func:`solve_weighted` for right-hand sides stacked on the last axis, ``rhs`` of shape ``(*grid, m)``.

    The columns share ``mu`` and run in one CG loop until each meets its own
    tolerance; a converged column keeps its iterate, as under ``jax.vmap`` of
    :func:`solve_weighted`, and every column is the same arithmetic as that
    solve (the inner products are the same fixed-order sums). ``precond`` is
    a stacked preconditioner ``g -> approx A^{-1} g`` (default one V-cycle of
    :func:`fluidcraft.ref.multigrid.make_vcycle_stack`). ``flexible`` uses the
    Polak-Ribiere coefficient ``<r_new, z_new - z_old> / <r_old, z_old>``,
    which tolerates a preconditioner that is not exactly linear (one run in
    lower precision). ``summer(x, axis)`` replaces ``ops.fixed_sum`` in the
    inner products (:func:`fluidcraft.ref.grouped_sum.fixed_sum`). ``tol`` may give
    one tolerance per column. ``lean`` takes each inner product as one sum of
    a product (no stacked products) and freezes only the iterate, the count
    and the residual norm of a converged column, which saves passes over the
    vectors; the inner products may then differ in their last bits (the
    product is contracted into the sum differently). Returns ``(phi,
    iterations, relative_residual)`` with one entry per column.
    """
    apply = weighted_operator_stack(mu, h)
    if precond is None:
        from .multigrid import make_vcycle_stack

        precond = make_vcycle_stack(mu, h, periodic=periodic)

    def neg_a(x):
        return -apply(x)

    def prec(r):
        return -precond(r)

    b = -rhs
    x = jnp.zeros_like(rhs) if x0 is None else x0
    r = b - neg_a(x)
    z = prec(r)
    p = z
    def dots(*pairs):
        return _dots_stack(*pairs, summer=summer)

    rz, bb, rr = dots((r, z), (b, b), (r, r))
    bnorm = jnp.sqrt(bb)
    target = tol * jnp.where(bnorm > 0.0, bnorm, 1.0)
    k0 = jnp.zeros(rhs.shape[-1], dtype=jnp.int32)

    def active(k, rr):
        return (k < maxiter) & (jnp.sqrt(rr) > target)

    def cond(state):
        k, rr = state[0], state[5]
        return jnp.any(active(k, rr))

    def body(state):
        k, x, r, p, rz, rr, z_old = state
        on = active(k, rr)
        ap = neg_a(p)
        (pap,) = dots((p, ap))
        alpha = rz / pap
        x_new = x + alpha * p
        r_new = r - alpha * ap
        z = prec(r_new)
        if flexible:
            rz_new, rzo, rr_new = dots((r_new, z), (r_new, z_old), (r_new, r_new))
            beta = (rz_new - rzo) / rz
        else:
            rz_new, rr_new = dots((r_new, z), (r_new, r_new))
            beta = rz_new / rz
        p_new = z + beta * p
        sel = lambda new, old: jnp.where(on, new, old)
        return (k + on.astype(jnp.int32), sel(x_new, x), sel(r_new, r), sel(p_new, p),
                sel(rz_new, rz), sel(rr_new, rr), sel(z, z_old) if flexible else z_old)

    m = rhs.shape[-1]

    def colsum(y):
        return (ops.fixed_sum if summer is None else summer)(y.reshape(-1, m), axis=0)

    def body_lean(state):
        # only the iterate, the count and the residual norm of a converged column are frozen;
        # its other vectors run on (possibly to NaN), and every column is independent of the others
        k, x, r, p, rz, rr, z_old = state
        on = active(k, rr)
        ap = neg_a(p)
        alpha = rz / colsum(p * ap)
        x = jnp.where(on, x + alpha * p, x)
        r = r - alpha * ap
        z = prec(r)
        rz_new = colsum(r * z)
        if flexible:
            beta = (rz_new - colsum(r * z_old)) / rz
        else:
            beta = rz_new / rz
        p = z + beta * p
        return (k + on.astype(jnp.int32), x, r, p, rz_new, jnp.where(on, colsum(r * r), rr),
                z if flexible else z_old)

    state = (k0, x, r, p, rz, rr, z if flexible else jnp.zeros((), rhs.dtype))
    k, x, r, _, _, rr, _ = jax.lax.while_loop(cond, body_lean if lean else body, state)
    rel = jnp.sqrt(rr) / jnp.where(bnorm > 0.0, bnorm, 1.0)
    return x, k, rel

