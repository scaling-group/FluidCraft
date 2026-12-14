"""Weighted operator with a zeroth-order term, ``A x = s x - D(mu G x)``, and its solver (reference layer).

The conduction solves of :mod:`fluidcraft.ref.heat` (an implicit stage, a steady
state) are of this form on the *live* cells: ``mu`` are face weights (the
conductivities between two unknown cells), ``s >= 0`` a cell coefficient (the
heat capacity over the stage step, plus the links to cells with a given
temperature), and the other cells carry no unknown. ``A`` is symmetric
positive definite on the live cells as soon as ``s > 0`` somewhere on each
connected set of them.

The V-cycle is the one of :mod:`fluidcraft.ref.multigrid` with three differences;
every building block is called
from there unchanged:

* every level carries ``s`` as a cell coefficient: ``s`` itself on the finest
  level, its restriction ``R s`` on the coarse ones, beside the Galerkin
  product ``R K P`` of the weighted operator (``shift_coarsening="lumped"``,
  the default; ``"galerkin"`` puts ``s`` through the product instead, which
  makes the cycle diverge next to held cells);
* the live cells are given by the caller (with ``s > 0`` a cell whose face
  weights all vanish is still an unknown);
* the constant is not deflated on the coarsest level: it is not a null
  vector here, and deflating it would return a wrong coarse solution.

The Krylov solver measures the residual in the norm scaled by the diagonal,
``sqrt(sum r^2 / diag)``: rows that differ by orders of magnitude (a cell
tied to a held neighbour by a large conductivity) then count alike.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import multigrid as mg
from . import ops


def _masked_weights(mu, live):
    """``mu`` with zero on every face that touches a cell without an unknown."""
    out = []
    for d, m in enumerate(mu):
        both = live & jnp.roll(live, 1, axis=d)
        out.append(jnp.where(both, m, 0.0))
    return tuple(out)


def operator(mu, shift, live, h: float):
    """``x -> s x - D(mu G x)`` on the live cells and ``x`` elsewhere.

    ``mu`` must vanish on the faces of cells that are not live (see
    :func:`_masked_weights`); the result on those cells is the input, so the
    operator is the identity there and symmetric as a whole.
    """

    def apply(x):
        flux = tuple(m * g for m, g in zip(mu, ops.gradient(x, h)))
        return jnp.where(live, shift * x - ops.divergence(flux, h), x)

    return apply


def diagonal(mu, shift, live, h: float):
    """Diagonal of :func:`operator` (1 on the cells that are not live)."""
    d = sum(m + jnp.roll(m, -1, axis=a) for a, m in enumerate(mu)) / (h * h) + shift
    return jnp.where(live, d, 1.0)


def _colours(shape, dtype):
    grids = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    red = jnp.asarray((sum(grids) % 2 == 0).astype(np.float64), dtype=dtype)
    return red, 1.0 - red


SHIFT_COARSENING = ("galerkin", "lumped")


def make_vcycle(mu, shift, live, h: float, sweeps: int = 2, periodic=None,
                coarsest_pairs: int = 10, dense_max: int = mg.DENSE_MAX, max_levels: int | None = None,
                shift_coarsening: str = "lumped"):
    """Return ``g -> approx A^{-1} g`` (one V-cycle from zero) for ``A = s - D(mu G .)`` on ``live``.

    The structure is :func:`fluidcraft.ref.multigrid.make_vcycle`: Galerkin coarse
    operators, interpolation masked to the live cells, red-black Gauss-Seidel
    in adjoint order before and after the coarse correction, a dense
    generalized inverse on the coarsest level (zero pivots, the cells without
    an unknown, are skipped). ``mu`` must vanish on faces of cells that are
    not live, ``shift`` on those cells. ``max_levels`` stops the coarsening
    early (a diagnosis of the hierarchy; default: as far as the sizes allow).

    ``shift_coarsening`` is how the zeroth-order term reaches the coarse
    levels. ``"lumped"`` (default): the stencil is ``R K P`` and the term
    stays a cell coefficient, ``R s`` (the row sums of ``R s P``), so the
    coarse operators are the ones of the weighted operator plus a diagonal.
    ``"galerkin"``: inside the Galerkin product, ``R (K + s) P``; a cell
    coefficient then becomes a full coarse stencil ``R s P`` whose entries
    between coarse cells of one colour can exceed their diagonal, and the
    colour-wise update of the smoother, which is a Gauss-Seidel sweep only
    for a five-point stencil, is then no contraction. Measured on 64 to 1024
    cells: with held cells the lumped form
    takes 9 to 15 CG iterations at every weight floor, the Galerkin form up to
    502; both give the same solution; for mild links (floor 1e-2) the
    Galerkin form is slightly better up to 512 cells. About one iteration per
    doubling of the grid remains in both, without a body too.
    """
    if shift_coarsening not in SHIFT_COARSENING:
        raise ValueError(f"shift_coarsening must be one of {SHIFT_COARSENING}, got {shift_coarsening!r}")
    lumped = shift_coarsening == "lumped"
    ndim = len(mu)
    periodic = mg._all_periodic(ndim, periodic)
    dtype = mu[0].dtype
    live = jnp.asarray(live)
    shift = jnp.where(live, shift, 0.0).astype(dtype)
    apply0 = operator(mu, shift, live, h)
    diag0 = diagonal(mu, shift, live, h)
    red0, black0 = _colours(mu[0].shape, dtype)
    live0 = live.astype(dtype)
    levels = [{"apply": apply0, "diag": diag0, "live": live0, "update": live0,
               "red": red0, "black": black0, "shape": mu[0].shape}]
    centre = (1,) * ndim
    coef0 = mg.face_stencil(mu, h)
    if not lumped:
        coef0 = coef0.at[centre].add(shift)
    coef, cell = None, shift            # the stencil and, when lumped, the cell coefficient of the current level
    while True:
        shape = levels[-1]["shape"]
        flags = mg._coarsen_flags(shape)
        if not any(flags) or (max_levels is not None and len(levels) >= max_levels):
            break
        coef = mg.galerkin(coef0 if coef is None else coef, periodic, flags)
        levels[-1]["coarsen"] = flags
        cshape = coef.shape[ndim:]
        diag = mg._centre(coef)
        if lumped:
            cell = mg.restrict(levels[-1]["live"] * cell, cshape, periodic, flags)
            diag = diag + cell
            apply = (lambda cf, sc: lambda x: mg.apply_stencil(cf, x) + sc * x)(coef, cell)
        else:
            apply = (lambda cf: lambda x: mg.apply_stencil(cf, x))(coef)
        alive = diag > 0.0
        red, black = _colours(cshape, dtype)
        levels.append({"apply": apply, "coef": coef, "cell": cell, "diag": jnp.where(alive, diag, 1.0),
                       "live": alive.astype(dtype), "update": alive.astype(dtype),
                       "red": red, "black": black, "shape": cshape})

    last = levels[-1]
    size = int(np.prod(last["shape"]))
    if size <= dense_max:
        dense = mg.dense_matrix(coef0 if len(levels) == 1 else last["coef"])
        if lumped:
            dense = dense + jnp.diag((shift if len(levels) == 1 else last["cell"]).ravel())
        last["inverse"] = mg.generalized_inverse(dense)

    def smooth(lev, g, x, order):
        for colour in order:
            x = x + lev[colour] * lev["update"] * (g - lev["apply"](x)) / lev["diag"]
        return x

    def repeat(count, body, x):
        return jax.lax.fori_loop(0, count, lambda _, y: body(y), x)

    def cycle(k, g):
        lev = levels[k]
        if k == len(levels) - 1:
            if "inverse" in lev:
                return mg.dense_solve(lev["inverse"], g)
            x = jnp.zeros_like(g)
            return repeat(coarsest_pairs,
                          lambda y: smooth(lev, g, smooth(lev, g, y, ("red", "black")),
                                           ("black", "red")), x)
        x = repeat(sweeps, lambda y: smooth(lev, g, y, ("red", "black")), jnp.zeros_like(g))
        r = lev["live"] * (g - lev["apply"](x))
        coarse = levels[k + 1]["shape"]
        e = cycle(k + 1, mg.restrict(r, coarse, periodic, lev["coarsen"]))
        x = x + lev["live"] * mg.prolong(e, periodic, lev["coarsen"])
        return repeat(sweeps, lambda y: smooth(lev, g, y, ("black", "red")), x)

    def vcycle(g):
        return cycle(0, jnp.where(live, g, 0.0))

    vcycle.levels = len(levels)
    vcycle.shapes = [lev["shape"] for lev in levels]
    return vcycle


def make_solver(mu, shift, live, h: float, periodic=None, tol: float = 1e-10, maxiter: int = 200,
                precond="mg", sweeps: int = 2, max_levels: int | None = None,
                shift_coarsening: str = "lumped"):
    """``solve(rhs, x0=None) -> (x, iterations, relative_residual)`` for ``A x = rhs`` on the live cells.

    ``A = s - D(mu G .)``; faces of ``mu`` that touch a cell without an
    unknown are dropped here, so the caller may pass the full weights.
    Preconditioned CG with one V-cycle (``precond="mg"``) or the diagonal
    (``"jacobi"``); the residual is measured in the norm scaled by the
    diagonal, relative to that norm of ``rhs``. Cells that are not live keep
    their ``x0`` (zero by default). The hierarchy is built here once.
    """
    live = jnp.asarray(live)
    mu = _masked_weights(tuple(jnp.asarray(m) for m in mu), live)
    shift = jnp.where(live, shift, 0.0)
    diag = diagonal(mu, shift, live, h)
    # a live cell with a zero row has no equation: it is taken out
    live = live & (diag > 0.0)
    mu = _masked_weights(mu, live)
    shift = jnp.where(live, shift, 0.0)
    diag = diagonal(mu, shift, live, h)
    apply = operator(mu, shift, live, h)
    if precond == "mg":
        approx = make_vcycle(mu, shift, live, h, sweeps=sweeps, periodic=periodic, max_levels=max_levels,
                             shift_coarsening=shift_coarsening)
    elif precond == "jacobi":
        def approx(r):
            return jnp.where(live, r / diag, 0.0)
    else:
        raise ValueError(f"unknown preconditioner {precond!r}")

    def norm(r):
        return jnp.sqrt(ops.fixed_sum(jnp.where(live, r * r / diag, 0.0)))

    def dot(a, b):
        return ops.fixed_sum(a * b)

    def solve(rhs, x0=None):
        b = jnp.where(live, rhs, 0.0)
        keep = jnp.zeros_like(b) if x0 is None else x0
        x = jnp.where(live, keep, 0.0)
        r = jnp.where(live, b - apply(x), 0.0)
        z = approx(r)
        p = z
        rz = dot(r, z)
        bnorm = norm(b)
        target = tol * jnp.where(bnorm > 0.0, bnorm, 1.0)

        def cond(state):
            k, _, r = state[:3]
            return (k < maxiter) & (norm(r) > target)

        def body(state):
            k, x, r, p, rz = state
            ap = jnp.where(live, apply(p), 0.0)
            alpha = rz / dot(p, ap)
            x = x + alpha * p
            r = r - alpha * ap
            z = approx(r)
            rz_new = dot(r, z)
            p = z + (rz_new / rz) * p
            return k + 1, x, r, p, rz_new

        k, x, r, _, _ = jax.lax.while_loop(cond, body, (0, x, r, p, rz))
        rel = norm(r) / jnp.where(bnorm > 0.0, bnorm, 1.0)
        return jnp.where(live, x, keep), k, rel

    solve.live = live
    solve.apply = apply
    solve.diag = diag
    solve.levels = getattr(approx, "levels", 0)
    solve.shapes = getattr(approx, "shapes", [])
    solve.precond = approx
    return solve
