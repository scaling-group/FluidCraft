"""Whole-step differentiability of the reference layer: implicit differentiation of the linear solves.

Every operator of the reference steps is a composition of gathers (``jnp.roll``), selects and
arithmetic, which JAX differentiates as it is. The exceptions are the Krylov solves: a CG loop is a
``while_loop`` whose trip count depends on the data, and JAX can neither transpose it nor should it
differentiate through its iterations. This module gives those solves derivatives by implicit
differentiation, so that a whole step, and a loop of steps, has a JVP and a VJP:

* :func:`solve_weighted_diff`: the weighted Poisson solve of the projection,
  ``A(mu) phi = rhs`` with ``A(mu) phi = D(mu G phi)`` (:func:`fluidcraft.ref.poisson.solve_weighted`),
  with the same signature and the same forward arithmetic (the bits of the step do not change). Its
  tangent is ``phi' = A^+ (rhs' - D(mu' G phi))`` and its cotangent one more solve with the same
  operator, ``lambda = A^+ phi_bar``, ``rhs_bar = lambda``, ``mu_bar_d = (G lambda)_d (G phi)_d``.
  ``A`` is symmetric, so the adjoint solve is the forward solver itself. ``A^+`` is the solve on the
  complement of the constant (one constant per connected region of the live cells): the right-hand
  side and the solution are projected onto it, so a cotangent with a component along the constant
  (an objective that reads the potential itself) still gives a consistent adjoint system, and the
  potential's tangent has zero mean on the live cells.
* :func:`differentiable_solver`: the same for a solver of a fixed operator (the implicit conduction
  of :mod:`fluidcraft.ref.heat`, :func:`fluidcraft.ref.helmholtz.make_solver`): derivatives in the
  right-hand side and the start values of the cells without an unknown; the coefficients are fixed.
* :func:`batched_solver`: ``jax.vmap`` of a solve for the stacked solves of the free-body steps
  (:mod:`fluidcraft.ref.free_body`, :mod:`fluidcraft.ref.hinged`, :mod:`fluidcraft.ref.school3d`).
* :func:`reusable_preconditioner`: the multigrid hierarchy of a fixed geometry, built once outside the
  loop of steps instead of in every solve.
* :func:`rollout`: a loop of steps as ``lax.scan`` with ``jax.checkpoint``, per step or in
  segments, so the reverse pass stores one state per step (or per segment) instead of every
  intermediate of every step.

The tangent and the adjoint solves are ``jax.lax.custom_linear_solve`` with ``symmetric=True``: the
forward-mode tangent and its transpose run the same preconditioned CG, started from zero, to the
relative tolerance ``adjoint_tol`` (default: the forward ``tol``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import ops
from .poisson import dead_cells, make_preconditioner, region_projection, solve_weighted, weighted_operator


def _float0_like(x):
    return np.zeros(np.shape(x), dtype=jax.dtypes.float0)


def live_projection(mu, regions=None):
    """``v -> v`` minus its mean over the live cells (per region with ``regions``), dead cells unchanged.

    The orthogonal projection onto the complement of the null space of ``weighted_operator(mu, h)``.
    """
    if regions is not None and int(regions[1]) > 1:
        return region_projection(regions[0], int(regions[1]))
    live = jnp.logical_not(dead_cells(mu))
    count = ops.fixed_sum(jnp.where(live, 1.0, 0.0))

    def project(v):
        return v - jnp.where(live, ops.fixed_sum(jnp.where(live, v, 0.0)) / count, 0.0)

    return project


def solve_weighted_diff(rhs, mu, h: float, x0=None, tol: float = 1e-10, maxiter: int = 500,
                        precond="mg", periodic=None, flexible: bool | None = None, compatible: bool = False,
                        regions=None, adjoint_tol: float | None = None, adjoint_maxiter: int | None = None,
                        callable_precond: str = "mg"):
    """:func:`fluidcraft.ref.poisson.solve_weighted` with derivatives in ``rhs`` and ``mu``.

    Same arguments and the same forward arithmetic; returns ``(phi, iterations, relative_residual)``.
    The start value ``x0`` carries no derivative (the solution does not depend on it beyond the
    tolerance). The tangent and adjoint solves use ``adjoint_tol`` (default ``tol``) and
    ``adjoint_maxiter`` (default ``maxiter``) and start from zero.

    ``precond`` is a name of :func:`fluidcraft.ref.poisson.make_preconditioner`; the preconditioner is
    then built from ``mu`` inside the solve. A callable made by :func:`reusable_preconditioner` (a
    hierarchy built once for a fixed geometry, outside the loop of steps) is used as it is. Any other
    callable (the steps pass the V-cycle they built from the same ``mu`` inside the step) is replaced by
    ``callable_precond`` (default ``"mg"``, the V-cycle the steps build, the same arithmetic): a function
    built inside a checkpointed step closes over intermediate values of that trace, which must not
    enter the custom derivative rules.
    """
    if callable(precond) and not getattr(precond, "reusable", False):
        precond = callable_precond
    mu = tuple(mu)
    if x0 is None:
        x0 = jnp.zeros_like(rhs)
    a_tol = tol if adjoint_tol is None else adjoint_tol
    a_max = maxiter if adjoint_maxiter is None else adjoint_maxiter
    # A reusable preconditioner enters the derivative rules as data: its closed-over arrays become operands of the
    # solve (its jaxpr evaluated with them as arguments, _as_data), so it may be built in any trace level (a segment of steps inside a scan) without its
    # values leaking into the custom rules. Its operands carry no derivative.
    consts = ()
    rebuild = None
    if callable(precond):
        converted, consts = _as_data(precond, rhs)
        flex = bool(getattr(precond, "flexible", False))

        def rebuild(cs):
            def apply(r):
                return converted(r, cs)

            apply.reusable = True
            apply.flexible = flex
            return apply

    def precond_of(cs):
        return precond if rebuild is None else rebuild(cs)

    def forward(rhs, mu, x0, cs):
        return solve_weighted(rhs, mu, h, x0=x0, tol=tol, maxiter=maxiter, precond=precond_of(cs),
                              periodic=periodic, flexible=flexible, compatible=compatible, regions=regions)

    @jax.custom_jvp
    def solve(rhs, mu, x0, cs):
        return forward(rhs, mu, x0, cs)

    @solve.defjvp
    def solve_jvp(primals, tangents):
        rhs, mu, x0, cs = primals
        rhs_dot, mu_dot = tangents[0], tangents[1]
        phi, iters, rel = forward(rhs, mu, x0, cs)
        grad_phi = ops.gradient(phi, h)
        # A(mu) phi = rhs  =>  A phi' = rhs' - D(mu' G phi); the dead-cell term of A has no mu-derivative
        t = rhs_dot - ops.divergence(tuple(m * g for m, g in zip(mu_dot, grad_phi)), h)
        phi_dot = linear_solve(mu, h, t, tol=a_tol, maxiter=a_max, precond=precond_of(cs), periodic=periodic,
                               flexible=flexible, regions=regions)
        return (phi, iters, rel), (phi_dot, _float0_like(iters), jnp.zeros_like(rel))

    return solve(rhs, mu, x0, tuple(jax.lax.stop_gradient(c) for c in consts))


def _as_data(fn, example):
    """``(apply(r, consts), consts)``: ``fn`` with every array it closes over (any dtype) as an explicit operand, so
    that a function built in one trace level can be called in another (the jaxpr of ``fn`` is evaluated as it is)."""
    closed = jax.make_jaxpr(fn)(example)

    def apply(r, consts):
        return jax.core.eval_jaxpr(closed.jaxpr, list(consts), r)[0]

    return apply, tuple(closed.consts)


def reusable_preconditioner(mu, h: float, precond="mg", periodic=None):
    """The preconditioner of a fixed geometry, built once: pass it as the steps' ``precond`` argument.

    ``make_preconditioner(mu, h, precond, periodic)`` marked as reusable, so that
    :func:`solve_weighted_diff` uses it in the forward, tangent and adjoint solves instead of building
    the hierarchy again in every solve. Build it outside the loop of steps (outside ``rollout``), from
    weights that do not change during the loop: the multigrid setup (Galerkin products and the dense
    inverse of the coarsest level) is then done once, not once per solve.
    """
    approx = make_preconditioner(mu, h, precond, periodic)

    def apply(r):
        return approx(r)

    apply.reusable = True
    apply.flexible = bool(getattr(approx, "flexible", False))
    return apply


def batched_solver(poisson=None):
    """A solver with the signature of :func:`fluidcraft.ref.poisson.solve_weighted_batched` that runs ``poisson``
    (default :func:`solve_weighted_diff`) on every right-hand side of the stack with ``jax.vmap`` (the
    ``"vmap"`` layout). The coupled steps of :mod:`fluidcraft.ref.free_body`, :mod:`fluidcraft.ref.hinged` and
    :mod:`fluidcraft.ref.school3d` take it through their ``poisson`` option."""
    one = solve_weighted_diff if poisson is None else poisson

    def solve(rhs, mu, h: float, x0=None, tol: float = 1e-10, maxiter: int = 500, precond="mg",
              periodic=None, layout=None):
        start = jnp.zeros_like(rhs) if x0 is None else x0
        return jax.vmap(lambda r, x: one(r, mu, h, x0=x, tol=tol, maxiter=maxiter, precond=precond,
                                         periodic=periodic))(rhs, start)

    return solve


def linear_solve(mu, h: float, b, tol: float = 1e-10, maxiter: int = 500, precond="mg", periodic=None,
                 flexible: bool | None = None, regions=None):
    """``A^+ b`` for ``A = weighted_operator(mu, h)``, linear and transposable in ``b`` (``mu`` held fixed).

    ``custom_linear_solve`` with ``symmetric=True``: the transpose (the adjoint solve) is the same
    projected CG. ``b`` and the result are projected onto the complement of the null space
    (:func:`live_projection`), so the solve is consistent for any ``b``, and the CG removes the
    constant at every iteration (``compatible=True``), so the V-cycle cannot feed it back.
    """
    mu = tuple(jax.lax.stop_gradient(m) for m in mu)
    apply = weighted_operator(mu, h)
    project = live_projection(mu, regions)
    approx = make_preconditioner(mu, h, precond, periodic)

    def solve(_, r):
        x, _, _ = solve_weighted(project(r), mu, h, x0=None, tol=tol, maxiter=maxiter, precond=approx,
                                 periodic=periodic, flexible=flexible, compatible=True, regions=regions)
        return project(x)

    return jax.lax.custom_linear_solve(apply, b, solve, symmetric=True)


def differentiable_solver(solver, adjoint_tol_solver=None):
    """Derivatives for ``solver(rhs, x0=None) -> (x, iterations, rel)`` of a fixed SPD operator on live cells.

    ``solver`` is :func:`fluidcraft.ref.helmholtz.make_solver`'s result (it carries ``live`` and
    ``apply``): the cells without an unknown return their start value, the live ones ``A^{-1} rhs``.
    The returned function has the same signature and forward arithmetic; its tangent is
    ``A^{-1} rhs'`` on the live cells and ``x0'`` elsewhere, and its transpose one more solve with
    the same operator. ``adjoint_tol_solver`` (default ``solver``) runs the tangent and adjoint
    solves. The operator's coefficients carry no derivative.
    """
    live = solver.live
    apply = solver.apply
    inner = solver if adjoint_tol_solver is None else adjoint_tol_solver

    def lin(b):
        def solve(_, r):
            x, _, _ = inner(jnp.where(live, r, 0.0))
            return jnp.where(live, x, r)

        return jax.lax.custom_linear_solve(apply, b, solve, symmetric=True)

    @jax.custom_jvp
    def solve(rhs, x0):
        return solver(rhs, x0)

    @solve.defjvp
    def solve_jvp(primals, tangents):
        rhs, x0 = primals
        rhs_dot, x0_dot = tangents
        x, iters, rel = solver(rhs, x0)
        x_dot = jnp.where(live, lin(jnp.where(live, rhs_dot, 0.0)), x0_dot)
        return (x, iters, rel), (x_dot, _float0_like(iters), jnp.zeros_like(rel))

    def call(rhs, x0=None):
        return solve(rhs, jnp.zeros_like(rhs) if x0 is None else x0)

    for name in ("live", "apply", "diag", "levels", "shapes", "precond"):
        if hasattr(solver, name):
            setattr(call, name, getattr(solver, name))
    return call


def rollout(step, carry, nsteps: int, segment: int | None = None, checkpoint: bool = True):
    """``(carry, ys)`` of ``nsteps`` applications of ``step(carry, k) -> (carry, y)``, ``k = 0 .. nsteps - 1``.

    ``lax.scan`` over the steps. With ``checkpoint`` (default) each step is wrapped in
    ``jax.checkpoint``: the reverse pass keeps the carry of every step and recomputes one step's
    intermediates when it needs them (memory ``O(nsteps)`` states, about one extra forward pass).
    With ``segment = K`` (``nsteps`` a multiple of ``K``) the steps are scanned in segments of ``K``
    and each segment is checkpointed as well: the reverse pass keeps the carry of every segment
    and recomputes a segment's carries when it reaches it (memory ``O(nsteps / K + K)`` states,
    about two extra forward passes; ``K ~ sqrt(nsteps)`` is the smallest). Without
    ``checkpoint`` every intermediate of every step is kept. ``ys`` is stacked over the steps.
    """
    ks = jnp.arange(nsteps)
    body = jax.checkpoint(step, prevent_cse=False) if checkpoint else step
    if segment is None or segment >= nsteps:
        return jax.lax.scan(body, carry, ks)
    if nsteps % segment:
        raise ValueError(f"nsteps = {nsteps} is not a multiple of segment = {segment}")

    def run_segment(c, kseg):
        return jax.lax.scan(body, c, kseg)

    outer = jax.checkpoint(run_segment, prevent_cse=False) if checkpoint else run_segment
    carry, ys = jax.lax.scan(outer, carry, ks.reshape(nsteps // segment, segment))
    return carry, jax.tree_util.tree_map(lambda y: y.reshape((nsteps,) + y.shape[2:]), ys)


def controlled_rollout(step, carry, controls, observe=None, segment: int | None = None):
    """``(carry, ys)`` of one ``step(carry, control) -> carry`` per entry of ``controls``.

    ``controls`` is a pytree whose leaves carry the steps on their leading axis (``nsteps``); step ``k`` gets
    the ``k``-th entry of every leaf, held over that step (:mod:`fluidcraft.ref.control`). ``observe(carry)``
    (optional) is read after every step and stacked over the steps in ``ys`` (``None`` without it). The loop and
    its checkpoints are those of :func:`rollout`, so ``jax.grad`` of an objective of ``ys`` or of the final
    carry with respect to ``controls`` is the gradient with respect to the whole control sequence (optimal
    control) through one reverse pass.
    """
    controls = jax.tree_util.tree_map(jnp.asarray, controls)
    leaves = jax.tree_util.tree_leaves(controls)
    if not leaves:
        raise ValueError("controls has no leaves: nothing gives the number of steps")
    if any(a.ndim == 0 for a in leaves) or len({int(a.shape[0]) for a in leaves}) != 1:
        raise ValueError("every leaf of controls needs the same number of steps on its leading axis")
    nsteps = int(leaves[0].shape[0])
    if segment is not None and int(segment) < 1:
        raise ValueError(f"segment must be at least 1, got {segment}")

    def body(c, ctl):
        new = step(c, ctl)
        # a scan carry keeps its types: steps return CG counts as int64 under x64 where the start may hold int32
        new = jax.tree_util.tree_map(_keep_int, new, c)
        return new, (None if observe is None else observe(new))

    # the controls are the scan's input (xs), so the reverse pass stacks one control cotangent per step
    one = jax.checkpoint(body, prevent_cse=False)
    if segment is None or segment >= nsteps:
        return jax.lax.scan(one, carry, controls)
    if nsteps % segment:
        raise ValueError(f"nsteps = {nsteps} is not a multiple of segment = {segment}")

    def run_segment(c, xs):
        return jax.lax.scan(one, c, xs)

    outer = jax.checkpoint(run_segment, prevent_cse=False)
    xs = jax.tree_util.tree_map(lambda a: a.reshape((nsteps // segment, segment) + a.shape[1:]), controls)
    carry, ys = jax.lax.scan(outer, carry, xs)
    return carry, jax.tree_util.tree_map(lambda y: y.reshape((nsteps,) + y.shape[2:]), ys)


def _keep_int(x, old):
    """``x`` with the dtype of ``old`` where both are integers (a CG count); any other leaf as it is."""
    x, old = jnp.asarray(x), jnp.asarray(old)
    if jnp.issubdtype(x.dtype, jnp.integer) and jnp.issubdtype(old.dtype, jnp.integer):
        return x.astype(old.dtype)
    return x
