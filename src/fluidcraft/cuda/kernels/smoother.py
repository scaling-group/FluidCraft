"""Kernel B: red-black Gauss-Seidel smoother for ``D(mu G phi) = g`` with temporal blocking.

Each of ``sweeps`` sweeps is a half-sweep on one colour and then on the other,

    x <- x + (g - A x) / diag   on the cells of the active colour,

with ``A`` from ``fluidcraft.ref.poisson.weighted_operator``, its diagonal, the
dead-cell rule and the colouring of the reference multigrid (red cells have
an even index sum). All 2 * sweeps half-sweeps run in
one kernel on tiles held in shared memory, so the field is read and written
once per call. ``red_first`` is the pre-smoothing order of the V-cycle, its
negation the post-smoothing order.

The map ``(x, g) -> x_new`` is linear for fixed ``mu``, so the forward kernel is
its own tangent kernel. Two primitives, each the transpose of the other:

* ``rbgs``         - forward: operands ``x, g, mu[n]``;
* ``rbgs_adjoint`` - the transposed half-sweeps in reverse order: operands
  ``w, mu[n]``, results ``(xbar, gbar)``.

With ``x = 0`` the adjoint in ``g`` is the forward with the colour order
reversed (forward Gauss-Seidel transposed is backward Gauss-Seidel). Sizes
must be even in every direction. Not differentiable in ``mu``.
"""

from __future__ import annotations

import numpy as np
from jax.interpreters import ad

from . import _primitive

_ATTRS = {"ndim": np.int64, "h": np.float64, "sweeps": np.int64, "red_first": np.bool_,
          "mover": np.int64}

rbgs_p = _primitive.define("fluidcraft_rbgs", "fluidcraft_rbgs_forward", lambda n: 1, _ATTRS)
rbgs_adjoint_p = _primitive.define("fluidcraft_rbgs_adjoint", "fluidcraft_rbgs_adjoint", lambda n: 2, _ATTRS)


def _no_weight_tangents(tangents, name):
    if not all(_primitive.is_zero(t) for t in tangents):
        raise NotImplementedError(f"{name} is not differentiable in the weights mu")


def _rbgs_jvp(primals, tangents, **params):
    _no_weight_tangents(tangents[2:], "rbgs")
    out = rbgs_p.bind(*primals, **params)
    if all(_primitive.is_zero(t) for t in tangents[:2]):
        return out, [_primitive.zero_like(o) for o in out]
    t_out = rbgs_p.bind(*map(_primitive.instantiate, tangents[:2]), *primals[2:], **params)
    return out, t_out


def _rbgs_transpose(cts, *args, **params):
    x, g, mu = args[0], args[1], args[2:]
    if any(ad.is_undefined_primal(m) for m in mu):
        raise NotImplementedError("rbgs is linear only in x and g")
    if all(_primitive.is_zero(c) for c in cts):
        return _primitive.zero_cotangents(args)
    xbar, gbar = rbgs_adjoint_p.bind(_primitive.instantiate(cts[0]), *mu, **params)
    res = [_primitive.unbroadcast(ct, a.aval.shape) if ad.is_undefined_primal(a) else None
           for a, ct in ((x, xbar), (g, gbar))]
    return res + [None] * len(mu)


def _adjoint_jvp(primals, tangents, **params):
    _no_weight_tangents(tangents[1:], "rbgs_adjoint")
    out = rbgs_adjoint_p.bind(*primals, **params)
    if _primitive.is_zero(tangents[0]):
        return out, [_primitive.zero_like(o) for o in out]
    t_out = rbgs_adjoint_p.bind(_primitive.instantiate(tangents[0]), *primals[1:], **params)
    return out, t_out


def _adjoint_transpose(cts, *args, **params):
    w, mu = args[0], args[1:]
    if any(ad.is_undefined_primal(m) for m in mu):
        raise NotImplementedError("rbgs_adjoint is linear only in w")
    if all(_primitive.is_zero(c) for c in cts):
        return _primitive.zero_cotangents(args)
    (wbar,) = rbgs_p.bind(*map(_primitive.instantiate, cts), *mu, **params)
    return [_primitive.unbroadcast(wbar, w.aval.shape) if ad.is_undefined_primal(w) else None] + [None] * len(mu)


ad.primitive_jvps[rbgs_p] = _rbgs_jvp
ad.primitive_transposes[rbgs_p] = _rbgs_transpose
ad.primitive_jvps[rbgs_adjoint_p] = _adjoint_jvp
ad.primitive_transposes[rbgs_adjoint_p] = _adjoint_transpose


# Tuning variants of the pack and pipe movers' tile shapes (cuda/kernels/src/smoother.cu,
# pack_interior): variant 0 is the default of each.
PACK_VARIANTS = {"pack0": 32, "pack1": 33, "pack2": 34, "pipe0": 40, "pipe1": 41, "pipe2": 42}


def _mover(mover: str) -> int:
    if mover in PACK_VARIANTS:
        return PACK_VARIANTS[mover]
    if mover not in ("auto", "pack", "pipe", "tile"):
        raise ValueError(f"the smoother's movers are auto, pack, pipe and tile, got {mover!r}")
    return _primitive.mover_code(mover)


def _params(mu, h, sweeps, red_first, mover="auto"):
    if not 1 <= int(sweeps) <= 4:
        raise ValueError(f"sweeps must be 1 to 4, got {sweeps}")
    return {"ndim": len(mu), "h": float(h), "sweeps": int(sweeps), "red_first": bool(red_first),
            "mover": _mover(mover)}


def smooth(x, g, mu, h: float, sweeps: int = 2, red_first: bool = True, *, mover: str = "auto"):
    """``sweeps`` red-black Gauss-Seidel sweeps of ``D(mu G x) = g`` from ``x`` (single environment).

    ``mover`` picks the data movement: "pack" (each thread keeps its cells in
    registers; shared memory only between threads), "tile" (shared-memory
    tiles) or "auto" (pack where it can run, else tile). They give bitwise
    identical results; "pack0" to "pack2" are tile-shape variants for tuning.
    """
    _primitive.require()
    (out,) = rbgs_p.bind(_primitive.lift(x), _primitive.lift(g), *map(_primitive.lift, mu),
                         **_params(mu, h, sweeps, red_first, mover))
    return out[0]


def smooth_adjoint(w, mu, h: float, sweeps: int = 2, red_first: bool = True, *,
                   mover: str = "auto"):
    """Cotangents ``(xbar, gbar)`` of ``smooth`` for the cotangent ``w`` of its result."""
    _primitive.require()
    xbar, gbar = rbgs_adjoint_p.bind(_primitive.lift(w), *map(_primitive.lift, mu),
                                     **_params(mu, h, sweeps, red_first, mover))
    return xbar[0], gbar[0]


def reference_smooth(x, g, mu, h: float, sweeps: int = 2, red_first: bool = True):
    """The same sweeps written with the public reference operator (the judge).

    ``A`` is :func:`fluidcraft.ref.poisson.weighted_operator`; its diagonal is
    ``-c = -2 n / h^2`` on the pinned dead cells. The fine level of the
    reference V-cycle runs the same updates on ``K = -A`` against ``-g``,
    which gives the same iterates.
    """
    import jax.numpy as jnp

    from ...ref import poisson

    apply = poisson.weighted_operator(mu, h)
    c = 2.0 * len(mu) / (h * h)
    diag = -sum(m + jnp.roll(m, -1, axis=d) for d, m in enumerate(mu)) / (h * h)
    diag = jnp.where(poisson.dead_cells(mu), -c, diag)
    grids = jnp.meshgrid(*[jnp.arange(s) for s in mu[0].shape], indexing="ij")
    red = (sum(grids) % 2 == 0).astype(mu[0].dtype)
    colour = {"red": red, "black": 1.0 - red}
    order = ("red", "black") if red_first else ("black", "red")
    for _ in range(sweeps):
        for name in order:
            x = x + colour[name] * (g - apply(x)) / diag
    return x
