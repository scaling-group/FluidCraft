"""Kernel C: BDIM mixing on the GPU, ``fluidcraft.ref.bdim.mix`` with a CUDA kernel.

    u* = mu0 f + (1 - mu0) b + mu1 n . grad(f - b)

Two primitives, each the transpose of the other:

* ``bdim_mix`` runs the forward kernel. The map is linear in ``(f, b)``, so it
  is also the tangent kernel: the JVP in ``f`` and ``b`` binds ``bdim_mix`` on
  the tangents. Tangents of the weights ``mu0`` and ``mu1 n`` are pointwise
  products with ``g = f - b`` and its central differences and are written with
  ``jax.numpy``.
* ``bdim_mix_adjoint`` runs the adjoint kernel, the transposed stencil written
  as a gather: given the cotangent ``w`` of ``u*`` it returns the cotangents of
  ``f`` and ``b``.

Operands, in order: ``f[n]``, ``b[n]``, ``mu0[n]``, ``mu1n[n][n]`` (row-major),
each of shape ``(E_k, *grid)``; see :mod:`fluidcraft.cuda.kernels._primitive`.
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp
from jax.interpreters import ad

from . import _primitive

_ATTRS = {"ndim": np.int64, "h": np.float64, "mover": np.int64}

mix_p = _primitive.define("fluidcraft_bdim_mix", "fluidcraft_bdim_mix_forward", lambda n: n, _ATTRS)
mix_adjoint_p = _primitive.define("fluidcraft_bdim_mix_adjoint", "fluidcraft_bdim_mix_adjoint",
                            lambda n: 2 * n, _ATTRS)


def _split(args, n):
    return list(args[:n]), list(args[n:2 * n]), list(args[2 * n:3 * n]), list(args[3 * n:])


def _diff(g, e, h):
    """Central difference of ``g`` (shape ``(E, *grid)``) along spatial axis ``e``."""
    return (jnp.roll(g, -1, axis=e + 1) - jnp.roll(g, 1, axis=e + 1)) / (2.0 * h)


def _diff_transpose(q, e, h):
    """Transpose of ``_diff``: ``(q[i - e] - q[i + e]) / (2h)``."""
    return (jnp.roll(q, 1, axis=e + 1) - jnp.roll(q, -1, axis=e + 1)) / (2.0 * h)


def _mix_jvp(primals, tangents, **params):
    n, h = params["ndim"], params["h"]
    out = mix_p.bind(*primals, **params)
    f, b, mu0, mu1n = _split(primals, n)
    tf, tb, tm0, tm1 = _split(tangents, n)
    t_out = None
    if not all(_primitive.is_zero(t) for t in tf + tb):
        t_out = mix_p.bind(*map(_primitive.instantiate, tf + tb), *mu0, *mu1n, **params)
    if not all(_primitive.is_zero(t) for t in tm0 + tm1):
        geo = []
        for d in range(n):
            g = f[d] - b[d]
            acc = jnp.zeros(out[d].shape, out[d].dtype)
            if not _primitive.is_zero(tm0[d]):
                acc = acc + tm0[d] * g
            for e in range(n):
                if not _primitive.is_zero(tm1[d * n + e]):
                    acc = acc + tm1[d * n + e] * _diff(g, e, h)
            geo.append(acc)
        t_out = geo if t_out is None else [x + y for x, y in zip(t_out, geo)]
    if t_out is None:
        t_out = [_primitive.zero_like(o) for o in out]
    return out, t_out


def _mix_transpose(cts, *args, **params):
    n = params["ndim"]
    f, b, mu0, mu1n = _split(args, n)
    if any(ad.is_undefined_primal(x) for x in mu0 + mu1n):
        raise NotImplementedError("bdim_mix is linear only in f and b")
    if all(_primitive.is_zero(c) for c in cts):
        return _primitive.zero_cotangents(args)
    adj = mix_adjoint_p.bind(*map(_primitive.instantiate, cts), *mu0, *mu1n, **params)
    res = [_primitive.unbroadcast(ct, x.aval.shape) if ad.is_undefined_primal(x) else None
           for x, ct in zip(f + b, adj)]
    return res + [None] * (n + n * n)


def _adjoint_jvp(primals, tangents, **params):
    n, h = params["ndim"], params["h"]
    out = mix_adjoint_p.bind(*primals, **params)
    w, mu0, mu1n = list(primals[:n]), list(primals[n:2 * n]), list(primals[2 * n:])
    tw, tm0, tm1 = list(tangents[:n]), list(tangents[n:2 * n]), list(tangents[2 * n:])
    t_out = None
    if not all(_primitive.is_zero(t) for t in tw):
        t_out = mix_adjoint_p.bind(*map(_primitive.instantiate, tw), *mu0, *mu1n, **params)
    if not all(_primitive.is_zero(t) for t in tm0 + tm1):
        geo_f, geo_b = [], []
        for d in range(n):
            acc = jnp.zeros(out[d].shape, out[d].dtype)
            if not _primitive.is_zero(tm0[d]):
                acc = acc + tm0[d] * w[d]
            ct_g = jnp.zeros(out[d].shape, out[d].dtype)
            for e in range(n):
                if not _primitive.is_zero(tm1[d * n + e]):
                    ct_g = ct_g + _diff_transpose(tm1[d * n + e] * w[d], e, h)
            geo_f.append(acc + ct_g)
            geo_b.append(-acc - ct_g)
        geo = geo_f + geo_b
        t_out = geo if t_out is None else [x + y for x, y in zip(t_out, geo)]
    if t_out is None:
        t_out = [_primitive.zero_like(o) for o in out]
    return out, t_out


def _adjoint_transpose(cts, *args, **params):
    n = params["ndim"]
    w, mu0, mu1n = list(args[:n]), list(args[n:2 * n]), list(args[2 * n:])
    if any(ad.is_undefined_primal(x) for x in mu0 + mu1n):
        raise NotImplementedError("bdim_mix_adjoint is linear only in w")
    if all(_primitive.is_zero(c) for c in cts):
        return _primitive.zero_cotangents(args)
    fwd = mix_p.bind(*map(_primitive.instantiate, cts), *mu0, *mu1n, **params)
    res = [_primitive.unbroadcast(ct, x.aval.shape) if ad.is_undefined_primal(x) else None
           for x, ct in zip(w, fwd)]
    return res + [None] * (n + n * n)


ad.primitive_jvps[mix_p] = _mix_jvp
ad.primitive_transposes[mix_p] = _mix_transpose
ad.primitive_jvps[mix_adjoint_p] = _adjoint_jvp
ad.primitive_transposes[mix_adjoint_p] = _adjoint_transpose


def _operands(f, body, mu0, mu1n):
    n = len(f)
    flat = [*f, *body, *mu0, *(mu1n[d][e] for d in range(n) for e in range(n))]
    return [_primitive.lift(x) for x in flat]


def mix(f, imm, h: float, *, mover: str = "auto"):
    """``fluidcraft.ref.bdim.mix(f, imm, h)`` computed by the CUDA kernel.

    ``f`` is a tuple of ``n`` single-environment arrays; batch with ``jax.vmap``.
    Differentiable in ``f``, ``imm.body``, ``imm.mu0`` and ``imm.mu1n``.
    ``mover`` picks the data movement ("auto", "scalar" or "pack"); all give
    bitwise identical results.
    """
    _primitive.require()
    params = {"ndim": len(f), "h": float(h), "mover": _primitive.mover_code(mover)}
    out = mix_p.bind(*_operands(f, imm.body, imm.mu0, imm.mu1n), **params)
    return tuple(o[0] for o in out)


def mix_adjoint(w, imm, h: float, *, mover: str = "auto"):
    """Cotangents ``(ct_f, ct_b)`` of ``mix`` for the cotangent ``w`` of its result."""
    _primitive.require()
    n = len(w)
    ops = [_primitive.lift(x) for x in (*w, *imm.mu0,
                                 *(imm.mu1n[d][e] for d in range(n) for e in range(n)))]
    out = mix_adjoint_p.bind(*ops, ndim=n, h=float(h), mover=_primitive.mover_code(mover))
    return tuple(o[0] for o in out[:n]), tuple(o[0] for o in out[n:])
