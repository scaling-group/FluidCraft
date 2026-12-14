"""Shared machinery for the kernel primitives: the environment axis.

Every primitive operand is an array of shape ``(E_k, *grid)``. ``E_k`` is
either the batch size ``E`` of the call or 1, and an operand with ``E_k = 1``
is broadcast to every environment by the kernel (stride 0), without a copy.
Every result has shape ``(E, *grid)``.

The public functions take single-environment arrays of shape ``grid`` and add
the leading axis of length 1. Under ``jax.vmap`` the batching rule folds the
mapped axis into this environment axis, so one kernel launch serves the whole
batch, and an operand that is not mapped (for example geometry shared by all
environments) stays a single array.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax._src import dispatch
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from ...ref import ops
from . import _ext


def check_operands(avals, ndim: int):
    """Return ``(E, grid, dtype)`` of a call, checking ranks, grids, dtypes and ``E_k``."""
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 or 3, got {ndim}")
    grid = tuple(avals[0].shape[1:])
    dtype = avals[0].dtype
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"fluidcraft kernels take float32 or float64, got {dtype}")
    envs = 1
    for a in avals:
        if a.ndim != ndim + 1 or tuple(a.shape[1:]) != grid:
            raise ValueError(f"operand of shape {a.shape} does not match the grid {grid}")
        if a.dtype != dtype:
            raise TypeError(f"mixed dtypes {a.dtype} and {dtype}")
        if a.shape[0] != 1:
            if envs not in (1, a.shape[0]):
                raise ValueError(f"environment counts must be 1 or E, got {a.shape[0]} and {envs}")
            envs = a.shape[0]
    return envs, grid, dtype


def define(name: str, target: str, n_out, attrs):
    """A primitive with ``n_out(ndim)`` results that lowers to the FFI ``target``.

    ``attrs`` maps each parameter name to the numpy type it is passed to the
    kernel as (the parameters are hashable Python scalars in the jaxpr).
    """
    p = Primitive(name)
    p.multiple_results = True
    p.def_impl(partial(dispatch.apply_primitive, p))

    def abstract(*avals, ndim, **params):
        envs, grid, dtype = check_operands(avals, ndim)
        return [ShapedArray((envs,) + grid, dtype) for _ in range(n_out(ndim))]

    p.def_abstract_eval(abstract)

    def lowering(ctx, *operands, **params):
        kw = {k: attrs[k](v) for k, v in params.items()}
        return jax.ffi.ffi_lowering(target)(ctx, *operands, **kw)

    mlir.register_lowering(p, lowering, platform="cuda")
    batching.primitive_batchers[p] = partial(_batch, p)
    return p


def _batch(p, args, dims, **params):
    """Fold the mapped axis into the environment axis: one launch for the whole batch."""
    size = next(x.shape[d] for x, d in zip(args, dims) if d is not None)
    moved = [x if d is None else jnp.moveaxis(x, d, 0) for x, d in zip(args, dims)]
    envs = max(x.shape[0] if d is None else x.shape[1] for x, d in zip(moved, dims))
    folded = []
    for x, d in zip(moved, dims):
        if d is None:
            if x.shape[0] == 1:
                folded.append(x)  # broadcast by the kernel
                continue
            x = jnp.broadcast_to(x[None], (size,) + x.shape)
        elif x.shape[1] != envs:
            x = jnp.broadcast_to(x, (size, envs) + x.shape[2:])
        folded.append(x.reshape((size * envs,) + x.shape[2:]))
    out = p.bind(*folded, **params)
    return [o.reshape((size, envs) + o.shape[1:]) for o in out], [0] * len(out)


def is_zero(t) -> bool:
    return type(t) is ad.Zero


def instantiate(t):
    return ad.instantiate_zeros(t)


def zero_like(x):
    return ad.Zero(jax.typeof(x).to_tangent_aval())


def unbroadcast(ct, shape):
    """Cotangent of an operand that the kernel broadcast over the environments.

    The environments are summed in a fixed pairwise order (``ops.fixed_sum``),
    so the result does not depend on how XLA tiles the reduction; a plain ``jnp.sum`` changed its last bits
    between compilations.
    """
    if ct.shape[0] != shape[0]:
        ct = ops.fixed_sum(ct, axis=0)[None]
    return ct


def zero_cotangents(args):
    return [ad.Zero(x.aval.to_ct_aval()) if ad.is_undefined_primal(x) else None for x in args]


def lift(x):
    """A single-environment array as a primitive operand of shape ``(1, *grid)``."""
    return jnp.asarray(x)[None]


# Data movement schemes (cuda/kernels/include/fluidcraft/kernels/launch.h). Each kernel implements
# a subset: kernel C scalar and pack; kernel A scalar, pack, rows (rows2,
# rows4, rows8 fix the rows per thread, for tuning) and pipe (rows with the next
# slab prefetched; pipe_r2, pipe_r4, pipe_r8); kernel B tile, pack and
# pipe (pack with asynchronous prefetch). "auto" picks the fastest one that can
# run on the given arrays.
MOVERS = {"auto": 0, "scalar": 1, "pack": 2, "rows": 3, "tile": 4, "pipe": 5,
          "rows2": 18, "rows4": 20, "rows8": 24, "pipe_r2": 52, "pipe_r4": 54, "pipe_r8": 58}


def mover_code(mover: str) -> int:
    """Kernel attribute of a data movement scheme; every scheme gives the same bits."""
    try:
        return MOVERS[mover]
    except KeyError:
        raise ValueError(f"mover must be one of {sorted(MOVERS)}, got {mover!r}") from None


def require() -> None:
    _ext.register_targets()
