"""Kernel A: the fused advection-diffusion predictor on the GPU.

    f = u + dt (-N(u) + nu L u)

with ``N = fluidcraft.ref.ops.convection_central`` and ``L = fluidcraft.ref.ops.laplacian``:
the first Heun stage of ``fluidcraft.ref.stepper.make_step`` before the projection,
in one kernel. Three primitives:

* ``advect``         - forward kernel;
* ``advect_tangent`` - tangent kernel ``v -> v + dt (-N'(u) v + nu L v)``,
  linear in ``v``; the JVP of ``advect`` binds it;
* ``advect_adjoint`` - adjoint kernel ``w -> w + dt (-N'(u)^T w + nu L w)``,
  the transposed stencil written as a gather; the transpose of
  ``advect_tangent`` binds it, and the other way round.

Operands are ``u[n]`` (then ``v[n]`` or ``w[n]``), each ``(E_k, *grid)``; see
:mod:`fluidcraft.cuda.kernels._primitive`. Second derivatives in ``u`` are not implemented.
"""

from __future__ import annotations

import numpy as np
from jax.interpreters import ad

from ...ref import stepper
from . import _primitive

_ATTRS = {"ndim": np.int64, "h": np.float64, "nu": np.float64, "dt": np.float64,
          "mover": np.int64}

advect_p = _primitive.define("fluidcraft_advect", "fluidcraft_advect_forward", lambda n: n, _ATTRS)
advect_tangent_p = _primitive.define("fluidcraft_advect_tangent", "fluidcraft_advect_tangent",
                               lambda n: n, _ATTRS)
advect_adjoint_p = _primitive.define("fluidcraft_advect_adjoint", "fluidcraft_advect_adjoint",
                               lambda n: n, _ATTRS)


def _advect_jvp(primals, tangents, **params):
    out = advect_p.bind(*primals, **params)
    if all(_primitive.is_zero(t) for t in tangents):
        return out, [_primitive.zero_like(o) for o in out]
    t_out = advect_tangent_p.bind(*primals, *map(_primitive.instantiate, tangents), **params)
    return out, t_out


def _linear_jvp(prim):
    def rule(primals, tangents, *, ndim, **params):
        n = ndim
        if not all(_primitive.is_zero(t) for t in tangents[:n]):
            raise NotImplementedError(f"second derivatives of {prim.name} in u")
        out = prim.bind(*primals, ndim=n, **params)
        if all(_primitive.is_zero(t) for t in tangents[n:]):
            return out, [_primitive.zero_like(o) for o in out]
        t_out = prim.bind(*primals[:n], *map(_primitive.instantiate, tangents[n:]), ndim=n, **params)
        return out, t_out
    return rule


def _linear_transpose(other):
    """Transpose of a primitive linear in its last n operands, given u: bind ``other``."""
    def rule(cts, *args, ndim, **params):
        n = ndim
        u, lin = args[:n], args[n:]
        if any(ad.is_undefined_primal(x) for x in u):
            raise NotImplementedError("the tangent and adjoint kernels are linear only in v and w")
        if all(_primitive.is_zero(c) for c in cts):
            return _primitive.zero_cotangents(args)
        res = other.bind(*u, *map(_primitive.instantiate, cts), ndim=n, **params)
        return [None] * n + [_primitive.unbroadcast(ct, x.aval.shape) if ad.is_undefined_primal(x)
                             else None for x, ct in zip(lin, res)]
    return rule


ad.primitive_jvps[advect_p] = _advect_jvp
ad.primitive_jvps[advect_tangent_p] = _linear_jvp(advect_tangent_p)
ad.primitive_jvps[advect_adjoint_p] = _linear_jvp(advect_adjoint_p)
ad.primitive_transposes[advect_tangent_p] = _linear_transpose(advect_adjoint_p)
ad.primitive_transposes[advect_adjoint_p] = _linear_transpose(advect_tangent_p)


def _params(u, h, nu, dt, mover):
    return {"ndim": len(u), "h": float(h), "nu": float(nu), "dt": float(dt),
            "mover": _primitive.mover_code(mover)}


def predictor(u, h: float, nu: float, dt: float, *, mover: str = "auto"):
    """``u + dt (-N(u) + nu L u)`` by the CUDA kernel; ``u`` is a tuple of single-environment arrays.

    ``mover`` picks the data movement: "scalar", "pack", "rows" (R cells along
    index 0 per thread; "rows2", "rows4", "rows8" fix R), "pipe" (rows with the
    next slab's rows prefetched by cp.async; "pipe_r2", "pipe_r4", "pipe_r8") or
    "auto" (rows where it can run, else pack, else scalar). All give bitwise
    identical results.
    """
    _primitive.require()
    out = advect_p.bind(*map(_primitive.lift, u), **_params(u, h, nu, dt, mover))
    return tuple(o[0] for o in out)


def predictor_tangent(u, v, h: float, nu: float, dt: float, *, mover: str = "auto"):
    """The tangent kernel: ``v + dt (-N'(u) v + nu L v)``."""
    _primitive.require()
    out = advect_tangent_p.bind(*map(_primitive.lift, u), *map(_primitive.lift, v),
                                **_params(u, h, nu, dt, mover))
    return tuple(o[0] for o in out)


def predictor_adjoint(u, w, h: float, nu: float, dt: float, *, mover: str = "auto"):
    """The adjoint kernel: ``w + dt (-N'(u)^T w + nu L w)``."""
    _primitive.require()
    out = advect_adjoint_p.bind(*map(_primitive.lift, u), *map(_primitive.lift, w),
                                **_params(u, h, nu, dt, mover))
    return tuple(o[0] for o in out)


def reference_predictor(u, h: float, nu: float, dt: float):
    """The same operator composed from the reference layer (the judge of the kernel)."""
    r = stepper.make_rhs(h, nu, "central")(u)
    return tuple(ud + dt * rd for ud, rd in zip(u, r))
