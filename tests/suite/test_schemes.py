"""The arrangement of the upwind-biased convection in the device kernels, checked on the CPU.

``cuda/step3d/include/fluidcraft/step3d/flow.cuh`` (``rhs_upwind``) and ``cuda/step2d/src/point.cuh`` (``momentum_rhs_upwind``)
do not follow ``ops.make_convection_upwind`` flux array by flux array: for each direction ``e`` they take the
four neighbours of the face along ``e``, the two advecting averages, and one face value per flux point. This
file writes that arrangement in NumPy, index for index, and compares it with the reference operators on random
periodic fields, so that a wrong index or sign shows without a GPU. The device tests (``tests/test_cuda_step3dm.py``,
``k4.run_schemes``) then compare the kernels themselves with the reference step.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fluidcraft.ref import ops, stepper  # noqa: E402


def _median3(a, b, c):
    return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))


def _face_value(scheme, up, c, dn):
    q = 0.125 * ((6.0 * c + 3.0 * dn) - up)
    if scheme == "quick":
        return q
    return _median3(q, c, _median3(10.0 * c - 9.0 * up, c, dn))


def _shift(a, e, s, f=None, t=0):
    """``a`` at the cell ``i + s e_e + t e_f`` (periodic), as the kernels' ``shifted``."""
    out = np.roll(a, -s, axis=e)
    return out if f is None or t == 0 else np.roll(out, -t, axis=f)


def device_rhs(u, h, nu, scheme):
    """``rhs_upwind`` of the kernels for every component, vectorised over the grid."""
    n = len(u)
    out = []
    for m in range(n):
        p = u[m]
        c = p
        acc, lap = 0.0, 0.0
        for e in range(n):
            up1, dn1, up2, dn2 = _shift(p, e, 1), _shift(p, e, -1), _shift(p, e, 2), _shift(p, e, -2)
            if e == m:
                a_hi = 0.5 * (c + up1)
                a_lo = 0.5 * (dn1 + c)
            else:
                q = u[e]
                a_lo = 0.5 * (q + _shift(q, m, -1))
                a_hi = 0.5 * (_shift(q, e, 1) + _shift(q, e, 1, m, -1))
            b_hi = np.where(a_hi >= 0.0, _face_value(scheme, dn1, c, up1), _face_value(scheme, up2, up1, c))
            b_lo = np.where(a_lo >= 0.0, _face_value(scheme, dn2, dn1, c), _face_value(scheme, up1, c, dn1))
            acc = acc + (a_hi * b_hi - a_lo * b_lo) / h
            lap = lap + ((up1 + dn1) - 2.0 * c)
        out.append(nu * (lap / (h * h)) - acc)
    return out


@pytest.mark.parametrize("scheme", ["quick", "quick_limited"])
@pytest.mark.parametrize("shape", [(12, 10), (8, 6, 10)])
def test_device_arrangement_equals_the_reference_operator(scheme, shape):
    rng = np.random.default_rng(len(shape) * 7 + len(scheme))
    u = [rng.standard_normal(shape) for _ in shape]            # both signs of every advecting velocity
    h, nu = 0.05, 1.3e-3
    ref = stepper.make_rhs(h, nu, ops.CONVECTION[scheme])(tuple(jnp.asarray(c) for c in u))
    dev = device_rhs(u, h, nu, scheme)
    scale = max(float(np.max(np.abs(np.asarray(r)))) for r in ref)
    for r, d in zip(ref, dev):
        assert float(np.max(np.abs(np.asarray(r) - d))) < 1e-12 * scale


def test_quick_differs_from_central_and_is_conservative():
    rng = np.random.default_rng(3)
    u = [rng.standard_normal((16, 12)) for _ in range(2)]
    quick = device_rhs(u, 0.1, 0.0, "quick")
    central = stepper.make_rhs(0.1, 0.0, "central")(tuple(jnp.asarray(c) for c in u))
    assert float(np.max(np.abs(quick[0] - np.asarray(central[0])))) > 1e-3
    for comp in quick:                                         # the flux differences telescope on a periodic grid
        assert abs(float(np.sum(comp))) < 1e-9
