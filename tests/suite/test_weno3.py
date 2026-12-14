"""The convection option ``weno3`` (QUICK with WENO-Z weights, ``ops.CONVECTION["weno3"]``; criteria in
``cases/weno3``): properties of the face value and of the operator, the arrangement of the device kernel written
in NumPy and compared with the reference on the CPU, the device steps that take or refuse the name, and the 3D
core against the reference on a GPU (skipped without one).
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from fluidcraft.cuda import schemes  # noqa: E402
from fluidcraft.harness.operators import measure as opmeasure
from fluidcraft.ref import ops, stepper  # noqa: E402
from fluidcraft.ref.grid import Grid  # noqa: E402


def test_weno3_is_quick_on_linear_data_and_close_to_quick_on_smooth_data():
    rng = np.random.default_rng(11)
    c = jnp.asarray(rng.standard_normal(512))
    slope = jnp.asarray(rng.standard_normal(512))
    lin = ops._face_weno3(c - slope, c, c + slope, 1e-4)          # equal smoothness: the linear weights, QUICK
    np.testing.assert_allclose(np.asarray(lin), np.asarray(ops._face_quick(c - slope, c, c + slope)), rtol=0, atol=1e-14)
    h = 1e-2                                                       # samples of sin, spacing h: O(h^3) from QUICK
    x = jnp.asarray(rng.uniform(0.0, 6.0, 512))
    up, cc, dn = jnp.sin(x - h), jnp.sin(x), jnp.sin(x + h)
    diff = np.max(np.abs(np.asarray(ops._face_weno3(up, cc, dn, h * h) - ops._face_quick(up, cc, dn))))
    assert diff < 10 * h ** 3, diff


def test_weno3_drops_the_candidate_across_a_jump():
    h = 0.1
    # up | c = dn: QUICK overshoots by 1/8, weno3 stays within 1% of the plateau
    over = float(ops._face_weno3(jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(1.0), h * h))
    assert float(ops._face_quick(0.0, 1.0, 1.0)) == pytest.approx(1.125)
    assert 1.0 <= over < 1.01, over
    # up = c | dn: the flat upwind candidate takes most of the weight (QUICK: 3/8; weno3 with eps = h^2: 0.028)
    flat = float(ops._face_weno3(jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(1.0), h * h))
    assert float(ops._face_quick(0.0, 0.0, 1.0)) == pytest.approx(0.375)
    assert 0.0 <= flat < 0.05, flat


@pytest.mark.parametrize("ndim", [2, 3])
def test_weno3_conserves_momentum_and_differs_from_quick_on_rough_data(ndim):
    grid = Grid.periodic_box(12, ndim)
    rng = np.random.default_rng(3 + ndim)
    u = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(ndim))
    out = ops.CONVECTION["weno3"](u, grid.h)
    for nd in out:
        assert abs(float(jnp.sum(nd))) < 1e-12 * float(jnp.sum(jnp.abs(nd)))
    quick = ops.CONVECTION["quick"](u, grid.h)
    assert max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(out, quick)) > 1e-3


def test_weno3_operator_is_second_order_on_a_smooth_field():
    r = opmeasure.operator_order("weno3", 2, range(4))           # 16 .. 128 cells per 2 pi
    assert 1.9 <= r["orders"]["l2"][-1] <= 2.1, r["orders"]
    assert 1.9 <= r["orders"]["linf"][-1] <= 2.1, r["orders"]


def test_a_wrong_candidate_coefficient_breaks_the_order():
    """The deliberately broken variant of the level-3 walkthrough (docs/harness.md): a sign typo in
    the first candidate, q0 = 1.5 c + 0.5 up, makes the face value inconsistent and the operator order about zero."""
    def broken(up, c, dn, eps):
        q0, q1 = 1.5 * c + 0.5 * up, 0.5 * (c + dn)
        b0, b1 = (c - up) ** 2, (dn - c) ** 2
        tau = jnp.abs(b0 - b1)
        a0, a1 = 0.25 * (1.0 + tau / (b0 + eps)), 0.75 * (1.0 + tau / (b1 + eps))
        return (a0 * q0 + a1 * q1) / (a0 + a1)

    def conv(u, h):
        return ops.make_convection_upwind(lambda up, c, dn: broken(up, c, dn, h * h))(u, h)

    r = opmeasure.operator_order(conv, 2, range(4))
    assert r["orders"]["l2"][-1] < 1.0, r["orders"]


# ---------------------------------------------------------------------------- the device arrangement on the CPU

def _face_weno3_np(up, c, dn, eps):
    q0 = 1.5 * c - 0.5 * up
    q1 = 0.5 * (c + dn)
    b0 = (c - up) * (c - up)
    b1 = (dn - c) * (dn - c)
    tau = np.abs(b0 - b1)
    a0 = 0.25 * (1.0 + tau / (b0 + eps))
    a1 = 0.75 * (1.0 + tau / (b1 + eps))
    return (a0 * q0 + a1 * q1) / (a0 + a1)


def _shift(a, e, s, f=None, t=0):
    out = np.roll(a, -s, axis=e)
    return out if f is None or t == 0 else np.roll(out, -t, axis=f)


def device_rhs_weno3(u, h, nu):
    """``rhs_upwind`` of cuda/step3d flow.cuh with ``face_value(kWeno3, ..., eps = h^2)``, vectorised."""
    eps = h * h
    n = len(u)
    out = []
    for m in range(n):
        c = u[m]
        acc, lap = 0.0, 0.0
        for e in range(n):
            up1, dn1, up2, dn2 = _shift(c, e, 1), _shift(c, e, -1), _shift(c, e, 2), _shift(c, e, -2)
            if e == m:
                a_hi, a_lo = 0.5 * (c + up1), 0.5 * (dn1 + c)
            else:
                q = u[e]
                a_lo = 0.5 * (q + _shift(q, m, -1))
                a_hi = 0.5 * (_shift(q, e, 1) + _shift(q, e, 1, m, -1))
            b_hi = np.where(a_hi >= 0.0, _face_weno3_np(dn1, c, up1, eps), _face_weno3_np(up2, up1, c, eps))
            b_lo = np.where(a_lo >= 0.0, _face_weno3_np(dn2, dn1, c, eps), _face_weno3_np(up1, c, dn1, eps))
            acc = acc + (a_hi * b_hi - a_lo * b_lo) / h
            lap = lap + ((up1 + dn1) - 2.0 * c)
        out.append(nu * (lap / (h * h)) - acc)
    return out


@pytest.mark.parametrize("shape", [(12, 10), (8, 6, 10)])
def test_device_arrangement_equals_the_reference_operator(shape):
    rng = np.random.default_rng(len(shape) * 13)
    u = [rng.standard_normal(shape) for _ in shape]
    h, nu = 0.05, 1.3e-3
    ref = stepper.make_rhs(h, nu, "weno3")(tuple(jnp.asarray(c) for c in u))
    dev = device_rhs_weno3(u, h, nu)
    scale = max(float(np.max(np.abs(np.asarray(r)))) for r in ref)
    for r, d in zip(ref, dev):
        assert float(np.max(np.abs(np.asarray(r) - d))) < 1e-12 * scale


def test_device_steps_take_or_refuse_the_name():
    assert schemes.scheme_code("weno3", schemes.STEP3D_SCHEMES) == 3
    for name, code in schemes.CONVECTION_SCHEMES.items():      # the existing codes are unchanged
        assert schemes.STEP3D_SCHEMES[name] == code
    with pytest.raises(ValueError):
        schemes.scheme_code("weno3")                           # the 2D steps


def test_the_command_line_offers_the_option():
    from fluidcraft.cases.common import convection_scheme as conv

    assert "weno3" in conv.NAMES
    assert ops.convection_name() == "quick"                    # the default is unchanged


# ---------------------------------------------------------------------------- the 3D core on a GPU

def _gpu():
    ok, why = opmeasure.device_available()
    return pytest.mark.skipif(not ok, reason=f"_fluidcraft_step3d: {why}")


@_gpu()
@pytest.mark.parametrize("box", ["channel", "periodic0"])
def test_core3d_rhs_against_reference(box):
    r = opmeasure.device_rhs("weno3", box)
    assert r["rel"] <= 1e-13, r


@_gpu()
@pytest.mark.parametrize("box", ["channel", "periodic0"])
def test_core3d_step_by_step_against_reference(box):
    r = opmeasure.device_lockstep("weno3", box, 6)
    assert r["u_rel_max"] <= 1e-12 and r["phi_rel_max"] <= 1e-12, r
    assert r["iterations_equal"] and r["repeat_bitwise"], r
