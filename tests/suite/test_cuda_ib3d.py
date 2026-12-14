"""IB markers on the 3D core (fluidcraft.cuda.ib3d): criteria K-IB-1 and K-IB-2, and the
device against fluidcraft.ref.markers.ib.Transfer."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cuda import step3d as c3

pytestmark = pytest.mark.skipif(not c3.available() or not hasattr(c3.extension(), "IbMarkers"),
                                reason="the CUDA extension _fluidcraft_step3d with IbMarkers is not available")


@pytest.fixture(autouse=True)
def _x64():
    jax.config.update("jax_enable_x64", True)


def _setup(periodic=(False, False, False), n=(40, 36, 44), m=300, seed=0):
    from fluidcraft.ref.grid import Grid
    g = Grid.bounded(n, 0.05, periodic=periodic, ghost=tuple(0 if p else 2 for p in periodic))
    rng = np.random.default_rng(seed)
    lo = np.full(3, 0.15)                     # away from every edge: the reference does not wrap its stencil
    hi = np.array(g.lengths) - 0.15
    X = rng.uniform(lo, hi, (m, 3))
    return g, X, rng


@pytest.mark.parametrize("periodic", [(False, False, False), (True, False, True)])
def test_against_the_reference_transfer(periodic):
    from fluidcraft.cuda import ib3d
    from fluidcraft.ref.markers import ib
    g, X, rng = _setup(periodic)
    u = tuple(rng.standard_normal(g.shape) for _ in range(3))
    F = rng.standard_normal(X.shape)
    dev = ib3d.Markers3D(g, 512)
    dev.set_positions(X)
    tr = ib.Transfer(g, jnp.asarray(X))
    U_ref = np.asarray(tr.interp(tuple(jnp.asarray(c) for c in u)))
    f_ref = [np.asarray(c) for c in tr.spread(jnp.asarray(F))]
    U = dev.interp(u)
    f = dev.spread(F)
    assert np.max(np.abs(U - U_ref)) <= 1e-13 * np.max(np.abs(U_ref))
    for a, b in zip(f, f_ref):
        assert np.max(np.abs(a - b)) <= 1e-13 * np.max(np.abs(b))


def test_adjoint_k_ib_1():
    """K-IB-1: <E u, F> against <u, E^T F>, relative 1e-13, 64^3 bounded box, 1000 markers."""
    from fluidcraft.cuda import ib3d
    g, X, rng = _setup(n=(64, 64, 64), m=1000, seed=1)
    u = tuple(rng.standard_normal(g.shape) for _ in range(3))
    F = rng.standard_normal(X.shape)
    dev = ib3d.Markers3D(g, 1000)
    dev.set_positions(X)
    lhs = float(np.sum(dev.interp(u) * F))
    rhs = float(sum(np.sum(a * b) for a, b in zip(u, dev.spread(F))))
    assert abs(lhs - rhs) <= 1e-13 * max(abs(lhs), abs(rhs))


def test_bitwise_reproducible_k_ib_2():
    """K-IB-2: two launches, and the markers given in another order, give the same bits (E^T F; E u per marker)."""
    from fluidcraft.cuda import ib3d
    g, X, rng = _setup(m=400, seed=2)
    u = tuple(rng.standard_normal(g.shape) for _ in range(3))
    F = rng.standard_normal(X.shape)
    dev = ib3d.Markers3D(g, 512)
    dev.set_positions(X)
    a = dev.spread(F)
    b = dev.spread(F)
    Ua = dev.interp(u)
    perm = rng.permutation(len(X))
    dev.set_positions(X[perm])
    c = dev.spread(F[perm])
    Uc = dev.interp(u)
    for x, y, z in zip(a, b, c):
        assert np.array_equal(x, y) and np.array_equal(x, z)
    assert np.array_equal(Ua[perm], Uc)


def test_two_dimensional_case_as_one_periodic_plane():
    """A 2D case on the core is n[0] = 1, periodic along axis 0: E and E^T equal the 2D reference on axes 1, 2."""
    from fluidcraft.cuda import ib3d
    from fluidcraft.ref.markers import ib
    from fluidcraft.ref.grid import Grid
    g2 = Grid.bounded((40, 36), 0.05, ghost=(2, 2))
    from types import SimpleNamespace
    g3 = SimpleNamespace(shape=(1, 44, 40), ghost=(0, 2, 2), periodic=(True, False, False), h=0.05, ndim=3)
    rng = np.random.default_rng(3)
    X2 = rng.uniform([0.15, 0.15], [1.85, 1.65], (120, 2))
    X3 = np.concatenate([rng.uniform(0.0, 0.05, (120, 1)), X2], axis=1)
    F2 = rng.standard_normal(X2.shape)
    F3 = np.concatenate([np.zeros((120, 1)), F2], axis=1)
    u2 = tuple(rng.standard_normal(g2.shape) for _ in range(2))
    u3 = (np.zeros(g3.shape), u2[0][None], u2[1][None])
    tr = ib.Transfer(g2, jnp.asarray(X2))
    dev = ib3d.Markers3D(g3, 128)
    dev.set_positions(X3)
    U = dev.interp(u3)
    assert np.max(np.abs(U[:, 1:] - np.asarray(tr.interp(tuple(jnp.asarray(c) for c in u2))))) <= 1e-13
    f = dev.spread(F3)
    ref = tr.spread(jnp.asarray(F2))
    for a, b in zip(f[1:], ref):
        assert np.max(np.abs(a[0] - np.asarray(b))) <= 1e-13 * np.max(np.abs(np.asarray(b)))


def _beam(n_el=24, theta0=0.3):
    from fluidcraft.ref.structures import solid
    L, t = 1.0, 0.02
    EI, rhoA = 0.0015, 1.5
    EA = 12.0 * EI / t ** 2
    GA = (5.0 / 6.0) * EA / 2.6
    rhoI = rhoA * t * t / 12.0
    s = np.linspace(0.0, L, n_el + 1)
    xy = np.stack([4.0 + s * np.cos(theta0), 5.0 + s * np.sin(theta0)], 1)
    th = np.full(n_el + 1, theta0)
    node_dof = np.arange(3 * (n_el + 1)).reshape(-1, 3)
    el = np.stack([np.arange(n_el), np.arange(1, n_el + 1)], 1)
    blk = solid.beam2d(xy, th, el, node_dof, EA, GA, EI, rhoA, rhoI)
    q0 = np.zeros(3 * (n_el + 1))
    q0[0::3], q0[1::3], q0[2::3] = xy[:, 0], xy[:, 1], th
    fixed = np.zeros(q0.size, bool)
    fixed[node_dof[0, :2]] = True
    model = solid.Model(q0, [blk], fixed)
    args = (xy.ravel().tolist(), th.tolist(), el.ravel().astype(int).tolist(), EA, GA, EI, rhoA, rhoI,
            fixed.astype(int).tolist())
    return model, args, node_dof


def test_device_beam_internal_force_and_tangent():
    """K-IB3: the written-out element force and tangent against the reference's automatic differentiation."""
    from fluidcraft.ref.structures import solid
    model, args, nd = _beam()
    dev = c3.extension().IbBeam(*args, 1e-3, 0.5, 1e-12, 30)
    rng = np.random.default_rng(4)
    x = model.q0 + 0.05 * rng.standard_normal(model.q0.size)
    fi, K = dev.internal(x.tolist())
    fr = np.asarray(solid.internal_force(model, jnp.asarray(x)))
    Kr = np.asarray(solid.stiffness(model, jnp.asarray(x)))
    assert np.max(np.abs(np.asarray(fi) - fr)) <= 1e-10 * np.max(np.abs(fr))
    assert np.max(np.abs(np.asarray(K).reshape(Kr.shape) - Kr)) <= 1e-10 * np.max(np.abs(Kr))
