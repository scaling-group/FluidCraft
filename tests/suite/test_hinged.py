"""The hinged step (fluidcraft.ref.hinged): one 2D body against make_coupled_step with a mount and a stop; two bodies."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.ref.boundary import Side, make_fill
from fluidcraft.ref.free_body import Mount, RigidBody, AngleStop, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.hinged import Hinge, initial_state, make_hinged_step

H = 1.0 / 30.0
NU, DT = 0.02, 0.004


@pytest.fixture(autouse=True)
def _x64():
    jax.config.update("jax_enable_x64", True)


def plate(length=0.5, thick=0.08):
    """A plate hanging from its hinge, turned by the angle (2D; the v3 leaflet's form)."""
    hs, hn = 0.5 * length, 0.5 * thick

    def sdf(points, xc, angle):
        c, s = jnp.cos(angle), jnp.sin(angle)
        dx, dy = points[0] - xc[0], points[1] - xc[1]
        along = dx * s - dy * c - hs
        across = dx * c + dy * s
        qa, qb = jnp.abs(along) - hs, jnp.abs(across) - hn
        oa, ob = jnp.maximum(qa, 0.0), jnp.maximum(qb, 0.0)
        outside = jnp.hypot(oa, ob)
        d = outside + jnp.minimum(jnp.maximum(qa, qb), 0.0)
        safe = jnp.where(outside > 0.0, outside, 1.0)
        na = jnp.where(outside > 0.0, oa / safe, jnp.where(qa > qb, 1.0, 0.0)) * jnp.sign(along)
        nb = jnp.where(outside > 0.0, ob / safe, jnp.where(qa > qb, 0.0, 1.0)) * jnp.sign(across)
        return d, (na * s + nb * c, -na * c + nb * s)

    return sdf


def channel():
    grid = Grid.bounded((60, 30), H, ghost=(2, 1))
    bc = ((Side("inflow", lambda p: (1.0 + 0.0 * p[0], 0.0 * p[0])), Side("outflow", speed=1.0)),
          (Side("wall"), Side("wall")))
    return grid, bc


def test_one_body_is_the_coupled_step_with_mount_and_stop():
    grid, bc = channel()
    hinge = (0.8, 0.85)
    sdf = plate()
    lower = math.radians(-5.0)
    ref = jax.jit(make_coupled_step(grid, NU, DT, RigidBody(sdf, 1.3, (0.0, 0.0, 0.0), oriented=True), None,
                                    mount=Mount((0.0, 0.0), (0.0, 0.0), hinge, (False, False, True)),
                                    stop=AngleStop(lower=lower), bc=bc))
    new = jax.jit(make_hinged_step(grid, NU, DT, [Hinge(lambda p, a: sdf(p, hinge, a), hinge, None, 1.3,
                                                        lower=lower)], bc=bc))
    u0 = make_fill(grid, bc)(tuple(jnp.zeros(grid.shape) for _ in range(2)))
    ext = initial_extra(grid, 3, solved=1, orientation=0.0, stop=True)
    a = (u0, jnp.zeros(grid.shape), tuple(jnp.asarray(v) for v in hinge), jnp.zeros(3), jnp.zeros(3), ext)
    b = initial_state(grid, [0.0], u0)
    for _ in range(8):
        a, b = ref(a), new(b)
        for x, y in zip(a[0], b[0]):
            assert float(jnp.max(jnp.abs(x - y))) <= 1e-12 * float(jnp.max(jnp.abs(x)))
        assert abs(float(a[5]["orientation"] - b[2][0])) <= 1e-13
        assert abs(float(a[3][2] - b[3][0])) <= 1e-12 * max(abs(float(a[3][2])), 1e-12)
        assert np.array_equal(np.asarray(a[5]["cg"]), np.asarray(b[4]["cg"]))
        assert int(a[5]["stop_side"]) == int(b[4]["stop_side"][0])


def test_two_bodies_move_and_respect_their_stops():
    grid, bc = channel()
    sdf = plate(0.4)
    h1, h2 = (0.8, 0.95), (0.8, 0.05)
    lo, hi = math.radians(-60.0), math.radians(60.0)
    step = jax.jit(make_hinged_step(grid, NU, DT, [
        Hinge(lambda p, a: sdf(p, h1, a), h1, None, 1.0, lower=math.radians(-10.0), upper=hi),
        Hinge(lambda p, a: sdf(p, h2, a + math.pi), h2, None, 1.0, lower=lo, upper=math.radians(10.0))], bc=bc))
    st = initial_state(grid, [0.0, 0.0], make_fill(grid, bc)(tuple(jnp.zeros(grid.shape) for _ in range(2))))
    for _ in range(20):
        st = step(st)
    ang, om = np.asarray(st[2]), np.asarray(st[3])
    assert np.all(np.isfinite(ang)) and np.all(np.isfinite(om))
    assert ang[0] >= math.radians(-10.0) - 1e-14 and ang[1] <= math.radians(10.0) + 1e-14
    assert abs(ang[0]) > 1e-6 and abs(ang[1]) > 1e-6
