"""Oriented rigid bodies, the hinge, and the checks VB1 and VC1 (checks.rotating_bodies_2d)."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import cylinder_added_mass_2d
from fluidcraft.cases.bodies import cylinder_shear_2d
from tests.checks import rotating_bodies_2d
from fluidcraft.ref.free_body import Mount, RigidBody, Walls, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid

gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="thousands of 2D steps: run in the GPU jobs")


# --------------------------------------------------------------------------- the added inertia

@pytest.mark.parametrize("aspect", [1.0, 2.0, 4.0, 10.0, 1e6])
def test_added_inertia_closed_form_against_the_surface_integral(aspect):
    b = 1.0 / aspect
    closed, numeric = rotating_bodies_2d.added_inertia(b), rotating_bodies_2d.added_inertia_by_quadrature(b)
    assert abs(numeric - closed) <= 1e-6 * max(closed, 1e-12)
    if aspect == 1.0:
        assert closed == 0.0                                  # a circle carries no fluid when it turns
    if aspect == 1e6:
        assert abs(closed - math.pi / 8.0) < 1e-11            # the flat plate of half length 1


# --------------------------------------------------------------------------- the signed distances

def test_plate_distance_follows_the_orientation():
    xc = (jnp.asarray(1.6), jnp.asarray(1.6))
    for angle in (0.0, 0.3, 2.0, -1.1):
        c, s = math.cos(angle), math.sin(angle)
        along = jnp.asarray([-0.1, 0.0, 0.3, 0.6, 0.7])       # tip, hinge, middle, end of the midline, far tip
        pts = (1.6 + along * c, 1.6 + along * s)
        d, _ = rotating_bodies_2d.plate_sdf(pts, xc, angle)
        np.testing.assert_allclose(np.asarray(d), [0.0, -0.1, -0.1, -0.1, 0.0], atol=1e-12)
        side = (1.6 + 0.3 * c - 0.25 * s, 1.6 + 0.3 * s + 0.25 * c)       # 0.25 off the midline
        d, normal = rotating_bodies_2d.plate_sdf(tuple(jnp.asarray([v]) for v in side), xc, angle)
        assert abs(float(d[0]) - 0.15) < 1e-12
        np.testing.assert_allclose([float(normal[0][0]), float(normal[1][0])], [-s, c], atol=1e-12)


def test_ellipse_distance_is_first_order_at_the_surface():
    sdf = rotating_bodies_2d.make_ellipse_sdf(0.25)
    xc = (jnp.asarray(0.0), jnp.asarray(0.0))
    angle = 0.37
    t = np.linspace(0.0, 2.0 * np.pi, 41)[:-1]
    bx, by = np.cos(t), 0.25 * np.sin(t)                       # surface points in the body frame
    nx, ny = bx / 1.0, by / 0.25 ** 2
    norm = np.hypot(nx, ny)
    nx, ny = nx / norm, ny / norm
    c, s = math.cos(angle), math.sin(angle)
    for eps in (0.0, 1e-3, -1e-3):
        px, py = bx + eps * nx, by + eps * ny
        pts = (jnp.asarray(c * px - s * py), jnp.asarray(s * px + c * py))
        d, normal = sdf(pts, xc, angle)
        np.testing.assert_allclose(np.asarray(d), eps, atol=4e-5)          # the error is second order in eps
        if eps == 0.0:
            np.testing.assert_allclose(np.asarray(normal[0]), c * nx - s * ny, atol=1e-12)
            np.testing.assert_allclose(np.asarray(normal[1]), s * nx + c * ny, atol=1e-12)


# --------------------------------------------------------------------------- the orientation in the step

def _same(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(jax.tree_util.tree_leaves(a),
                                                                            jax.tree_util.tree_leaves(b)))


def test_a_circle_with_an_orientation_gives_the_bits_of_one_without():
    """B14's cylinder inside its outer wall: the oriented path differs only in the entry it carries."""
    n, dt = 64, 2e-3
    grid = Grid((n, n), cylinder_added_mass_2d.BOX / n)
    walls = Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity)
    plain = RigidBody(cylinder_added_mass_2d.body_sdf, 2.0, (cylinder_added_mass_2d.FORCE, 0.0, 0.3))
    turned = RigidBody(lambda points, xc, angle: cylinder_added_mass_2d.body_sdf(points, xc), 2.0, (cylinder_added_mass_2d.FORCE, 0.0, 0.3), oriented=True)
    zeros = jnp.zeros(grid.shape)
    base = ((zeros, zeros), zeros, (jnp.asarray(cylinder_added_mass_2d.CENTRE[0]), jnp.asarray(cylinder_added_mass_2d.CENTRE[1])), jnp.zeros(3), jnp.zeros(3))
    step_a = jax.jit(make_coupled_step(grid, cylinder_added_mass_2d.NU, dt, plain, walls))
    step_b = jax.jit(make_coupled_step(grid, cylinder_added_mass_2d.NU, dt, turned, walls))
    a, b = base, base + (initial_extra(grid, 3, orientation=0.4),)
    for _ in range(3):
        a, b = step_a(a), step_b(b)
    assert _same(a[:5], b[:5])
    q = np.asarray(a[3])
    assert q[2] != 0.0
    # the angle is advanced by the trapezoidal rule with the angular velocity
    assert float(b[5]["orientation"]) != 0.4 and abs(float(b[5]["orientation"]) - 0.4) < 3 * dt * abs(q[2]) + 1e-15


def test_orientation_with_mount_and_boundaries_gives_the_bits_of_v1():
    setup = cylinder_shear_2d.configure(1.0, 4, lh=2.0, omega0=0.0)
    grid, dt = setup["grid"], setup["dt"]
    bc = cylinder_shear_2d.boundary_conditions(setup["wall_speed"])
    mount = Mount((0.0, 0.0), (0.0, 0.0), setup["centre"], (False, False, True))
    turned = RigidBody(lambda points, xc, angle: cylinder_shear_2d.cylinder_sdf(points, xc), 1.0, (0.0, 0.0, 0.0), oriented=True)
    step = make_coupled_step(grid, setup["nu"], dt, turned, None, tol=setup["tol"], mount=mount, bc=bc)
    init, runner, _ = cylinder_shear_2d.build(setup, 4)
    a, _, _ = runner(cylinder_shear_2d.with_extra(init, grid, 0, dt), 4)
    b, _, _ = cylinder_shear_2d.make_runner(step, 4)(tuple(init) + (initial_extra(grid, 3, solved=1, orientation=0.0),), 4)
    assert _same(a[:5], b[:5])
    # trapezoidal rule: the angle is dt times the sum of the mean angular velocities of the steps
    assert float(b[5]["orientation"]) < 0.0


def test_an_oriented_body_needs_the_implicit_coupling():
    grid = Grid((32, 32), cylinder_added_mass_2d.BOX / 32)
    body = RigidBody(lambda points, xc, angle: cylinder_added_mass_2d.body_sdf(points, xc), 2.0, (1.0, 0.0, 0.0), oriented=True)
    with pytest.raises(ValueError):
        make_coupled_step(grid, cylinder_added_mass_2d.NU, 1e-3, body, Walls(cylinder_added_mass_2d.wall_sdf, cylinder_added_mass_2d.wall_velocity), mode="explicit")


# --------------------------------------------------------------------------- the checks

def test_quick_runs_stay_finite():
    for run in (rotating_bodies_2d.vb1, rotating_bodies_2d.vc1, rotating_bodies_2d.vd1):
        rep = run(quick=True)
        assert rep["passed"], rep["checks"]


def test_the_hinged_plate_keeps_its_place_in_rigid_rotation():
    """A tenth of a turn on a coarse grid: the plate's angle and the centroid of its cells follow Omega t."""
    row = rotating_bodies_2d.b1_run(64, 1.0, turns=0.1)
    assert row["finite"]
    assert abs(row["angle_error"]) < 1e-3 and abs(row["centroid_angle_error"]) < 0.02
    assert abs(row["centroid_radius"] - 0.3) < 0.02


def test_a_plate_of_a_fixed_number_of_cells_follows_the_rotation():
    """VD1's plate, 4 and 3 cells thick, for a tenth of a turn on a coarse grid; the default plate is VB1's."""
    for cells in (4.0, 3.0):
        row = rotating_bodies_2d.b1_run(64, 1.0, turns=0.1, plate_cells=cells, case="VD1")
        assert row["finite"] and abs(row["plate_cells"] - cells) < 1e-12
        assert abs(row["angle_error"]) < 1e-3 and abs(row["centroid_angle_error"]) < 0.05
    pts = (jnp.asarray([0.3, 0.3]), jnp.asarray([0.02, 0.2]))
    xc = (jnp.asarray(0.0), jnp.asarray(0.0))
    d_default, _ = rotating_bodies_2d.plate_sdf(pts, xc, 0.0)
    d_made, _ = rotating_bodies_2d.make_plate_sdf(rotating_bodies_2d.PLATE_R)(pts, xc, 0.0)
    assert bool(jnp.all(d_default == d_made))
    d_thin, _ = rotating_bodies_2d.make_plate_sdf(0.05)(pts, xc, 0.0)
    assert bool(jnp.all(jnp.abs(d_thin - d_default - 0.05) < 1e-15))
