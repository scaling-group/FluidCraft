"""Rigid-body Schur complement coupling, and its deforming-body path."""

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.bodies import cylinder_added_mass_2d
from fluidcraft.ref import swimmer2d
from fluidcraft.ref.free_body import DeformingBody, make_coupled_step, rigid_modes
from fluidcraft.ref.grid import Grid


def test_rigid_modes_2d():
    x = jnp.asarray([[1.0, 2.0]])
    y = jnp.asarray([[3.0, 5.0]])
    faces = [(x, y), (x, y)]
    tx, ty, rot = rigid_modes(faces, (jnp.asarray(1.0), jnp.asarray(1.0)))
    assert float(tx[0].sum()) == 2.0 and float(tx[1].sum()) == 0.0
    assert float(ty[1].sum()) == 2.0 and float(ty[0].sum()) == 0.0
    np.testing.assert_allclose(np.asarray(rot[0]), -(np.asarray(y) - 1.0))
    np.testing.assert_allclose(np.asarray(rot[1]), np.asarray(x) - 1.0)


def test_rigid_modes_3d_rotation_is_a_cross_r():
    pts = tuple(jnp.asarray([[0.3]]) * (k + 1) for k in range(3))
    faces = [pts, pts, pts]
    modes = rigid_modes(faces, tuple(jnp.asarray(0.0) for _ in range(3)))
    r = np.array([0.3, 0.6, 0.9])
    for a in range(3):
        expected = np.cross(np.eye(3)[a], r)
        got = np.array([float(c[0, 0]) for c in modes[3 + a]])
        np.testing.assert_allclose(got, expected, atol=1e-15)


def test_added_mass_on_a_coarse_grid():
    for s in (0.1, 1.0):
        qs = cylinder_added_mass_2d.simulate(48, s, 0.01, 2)
        a = qs[0, 0] / 0.01
        assert abs(a - cylinder_added_mass_2d.expected_acceleration(s)) < 0.1 * cylinder_added_mass_2d.expected_acceleration(s)


def test_history_free_band_keeps_the_added_mass_after_the_first_step():
    """BDIM re-mixes the band every step and the added mass drifts; the rebuilt band does not."""
    s, dt = 0.1, 0.01
    exact = cylinder_added_mass_2d.expected_acceleration(s)
    qs = cylinder_added_mass_2d.simulate(48, s, dt, 5, scheme="hf")[:, 0]
    accel = np.diff(np.concatenate([[0.0], qs])) / dt
    assert np.all(np.abs(accel / exact - 1.0) < 0.1), accel / exact - 1.0
    assert abs(accel[4] - accel[1]) < 0.02 * exact, accel / exact - 1.0   # no drift


def test_explicit_coupling_diverges_where_schur_does_not():
    explicit = cylinder_added_mass_2d.simulate(32, 0.5, 0.01, 30, mode="explicit")[:, 0]
    schur = cylinder_added_mass_2d.simulate(32, 0.5, 0.01, 30, mode="schur")[:, 0]
    assert (not np.all(np.isfinite(explicit))) or np.max(np.abs(explicit)) > 1e3
    assert np.all(np.isfinite(schur)) and np.max(np.abs(schur)) < 10.0


def test_rigid_modes_take_the_nearest_periodic_image():
    x = jnp.asarray([[0.1, 3.9]])
    y = jnp.asarray([[2.0, 2.0]])
    faces = [(x, y), (x, y)]
    plain = rigid_modes(faces, (jnp.asarray(3.8), jnp.asarray(2.0)))
    wrapped = rigid_modes(faces, (jnp.asarray(3.8), jnp.asarray(2.0)), (4.0, None))
    np.testing.assert_allclose(np.asarray(plain[2][1]), [[-3.7, 0.1]])
    np.testing.assert_allclose(np.asarray(wrapped[2][1]), [[0.3, 0.1]])


def _swimmer_run(angle, sigma=True, n=48, length=3.0, dt=0.01, steps=6, nu=1e-3, weak_link=0.0):
    """A self-propelled swimmer with the given tangent angle, from rest in a periodic box."""
    grid = Grid((n, n), length / n)
    s = np.linspace(0.0, 1.0, 81)
    w = 0.08 * np.sqrt(np.abs(np.sin(np.pi * s)))
    w[0] = w[-1] = 0.0
    sw = swimmer2d.Swimmer2D(s, w, swimmer2d.angle_midline(angle))
    dbody = DeformingBody(swimmer2d.make_measure(grid, sw, grid.h), 1.0, (0.0, 0.0, 0.0), sigma=sigma,
                          weak_link=weak_link)
    step = make_coupled_step(grid, nu, dt, dbody, None, diagnostics=True)
    zeros = jnp.zeros(grid.shape)
    state = ((zeros, zeros), zeros, (jnp.asarray(0.5 * length), jnp.asarray(0.5 * length)),
             jnp.zeros(3), jnp.zeros(3), jnp.asarray(0.0), jnp.asarray(0.0))
    final, info = jax.jit(lambda st: jax.lax.scan(lambda c, _: step(c), st, None, length=steps))(state)
    return grid, final, info


def test_rigid_rotation_in_the_body_frame_does_not_propel():
    """A deformation that is a rigid motion is removed entirely: no flow, and the frame counter-rotates."""
    omega, dt, steps = 0.5, 0.01, 6
    _, final, info = _swimmer_run(lambda s, t: 1.2 * s + omega * t, dt=dt, steps=steps)
    u, _, xc, q, _, alpha, t = final
    assert max(float(jnp.max(jnp.abs(c))) for c in u) < 1e-12
    assert float(jnp.max(jnp.abs(q))) < 1e-12
    np.testing.assert_allclose(np.asarray(info["correction"][:, :, 2]), omega, atol=1e-12)
    assert abs(float(alpha) + omega * steps * dt) < 1e-12
    assert abs(float(xc[0]) - 1.5) < 1e-12 and abs(float(xc[1]) - 1.5) < 1e-12


def test_swimmer_conserves_the_total_momentum():
    """Neutrally buoyant and force free: the field's total momentum stays zero, with or without sigma."""
    for sigma in (True, False):
        _, final, info = _swimmer_run(lambda s, t: 0.9 * s * jnp.sin(2.0 * jnp.pi * (s - t)),
                                      sigma=sigma)
        assert np.all(np.isfinite(np.asarray(info["frame_velocity"])))
        assert float(np.max(np.abs(np.asarray(info["momentum"])))) < 1e-12
        assert int(np.max(np.asarray(info["cg_iterations"]))) < 100
        assert float(np.max(np.abs(np.asarray(final[3])))) > 1e-4   # the body moves


def test_pin_weak_cells_pins_pockets_and_keeps_linked_cells():
    """A two-cell pocket reached only through 1e-9 faces is pinned; a cell behind a 1e-2 face is kept."""
    from fluidcraft.ref.free_body import _pin_weak_cells
    from fluidcraft.ref.poisson import dead_cells

    n = 8
    mu = [np.ones((n, n)), np.ones((n, n))]
    # a dead block, rows/cols 2..5, carved out of the fluid: all faces touching it are zero
    for d in range(2):
        for i in range(2, 6):
            for j in range(2, 6):
                mu[d][i, j] = 0.0
                if d == 0:
                    mu[d][i + 1, j] = 0.0
                else:
                    mu[d][i, j + 1] = 0.0
    # pocket: block cells (2, 3) and (3, 3) joined by a strong face, linked to the fluid cell
    # (1, 3) by a 1e-9 face only
    mu[0][3, 3] = 0.5
    mu[0][2, 3] = 1e-9
    # block cell (5, 5) linked to the fluid cell (6, 5) through a 1e-2 face
    mu[0][6, 5] = 1e-2
    before = np.asarray(dead_cells(tuple(jnp.asarray(m) for m in mu)))
    assert not before[2, 3] and not before[3, 3] and not before[5, 5]
    fluid_c = np.ones((n, n))
    fluid_c[2:6, 2:6] = 0.0                                      # centres on the body side
    out = _pin_weak_cells(tuple(jnp.asarray(m) for m in mu), jnp.asarray(fluid_c), 1e-6, 6)
    dead = np.asarray(dead_cells(out))
    assert dead[2, 3] and dead[3, 3]
    assert not dead[5, 5]
    assert float(out[0][6, 5]) == 1e-2
    assert float(out[0][2, 3]) == 0.0 and float(out[0][3, 3]) == 0.0
    # nothing changes away from the pocket
    np.testing.assert_array_equal(np.asarray(out[0])[:, :3], mu[0][:, :3])
    np.testing.assert_array_equal(np.asarray(out[1]), mu[1])


def test_weak_link_leaves_no_weak_live_cell():
    """With weak_link every live cell has a face of weight >= the link, and momentum is still conserved."""
    floor = 1e-6
    _, _, info = _swimmer_run(lambda s, t: 0.9 * s * jnp.sin(2.0 * jnp.pi * (s - t)), sigma=False,
                              weak_link=floor)
    assert float(np.min(np.asarray(info["weakest_cell"]))) >= floor
    assert float(np.max(np.asarray(info["weak_rhs"]))) == 0.0
    assert float(np.max(np.abs(np.asarray(info["momentum"])))) < 1e-12
