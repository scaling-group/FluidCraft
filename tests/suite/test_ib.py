"""ref/markers/ib.py: the marker IB."""

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from fluidcraft.cases.flows import schaefer_turek_2d  # noqa: E402
from fluidcraft.ref import bdim
from fluidcraft.ref.markers import ib
from fluidcraft.ref.boundary import make_bounded_immersed_step, make_fill, poisson_weights  # noqa: E402
from fluidcraft.ref.grid import Grid  # noqa: E402
from fluidcraft.ref.poisson import dead_cells  # noqa: E402


def _channel(level=-1):
    grid = schaefer_turek_2d.make_grid(level)
    um = 0.3
    dt = min(schaefer_turek_2d.DIFFUSION_SAFETY * grid.h ** 2 / (4.0 * schaefer_turek_2d.NU), schaefer_turek_2d.CFL * grid.h / um)
    return grid, um, dt, schaefer_turek_2d.boundary_conditions(um)


def test_roma_moments():
    r = np.linspace(-0.5, 0.5, 41)
    k = np.arange(-2, 3)
    w = np.asarray(ib.roma(jnp.asarray(r[:, None] - k[None, :])))
    assert np.max(np.abs(w.sum(1) - 1.0)) < 1e-14
    assert np.max(np.abs((w * (r[:, None] - k[None, :])).sum(1))) < 1e-14


def test_transfer_adjoint_and_partition_of_unity():
    """I2-a."""
    g = Grid.bounded((48, 40), 0.05)
    rng = np.random.default_rng(0)
    X = jnp.asarray(rng.uniform([0.6, 0.6], [1.8, 1.4], (37, 2)))
    tr = ib.Transfer(g, X)
    u = tuple(jnp.asarray(rng.standard_normal(g.shape)) for _ in range(2))
    F = jnp.asarray(rng.standard_normal((37, 2)))
    lhs = float(jnp.sum(tr.interp(u) * F))
    rhs = float(sum(jnp.sum(a * b) for a, b in zip(u, tr.spread(F))))
    assert abs(lhs - rhs) <= 1e-14 * max(abs(lhs), abs(rhs))
    one = tuple(jnp.ones(g.shape) for _ in range(2))
    assert np.max(np.abs(np.asarray(tr.interp(one)) - 1.0)) < 1e-14


def test_no_markers_is_the_bounded_step():
    """I2-c: without markers the IB step is the bounded immersed step, bit for bit (two steps, with a BDIM
    cylinder, the 'balance' outflow and the compatible CG)."""
    grid, um, dt, bc = _channel()
    imm = bdim.measure(grid, schaefer_turek_2d.cylinder_sdf, schaefer_turek_2d.at_rest, 1.0)
    fill = make_fill(grid, bc)
    u0 = fill(schaefer_turek_2d.initial_velocity(grid, um, False))
    kw = dict(outflow="balance", compatible=True)
    a = jax.jit(make_bounded_immersed_step(grid, schaefer_turek_2d.NU, dt, bc, **kw))
    b = jax.jit(ib.make_ib_step(grid, schaefer_turek_2d.NU, dt, bc, **kw))
    ua, pa, ub, pb = u0, jnp.zeros(grid.shape), u0, jnp.zeros(grid.shape)
    for _ in range(2):
        ua, pa, _ = a(ua, pa, imm)
        ub, pb, _ = b(ub, pb, imm)
    for x, y in zip(ua, ub):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    assert np.array_equal(np.asarray(pa), np.asarray(pb))


def _ib_cylinder(grid):
    X = ib.circle_markers(schaefer_turek_2d.CENTRE, 0.5 * schaefer_turek_2d.DIAMETER, 2.0 * grid.h)
    z = jnp.zeros(X.shape)
    return ib.MarkerSet(jnp.asarray(X), z, z, jnp.ones(len(X), bool), z)


def test_constraint_holds_after_each_stage():
    """I2-b: a fixed IB cylinder in the channel; E u = 0 after both stages."""
    grid, um, dt, bc = _channel()
    imm = bdim.measure(grid, lambda p: (np.full(p[0].shape, 1.0), (np.ones_like(p[0]), np.zeros_like(p[0]))),
                       schaefer_turek_2d.at_rest, 1.0)       # no BDIM body
    fill = make_fill(grid, bc)
    u = fill(schaefer_turek_2d.initial_velocity(grid, um, False))
    m = _ib_cylinder(grid)
    step = jax.jit(ib.make_ib_step(grid, schaefer_turek_2d.NU, dt, bc, outflow="balance", compatible=True))
    phi = jnp.zeros(grid.shape)
    tr = ib.Transfer(grid, m.X)
    for _ in range(3):
        u, phi, st = step(u, phi, imm, m)
        for key in ("u1", "u2"):
            assert float(jnp.max(jnp.abs(tr.interp(st[key])))) <= 1e-8 * um
        m = ib.MarkerSet(m.X, m.V1, m.V2, m.active, st["F2"])


def test_marker_operator_is_symmetric():
    """I2-d (a unit-sized version): <F1, B F2> = <B F1, F2> with a tight Poisson tolerance."""
    grid, um, dt, bc = _channel()
    imm = bdim.measure(grid, lambda p: (np.full(p[0].shape, 1.0), (np.ones_like(p[0]), np.zeros_like(p[0]))),
                       schaefer_turek_2d.at_rest, 1.0)
    mu = poisson_weights(imm, grid)
    live = jnp.logical_not(dead_cells(mu))
    m = _ib_cylinder(grid)
    tr = ib.Transfer(grid, m.X)
    from fluidcraft.ref import ops
    from fluidcraft.ref.poisson import solve_weighted

    def B(F):
        e = tr.spread(F)
        phi, _, _ = solve_weighted(jnp.where(live, ops.divergence(e, grid.h), 0.0), mu, grid.h, tol=1e-13,
                                   maxiter=2000, compatible=True)
        g = ops.gradient(phi, grid.h)
        return tr.interp(tuple(a - w * b for a, w, b in zip(e, mu, g)))

    rng = np.random.default_rng(2)
    F1 = jnp.asarray(rng.standard_normal(m.X.shape))
    F2 = jnp.asarray(rng.standard_normal(m.X.shape))
    a = float(jnp.sum(F1 * B(F2)))
    b = float(jnp.sum(B(F1) * F2))
    assert abs(a - b) <= 1e-8 * max(abs(a), abs(b))


def test_btilde_preconditioner_gives_the_same_forces():
    """K-IB: with the tabulated B~ preconditioner the marker solve converges to the same forces (fixed IB
    cylinder, one step), in fewer marker iterations."""
    from fluidcraft.ref.markers import lattice_green
    grid, um, dt, bc = _channel()
    imm = bdim.measure(grid, lambda p: (np.full(p[0].shape, 1.0), (np.ones_like(p[0]), np.zeros_like(p[0]))),
                       schaefer_turek_2d.at_rest, 1.0)
    u = make_fill(grid, bc)(schaefer_turek_2d.initial_velocity(grid, um, False))
    m = _ib_cylinder(grid)
    phi = jnp.zeros(grid.shape)
    plain = jax.jit(ib.make_ib_step(grid, schaefer_turek_2d.NU, dt, bc, outflow="balance", compatible=True, count_inner=True))
    pre = jax.jit(ib.make_ib_step(grid, schaefer_turek_2d.NU, dt, bc, outflow="balance", compatible=True, count_inner=True,
                                  marker_precond=lattice_green.make_precond(lattice_green.build_table(grid.h, 6.0))))
    _, _, a = plain(u, phi, imm, m)
    _, _, b = pre(u, phi, imm, m)
    scale = float(jnp.max(jnp.abs(a["F2"])))
    assert float(jnp.max(jnp.abs(a["F2"] - b["F2"]))) <= 1e-7 * scale
    assert int(np.asarray(b["ib_iterations"])[:, 0].sum()) < int(np.asarray(a["ib_iterations"])[:, 0].sum())


def test_block_solver_gives_the_nested_answer():
    """K-IB primary: one FGMRES on (phi, F) with the block preconditioner gives the nested solver's velocity and
    forces (fixed IB cylinder, two steps, both at 1e-10)."""
    from fluidcraft.ref.markers import lattice_green
    grid, um, dt, bc = _channel()
    imm = bdim.measure(grid, lambda p: (np.full(p[0].shape, 1.0), (np.ones_like(p[0]), np.zeros_like(p[0]))),
                       schaefer_turek_2d.at_rest, 1.0)
    u0 = make_fill(grid, bc)(schaefer_turek_2d.initial_velocity(grid, um, False))
    m = _ib_cylinder(grid)
    pre = lattice_green.make_precond(lattice_green.build_table(grid.h, 6.0))
    nested = jax.jit(ib.make_ib_step(grid, schaefer_turek_2d.NU, dt, bc, outflow="balance", compatible=True))
    block = jax.jit(ib.make_ib_step(grid, schaefer_turek_2d.NU, dt, bc, outflow="balance", compatible=True, solver="block",
                                    marker_precond=pre))
    ua = ub = u0
    pa = pb = jnp.zeros(grid.shape)
    for _ in range(2):
        ua, pa, a = nested(ua, pa, imm, m)
        ub, pb, b = block(ub, pb, imm, m)
    scale = max(float(jnp.max(jnp.abs(c))) for c in ua)
    assert max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(ua, ub)) <= 1e-7 * scale
    assert float(jnp.max(jnp.abs(a["F2"] - b["F2"]))) <= 1e-6 * float(jnp.max(jnp.abs(a["F2"])))


