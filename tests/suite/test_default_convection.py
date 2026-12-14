"""The default convection scheme and how a scheme is named.

The default is QUICK, defined once (``fluidcraft.ref.ops.DEFAULT_CONVECTION``) and resolved when a step
is built; ``central`` is a named option and gives the earlier path bit for bit; a grid with bounded
directions keeps the central scheme near its bounded sides (``fluidcraft.ref.boundary.edge_convection``);
the benches resolve through ``fluidcraft.cases.common.convection_scheme``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import cylinder_re100_2d
from fluidcraft.cases.common import convection_scheme as conv
from fluidcraft.ref import boundary, nested, ops, stepper
from fluidcraft.ref.grid import Grid

jax.config.update("jax_enable_x64", True)


def _field(grid: Grid, seed: int = 0):
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(grid.ndim))


def _edge(grid: Grid, component: int):
    """The band of one component, written out: per bounded direction the stored positions whose distance from
    either side is below EDGE_CELLS spacings (faces for the component along that direction, cell centres for
    the others), and everything outside the domain."""
    edge = np.zeros(grid.shape, dtype=bool)
    for d in range(grid.ndim):
        if grid.periodic[d]:
            continue
        i = np.arange(grid.shape[d]).reshape(tuple(-1 if e == d else 1 for e in range(grid.ndim)))
        g, m, k = grid.ghost[d], grid.cells[d], boundary.EDGE_CELLS
        low = [g + j for j in range(k)]                                       # g, g + 1, g + 2
        high = [g + m - j for j in range(k)] if component == d else [g + m - 1 - j for j in range(k)]
        assert len(low) == len(high) == k
        edge |= np.isin(i, low + high) | (i < g) | (i > max(high))
    return edge


def _deep_ghost(grid: Grid, depth: int = 1):
    """Cells more than ``depth`` layers outside the interior of a bounded direction."""
    out = np.zeros(grid.shape, dtype=bool)
    for d in range(grid.ndim):
        if grid.periodic[d]:
            continue
        i = np.arange(grid.shape[d]).reshape(tuple(-1 if e == d else 1 for e in range(grid.ndim)))
        g, m = grid.ghost[d], grid.cells[d]
        out |= (i < g - depth) | (i >= g + m + depth)
    return out


# --------------------------------------------------------------------------- the one definition

def test_the_default_is_quick_and_a_name_or_an_operator_resolves():
    assert ops.DEFAULT_CONVECTION == "quick"
    assert ops.convection_name() == "quick" and ops.convection_name("central") == "central"
    assert ops.convection() is ops.CONVECTION["quick"]
    assert ops.convection("quick") is ops.CONVECTION["quick"]
    assert ops.convection("central") is ops.convection_central
    mine = lambda u, h: u                                                   # noqa: E731
    assert ops.convection(mine) is mine
    with pytest.raises(ValueError):
        ops.convection("third_order")


def test_the_override_holds_for_a_block_and_is_undone():
    with ops.default_convection("central"):
        assert ops.convection_name() == "central"
        assert ops.convection() is ops.convection_central
        inside = stepper.make_rhs(0.1, 0.01)
    assert ops.convection_name() == "quick"
    with pytest.raises(RuntimeError):
        with ops.default_convection("central"):
            raise RuntimeError("leave the block")
    assert ops.convection_name() == "quick"
    with pytest.raises(ValueError):
        with ops.default_convection("third_order"):
            pass
    # a step built inside the block keeps its scheme afterwards
    grid = Grid(shape=(16, 12), h=0.1)
    u = _field(grid)
    named = stepper.make_rhs(0.1, 0.01, "central")(u)
    for a, b in zip(inside(u), named):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("shape", [(16, 12), (8, 10, 12)])
def test_the_right_hand_side_without_a_name_is_quick_and_central_is_the_earlier_expression(shape):
    grid = Grid(shape=shape, h=0.1)
    u, nu = _field(grid, 3), 0.02
    default = stepper.make_rhs(grid.h, nu)(u)
    quick = stepper.make_rhs(grid.h, nu, "quick")(u)
    central = stepper.make_rhs(grid.h, nu, "central")(u)
    earlier = tuple(-n + nu * ops.laplacian(c, grid.h) for n, c in zip(ops.convection_central(u, grid.h), u))
    for d, q, c, e in zip(default, quick, central, earlier):
        np.testing.assert_array_equal(np.asarray(d), np.asarray(q))
        np.testing.assert_array_equal(np.asarray(c), np.asarray(e))
        assert np.max(np.abs(np.asarray(d) - np.asarray(c))) > 1e-3


# --------------------------------------------------------------------------- grids with bounded directions

def test_central_is_the_function_itself_and_unknown_names_fail():
    grid = Grid.bounded((24, 16), 0.1)
    assert boundary.convection_for(grid, "central") is ops.convection_central
    assert conv.select("central", grid) is ops.convection_central
    assert conv.options("central", grid) == {"convection": ops.convection_central}
    with pytest.raises(ValueError):
        conv.select("third_order", grid)
    with pytest.raises(ValueError):
        boundary.convection_for(grid, "third_order")


def test_periodic_grid_takes_the_wide_scheme_everywhere():
    grid = Grid(shape=(16, 16), h=0.1)
    assert conv.select("quick", grid) is ops.CONVECTION["quick"]
    assert boundary.convection_for(grid) is ops.CONVECTION["quick"]
    assert Grid.bounded((16, 16), 0.1, periodic=(True, True)).periodic == (True, True)
    assert boundary.convection_for(Grid.bounded((16, 16), 0.1, periodic=(True, True))) is ops.CONVECTION["quick"]


@pytest.mark.parametrize("cells, ghost, periodic", [
    ((24, 16), (4, 8), None), ((12, 10, 14), (2, 3, 1), None),                       # every direction bounded
    ((24, 16), (4, 0), (False, True)), ((24, 16), (0, 2), (True, False)),            # a channel either way
    ((12, 10, 14), (2, 0, 1), (False, True, False)), ((12, 10, 14), (0, 0, 3), (True, True, False))])
def test_bounded_directions_keep_central_near_their_sides(cells, ghost, periodic):
    grid = Grid.bounded(cells, 0.1, periodic=periodic, ghost=ghost)
    u = _field(grid)
    operator = boundary.convection_for(grid, "quick")
    got = operator(u, grid.h)
    central = ops.convection_central(u, grid.h)
    quick = ops.CONVECTION["quick"](u, grid.h)
    edges = [_edge(grid, k) for k in range(grid.ndim)]
    for edge, g, c, q in zip(edges, got, central, quick):
        assert edge.any() and not edge.all()
        np.testing.assert_array_equal(np.asarray(g)[edge], np.asarray(c)[edge])
        np.testing.assert_array_equal(np.asarray(g)[~edge], np.asarray(q)[~edge])
    # the default on this grid is the same operator as the named one
    for g, d in zip(got, boundary.convection_for(grid)(u, grid.h)):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(d))
    # the wide stencil of a kept value never reads a ghost layer beyond the first
    poisoned = tuple(jnp.asarray(np.where(_deep_ghost(grid), 1e30, np.asarray(c))) for c in u)
    again = operator(poisoned, grid.h)
    inner = ~_deep_ghost(grid, depth=0)
    for edge, g, a in zip(edges, got, again):
        np.testing.assert_array_equal(np.asarray(g)[inner & ~edge], np.asarray(a)[inner & ~edge])
    # ... and the central scheme in the band reads the first ghost layer at most
    for edge, g, a in zip(edges, got, again):
        np.testing.assert_array_equal(np.asarray(g)[inner & edge], np.asarray(a)[inner & edge])


@pytest.mark.parametrize("cells, ghost, periodic", [((24, 16), (4, 8), None), ((12, 10, 14), (2, 3, 1), None),
                                                    ((24, 16), (0, 2), (True, False))])
def test_the_band_is_mirror_symmetric(cells, ghost, periodic):
    """Mirror a field about the middle of the domain along a bounded direction (the component along that
    direction changes sign): the result is the mirror image, to rounding. With a band that is deeper on one
    side the difference is of the size of the result."""
    grid = Grid.bounded(cells, 0.1, periodic=periodic, ghost=ghost)
    operator = boundary.convection_for(grid, "quick")
    u = _field(grid, 9)

    def mirror(field, d):
        g, m = grid.ghost[d], grid.cells[d]
        out = []
        for c, a in enumerate(field):
            a = np.asarray(a)
            index = np.arange(grid.shape[d])
            # a cell j maps to 2 g + m - 1 - j, a face j to 2 g + m - j; positions that fall outside stay zero
            source = (2 * g + m - index) if c == d else (2 * g + m - 1 - index)
            ok = (source >= 0) & (source < grid.shape[d])
            b = np.zeros_like(a)
            dst = [slice(None)] * grid.ndim
            dst[d] = np.where(ok)[0]
            src = [slice(None)] * grid.ndim
            src[d] = source[ok]
            b[tuple(dst)] = (-1.0 if c == d else 1.0) * a[tuple(src)]
            out.append(b)
        return out

    for d in range(grid.ndim):
        if grid.periodic[d]:
            continue
        # a field that is its own mirror image wherever both a position and its image are stored
        sym = [0.5 * (np.asarray(a) + b) for a, b in zip(u, mirror(u, d))]
        got = [np.asarray(c) for c in operator(tuple(jnp.asarray(a) for a in sym), grid.h)]
        image = mirror(got, d)
        inner = ~_deep_ghost(grid, depth=0)
        for c in range(grid.ndim):
            keep = inner.copy()
            if c == d:      # the faces of this component strictly inside the domain
                i = np.arange(grid.shape[d]).reshape(tuple(-1 if e == d else 1 for e in range(grid.ndim)))
                keep &= (i > grid.ghost[d]) & (i < grid.ghost[d] + grid.cells[d])
            scale = np.max(np.abs(got[c][keep]))
            assert np.max(np.abs(got[c][keep] - image[c][keep])) < 1e-12 * scale, (d, c)


def test_a_periodic_direction_of_a_mixed_grid_wraps():
    """Rolling the field along the periodic direction rolls the result: no band, no seam there."""
    grid = Grid.bounded((24, 16), 0.1, periodic=(False, True), ghost=(2, 0))
    u = _field(grid, 5)
    operator = boundary.convection_for(grid)
    plain = operator(u, grid.h)
    rolled = operator(tuple(jnp.roll(c, 5, axis=1) for c in u), grid.h)
    for a, b in zip(plain, rolled):
        np.testing.assert_array_equal(np.asarray(jnp.roll(a, 5, axis=1)), np.asarray(b))


def test_nested_levels_take_the_plain_operator_on_patches_and_the_edge_treatment_on_a_bounded_top():
    top = Grid.bounded((16, 16), 0.2, ghost=(2, 2))
    nst = nested.nest(top, [((4, 4), (8, 8))], align=8)
    schemes = nested.level_convections(nst)
    assert schemes[0] is ops.CONVECTION["quick"]
    u = _field(top, 7)
    for a, b in zip(schemes[-1](u, top.h), boundary.convection_for(top, "quick")(u, top.h)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert nested.level_convections(nst, "central") == [ops.convection_central] * 2
    periodic = nested.nest(Grid.periodic_box(16, 2), [((4, 4), (8, 8))], align=8)
    assert nested.level_convections(periodic) == [ops.CONVECTION["quick"]] * 2


# --------------------------------------------------------------------------- what stays central must be named

def test_refluxing_needs_the_central_scheme_by_name():
    nst = nested.nest(Grid.periodic_box(16, 2), [((4, 4), (8, 8))], align=8)
    with pytest.raises(ValueError):
        nested.make_momentum(nst, 0.01, reflux=True)
    with pytest.raises(ValueError):
        nested.make_momentum(nst, 0.01, reflux=True, convection="quick")
    nested.make_momentum(nst, 0.01, reflux=True, convection="central")
    nested.make_momentum(nst, 0.01, reflux=True, convection=ops.convection_central)
    with ops.default_convection("central"):
        nested.make_momentum(nst, 0.01, reflux=True)


def test_the_fixed_body_device_step_needs_the_central_scheme_by_name():
    """It raises before it looks for the extension, so this runs without a GPU."""
    from fluidcraft.cuda import Flow2D, schemes

    grid = Grid(shape=(16, 16), h=0.1)
    with pytest.raises(NotImplementedError, match="convection='central'"):
        Flow2D(grid, None, 0.01, 0.01)
    with pytest.raises(NotImplementedError):
        Flow2D(grid, None, 0.01, 0.01, convection="quick")
    assert schemes.scheme_code() == schemes.CONVECTION_SCHEMES["quick"] == 1
    assert schemes.scheme_code("central") == 0
    with ops.default_convection("central"):
        assert schemes.scheme_code() == 0
    with pytest.raises(ValueError):
        schemes.scheme_code("upwind1")                    # a scheme of the reference layer the devices lack


# --------------------------------------------------------------------------- the benches

def test_run_names_and_specs_carry_the_scheme():
    o = cylinder_re100_2d.parse("case=zero,d=32,conv=quick")
    assert o["options"] == {"conv": "quick"}
    assert cylinder_re100_2d.run_name(o["case"], o["d"], o["options"]) == "b18_zero_d32_quick"
    assert cylinder_re100_2d.run_name("zero", 16, {"height": 80.0, "lu": 20.0, "coarse": 16, "conv": "quick"}) \
        == "b18_zero_d16_H80_lu20_c16_quick"
    # central keeps the names of the recorded runs; a spec without the key takes the default and says so
    assert cylinder_re100_2d.run_name("zero", 32, {"conv": "central"}) == "b18_zero_d32"
    assert cylinder_re100_2d.run_name("zero", 32, {}) == "b18_zero_d32_quick"
    assert cylinder_re100_2d.configure("zero", 4, lu=4.0, ld=8.0, height=8.0)["convection"] == "quick"
    assert cylinder_re100_2d.configure("zero", 4, lu=4.0, ld=8.0, height=8.0, conv="central")["convection"] == "central"
    with ops.default_convection("central"):
        assert cylinder_re100_2d.run_name("zero", 32, {}) == "b18_zero_d32"
        assert cylinder_re100_2d.configure("zero", 4, lu=4.0, ld=8.0, height=8.0)["convection"] == "central"
    with pytest.raises(ValueError):
        cylinder_re100_2d.configure("zero", 4, lu=4.0, ld=8.0, height=8.0, conv="third_order")


def test_other_benches_carry_the_scheme_in_their_run_names():
    from fluidcraft.cases.bodies import oscillating_cylinder_2d
    from fluidcraft.cases.flows import naca0012_2d, schaefer_turek_3d_1z
    from fluidcraft.cases.bodies import settling_sphere_ten_cate_3d, settling_cylinder_2d
    from fluidcraft.cases.common import eel_setup_3d

    assert oscillating_cylinder_2d.run_name("re100kc5", 128, wall_shift=True, conv="quick") == "b3_re100kc5_d128_shift_quick"
    assert oscillating_cylinder_2d.run_name("re100kc5", 32, domain=31.0, wall_shift=True, conv="quick") == "b3_re100kc5_d32_L31_shift_quick"
    assert oscillating_cylinder_2d.run_name("re100kc5", 128, wall_shift=True, conv="central") == "b3_re100kc5_d128_shift"
    assert oscillating_cylinder_2d.run_name("re100kc5", 128, wall_shift=True) == "b3_re100kc5_d128_shift_quick"
    assert settling_sphere_ten_cate_3d.run_name("E4", 24, settling_sphere_ten_cate_3d.SIGMA, 1e-10, "exact", None, False, "quick") == "b11_E4_d24_quick"
    assert settling_sphere_ten_cate_3d.run_name("E4", 16, settling_sphere_ten_cate_3d.SIGMA, 1e-10, "exact", None, True, "quick") == "b11_E4_d16_ws_quick"
    assert settling_sphere_ten_cate_3d.run_name("E4", 24, settling_sphere_ten_cate_3d.SIGMA, 1e-10, "exact", conv="central") == "b11_E4_d24"
    assert settling_cylinder_2d.run_name(2, 20, conv="quick") == settling_cylinder_2d.run_name(2, 20) == "b11a_k2_n20_quick"
    assert settling_cylinder_2d.run_name(2, 20, conv="central") == "b11a_k2_n20"
    opts = schaefer_turek_3d_1z._parse_run("n=82,shift=1,conv=quick")
    assert opts == {"n": 82, "wall_shift": True, "convection": "quick"}
    assert schaefer_turek_3d_1z.run_name(opts) == "xc1_n82_shift_quick"
    assert schaefer_turek_3d_1z.run_name({"n": 82, "convection": "central"}) == "xc1_n82_bdim"
    assert schaefer_turek_3d_1z.run_name({"n": 82}) == "xc1_n82_bdim_quick"
    assert naca0012_2d.run_name({"n": 90}) == "xa_n90_sharp_quick"
    assert naca0012_2d.run_name({"n": 90, "convection": "central"}) == "xa_n90_sharp_central"
    # the 3D swims: central keeps the names of the recorded runs, any other scheme is in the name
    named = eel_setup_3d._parse_run("carling:64:4x2x1:16/ax=-1.5/wx=0.5/ay=1.0/wy=0.5/conv=quick")
    plain = eel_setup_3d._parse_run("carling:64:4x2x1:16/ax=-1.5/wx=0.5/ay=1.0/wy=0.5")
    central = eel_setup_3d._parse_run("carling:64:4x2x1:16/ax=-1.5/wx=0.5/ay=1.0/wy=0.5/conv=central")
    assert named["conv"] == plain["conv"] == "quick" and central["conv"] == "central"
    assert eel_setup_3d.run_name(named) == eel_setup_3d.run_name(plain)
    assert "_conv_quick" in eel_setup_3d.run_name(named)
    assert "conv" not in eel_setup_3d.run_name(central)


def test_the_entry_option_and_the_stamp():
    assert conv.split_option(["K4S", "--convection", "central", "--out", "x.json"]) == ("central", ["K4S", "--out", "x.json"])
    assert conv.split_option(["--convection=quick", "K4S"]) == ("quick", ["K4S"])
    assert conv.split_option(["K4S"]) == (None, ["K4S"])
    with pytest.raises(SystemExit):
        conv.split_option(["--convection", "third_order"])
    with pytest.raises(SystemExit):
        conv.split_option(["K4S", "--convection"])

    @conv.entry
    def main(argv=None):
        return conv.stamp({"argv": argv})

    assert main(["a", "--convection", "central"]) == {"argv": ["a"], "convection_default": "central"}
    assert main(["a"]) == {"argv": ["a"], "convection_default": "quick"}
    assert conv.name() == "quick"


def test_rigid_step_without_a_name_is_the_quick_step_and_central_is_the_earlier_one():
    """On B18's bounded grid: no name and ``quick`` give the same bits; ``central`` by name and the central
    operator passed in give the same bits (the path of the runs recorded before the default changed)."""
    from fluidcraft.ref.boundary import make_fill
    from fluidcraft.ref.free_body import Mount, RigidBody, initial_extra, make_coupled_step

    setup = cylinder_re100_2d.configure("zero", 4, lu=4.0, ld=8.0, height=8.0)
    grid, dt, nu = setup["grid"], setup["dt"], setup["nu"]
    bc = cylinder_re100_2d.boundary_conditions()
    body = RigidBody(cylinder_re100_2d.cylinder_sdf, 0.0, (0.0, 0.0, 0.0))
    mount = Mount((0.0, 0.0), (0.0, 0.0), setup["centre"], cylinder_re100_2d.DOF["y"])
    u0 = make_fill(grid, bc)(cylinder_re100_2d.initial_velocity(grid, setup["centre"]))
    init = (u0, jnp.zeros(grid.shape), tuple(jnp.asarray(np.float64(v)) for v in setup["centre"]),
            jnp.zeros(3), jnp.zeros(3), initial_extra(grid, 3, solved=1))
    hashes = {}
    for label, options in (("none", {}), ("quick", {"convection": "quick"}),
                           ("quick_operator", conv.options("quick", grid)),
                           ("central", {"convection": "central"}),
                           ("central_operator", {"convection": ops.convection_central})):
        step = jax.jit(make_coupled_step(grid, nu, dt, body, None, eps_cells=cylinder_re100_2d.EPS_CELLS, tol=1e-8,
                                         mount=mount, bc=bc, **options))
        state = init
        for _ in range(4):
            state = step(state)
        hashes[label] = cylinder_re100_2d.state_hash(state)
    assert hashes["none"] == hashes["quick"] == hashes["quick_operator"]
    assert hashes["central"] == hashes["central_operator"]
    assert hashes["none"] != hashes["central"]


def test_quick_run_of_the_case_is_finite_and_differs_from_central():
    dt = cylinder_re100_2d.configure("zero", 4, lu=4.0, ld=8.0, height=8.0)["dt"]
    sims = {}
    for name in ("central", "quick", None):
        setup = cylinder_re100_2d.configure("zero", 4, lu=4.0, ld=8.0, height=8.0, conv=name)
        sims[name] = cylinder_re100_2d.simulate(setup, 8 * dt, 8 * dt, chunk=4, snapshot=False)
        assert sims[name]["finite"] and np.all(np.isfinite(sims[name]["history"]))
    assert sims["central"]["state_sha256"] != sims["quick"]["state_sha256"]
    assert sims[None]["state_sha256"] == sims["quick"]["state_sha256"]
    # the transverse force on the massless cylinder vanishes with either scheme
    assert np.max(np.abs(sims["quick"]["history"][8:, 6])) < 1e-8
