"""The self-propelled body on a nested grid that follows it: small cases."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.bodies import eel_2d
from fluidcraft.ref import nested
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.nested_body import make_shift
from tests.checks import eel_2d_added_mass, eel_2d_geometry_timing, eel_2d_lockstep


def _poly(points, c: int):
    """A velocity component that is quadratic in every direction (and mixed)."""
    x, y = points
    return (0.3 + 0.7 * x - 0.4 * y + 0.5 * x * x - 0.2 * y * y + 0.6 * x * y + 0.1 * x * x * y * y) * (1.0 + 0.5 * c)


@pytest.mark.parametrize("boxes", [[((6, 5), (14, 12))], [((6, 5), (14, 12)), ((5, 4), (16, 14))]])
@pytest.mark.parametrize("d,sign", [(0, -1), (0, 1), (1, -1), (1, 1)])
def test_shift_interpolates_quadratics_exactly(boxes, d, sign):
    nst = nested.nest(Grid.periodic_box(32, 2, length=3.2), boxes)
    hb = nst.grids[-1].h
    u = [tuple(jnp.asarray(_poly(nst.faces(l, c), c)) for c in range(2)) for l in range(nst.levels)]
    phi = [jnp.zeros(g.shape) for g in nst.grids]
    shift = make_shift(nst)
    moved, _ = jax.jit(lambda u, phi: shift(u, phi, d, sign))(u, phi)
    for l in range(nst.levels - 1):
        for c in range(2):
            pts = list(nst.faces(l, c))
            pts[d] = pts[d] + sign * hb
            want = _poly(pts, c)
            mask = nested.valid_faces(nst, l, c)
            err = np.max(np.abs(np.asarray(moved[l][c]) - want)[mask])
            assert err < 1e-12, (l, c, err)
    cost = shift.cost[d]
    assert cost["layers_per_level"] == [2 ** (nst.levels - 1 - l) for l in range(nst.levels - 1)]
    assert cost["faces_interpolated"] > 0 and cost["cells_interpolated"] > 0


def test_shift_there_and_back_keeps_the_old_data_bit_for_bit():
    nst = nested.nest(Grid.periodic_box(32, 2, length=3.2), [((6, 5), (14, 12)), ((5, 4), (16, 14))])
    rng = np.random.default_rng(5)
    u = nested.average_down(nst, [tuple(jnp.asarray(rng.standard_normal(g.shape)) for _ in range(2)) for g in nst.grids])
    phi = [jnp.asarray(rng.standard_normal(g.shape)) for g in nst.grids]
    shift = make_shift(nst)
    for d in range(2):
        back, phi_back = jax.jit(lambda u, phi: shift(*shift(u, phi, d, -1), d, 1))(u, phi)
        for l in range(nst.levels):
            grid = nst.grids[l]
            m = 2 ** (nst.levels - 1 - l)
            for c in range(2):
                keep = nested.valid_faces(nst, l, c)
                if l < nst.levels - 1:               # the layers that left the patch and came back interpolated
                    i = np.arange(grid.shape[d]).reshape(tuple(-1 if e == d else 1 for e in range(2)))
                    top = grid.ghost[d] + grid.cells[d] + (1 if c == d else 0)
                    keep = keep & (i < top - m)
                # data that sat under the finer patch in between were replaced by its means, as they should
                keep = keep & ~np.roll(nested.covered_faces(nst, l, c), -m, axis=d)
                assert np.array_equal(np.asarray(back[l][c])[keep], np.asarray(u[l][c])[keep]), (d, l, c)
            top_level = nst.levels - 1
            valid = nested.valid_cells(nst, top_level) & ~np.roll(nested.covered_cells(nst, top_level), -1, axis=d)
            assert np.array_equal(np.asarray(phi_back[-1])[valid], np.asarray(phi[-1])[valid])


def test_prebuilt_vcycles_give_the_bits_of_the_default_composite_solver():
    nst = nested.nest(Grid.periodic_box(32, 2), [((6, 5), (14, 12)), ((5, 4), (16, 14))])
    rng = np.random.default_rng(7)
    rhs = [jnp.asarray(rng.standard_normal(g.shape)) for g in nst.grids]

    def solve(mu, rhs, with_prebuilt):
        pre = nested.prebuild(nst, mu) if with_prebuilt else None
        comp = nested.CompositeProjection(nst, mu, tol=1e-10, prebuilt=pre)
        x, k, _ = comp.solve(comp.compatible(rhs))
        return x, k

    mu = nested.poisson_weights(nst)
    a, ka = jax.jit(lambda mu, rhs: solve(mu, rhs, False))(mu, rhs)
    b, kb = jax.jit(lambda mu, rhs: solve(mu, rhs, True))(mu, rhs)
    assert int(ka) == int(kb)
    for x, y in zip(a, b):
        assert np.array_equal(np.asarray(x), np.asarray(y))


def test_layout_boxes_are_nested_nice_and_the_same_for_the_same_spacing():
    for n in (100, 372, 868):
        size = eel_2d.nice(n)
        assert size >= n and size % 2 == 0 and eel_2d._reduced(size) <= 25
    two, info2 = eel_2d.layout(0.02, 2)
    three, info3 = eel_2d.layout(0.02, 3)
    assert two.levels == 3 and three.levels == 4
    env = eel_2d.ENVELOPE
    for info in (info2, info3):
        for row in info["levels"][:-1]:
            beyond = row["beyond_envelope"]
            pad = eel_2d.PAD_CELLS * row["h"]
            assert beyond["ahead"] >= pad + 0.01 - 1e-12 and beyond["side_low"] >= pad + 0.01 - 1e-12
            assert beyond["side_high"] >= pad + 0.01 - 1e-12 and beyond["behind"] >= 2.0 * pad + 0.01 - 1e-12
            for s in row["stored"]:
                assert eel_2d._reduced(s) <= 25
    assert info3["cells_composite"] < info3["cells_uniform_at_finest"] / 10
    assert env["ahead"] > 0.39 and env["behind"] > 0.61


def test_one_level_reproduces_the_uniform_step():
    """Check A on a small box: the same CG gives round-off, the composite solver its tolerance, shifts relabel."""
    report = eel_2d_lockstep.run_lockstep(quick=True)
    case = report["cases"][0]["variants"]
    assert case["uniform"]["u"]["max_abs"] < 1e-12, case["uniform"]
    assert case["uniform"]["xc_history"]["max_abs"] < 1e-13
    assert case["composite"]["u"]["max_abs"] < 1e-7, case["composite"]
    assert case["uniform+shift"]["u"]["max_abs"] < 1e-10, case["uniform+shift"]
    assert case["composite+shift"]["u"]["max_abs"] < 1e-7, case["composite+shift"]


def test_nested_swim_smoke_and_added_mass():
    """One refinement around the eel on a small box: a short swim and the coupling's Jacobian against uniform."""
    row = eel_2d.swim(0.04, 1, 0.25, box=(5.12, 1.92))
    assert row["finite"]
    assert row["divergence_spread_h"] < 1e-8, row["divergence_spread_h"]
    assert row["iterations_pressure_max"] < 40 and row["iterations_influence_max"] < 40
    assert row["clearance_min_cells"][0] >= eel_2d.CLEARANCE_CELLS
    assert row["cells_composite"] < row["cells_uniform_at_h_near"]
    report = eel_2d_added_mass.run_added_mass(quick=True)
    for r in report["rows"]:
        assert r["nested"]["rel_diff_max"] < 0.02, r["nested"]
        assert r["nested"]["mass_rel_diff_max"] < 1e-9
        # the solve closed inside the smallest patch overestimates the lateral added mass
        assert r["local_pad8"]["added_mass_rel_diff_diag"][1] > abs(r["nested"]["added_mass_rel_diff_diag"][1])


def test_band_measure_matches_the_window_measure():
    """The geometry evaluated on the tiles near the body: everything the step reads, to round-off."""
    report = eel_2d_geometry_timing.run_timing(quick=True)
    row = report["rows"][0]
    assert max(row["band_minus_window_max_abs"].values()) < 1e-13, row["band_minus_window_max_abs"]
    assert row["band"]["points"] < row["window"]["points"]


def test_marching_in_pieces_with_a_checkpoint_continues_the_same_run(tmp_path):
    """Pieces of five steps, stopped after the first and resumed from its checkpoint, against one march of ten."""
    run = eel_2d.make_run(0.04, 1, box=(5.12, 1.92))
    _, whole, _, _ = eel_2d.march(run, 10)
    ckpt = str(tmp_path / "run.npz")
    _, part, _, _, done, _ = eel_2d.march_chunked(run, 10, 5, checkpoint=ckpt, deadline=0.0)
    assert done == 5 and part["xc"].shape[0] == 5
    final, hist, _, _, done, resumed = eel_2d.march_chunked(run, 10, 5, checkpoint=ckpt, resume=ckpt)
    assert done == 10 and resumed == 5
    for key in ("xc", "q", "alpha"):
        assert np.max(np.abs(hist[key] - whole[key])) < 1e-13, key
    assert np.array_equal(hist["shift"], whole["shift"])
