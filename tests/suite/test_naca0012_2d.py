"""XC2 (NACA 0012 on nested grids): the signed distance, the grid family, the convection switch, the statistics."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fluidcraft.cases.flows import naca0012_2d
from fluidcraft.ref import multigrid, nested, ops

gpu_only = pytest.mark.skipif(jax.default_backend() == "cpu",
                              reason="nested airfoil step: XLA CPU compilation takes minutes; runs in GPU jobs")


@pytest.mark.parametrize("te", ["sharp", "blunt"])
def test_signed_distance_of_the_section(te):
    poly = naca0012_2d.outline(te)
    lab = naca0012_2d.to_lab(poly[:, 0], poly[:, 1])
    d, _ = naca0012_2d.sdf(lab, te)
    assert np.max(np.abs(d)) < 1e-12                       # zero on the outline
    # points pushed out and in along the outline's normals: the distance is the offset
    seg = np.roll(poly, -1, axis=0) - poly
    keep = np.linalg.norm(seg, axis=1) > 0.0
    mid = (poly + 0.5 * seg)[keep]
    nrm = np.column_stack([seg[keep, 1], -seg[keep, 0]]) / np.linalg.norm(seg[keep], axis=1)[:, None]
    for offset in (0.004, -0.0004):
        pts = mid + offset * nrm
        d, n = naca0012_2d.sdf(naca0012_2d.to_lab(pts[:, 0], pts[:, 1]), te)
        # away from the nose and the trailing edge the nearest point is the foot of the normal
        body = (mid[:, 0] > 0.05) & (mid[:, 0] < 0.9)
        assert np.max(np.abs(d[body] - offset)) < 2e-6, np.max(np.abs(d[body] - offset))
        assert np.all(np.sign(d[body]) == np.sign(offset))
        assert np.max(np.abs(np.hypot(*n) - 1.0)) < 1e-12
    # far away: positive, at least FAR
    x = np.array([naca0012_2d.QUARTER[0] + 3.0, naca0012_2d.QUARTER[0] - 2.0])
    y = np.array([naca0012_2d.QUARTER[1] + 1.0, naca0012_2d.QUARTER[1] - 5.0])
    d, _ = naca0012_2d.sdf((x, y), te)
    assert np.all(d >= naca0012_2d.FAR)
    # the trailing edge: nose up, so it lies below and behind the quarter-chord point
    tx, ty = naca0012_2d.to_lab(1.0, 0.0)
    a = math.radians(naca0012_2d.ALPHA_DEG)
    assert abs(tx - naca0012_2d.QUARTER[0] - 0.75 * math.cos(a)) < 1e-12 and abs(ty - naca0012_2d.QUARTER[1] + 0.75 * math.sin(a)) < 1e-12
    thickness = 2.0 * float(naca0012_2d.half_thickness(1.0, te))
    assert (abs(thickness - 0.00252) < 1e-5) if te == "blunt" else (abs(thickness) < 1e-12)


@pytest.mark.parametrize("n", [45, 90, 180, 360])
def test_grid_family(n):
    nst = naca0012_2d.make_nested(n)
    assert nst.levels == naca0012_2d.LEVELS[n] + 1
    assert abs(nst.grids[0].h * n - 1.0) < 1e-12
    for l in range(nst.levels - 1):
        assert abs(nst.grids[l + 1].h - 2.0 * nst.grids[l].h) < 1e-15
        box = naca0012_2d.BOXES[l]
        for d in range(2):
            assert abs(nst.origins[l][d] - (naca0012_2d.QUARTER[d] + box[d][0] * naca0012_2d.UNIT)) < 1e-9
            assert abs(nst.grids[l].lengths[d] - (box[d][1] - box[d][0]) * naca0012_2d.UNIT) < 1e-9
    # the section and the force region lie well inside the finest box
    poly = naca0012_2d.outline("blunt")
    x, y = naca0012_2d.to_lab(poly[:, 0], poly[:, 1])
    lo, hi = nst.origins[0], [o + s for o, s in zip(nst.origins[0], nst.grids[0].lengths)]
    assert x.min() - lo[0] > 0.4 and hi[0] - x.max() > 1.0
    assert y.min() - lo[1] > 0.4 and hi[1] - y.max() > 0.4
    if n > 45:                                             # the same boxes: twice the cells of the next coarser grid
        coarser = naca0012_2d.make_nested(n // 2)
        assert nst.grids[0].cells == tuple(2 * c for c in coarser.grids[0].cells)
    # every patch V-cycle can halve its stored shape down to the size of the dense coarsest solve
    # (n = 180 with stored 552 x 248 stopped at 69 x 31 and failed in an earlier run)
    for grid in nst.grids[:-1]:
        shape = tuple(grid.shape)
        while any(nested._coarsen_flags(shape)):
            shape = tuple(s // 2 if flag else s for s, flag in zip(shape, nested._coarsen_flags(shape)))
        assert math.prod(shape) <= multigrid.DENSE_MAX, (n, grid.shape, shape)
        assert grid.shape != nst.grids[-1].shape


def test_grid_of_the_finished_runs_is_unchanged():
    # the saved states of earlier runs (n = 90) are stored arrays of these shapes
    nst = naca0012_2d.make_nested(90)
    assert [tuple(g.shape) for g in nst.grids] == [(280, 128), (280, 128), (280, 128), (264, 128), (256, 256)]


def test_quick_keeps_the_central_scheme_at_the_domain_boundary():
    nst = naca0012_2d.make_nested(45)
    top = nst.grids[-1]
    conv = naca0012_2d.make_convection("quick", top)
    rng = np.random.default_rng(1)
    u = tuple(jnp.asarray(rng.standard_normal(top.shape)) for _ in range(2))
    out, quick, central = conv(u, top.h), ops.CONVECTION["quick"](u, top.h), ops.convection_central(u, top.h)
    g, m = top.ghost[0], top.cells[0]
    inner = (slice(g + 8, g + m - 8),) * 2
    edge = (slice(g, g + 2), slice(g + 8, g + m - 8))
    for d in range(2):
        assert np.array_equal(np.asarray(out[d])[inner], np.asarray(quick[d])[inner])
        assert np.array_equal(np.asarray(out[d])[edge], np.asarray(central[d])[edge])
    # a patch (another stored shape) takes the wide scheme everywhere
    fine = nst.grids[0]
    v = tuple(jnp.asarray(rng.standard_normal(fine.shape)) for _ in range(2))
    for a, b in zip(conv(v, fine.h), ops.CONVECTION["quick"](v, fine.h)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert naca0012_2d.make_convection("central", top) is ops.convection_central


def test_central_scheme_on_the_finest_levels_only():
    nst = naca0012_2d.make_nested(90)
    conv = naca0012_2d.make_convection("quick", nst.grids[-1], central_below=nst.grids[2].h)
    rng = np.random.default_rng(2)
    for l, wide in ((0, False), (1, False), (2, True), (3, True)):
        grid = nst.grids[l]
        u = tuple(jnp.asarray(rng.standard_normal(grid.shape)) for _ in range(2))
        want = (ops.CONVECTION["quick"] if wide else ops.convection_central)(u, grid.h)
        for a, b in zip(conv(u, grid.h), want):
            assert np.array_equal(np.asarray(a), np.asarray(b))


def test_grown_box_and_first_velocity_above_the_threshold():
    base, grown = naca0012_2d.make_nested(90), naca0012_2d.make_nested(90, grow=(2, 16, 16))
    assert grown.grids[2].cells == (base.grids[2].cells[0] + 16, base.grids[2].cells[1] + 16)
    assert grown.origins[2] == base.origins[2]
    for l in (0, 1, 3, 4):
        assert grown.grids[l].cells == base.grids[l].cells and grown.origins[l] == base.origins[l]
    assert abs(grown.grids[2].lengths[0] - base.grids[2].lengths[0] - 16 * naca0012_2d.UNIT) < 1e-12

    def row(level, value, finite=True):
        return {"level": level, "max": value, "finite": finite, "x": 1.0, "y": 2.0}

    units = [{"t": 1.0, "levels": [row(0, 1.38), row(1, 1.1)]}, {"t": 2.0, "levels": [row(0, 1.3), row(1, 1.6)]},
             {"t": 3.0, "levels": [row(0, -1.0, False), row(1, -1.0, False)]}]
    found = naca0012_2d.first_above(units)
    assert found["unit"]["t"] == 2.0 and [r["level"] for r in found["unit"]["levels"]] == [1]
    assert naca0012_2d.first_above(units[:1])["unit"] is None
    chunks = {"chunks": [{"t": 1.5, "levels": [row(0, 1.2)]}, {"t": 1.6, "levels": [row(0, 1.2), row(1, 1.51)]}]}
    assert naca0012_2d.first_above(units, chunks)["chunk"]["t"] == 1.6


def test_statistics_of_a_known_signal():
    t = np.arange(0.0, 100.0, 0.002) + 0.001
    f = 0.87
    cl = 0.41 + 0.023 * np.sin(2.0 * np.pi * f * t + 0.3)
    cd = 0.165 + 0.0024 * np.sin(2.0 * np.pi * f * t + 1.1)
    s = naca0012_2d.statistics(t, cd, cl, 60.0, 100.0)
    assert s["periodic"] and s["periods"] == 34
    assert abs(s["c_l_mean"] - 0.41) < 1e-6 and abs(s["c_d_mean"] - 0.165) < 1e-6
    assert abs(s["st_chord"] - f) < 1e-5
    assert abs(s["st_sin_alpha"] - f * math.sin(math.radians(naca0012_2d.ALPHA_DEG))) < 1e-5
    assert abs(s["c_l_amplitude"] - 0.023) < 1e-6


def test_immersion_of_the_finest_level():
    nst = naca0012_2d.make_nested(45)
    imm = naca0012_2d.measure(nst, "sharp")
    shifted = naca0012_2d.measure(nst, "sharp", 0.05)
    for d in range(2):
        mu0 = np.asarray(imm.mu0[d])
        assert mu0.min() >= 0.0 and mu0.max() <= 1.0 and mu0.min() < 0.05 and mu0.max() == 1.0
        # the shift grows the body: the distance falls by the offset
        delta = np.asarray(shifted.dist[d]) - np.asarray(imm.dist[d])
        assert np.allclose(delta, delta.flat[0]) and delta.flat[0] < 0.0


@gpu_only
@pytest.mark.parametrize("convection", ["central", "quick"])
def test_short_airfoil_run(convection):
    sim = naca0012_2d.simulate(45, "sharp", convection, t_end=1.0)
    assert sim["finite"]
    assert sim["max_div"] < 1e-8
    assert abs(sim["net_outflux"]) < 1e-12
    # just after the impulsive start: positive lift and drag of order one
    assert 0.0 < sim["units"][-1]["c_l"] < 3.0 and 0.0 < sim["units"][-1]["c_d"] < 3.0
    assert sim["first_above"]["unit"] is None and len(sim["units"][-1]["levels"]) == 4


@gpu_only
def test_short_run_with_the_options_of_the_corner_job(tmp_path):
    sim = naca0012_2d.simulate(45, "sharp", "quick", t_end=1.0, central_levels=1, grow=(2, 16, 16), dumps=(0.5, 1.0),
                      fields_to=tmp_path / "x_fields.npz")
    assert sim["finite"] and sim["max_div"] < 1e-8
    assert [round(d["t"], 2) for d in sim["dumps"]] == [0.5, 1.0]
    assert all((tmp_path / d["file"]).exists() for d in sim["dumps"])
    assert sim["first_above"]["unit"] is None
    box = sim["levels"][2]["box"]
    assert abs(box[1] - 10.024) < 1e-3 and abs(box[3] - 3.157) < 1e-3
