"""The 3D core on the periodic box (:class:`fluidcraft.cuda.step3d.Flow3D`) against the reference layer.

The pieces that run on the CPU (the band of the mixing, the copied B21 metrics on the spectral
reference itself) are always checked. The step tests need the extension ``_fluidcraft_step3d`` and
a GPU (skipped otherwise): every variant runs twice from the same state and must repeat
bitwise (velocity, potential, per-step CG records); the float64 V-cycle must take the CG
iterations of :func:`fluidcraft.ref.stepper.make_immersed_step` at every step and match its
velocity within 1e-10; the float32 V-cycle must meet the tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.checks import periodic_step3d
from fluidcraft.cuda import step3d as c3

gpu = pytest.mark.skipif(not c3.available(), reason=f"_fluidcraft_step3d: {c3.unavailable_reason()}")


def test_band_holds_every_face_the_mixing_changes():
    imm = periodic_step3d.sphere_immersion(32)
    band = c3.band_of(imm, (32, 32, 32))
    for d in range(3):
        m0 = np.asarray(imm.mu0[d])
        m1 = [np.asarray(imm.mu1n[d][e]) for e in range(3)]
        sel = (m0 != 1.0) | (m1[0] != 0.0) | (m1[1] != 0.0) | (m1[2] != 0.0)
        idx = band["idx"][band["comp"] == d]
        assert np.array_equal(np.sort(idx), np.nonzero(sel.ravel())[0])
        assert np.array_equal(band["mu0"][band["comp"] == d], m0.ravel()[idx])
    assert band["idx"].size > 0


def test_metrics_of_the_reference_itself():
    ref = periodic_step3d.load_reference()
    sel = ref["t"] <= 20.0
    m = periodic_step3d.metrics(ref["t"][sel], ref["ek"][sel], ref["enstrophy"][sel])
    assert abs(m["eps_peak"] - periodic_step3d.REFERENCE["eps_peak"]) < 2e-5
    assert abs(m["ek_10"] - periodic_step3d.REFERENCE["ek_10"]) < 1e-5


def test_initial_velocity_matches_b21():
    from fluidcraft.ref.grid import Grid

    n = 16
    grid = Grid.periodic_box(n, 3)
    x0, y0, z0 = grid.faces(0)
    x1, y1, z1 = grid.faces(1)
    u = periodic_step3d.initial_velocity(n)
    assert np.array_equal(u[0], np.sin(x0) * np.cos(y0) * np.cos(z0))
    assert np.array_equal(u[1], -np.cos(x1) * np.sin(y1) * np.cos(z1))
    assert abs(periodic_step3d.np_diagnostics(u, grid.h)["ek"] - 0.125) < 1e-12


@gpu
@pytest.mark.parametrize("name", ["tgv32_f64", "sphere32_f64"])
def test_float64_cycle_matches_reference_and_repeats(name):
    case = next(c for c in periodic_step3d.D2_CASES if c[0] == name)
    r = periodic_step3d.run_case(*case)
    assert r["repeat_bitwise"]
    assert r["cuda_iters"] == r["ref_iters"]
    assert r["rel_u"] < 1e-10
    assert r["passed"]


@gpu
def test_float32_cycle_meets_the_tolerance_and_repeats():
    r = periodic_step3d.run_case("t", 32, "sphere", "f32", "adaptive", 1.0, 1e-6, 10, None)
    assert r["repeat_bitwise"]
    assert r["relres_max"] <= 1e-6
    assert r["passed"]
